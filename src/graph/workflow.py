"""LangGraph closed-loop SFT & DPO synthesis workflow.

Architecture:
    classify -> evolve -> generate (1 or Best-of-N) -> critic -> track_progress
                                                          ▲            │
                                                          │            ├──(done)──> finalize -> END
                                                          └─ refiner ◀─┴──(continue)

For CODE tasks with Best-of-N >= 2, `generate` performs Execution-Guided Best-of-N:
all candidates are verified inside the isolated sandbox against adversarial edge-case
and differential-oracle unit tests BEFORE invoking PairwiseJudge:
- If one candidate strictly outperforms others on test pass rate, it wins objectively
  (saving judge LLM calls) and emits a zero-noise `execution_verified` DPO pair.
- If top candidates tie on execution pass rate, PairwiseJudge (with A/B swap check)
  breaks the tie cleanly.
"""

from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Literal, Optional, Tuple, TypedDict

from langgraph.graph import END, StateGraph

from config.settings import Settings, settings as default_settings
from src.agents.critic import CriticAgent
from src.agents.generator import GeneratorAgent
from src.agents.pairwise_judge import PairwiseJudge
from src.agents.refiner import RefinerAgent
from src.core.code_sandbox import (
    CodeSandbox,
    CodeTestCase,
    CodeValidationResult,
    extract_api_signature,
    extract_interface_stub,
    extract_python_code,
)
from src.core.complexity_evolver import InstructionEvolver
from src.core.local_context import LocalContextRetriever
from src.core.task_classifier import TaskClassifier
from src.core.test_generator import AdversarialTestGenerator
from src.llm.deepseek_client import LLMClientProtocol
from src.schemas import (
    ChecklistItem,
    CritiqueResult,
    DPOPair,
    SFTExample,
    SynthesisRecord,
    TaskType,
    UsageStats,
)


class WorkflowState(TypedDict, total=False):
    task_id: str
    original_task: str
    evolved_task: str
    task_type: TaskType
    local_context: str

    current_draft: Optional[SFTExample]
    current_critique: Optional[CritiqueResult]
    current_score: float

    # Execution-guided caching for CODE tasks & frozen rubric checklist across iterations
    precomputed_validation: Optional[CodeValidationResult]
    cached_test_suite: List[CodeTestCase]
    cached_api_signature: str
    frozen_checklist: List[ChecklistItem]

    best_draft: Optional[SFTExample]
    best_critique: Optional[CritiqueResult]
    best_verified: Optional[bool]
    best_score: float
    weakest_draft: Optional[SFTExample]
    weakest_score: float

    iteration: int
    stall_count: int
    refine_temperature: float
    should_continue: bool
    stopped_reason: str

    dpo_pairs: List[DPOPair]
    iteration_history: List[Dict[str, Any]]
    error: Optional[str]


class SynthesisWorkflow:
    """End-to-end async LangGraph pipeline producing verified SFT examples + DPO pairs."""

    def __init__(
        self,
        llm: LLMClientProtocol,
        *,
        app_settings: Optional[Settings] = None,
        local_retriever: Optional[LocalContextRetriever] = None,
        sandbox: Optional[CodeSandbox] = None,
        best_of_n: Optional[int] = None,
        quality_threshold: Optional[float] = None,
        max_iterations: Optional[int] = None,
        enable_evolution: Optional[bool] = None,
        enable_swap_check: Optional[bool] = None,
        enable_code_tests: bool = True,
    ):
        self.settings = app_settings or default_settings
        self.llm = llm
        self.local_retriever = local_retriever

        self.best_of_n = best_of_n if best_of_n is not None else self.settings.best_of_n
        self.quality_threshold = (
            quality_threshold if quality_threshold is not None else self.settings.quality_threshold
        )
        self.max_iterations = (
            max_iterations if max_iterations is not None else self.settings.max_iterations
        )
        self.stall_patience = self.settings.stall_patience
        self.enable_evolution = (
            enable_evolution if enable_evolution is not None else self.settings.enable_evolution
        )
        self.enable_code_tests = enable_code_tests
        self.dpo_min_margin = self.settings.dpo_min_score_margin
        self.include_think = self.settings.include_reasoning_trace

        gen_model = self.settings.generator_model
        critic_model = self.settings.critic_model
        swap_check = (
            enable_swap_check if enable_swap_check is not None else self.settings.enable_swap_check
        )

        self.sandbox = sandbox or CodeSandbox(
            timeout=self.settings.sandbox_timeout,
            memory_mb=self.settings.sandbox_memory_mb,
        )
        self.test_generator = AdversarialTestGenerator(llm=llm, model=critic_model)
        self.classifier = TaskClassifier(llm=llm, model=critic_model)
        self.evolver = InstructionEvolver(llm=llm, model=gen_model)
        self.generator = GeneratorAgent(llm=llm, model=gen_model)
        self.judge = PairwiseJudge(
            llm=llm,
            model=critic_model,
            enable_swap_check=swap_check,
            min_dpo_margin=max(0.4, self.dpo_min_margin * 0.6),
        )
        self.critic = CriticAgent(
            llm=llm,
            model=critic_model,
            sandbox=self.sandbox,
            test_generator=self.test_generator,
            enable_code_tests=enable_code_tests,
        )
        self.refiner = RefinerAgent(llm=llm, model=gen_model)

        self._graph = self._build_graph()

    def _build_graph(self):
        graph = StateGraph(WorkflowState)

        graph.add_node("classify", self._node_classify)
        graph.add_node("evolve", self._node_evolve)
        graph.add_node("generate", self._node_generate)
        graph.add_node("critic", self._node_critic)
        graph.add_node("track_progress", self._node_track_progress)
        graph.add_node("refiner", self._node_refiner)
        graph.add_node("finalize", self._node_finalize)

        graph.set_entry_point("classify")
        graph.add_edge("classify", "evolve")
        graph.add_edge("evolve", "generate")
        graph.add_edge("generate", "critic")
        graph.add_edge("critic", "track_progress")
        graph.add_conditional_edges(
            "track_progress",
            self._route_after_progress,
            {
                "refine": "refiner",
                "finalize": "finalize",
            },
        )
        graph.add_edge("refiner", "critic")
        graph.add_edge("finalize", END)

        return graph.compile()

    async def _node_classify(self, state: WorkflowState) -> Dict[str, Any]:
        cls = await self.classifier.classify(state["original_task"])
        ctx = ""
        if self.local_retriever is not None:
            ctx = self.local_retriever.format_context(state["original_task"], top_k=3)
        return {"task_type": cls.task_type, "local_context": ctx}

    async def _node_evolve(self, state: WorkflowState) -> Dict[str, Any]:
        evo = await self.evolver.maybe_evolve(
            state["original_task"],
            state["task_type"],
            enabled=self.enable_evolution,
        )
        return {"evolved_task": evo.evolved_instruction}

    async def _select_code_execution_guided(
        self,
        instruction: str,
        candidates: List[SFTExample],
    ) -> Tuple[SFTExample, CodeValidationResult, List[CodeTestCase], str, List[DPOPair]]:
        """Execution-Guided Best-of-N for CODE tasks.

        Runs adversarial edge + differential oracle unit tests on every candidate inside
        the sandbox BEFORE calling PairwiseJudge:
        - Clear pass-rate winner -> chosen objectively (0 judge calls) + emits verifiable DPO pair.
        - Tie among top candidates -> PairwiseJudge (A/B swap check) breaks the tie.
        """
        sig_suites: Dict[str, List[CodeTestCase]] = {}
        evaluated: List[Tuple[SFTExample, CodeValidationResult, List[CodeTestCase], str]] = []

        for cand in candidates:
            code = extract_python_code(cand.output)
            if not code:
                val = CodeValidationResult(
                    syntax_valid=False,
                    safety_passed=False,
                    can_execute=False,
                    error="未提取到 Python 代码块",
                )
                evaluated.append((cand, val, [], ""))
                continue

            sig = extract_api_signature(code)
            sig_key = sig or f"__anon_{len(sig_suites)}"
            if self.enable_code_tests and sig_key not in sig_suites:
                sig_suites[sig_key] = await self.test_generator.generate_suite(instruction, code)
            suite = sig_suites.get(sig_key, [])
            val = self.sandbox.validate_suite(code, suite) if suite else self.sandbox.validate(code)
            evaluated.append((cand, val, suite, sig))

        # CodeT-style Consensus + On-Demand TestAuditor:
        # Within each shared signature group with >= 2 executing candidates, when a test case
        # fails on 0/K candidates, invoke TestAuditor once to decide:
        #   - `test_bug`   -> quarantine the faulty/ambiguous test case (protect Precision)
        #   - `common_bug` -> KEEP the test case so Refiner fixes the shared blind spot (protect Recall)
        by_sig: Dict[str, List[int]] = {}
        for idx, (_, val, _, sig) in enumerate(evaluated):
            if sig and val.can_execute and val.tests_executed and val.case_results:
                by_sig.setdefault(sig, []).append(idx)

        for sig, idxs in by_sig.items():
            if len(idxs) < 2:
                continue
            ref_suite = evaluated[idxs[0]][2]
            suite_by_name = {tc.name: tc for tc in ref_suite}
            ref_code = extract_python_code(evaluated[idxs[0]][0].output) or ""
            stub = extract_interface_stub(ref_code) or sig

            case_names = [c.name for c in evaluated[idxs[0]][1].case_results]
            quarantine_names = set()
            for cname in case_names:
                pass_cnt = sum(
                    1
                    for i in idxs
                    for c in evaluated[i][1].case_results
                    if c.name == cname and c.passed
                )
                if pass_cnt != 0:
                    continue
                failed_tc = suite_by_name.get(cname)
                if failed_tc is None:
                    continue
                cand_errors = [
                    c.error or "AssertionError"
                    for i in idxs
                    for c in evaluated[i][1].case_results
                    if c.name == cname and not c.passed
                ]
                verdict, _ = await self.test_generator.audit_unanimous_failure(
                    instruction,
                    stub,
                    failed_tc,
                    cand_errors,
                )
                if verdict == "test_bug":
                    quarantine_names.add(cname)

            # Apply quarantine only if at least one non-quarantined test remains
            if quarantine_names and len(quarantine_names) < len(case_names):
                for i in idxs:
                    cand, val, suite, s = evaluated[i]
                    kept_cases = [c for c in val.case_results if c.name not in quarantine_names]
                    kept_suite = [tc for tc in suite if tc.name not in quarantine_names]
                    val.case_results = kept_cases
                    val.tests_total = len(kept_cases)
                    val.tests_passed_count = sum(1 for c in kept_cases if c.passed)
                    val.tests_passed = val.tests_total > 0 and val.tests_passed_count == val.tests_total
                    if val.tests_passed:
                        val.error = None
                    else:
                        failed_msgs = [
                            f"[{c.tier}] {c.name}: {c.error}" for c in kept_cases if not c.passed
                        ]
                        val.error = " | ".join(failed_msgs)[:500]
                    evaluated[i] = (cand, val, kept_suite, s)

        def _effective_rate(v: CodeValidationResult) -> float:
            if not v.syntax_valid or not v.safety_passed or not v.can_execute:
                return 0.0
            if not v.tests_executed:
                return 1.0
            # Evaluate on valid test cases excluding interface_mismatch artifacts
            comparable = [c for c in v.case_results if c.failure_kind != "interface_mismatch"]
            if not comparable:
                return 1.0
            return sum(1 for c in comparable if c.passed) / len(comparable)

        def _rank_key(item: Tuple[SFTExample, CodeValidationResult, List[CodeTestCase], str]):
            _, v, _, _ = item
            eff = round(_effective_rate(v), 4)
            return (
                int(v.can_execute and v.syntax_valid and v.safety_passed and not v.has_genuine_failure),
                eff,
                -len(v.logic_failed_cases),
                int(v.can_execute),
                int(v.syntax_valid and v.safety_passed),
            )

        evaluated.sort(key=_rank_key, reverse=True)
        top_key = _rank_key(evaluated[0])
        top_tied = [item for item in evaluated if _rank_key(item) == top_key]
        strictly_weaker = [item for item in evaluated if _rank_key(item) < top_key]

        dpo_pairs: List[DPOPair] = []

        if len(top_tied) == 1:
            winner_cand, winner_val, winner_suite, winner_sig = top_tied[0]
        else:
            # Break tie among equally-passing candidates using position-bias-checked PairwiseJudge
            tied_examples = [item[0] for item in top_tied]
            best_ex, judge_pairs, _ = await self.judge.select_best(
                instruction,
                TaskType.CODE,
                tied_examples,
                include_think=self.include_think,
            )
            dpo_pairs.extend(judge_pairs)
            winner_tuple = next(item for item in top_tied if item[0] is best_ex)
            winner_cand, winner_val, winner_suite, winner_sig = winner_tuple

        # Harvest zero-noise execution-verified DPO pair ONLY under strict validity conditions:
        # 1. Winner and loser were evaluated on the EXACT SAME shared black-box test suite (`winner_sig == loser_sig`)
        # 2. Winner executed cleanly and passed tests cleanly (no genuine failure on winner)
        # 3. Loser had a genuine logic/execution failure (NOT a mere interface_mismatch like missing optional __len__)
        if strictly_weaker and winner_val.can_execute and not winner_val.has_genuine_failure:
            eligible_losers = [
                item
                for item in strictly_weaker
                if item[3] == winner_sig and item[1].has_genuine_failure
            ]
            if eligible_losers:
                loser_cand, loser_val, _, _ = eligible_losers[-1]
                chosen_text = winner_cand.formatted_output(include_think=self.include_think)
                rejected_text = loser_cand.formatted_output(include_think=self.include_think)
                if chosen_text != rejected_text:
                    rate_diff = max(0.1, winner_val.test_pass_rate - loser_val.test_pass_rate)
                    if not loser_val.can_execute:
                        loser_desc = "沙箱执行报错/崩溃"
                    else:
                        failed_tiers = sorted({c.tier for c in loser_val.logic_failed_cases})
                        tier_note = f"，未通过层: {','.join(failed_tiers)}" if failed_tiers else ""
                        loser_desc = (
                            f"{loser_val.tests_passed_count}/{loser_val.tests_total} "
                            f"({loser_val.test_pass_rate:.0%}){tier_note}"
                        )
                    reason = (
                        f"同套黑盒对抗/对拍测试客观胜出: "
                        f"{winner_val.tests_passed_count}/{winner_val.tests_total} "
                        f"({winner_val.test_pass_rate:.0%}) vs {loser_desc}"
                    )
                    dpo_pairs.append(
                        DPOPair(
                            prompt=winner_cand.full_prompt,
                            chosen=chosen_text,
                            rejected=rejected_text,
                            source="execution_verified",
                            score_margin=round(rate_diff * 5.0, 3),
                            task_type=TaskType.CODE.value,
                            reason=reason,
                        )
                    )

        return winner_cand, winner_val, winner_suite, winner_sig, dpo_pairs

    async def _node_generate(self, state: WorkflowState) -> Dict[str, Any]:
        instruction = state["evolved_task"]
        task_type = state["task_type"]
        ctx = state.get("local_context", "")

        candidates = await self.generator.generate_candidates(
            instruction,
            task_type,
            n=self.best_of_n,
            local_context=ctx,
        )
        dpo_pairs = list(state.get("dpo_pairs", []))
        precomputed_val: Optional[CodeValidationResult] = None
        cached_suite: List[CodeTestCase] = []
        cached_sig = ""

        if len(candidates) > 1 and task_type == TaskType.CODE and self.enable_code_tests:
            (
                best_candidate,
                precomputed_val,
                cached_suite,
                cached_sig,
                exec_pairs,
            ) = await self._select_code_execution_guided(instruction, candidates)
            dpo_pairs.extend(exec_pairs)
        elif len(candidates) > 1:
            best_candidate, new_pairs, _ = await self.judge.select_best(
                instruction,
                task_type,
                candidates,
                include_think=self.include_think,
            )
            dpo_pairs.extend(new_pairs)
        else:
            best_candidate = candidates[0]

        return {
            "current_draft": best_candidate,
            "precomputed_validation": precomputed_val,
            "cached_test_suite": cached_suite,
            "cached_api_signature": cached_sig,
            "dpo_pairs": dpo_pairs,
        }

    async def _node_critic(self, state: WorkflowState) -> Dict[str, Any]:
        draft = state.get("current_draft")
        if draft is None:
            return {
                "current_critique": CritiqueResult(score=0.0, feedback="缺少草稿", issues=["空草稿"]),
                "current_score": 0.0,
                "iteration": state.get("iteration", 0) + 1,
            }

        precomputed = state.get("precomputed_validation")
        cached_suite = list(state.get("cached_test_suite") or [])
        cached_sig = state.get("cached_api_signature", "")

        # When CODE task has no precomputed validation (N=1 or post-Refiner), run & cache suite now
        if state["task_type"] == TaskType.CODE and precomputed is None:
            precomputed, cached_suite, cached_sig = await self.critic.verify_code_draft(
                draft.instruction,
                draft,
                cached_suite=cached_suite,
                cached_signature=cached_sig,
            )

        frozen_checklist = list(state.get("frozen_checklist") or [])
        critique = await self.critic.critique(
            state["evolved_task"],
            draft,
            state["task_type"],
            precomputed_validation=precomputed,
            cached_suite=cached_suite,
            cached_signature=cached_sig,
            frozen_checklist=frozen_checklist or None,
        )
        # Freeze iteration-1 checklist criteria so subsequent iterations are graded on the exact same yardstick
        if not frozen_checklist and critique.checklist:
            frozen_checklist = list(critique.checklist)
        return {
            "current_critique": critique,
            "current_score": critique.score,
            "precomputed_validation": precomputed,
            "cached_test_suite": cached_suite,
            "cached_api_signature": cached_sig,
            "frozen_checklist": frozen_checklist,
            "iteration": state.get("iteration", 0) + 1,
        }

    async def _node_track_progress(self, state: WorkflowState) -> Dict[str, Any]:
        """Pure state-update node: tracks monotonic best draft, stall count, rollback, and stopping."""
        draft = state.get("current_draft")
        critique = state.get("current_critique")
        val = state.get("precomputed_validation")
        score = float(state.get("current_score", 0.0))
        iteration = int(state.get("iteration", 1))

        best_score = float(state.get("best_score", -1.0))
        best_draft = state.get("best_draft")
        best_critique = state.get("best_critique")
        best_verified = state.get("best_verified")
        weakest_score = float(state.get("weakest_score", 11.0))
        weakest_draft = state.get("weakest_draft")
        stall_count = int(state.get("stall_count", 0))
        refine_temp = float(state.get("refine_temperature", 0.4))

        rolled_back = False
        if draft is not None:
            if score < weakest_score:
                weakest_score = score
                weakest_draft = draft

            if score > best_score:
                improvement = score - best_score if best_score >= 0 else score
                best_score = score
                best_draft = draft
                best_critique = critique
                best_verified = critique.verification_passed if critique else None
                stall_count = 0 if (best_score == score and improvement >= 0.2) else stall_count + 1
                refine_temp = 0.4
            else:
                stall_count += 1
                if best_draft is not None and score < best_score - 0.4:
                    draft = best_draft
                    # Keep critique strictly paired with the rolled-back draft!
                    if best_critique is not None:
                        critique = best_critique
                    rolled_back = True
                    refine_temp = min(0.75, round(refine_temp + 0.12, 2))

        record_entry: Dict[str, Any] = {
            "iteration": iteration,
            "score": score,
            "best_score": best_score,
            "rolled_back": rolled_back,
            "verification_passed": state.get("current_critique").verification_passed
            if state.get("current_critique")
            else None,
            "issues": state.get("current_critique").issues if state.get("current_critique") else [],
        }
        if val is not None and val.tests_executed:
            record_entry["tests_passed_count"] = val.tests_passed_count
            record_entry["tests_total"] = val.tests_total
            record_entry["test_pass_rate"] = round(val.test_pass_rate, 3)
        cur_crit = state.get("current_critique")
        if cur_crit is not None and cur_crit.checklist:
            record_entry["checklist_passed"] = sum(
                1 for item in cur_crit.checklist if item.status == "pass"
            )
            record_entry["checklist_total"] = len(cur_crit.checklist)

        history = list(state.get("iteration_history", []))
        history.append(record_entry)

        should_continue = True
        stopped_reason = ""
        if best_score >= self.quality_threshold and best_verified is not False:
            should_continue = False
            stopped_reason = "quality_threshold_reached"
        elif iteration >= self.max_iterations:
            should_continue = False
            stopped_reason = "max_iterations_reached"
        elif stall_count >= self.stall_patience:
            should_continue = False
            stopped_reason = "early_stopped_stalled"

        return {
            "current_draft": draft,
            "current_critique": critique,
            "best_draft": best_draft,
            "best_critique": best_critique,
            "best_verified": best_verified,
            "best_score": best_score,
            "weakest_draft": weakest_draft,
            "weakest_score": weakest_score,
            "stall_count": stall_count,
            "refine_temperature": refine_temp,
            "should_continue": should_continue,
            "stopped_reason": stopped_reason,
            "iteration_history": history,
        }

    @staticmethod
    def _route_after_progress(state: WorkflowState) -> Literal["refine", "finalize"]:
        return "refine" if state.get("should_continue", False) else "finalize"

    async def _node_refiner(self, state: WorkflowState) -> Dict[str, Any]:
        draft = state.get("current_draft")
        critique = state.get("current_critique")
        if draft is None or critique is None:
            return {}
        score_history = [h["score"] for h in state.get("iteration_history", [])]
        refined = await self.refiner.refine(
            state["evolved_task"],
            draft,
            critique,
            state["task_type"],
            temperature=float(state.get("refine_temperature", 0.4)),
            score_history=score_history,
        )
        # Clear precomputed_validation so Critic re-runs the sandbox on the refined code!
        return {
            "current_draft": refined,
            "precomputed_validation": None,
        }

    async def _node_finalize(self, state: WorkflowState) -> Dict[str, Any]:
        """Restore best draft and harvest a refinement DPO pair if meaningful gain occurred."""
        best_draft = state.get("best_draft") or state.get("current_draft")
        best_score = float(state.get("best_score", state.get("current_score", 0.0)))
        weakest_draft = state.get("weakest_draft")
        weakest_score = float(state.get("weakest_score", best_score))
        dpo_pairs = list(state.get("dpo_pairs", []))

        if best_draft is not None and weakest_draft is not None:
            margin = best_score - weakest_score
            chosen_text = best_draft.formatted_output(include_think=self.include_think)
            rejected_text = weakest_draft.formatted_output(include_think=self.include_think)
            history = state.get("iteration_history", [])
            best_verified = True
            for h in history:
                if h.get("score") == best_score and h.get("verification_passed") is False:
                    best_verified = False
                    break
            # Only emit refinement DPO pair if chosen draft is genuinely high-quality and verified
            if (
                best_score >= 7.5
                and best_verified
                and margin >= self.dpo_min_margin
                and chosen_text != rejected_text
            ):
                first_score = history[0].get("score", weakest_score) if history else weakest_score
                reason = (
                    f"迭代优化显著提分: {weakest_score:.2f} -> {best_score:.2f}"
                    if best_score > first_score
                    else f"最优版本优于退化草稿: {best_score:.2f} vs {weakest_score:.2f}"
                )
                dpo_pairs.append(
                    DPOPair(
                        prompt=best_draft.full_prompt,
                        chosen=chosen_text,
                        rejected=rejected_text,
                        source="refinement",
                        score_margin=round(margin, 3),
                        task_type=state["task_type"].value,
                        reason=reason,
                    )
                )

        return {
            "current_draft": best_draft,
            "current_score": best_score,
            "dpo_pairs": dpo_pairs,
        }

    @staticmethod
    def make_task_id(task: str) -> str:
        return hashlib.sha1(task.strip().encode("utf-8")).hexdigest()[:12]

    async def arun(self, task: str, *, task_id: Optional[str] = None) -> SynthesisRecord:
        """Execute the full synthesis pipeline asynchronously for one seed task."""
        tid = task_id or self.make_task_id(task)
        usage_before = self.llm.usage.model_copy()

        initial_state: WorkflowState = {
            "task_id": tid,
            "original_task": task.strip(),
            "evolved_task": task.strip(),
            "task_type": TaskType.QA,
            "local_context": "",
            "current_draft": None,
            "current_critique": None,
            "current_score": 0.0,
            "precomputed_validation": None,
            "cached_test_suite": [],
            "cached_api_signature": "",
            "frozen_checklist": [],
            "best_draft": None,
            "best_critique": None,
            "best_verified": None,
            "best_score": -1.0,
            "weakest_draft": None,
            "weakest_score": 11.0,
            "iteration": 0,
            "stall_count": 0,
            "refine_temperature": 0.4,
            "should_continue": True,
            "stopped_reason": "",
            "dpo_pairs": [],
            "iteration_history": [],
            "error": None,
        }

        try:
            final_state = await self._graph.ainvoke(initial_state)
            delta_usage = UsageStats(
                calls=max(0, self.llm.usage.calls - usage_before.calls),
                prompt_tokens=max(0, self.llm.usage.prompt_tokens - usage_before.prompt_tokens),
                prompt_cache_hit_tokens=max(
                    0,
                    self.llm.usage.prompt_cache_hit_tokens - usage_before.prompt_cache_hit_tokens,
                ),
                completion_tokens=max(
                    0, self.llm.usage.completion_tokens - usage_before.completion_tokens
                ),
                estimated_cost_cny=round(
                    max(0.0, self.llm.usage.estimated_cost_cny - usage_before.estimated_cost_cny),
                    6,
                ),
            )
            example = final_state.get("current_draft")
            score = float(final_state.get("current_score", 0.0))
            return SynthesisRecord(
                task_id=tid,
                original_task=task.strip(),
                evolved_task=final_state.get("evolved_task", task.strip()),
                task_type=final_state.get("task_type", TaskType.QA),
                success=example is not None,
                score=round(score, 2),
                iterations=int(final_state.get("iteration", 0)),
                stopped_reason=str(final_state.get("stopped_reason", "")),
                example=example,
                dpo_pairs=final_state.get("dpo_pairs", []),
                iteration_history=final_state.get("iteration_history", []),
                usage=delta_usage,
            )
        except Exception as exc:
            return SynthesisRecord(
                task_id=tid,
                original_task=task.strip(),
                evolved_task=task.strip(),
                task_type=TaskType.QA,
                success=False,
                score=0.0,
                iterations=0,
                stopped_reason="error",
                error=str(exc),
            )
