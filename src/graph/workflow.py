"""Lean 4-node LangGraph closed-loop SFT & DPO synthesis workflow.

Topology:
    generate (1 or Best-of-N) -> critic -> track_progress -> (refiner -> critic)* -> finalize -> END

Core guarantees:
- Execution-Guided Best-of-N for CODE (black-box stub + 3-tier sandbox + 0/K TestAuditor)
- Frozen 5-item Checklist across iterations (zero moving goalpost)
- Synchronized best_draft + best_critique rollback on quality degradation
- Zero-noise DPO harvesting gates (`execution_verified`, swap-consistent `best_of_n`, verified `refinement`)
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
    extract_interface_stub,
    extract_python_code,
)
from src.core.task_classifier import classify_task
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
    task: str
    task_type: TaskType

    current_draft: Optional[SFTExample]
    current_critique: Optional[CritiqueResult]
    current_score: float

    precomputed_validation: Optional[CodeValidationResult]
    cached_test_suite: List[CodeTestCase]
    cached_stub: str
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


class SynthesisWorkflow:
    """Async 4-node LangGraph pipeline producing verified SFT examples + DPO preference pairs."""

    def __init__(
        self,
        llm: LLMClientProtocol,
        *,
        app_settings: Optional[Settings] = None,
        sandbox: Optional[CodeSandbox] = None,
        best_of_n: Optional[int] = None,
        quality_threshold: Optional[float] = None,
        max_iterations: Optional[int] = None,
        use_checklist: Optional[bool] = None,
        enable_swap_check: Optional[bool] = None,
        enable_code_tests: bool = True,
    ):
        self.settings = app_settings or default_settings
        self.llm = llm
        self.best_of_n = best_of_n if best_of_n is not None else self.settings.best_of_n
        self.quality_threshold = quality_threshold if quality_threshold is not None else self.settings.quality_threshold
        self.max_iterations = max_iterations if max_iterations is not None else self.settings.max_iterations
        self.stall_patience = self.settings.stall_patience
        self.use_checklist = use_checklist if use_checklist is not None else self.settings.use_checklist
        self.enable_code_tests = enable_code_tests
        self.dpo_min_margin = self.settings.dpo_min_score_margin
        self.include_think = self.settings.include_reasoning_trace

        gen_model = self.settings.generator_model
        critic_model = self.settings.critic_model
        swap_check = enable_swap_check if enable_swap_check is not None else self.settings.enable_swap_check

        self.sandbox = sandbox or CodeSandbox(
            timeout=self.settings.sandbox_timeout, memory_mb=self.settings.sandbox_memory_mb
        )
        self.test_generator = AdversarialTestGenerator(llm=llm, model=critic_model)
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
            use_checklist=self.use_checklist,
        )
        self.refiner = RefinerAgent(llm=llm, model=gen_model)
        self._graph = self._build_graph()

    def _build_graph(self):
        g = StateGraph(WorkflowState)
        g.add_node("generate", self._node_generate)
        g.add_node("critic", self._node_critic)
        g.add_node("track_progress", self._node_track_progress)
        g.add_node("refiner", self._node_refiner)
        g.add_node("finalize", self._node_finalize)

        g.set_entry_point("generate")
        g.add_edge("generate", "critic")
        g.add_edge("critic", "track_progress")
        g.add_conditional_edges(
            "track_progress",
            lambda s: "refine" if s.get("should_continue", False) else "finalize",
            {"refine": "refiner", "finalize": "finalize"},
        )
        g.add_edge("refiner", "critic")
        g.add_edge("finalize", END)
        return g.compile()

    async def _audit_unanimous_failures(
        self,
        instruction: str,
        evaluated: List[Tuple[SFTExample, CodeValidationResult, List[CodeTestCase], str]],
    ) -> None:
        """On-demand TestAuditor for 0/K unanimous test failures within shared-stub groups."""
        by_stub: Dict[str, List[int]] = {}
        for idx, (_, val, _, stub) in enumerate(evaluated):
            if stub and val.can_execute and val.tests_executed and val.case_results:
                by_stub.setdefault(stub, []).append(idx)

        for stub, idxs in by_stub.items():
            if len(idxs) < 2:
                continue
            suite_by_name = {tc.name: tc for tc in evaluated[idxs[0]][2]}
            case_names = [c.name for c in evaluated[idxs[0]][1].case_results]
            quarantine = set()

            for cname in case_names:
                passed_any = any(
                    c.passed for i in idxs for c in evaluated[i][1].case_results if c.name == cname
                )
                if passed_any or cname not in suite_by_name:
                    continue
                errs = [
                    c.error or "AssertionError"
                    for i in idxs
                    for c in evaluated[i][1].case_results
                    if c.name == cname and not c.passed
                ]
                verdict, _ = await self.test_generator.audit_unanimous_failure(
                    instruction, stub, suite_by_name[cname], errs
                )
                if verdict == "test_bug":
                    quarantine.add(cname)

            if quarantine and len(quarantine) < len(case_names):
                for i in idxs:
                    cand, val, suite, s = evaluated[i]
                    kept_cases = [c for c in val.case_results if c.name not in quarantine]
                    val.case_results = kept_cases
                    val.tests_total = len(kept_cases)
                    val.tests_passed_count = sum(1 for c in kept_cases if c.passed)
                    val.tests_passed = val.tests_total > 0 and val.tests_passed_count == val.tests_total
                    val.error = (
                        None
                        if val.tests_passed
                        else " | ".join(f"[{c.tier}] {c.name}: {c.error}" for c in kept_cases if not c.passed)[:500]
                    )
                    evaluated[i] = (cand, val, [tc for tc in suite if tc.name not in quarantine], s)

    async def _select_code_execution_guided(
        self,
        instruction: str,
        candidates: List[SFTExample],
    ) -> Tuple[SFTExample, CodeValidationResult, List[CodeTestCase], str, List[DPOPair]]:
        stub_suites: Dict[str, List[CodeTestCase]] = {}
        evaluated: List[Tuple[SFTExample, CodeValidationResult, List[CodeTestCase], str]] = []

        for cand in candidates:
            code = extract_python_code(cand.output)
            if not code:
                evaluated.append((cand, CodeValidationResult(error="未提取到 Python 代码块"), [], ""))
                continue
            stub = extract_interface_stub(code)
            key = stub or f"__anon_{len(stub_suites)}"
            if key not in stub_suites:
                stub_suites[key] = await self.test_generator.generate_suite(instruction, stub or code)
            suite = stub_suites[key]
            val = self.sandbox.validate(code, suite if suite else None)
            evaluated.append((cand, val, suite, stub))

        await self._audit_unanimous_failures(instruction, evaluated)

        def _eff_rate(v: CodeValidationResult) -> float:
            if not (v.syntax_valid and v.safety_passed and v.can_execute):
                return 0.0
            comparable = [c for c in v.case_results if c.failure_kind != "interface_mismatch"]
            return (sum(1 for c in comparable if c.passed) / len(comparable)) if comparable else 1.0

        def _rank(item: Tuple[SFTExample, CodeValidationResult, List[CodeTestCase], str]):
            v = item[1]
            return (
                int(v.can_execute and v.syntax_valid and v.safety_passed and not v.has_genuine_failure),
                round(_eff_rate(v), 4),
                -len(v.logic_failed_cases),
                int(v.can_execute),
            )

        evaluated.sort(key=_rank, reverse=True)
        top_key = _rank(evaluated[0])
        top_tied = [x for x in evaluated if _rank(x) == top_key]
        weaker = [x for x in evaluated if _rank(x) < top_key]
        dpo_pairs: List[DPOPair] = []

        if len(top_tied) == 1:
            winner_cand, winner_val, winner_suite, winner_stub = top_tied[0]
        else:
            best_ex, judge_pairs, _ = await self.judge.select_best(
                instruction, TaskType.CODE, [x[0] for x in top_tied], include_think=self.include_think
            )
            dpo_pairs.extend(judge_pairs)
            winner_cand, winner_val, winner_suite, winner_stub = next(x for x in top_tied if x[0] is best_ex)

        # Strict execution_verified DPO gate: same black-box stub, clean winner, genuine logic/crash loser
        if weaker and winner_val.can_execute and not winner_val.has_genuine_failure:
            eligible = [x for x in weaker if x[3] == winner_stub and x[1].has_genuine_failure]
            if eligible:
                loser_cand, loser_val, _, _ = eligible[-1]
                chosen_txt = winner_cand.formatted_output(include_think=self.include_think)
                rejected_txt = loser_cand.formatted_output(include_think=self.include_think)
                if chosen_txt != rejected_txt:
                    diff = max(0.1, winner_val.test_pass_rate - loser_val.test_pass_rate)
                    if not loser_val.can_execute:
                        loser_desc = "沙箱执行报错/崩溃"
                    else:
                        tiers = ",".join(sorted({c.tier for c in loser_val.logic_failed_cases}))
                        loser_desc = f"{loser_val.tests_passed_count}/{loser_val.tests_total} ({loser_val.test_pass_rate:.0%})" + (f"，未通过层: {tiers}" if tiers else "")
                    dpo_pairs.append(
                        DPOPair(
                            prompt=winner_cand.full_prompt,
                            chosen=chosen_txt,
                            rejected=rejected_txt,
                            source="execution_verified",
                            score_margin=round(diff * 5.0, 3),
                            task_type=TaskType.CODE.value,
                            reason=f"同套黑盒对抗/对拍测试客观胜出: {winner_val.tests_passed_count}/{winner_val.tests_total} ({winner_val.test_pass_rate:.0%}) vs {loser_desc}",
                        )
                    )

        return winner_cand, winner_val, winner_suite, winner_stub, dpo_pairs

    async def _node_generate(self, state: WorkflowState) -> Dict[str, Any]:
        task, task_type = state["task"], state["task_type"]
        candidates = await self.generator.generate_candidates(task, task_type, n=self.best_of_n)
        dpo_pairs = list(state.get("dpo_pairs", []))
        pre_val: Optional[CodeValidationResult] = None
        suite: List[CodeTestCase] = []
        stub = ""

        if len(candidates) > 1 and task_type == TaskType.CODE and self.enable_code_tests:
            best_cand, pre_val, suite, stub, exec_pairs = await self._select_code_execution_guided(task, candidates)
            dpo_pairs.extend(exec_pairs)
        elif len(candidates) > 1:
            best_cand, judge_pairs, _ = await self.judge.select_best(
                task, task_type, candidates, include_think=self.include_think
            )
            dpo_pairs.extend(judge_pairs)
        else:
            best_cand = candidates[0]

        return {
            "current_draft": best_cand,
            "precomputed_validation": pre_val,
            "cached_test_suite": suite,
            "cached_stub": stub,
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

        pre_val = state.get("precomputed_validation")
        suite = list(state.get("cached_test_suite") or [])
        stub = state.get("cached_stub", "")
        if state["task_type"] == TaskType.CODE and self.enable_code_tests and pre_val is None:
            pre_val, suite, stub = await self.critic.verify_code_draft(
                draft.instruction, draft, cached_suite=suite, cached_stub=stub
            )

        frozen = list(state.get("frozen_checklist") or [])
        critique = await self.critic.critique(
            state["task"],
            draft,
            state["task_type"],
            precomputed_validation=pre_val,
            cached_suite=suite,
            cached_stub=stub,
            frozen_checklist=frozen or None,
        )
        if not frozen and critique.checklist:
            frozen = list(critique.checklist)

        return {
            "current_critique": critique,
            "current_score": critique.score,
            "precomputed_validation": pre_val,
            "cached_test_suite": suite,
            "cached_stub": stub,
            "frozen_checklist": frozen,
            "iteration": state.get("iteration", 0) + 1,
        }

    async def _node_track_progress(self, state: WorkflowState) -> Dict[str, Any]:
        draft = state.get("current_draft")
        cur_crit = state.get("current_critique")
        val = state.get("precomputed_validation")
        score = float(state.get("current_score", 0.0))
        iteration = int(state.get("iteration", 1))

        best_score = float(state.get("best_score", -1.0))
        best_draft = state.get("best_draft")
        best_crit = state.get("best_critique")
        best_verified = state.get("best_verified")
        weakest_score = float(state.get("weakest_score", 11.0))
        weakest_draft = state.get("weakest_draft")
        stall_count = int(state.get("stall_count", 0))
        refine_temp = float(state.get("refine_temperature", 0.4))

        next_crit = cur_crit
        rolled_back = False
        if draft is not None:
            if score < weakest_score:
                weakest_score, weakest_draft = score, draft
            if score > best_score:
                gain = score - best_score if best_score >= 0 else score
                best_score, best_draft, best_crit = score, draft, cur_crit
                best_verified = cur_crit.verification_passed if cur_crit else None
                stall_count = 0 if gain >= 0.2 else stall_count + 1
                refine_temp = 0.4
            else:
                stall_count += 1
                if best_draft is not None and score < best_score - 0.4:
                    draft = best_draft
                    if best_crit is not None:
                        next_crit = best_crit
                    rolled_back = True
                    refine_temp = min(0.75, round(refine_temp + 0.12, 2))

        entry: Dict[str, Any] = {
            "iteration": iteration,
            "score": score,
            "best_score": best_score,
            "rolled_back": rolled_back,
            "verification_passed": cur_crit.verification_passed if cur_crit else None,
            "issues": cur_crit.issues if cur_crit else [],
        }
        if val is not None and val.tests_executed:
            entry["tests_passed_count"] = val.tests_passed_count
            entry["tests_total"] = val.tests_total
            entry["test_pass_rate"] = round(val.test_pass_rate, 3)
        if cur_crit is not None and cur_crit.checklist:
            entry["checklist_passed"] = sum(1 for it in cur_crit.checklist if it.status == "pass")
            entry["checklist_total"] = len(cur_crit.checklist)

        history = list(state.get("iteration_history", [])) + [entry]

        should_continue, stopped_reason = True, ""
        if best_score >= self.quality_threshold and best_verified is not False:
            should_continue, stopped_reason = False, "quality_threshold_reached"
        elif iteration >= self.max_iterations:
            should_continue, stopped_reason = False, "max_iterations_reached"
        elif stall_count >= self.stall_patience:
            should_continue, stopped_reason = False, "early_stopped_stalled"

        return {
            "current_draft": draft,
            "current_critique": next_crit,
            "best_draft": best_draft,
            "best_critique": best_crit,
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

    async def _node_refiner(self, state: WorkflowState) -> Dict[str, Any]:
        draft, critique = state.get("current_draft"), state.get("current_critique")
        if draft is None or critique is None:
            return {}
        refined = await self.refiner.refine(
            state["task"],
            draft,
            critique,
            state["task_type"],
            temperature=float(state.get("refine_temperature", 0.4)),
            score_history=[h["score"] for h in state.get("iteration_history", [])],
        )
        return {"current_draft": refined, "precomputed_validation": None}

    async def _node_finalize(self, state: WorkflowState) -> Dict[str, Any]:
        best_draft = state.get("best_draft") or state.get("current_draft")
        best_score = float(state.get("best_score", state.get("current_score", 0.0)))
        weakest_draft = state.get("weakest_draft")
        weakest_score = float(state.get("weakest_score", best_score))
        dpo_pairs = list(state.get("dpo_pairs", []))

        if best_draft is not None and weakest_draft is not None:
            margin = best_score - weakest_score
            chosen_txt = best_draft.formatted_output(include_think=self.include_think)
            rejected_txt = weakest_draft.formatted_output(include_think=self.include_think)
            if (
                best_score >= 7.5
                and state.get("best_verified") is not False
                and margin >= self.dpo_min_margin
                and chosen_txt != rejected_txt
            ):
                history = state.get("iteration_history", [])
                first_score = history[0].get("score", weakest_score) if history else weakest_score
                reason = (
                    f"迭代优化显著提分: {weakest_score:.2f} -> {best_score:.2f}"
                    if best_score > first_score
                    else f"最优版本优于退化草稿: {best_score:.2f} vs {weakest_score:.2f}"
                )
                dpo_pairs.append(
                    DPOPair(
                        prompt=best_draft.full_prompt,
                        chosen=chosen_txt,
                        rejected=rejected_txt,
                        source="refinement",
                        score_margin=round(margin, 3),
                        task_type=state["task_type"].value,
                        reason=reason,
                    )
                )

        return {"current_draft": best_draft, "current_score": best_score, "dpo_pairs": dpo_pairs}

    @staticmethod
    def make_task_id(task: str) -> str:
        return hashlib.sha1(task.strip().encode("utf-8")).hexdigest()[:12]

    async def arun(self, task: str, *, task_id: Optional[str] = None) -> SynthesisRecord:
        clean_task = task.strip()
        tid = task_id or self.make_task_id(clean_task)
        task_type = classify_task(clean_task)
        usage_before = self.llm.usage.model_copy()

        init_state: WorkflowState = {
            "task_id": tid,
            "task": clean_task,
            "task_type": task_type,
            "current_draft": None,
            "current_critique": None,
            "current_score": 0.0,
            "precomputed_validation": None,
            "cached_test_suite": [],
            "cached_stub": "",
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
        }

        try:
            final = await self._graph.ainvoke(init_state)
            delta = UsageStats(
                calls=max(0, self.llm.usage.calls - usage_before.calls),
                prompt_tokens=max(0, self.llm.usage.prompt_tokens - usage_before.prompt_tokens),
                prompt_cache_hit_tokens=max(
                    0, self.llm.usage.prompt_cache_hit_tokens - usage_before.prompt_cache_hit_tokens
                ),
                completion_tokens=max(
                    0, self.llm.usage.completion_tokens - usage_before.completion_tokens
                ),
                estimated_cost_cny=round(
                    max(0.0, self.llm.usage.estimated_cost_cny - usage_before.estimated_cost_cny), 6
                ),
            )
            ex = final.get("current_draft")
            return SynthesisRecord(
                task_id=tid,
                task=clean_task,
                task_type=task_type,
                success=ex is not None,
                score=round(float(final.get("current_score", 0.0)), 2),
                iterations=int(final.get("iteration", 0)),
                stopped_reason=str(final.get("stopped_reason", "")),
                example=ex,
                dpo_pairs=final.get("dpo_pairs", []),
                iteration_history=final.get("iteration_history", []),
                usage=delta,
            )
        except Exception as exc:
            return SynthesisRecord(
                task_id=tid,
                task=clean_task,
                task_type=task_type,
                success=False,
                stopped_reason="error",
                error=str(exc),
            )
