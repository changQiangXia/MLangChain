"""Position-bias-mitigated Pairwise Judge for Best-of-N selection & DPO harvesting."""

from __future__ import annotations

from typing import List, Optional, Tuple
from pydantic import BaseModel, Field

from src.llm.deepseek_client import LLMClientProtocol
from src.schemas import DPOPair, SFTExample, TaskType


class PairwiseVerdict(BaseModel):
    winner: str = Field(description="A or B")
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    score_a: float = Field(default=7.0, ge=0.0, le=10.0)
    score_b: float = Field(default=7.0, ge=0.0, le=10.0)
    reasoning: str = ""
    position_consistent: bool = True


class PairwiseJudge:
    """Compares candidate responses with optional A/B swap consistency verification.

    If A/B and swapped B/A agree on the same winner, the comparison is marked
    `position_consistent=True` and automatically harvested as a clean DPO pair.
    If they disagree (position bias detected), we break the tie by averaged score
    and skip emitting a noisy preference pair.
    """

    def __init__(
        self,
        llm: LLMClientProtocol,
        *,
        model: Optional[str] = None,
        enable_swap_check: bool = True,
        min_dpo_margin: float = 0.5,
    ):
        self.llm = llm
        self.model = model
        self.enable_swap_check = enable_swap_check
        self.min_dpo_margin = min_dpo_margin

    async def _judge_once(
        self,
        instruction: str,
        task_type: TaskType,
        resp_a: str,
        resp_b: str,
    ) -> Tuple[str, float, float, float, str]:
        messages = [
            {
                "role": "system",
                "content": (
                    "你是一个客观严谨的大模型回答成对评审专家。\n"
                    "请仅根据准确性、任务契合度、深度/严密性与清晰简洁度判断 A 和 B 谁更好。\n"
                    "重要：严禁因为回答更长而给高分（反长度偏置），严禁偏袒排在前面的选项。\n"
                    "仅输出 JSON：\n"
                    '{"winner": "A"|"B", "score_a": 0-10, "score_b": 0-10, "confidence": 0-1, "reasoning": "..."}'
                ),
            },
            {
                "role": "user",
                "content": (
                    f"任务类型：{task_type.value}\n"
                    f"用户指令：{instruction}\n\n"
                    f"=== 候选 A ===\n{resp_a[:12000]}\n\n"
                    f"=== 候选 B ===\n{resp_b[:12000]}"
                ),
            },
        ]
        data, _ = await self.llm.complete_json(
            messages,
            model=self.model,
            temperature=0.0,
            max_tokens=1024,
        )
        winner = str(data.get("winner", "A")).strip().upper()
        if winner not in ("A", "B"):
            winner = "A"
        score_a = max(0.0, min(10.0, float(data.get("score_a", 7.0))))
        score_b = max(0.0, min(10.0, float(data.get("score_b", 7.0))))
        confidence = max(0.0, min(1.0, float(data.get("confidence", 0.7))))
        reasoning = str(data.get("reasoning", "")).strip()
        return winner, score_a, score_b, confidence, reasoning

    async def compare(
        self,
        instruction: str,
        task_type: TaskType,
        cand_a: SFTExample,
        cand_b: SFTExample,
    ) -> PairwiseVerdict:
        w1, sa1, sb1, c1, r1 = await self._judge_once(
            instruction, task_type, cand_a.output, cand_b.output
        )

        if not self.enable_swap_check:
            return PairwiseVerdict(
                winner=w1,
                confidence=c1,
                score_a=sa1,
                score_b=sb1,
                reasoning=r1,
                position_consistent=True,
            )

        # Swap order: B goes first (as A'), A goes second (as B')
        w2_swapped, sb2, sa2, c2, r2 = await self._judge_once(
            instruction, task_type, cand_b.output, cand_a.output
        )
        # Map swapped verdict back to original A/B labels
        w2 = "B" if w2_swapped == "A" else "A"

        avg_a = round((sa1 + sa2) / 2.0, 2)
        avg_b = round((sb1 + sb2) / 2.0, 2)

        if w1 == w2:
            return PairwiseVerdict(
                winner=w1,
                confidence=round((c1 + c2) / 2.0, 3),
                score_a=avg_a,
                score_b=avg_b,
                reasoning=r1 or r2,
                position_consistent=True,
            )

        # Position bias detected: break tie by averaged dimension score
        tie_winner = "A" if avg_a >= avg_b else "B"
        return PairwiseVerdict(
            winner=tie_winner,
            confidence=round(min(c1, c2) * 0.5, 3),
            score_a=avg_a,
            score_b=avg_b,
            reasoning=f"[位置偏置预警：正反序判别不一致，按均分决胜] {r1}",
            position_consistent=False,
        )

    async def select_best(
        self,
        instruction: str,
        task_type: TaskType,
        candidates: List[SFTExample],
        *,
        include_think: bool = True,
    ) -> Tuple[SFTExample, List[DPOPair], List[str]]:
        """Run tournament over candidates and harvest consistent DPO preference pairs."""
        if not candidates:
            raise ValueError("候选列表不能为空")
        if len(candidates) == 1:
            return candidates[0], [], []

        winner = candidates[0]
        dpo_pairs: List[DPOPair] = []
        notes: List[str] = []

        for idx in range(1, len(candidates)):
            challenger = candidates[idx]
            verdict = await self.compare(instruction, task_type, winner, challenger)

            if verdict.winner == "A":
                chosen_ex, rejected_ex = winner, challenger
                margin = max(0.0, verdict.score_a - verdict.score_b)
            else:
                chosen_ex, rejected_ex = challenger, winner
                margin = max(0.0, verdict.score_b - verdict.score_a)

            winner = chosen_ex
            notes.append(
                f"Best-of-N Round {idx}: consistent={verdict.position_consistent}, "
                f"margin={margin:.2f}, reason={verdict.reasoning[:80]}"
            )

            # Only emit clean DPO pairs when order-consistent and outputs actually differ
            chosen_text = chosen_ex.formatted_output(include_think=include_think)
            rejected_text = rejected_ex.formatted_output(include_think=include_think)
            if (
                verdict.position_consistent
                and margin >= self.min_dpo_margin
                and chosen_text != rejected_text
            ):
                dpo_pairs.append(
                    DPOPair(
                        prompt=chosen_ex.full_prompt,
                        chosen=chosen_text,
                        rejected=rejected_text,
                        source="best_of_n",
                        score_margin=round(margin, 3),
                        task_type=task_type.value,
                        reason=verdict.reasoning[:200],
                    )
                )

        return winner, dpo_pairs, notes
