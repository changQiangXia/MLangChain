"""Task-aware, anti-slop grading rubrics.

Designed to avoid two classic synthetic-data failure modes:
1. Verbosity bias (rewarding padded length over accuracy and conciseness)
2. Metric hallucination (forcing models to invent fake benchmark numbers)
"""

from __future__ import annotations

from typing import Dict, List
from pydantic import BaseModel, Field

from src.schemas import TaskType


class RubricDimension(BaseModel):
    name: str
    description: str
    max_score: float = Field(gt=0.0)


class TaskRubric(BaseModel):
    task_type: TaskType
    title: str
    dimensions: List[RubricDimension]
    anti_patterns: List[str]

    def render_prompt_block(self) -> str:
        lines = [f"### 任务类型：{self.title}", "", "#### 评分维度（总分 10 分）"]
        for dim in self.dimensions:
            lines.append(f"- **{dim.name}** (0-{dim.max_score:g}分): {dim.description}")
        lines.extend(["", "#### 明确扣分项（Anti-Patterns）"])
        for item in self.anti_patterns:
            lines.append(f"- {item}")
        return "\n".join(lines)


RUBRIC_MAP: Dict[TaskType, TaskRubric] = {
    TaskType.CODE: TaskRubric(
        task_type=TaskType.CODE,
        title="代码生成与算法实现",
        dimensions=[
            RubricDimension(name="correctness", description="逻辑与边界条件正确，真正解决题目需求", max_score=4.0),
            RubricDimension(name="efficiency", description="时间/空间复杂度合理，无明显性能缺陷", max_score=2.0),
            RubricDimension(name="readability", description="命名清晰、结构干净、必要注释与类型标注", max_score=2.0),
            RubricDimension(name="explanation", description="思路与复杂度说明简明准确", max_score=2.0),
        ],
        anti_patterns=[
            "代码文不对题、仅写空壳函数或伪代码占位（直接 ≤4 分）",
            "忽略明显边界条件（空输入、负数、越界等）",
            "过度堆砌无关废话稀释核心代码",
        ],
    ),
    TaskType.REASONING: TaskRubric(
        task_type=TaskType.REASONING,
        title="逻辑推理与数学推导",
        dimensions=[
            RubricDimension(name="final_correctness", description="最终结论/计算结果完全正确", max_score=3.5),
            RubricDimension(name="reasoning_rigor", description="推导步骤严密、无跳步和循环论证", max_score=3.5),
            RubricDimension(name="clarity", description="符号定义清楚、层次分明", max_score=2.0),
            RubricDimension(name="conciseness", description="直击要害，无冗余套话", max_score=1.0),
        ],
        anti_patterns=[
            "过程看似严谨但最终答案错误（总分不得高于 5 分）",
            "凭空编造定理或跳过关键推导步骤",
        ],
    ),
    TaskType.EXPLANATION: TaskRubric(
        task_type=TaskType.EXPLANATION,
        title="概念解析与技术问答",
        dimensions=[
            RubricDimension(name="accuracy", description="技术细节、术语与原理准确无幻觉", max_score=3.5),
            RubricDimension(name="depth", description="讲清本质机制、适用边界与权衡，而非停留在定义复读", max_score=3.0),
            RubricDimension(name="clarity", description="结构清晰，恰当使用直觉类比或简短示例", max_score=2.0),
            RubricDimension(name="conciseness", description="信息密度高，无注水八股文", max_score=1.5),
        ],
        anti_patterns=[
            "为了凑字数硬塞空泛套话或无根据的虚构百分比/benchmark 数字（严重扣分）",
            "把简单概念写成冗长模板八股",
        ],
    ),
    TaskType.CREATIVE: TaskRubric(
        task_type=TaskType.CREATIVE,
        title="创意写作与表达",
        dimensions=[
            RubricDimension(name="alignment", description="准确满足主题、体裁与约束条件", max_score=3.0),
            RubricDimension(name="originality", description="构思新颖、有具体意象而非陈词滥调", max_score=3.0),
            RubricDimension(name="coherence", description="节奏流畅、前后呼应", max_score=2.0),
            RubricDimension(name="style", description="语言自然有质感，无生硬 AI 翻译腔", max_score=2.0),
        ],
        anti_patterns=[
            "充满机械式“总而言之/综上所述/值得注意的是”等 AI 模板腔",
            "偏离用户指定的风格或约束",
        ],
    ),
    TaskType.QA: TaskRubric(
        task_type=TaskType.QA,
        title="通用指令与实用问答",
        dimensions=[
            RubricDimension(name="helpfulness", description="直接、切实解决用户问题", max_score=3.5),
            RubricDimension(name="accuracy", description="事实可靠，不确定时如实说明而不编造", max_score=3.0),
            RubricDimension(name="completeness", description="覆盖关键方面与必要注意事项", max_score=2.0),
            RubricDimension(name="conciseness", description="篇幅与问题复杂度匹配，简洁自然", max_score=1.5),
        ],
        anti_patterns=[
            "答非所问或过度发散",
            "强行拉长篇幅、编造虚假数据或来源",
        ],
    ),
}


def get_rubric(task_type: TaskType) -> TaskRubric:
    return RUBRIC_MAP.get(task_type, RUBRIC_MAP[TaskType.QA])
