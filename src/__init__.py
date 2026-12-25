"""MLangChain v3.0 — DeepSeek-native synthetic SFT & DPO dataset generation engine."""

__version__ = "3.0.0"

from src.graph.workflow import SynthesisWorkflow
from src.llm.deepseek_client import DeepSeekClient
from src.pipeline.batch_runner import BatchRunner, BatchSummary
from src.schemas import CritiqueResult, DPOPair, SFTExample, SynthesisRecord, TaskType, UsageStats

__all__ = [
    "__version__",
    "DeepSeekClient",
    "SynthesisWorkflow",
    "BatchRunner",
    "BatchSummary",
    "SFTExample",
    "DPOPair",
    "CritiqueResult",
    "SynthesisRecord",
    "TaskType",
    "UsageStats",
]
