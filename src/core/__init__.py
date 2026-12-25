"""Core modules package exports."""

from src.core.code_sandbox import (
    CodeSandbox,
    CodeTestCase,
    CodeTestCaseResult,
    CodeValidationResult,
    extract_api_signature,
    extract_interface_stub,
    extract_python_code,
)
from src.core.complexity_evolver import EvolutionResult, InstructionEvolver, estimate_complexity
from src.core.deduplicator import MinHashDeduplicator
from src.core.exporters import export_bundle, export_dpo, export_sft
from src.core.grading_criteria import get_rubric
from src.core.json_parser import safe_json_loads
from src.core.local_context import LocalContextRetriever
from src.core.task_classifier import TaskClassifier
from src.core.test_generator import AdversarialTestGenerator

__all__ = [
    "CodeSandbox",
    "CodeTestCase",
    "CodeTestCaseResult",
    "CodeValidationResult",
    "extract_api_signature",
    "extract_python_code",
    "AdversarialTestGenerator",
    "EvolutionResult",
    "InstructionEvolver",
    "estimate_complexity",
    "MinHashDeduplicator",
    "export_bundle",
    "export_dpo",
    "export_sft",
    "get_rubric",
    "safe_json_loads",
    "LocalContextRetriever",
    "TaskClassifier",
]
