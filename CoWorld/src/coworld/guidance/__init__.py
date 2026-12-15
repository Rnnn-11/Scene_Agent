"""Multimodal visual guidance, persistent Qwen daemon, honest ReferenceValidator and WorldModel hooks."""
from .qwen_daemon import QwenDaemonClient
from .reference_validator import (
    AdmissionDecision,
    AdmissionTier,
    CheckResult,
    ReferenceValidationReport,
    SemanticReviewInput,
    archive_reference_bundle,
    decide_admission,
    validate_reference,
)
from .visual_guide import (
    GuidanceResult,
    PromptSpec,
    build_four_slot_prompt,
    check_cross_view_consistency,
    run_visual_guidance,
)
from .world_model import (
    ExplorationFrame,
    NullWorldModelGuide,
    WorldModelGuide,
    WorldModelResult,
)

__all__ = [
    'AdmissionDecision',
    'AdmissionTier',
    'CheckResult',
    'ExplorationFrame',
    'GuidanceResult',
    'NullWorldModelGuide',
    'PromptSpec',
    'QwenDaemonClient',
    'ReferenceValidationReport',
    'SemanticReviewInput',
    'WorldModelGuide',
    'WorldModelResult',
    'archive_reference_bundle',
    'build_four_slot_prompt',
    'check_cross_view_consistency',
    'decide_admission',
    'run_visual_guidance',
    'validate_reference',
]
