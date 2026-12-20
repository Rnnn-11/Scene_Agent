"""Multimodal visual guidance, persistent Qwen daemon, ReferenceRouter, G2/G3 grounding and single-GPU media."""
from .flux_dev import FluxDevConfig, FluxDevReceipt, FluxDevT2IAdapter
from .grounding import (
    ProposedDesignDelta,
    ReferenceAdoptionTrace,
    ground_design_proposal,
    record_adoption_trace,
)
from .qwen_daemon import QwenDaemonClient
from .reference_router import (
    PhaseReadiness,
    ReferenceReceipt,
    ReferenceRequest,
    ReferenceRouter,
    ScheduledQuerySpec,
)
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
from .single_gpu_media import (
    SingleGPUVideoAdapter,
    SingleGPUVideoConfig,
    VideoGenerationReceipt,
    decode_video_keyframes,
    shared_gpu_device_lock,
)
from .visual_guide import (
    GuidanceResult,
    PromptSpec,
    build_four_slot_prompt,
    check_cross_view_consistency,
    load_guidance_result,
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
    'FluxDevConfig',
    'FluxDevReceipt',
    'FluxDevT2IAdapter',
    'GuidanceResult',
    'NullWorldModelGuide',
    'PhaseReadiness',
    'PromptSpec',
    'ProposedDesignDelta',
    'QwenDaemonClient',
    'ReferenceAdoptionTrace',
    'ReferenceReceipt',
    'ReferenceRequest',
    'ReferenceRouter',
    'ReferenceValidationReport',
    'ScheduledQuerySpec',
    'SemanticReviewInput',
    'SingleGPUVideoAdapter',
    'SingleGPUVideoConfig',
    'VideoGenerationReceipt',
    'WorldModelGuide',
    'WorldModelResult',
    'archive_reference_bundle',
    'build_four_slot_prompt',
    'check_cross_view_consistency',
    'load_guidance_result',
    'decide_admission',
    'decode_video_keyframes',
    'ground_design_proposal',
    'record_adoption_trace',
    'run_visual_guidance',
    'shared_gpu_device_lock',
    'validate_reference',
]
