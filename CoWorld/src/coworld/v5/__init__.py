"""CoWorld V5 adaptive hierarchical Blender pipeline."""

from .inspector import (
    CameraPrecheckResult,
    DeterministicInspector,
    FocusSelection,
    InspectorSummary,
    PostRenderCheck,
    generate_focus_candidates,
    verify_rendered_frame,
)
from .paired_q import (
    PairedQAuditReport,
    PairedQLimits,
    SharedS3Baseline,
    audit_paired_q_runs,
    default_scheduled_manifest,
    export_shared_s3_baseline,
    load_and_verify_shared_s3_baseline,
    policy_for_arm,
)
from .pipeline import V5Drivers, run_v5
from .protocol_align import (
    SCENE_V2_WEIGHTS,
    ProtocolAlignmentReport,
    SceneV2ScoreResult,
    score_with_native_scene_v2,
    verify_protocol_alignment,
    verify_scene_v2_scores,
)
from .role_runner import (
    ExperimentPolicy,
    RoleSpec,
    RoleTaskResult,
    RoleTaskRunner,
    make_q0_policy,
)
from .state import (
    ABLATION_PROFILES,
    AblationArm,
    AblationFlags,
    V5Config,
    V5Stage,
    V5State,
)
from .walkthrough import (
    MaterialPreviewCache,
    MaterialPreviewEntry,
    WalkthroughDeduplicator,
    WalkthroughRequest,
)

__all__ = [
    'ABLATION_PROFILES',
    'AblationArm',
    'AblationFlags',
    'CameraPrecheckResult',
    'DeterministicInspector',
    'ExperimentPolicy',
    'FocusSelection',
    'InspectorSummary',
    'MaterialPreviewCache',
    'MaterialPreviewEntry',
    'PairedQAuditReport',
    'PairedQLimits',
    'PostRenderCheck',
    'ProtocolAlignmentReport',
    'RoleSpec',
    'RoleTaskResult',
    'RoleTaskRunner',
    'SCENE_V2_WEIGHTS',
    'SceneV2ScoreResult',
    'SharedS3Baseline',
    'V5Config',
    'V5Drivers',
    'V5Stage',
    'V5State',
    'WalkthroughDeduplicator',
    'WalkthroughRequest',
    'audit_paired_q_runs',
    'default_scheduled_manifest',
    'export_shared_s3_baseline',
    'generate_focus_candidates',
    'load_and_verify_shared_s3_baseline',
    'make_q0_policy',
    'policy_for_arm',
    'run_v5',
    'score_with_native_scene_v2',
    'verify_protocol_alignment',
    'verify_rendered_frame',
    'verify_scene_v2_scores',
]
