"""CoWorld V5 configuration, ablation profiles (C/D/E/F/G), and checkpointed lifecycle state."""

from typing import Literal

from pydantic import Field, model_validator

from ..contracts import Strict

AblationArm = Literal['C', 'D', 'E', 'F', 'G', 'Q0', 'Q1', 'Q2', 'Q3', 'E0', 'E1', 'E2', 'E3']
V5Stage = Literal[
    'stage0_intent',
    'stage1_plan',
    'stage2_coarse',
    'stage3_anchor',
    'stage4_hero',
    'stage5_region',
    'stage5_5_boundary',
    'stage6_deliver',
    'stage7_independent',
    'done',
]


class AblationFlags(Strict):
    """Capability toggles for legacy arms C-G and V5.3.1 Q0-Q3 / E0-E3 arms."""

    arm: AblationArm
    use_global_anchor: bool
    use_hero_r2e: bool
    use_region_r2e: bool
    use_quality_map_loop: bool
    use_boundary_coordination: bool
    use_hero_refine: bool = False
    use_region_refine: bool = False
    query_policy: Literal['off', 'scheduled', 'active', 'hybrid'] = 'off'
    allow_image: bool = False
    allow_video: bool = False


ABLATION_PROFILES: dict[AblationArm, AblationFlags] = {
    'C': AblationFlags(
        arm='C',
        use_global_anchor=False,
        use_hero_r2e=False,
        use_region_r2e=False,
        use_quality_map_loop=False,
        use_boundary_coordination=False,
        use_hero_refine=False,
        use_region_refine=False,
        query_policy='off',
    ),
    'Q0': AblationFlags(
        arm='Q0',
        use_global_anchor=False,
        use_hero_r2e=False,
        use_region_r2e=False,
        use_quality_map_loop=True,
        use_boundary_coordination=True,
        use_hero_refine=True,
        use_region_refine=True,
        query_policy='off',
        allow_image=False,
        allow_video=False,
    ),
    'Q1': AblationFlags(
        arm='Q1',
        use_global_anchor=True,
        use_hero_r2e=True,
        use_region_r2e=False,
        use_quality_map_loop=True,
        use_boundary_coordination=True,
        use_hero_refine=True,
        use_region_refine=True,
        query_policy='scheduled',
        allow_image=True,
        allow_video=False,
    ),
    'Q2': AblationFlags(
        arm='Q2',
        use_global_anchor=False,
        use_hero_r2e=True,
        use_region_r2e=True,
        use_quality_map_loop=True,
        use_boundary_coordination=True,
        use_hero_refine=True,
        use_region_refine=True,
        query_policy='active',
        allow_image=True,
        allow_video=False,
    ),
    'Q3': AblationFlags(
        arm='Q3',
        use_global_anchor=True,
        use_hero_r2e=True,
        use_region_r2e=True,
        use_quality_map_loop=True,
        use_boundary_coordination=True,
        use_hero_refine=True,
        use_region_refine=True,
        query_policy='hybrid',
        allow_image=True,
        allow_video=False,
    ),
    'E0': AblationFlags(
        arm='E0',
        use_global_anchor=False,
        use_hero_r2e=False,
        use_region_r2e=False,
        use_quality_map_loop=True,
        use_boundary_coordination=True,
        use_hero_refine=True,
        use_region_refine=True,
        query_policy='off',
        allow_image=False,
        allow_video=False,
    ),
    'E1': AblationFlags(
        arm='E1',
        use_global_anchor=True,
        use_hero_r2e=True,
        use_region_r2e=True,
        use_quality_map_loop=True,
        use_boundary_coordination=True,
        use_hero_refine=True,
        use_region_refine=True,
        query_policy='hybrid',
        allow_image=True,
        allow_video=False,
    ),
    'E2': AblationFlags(
        arm='E2',
        use_global_anchor=False,
        use_hero_r2e=False,
        use_region_r2e=False,
        use_quality_map_loop=True,
        use_boundary_coordination=True,
        use_hero_refine=True,
        use_region_refine=True,
        query_policy='hybrid',
        allow_image=False,
        allow_video=True,
    ),
    'E3': AblationFlags(
        arm='E3',
        use_global_anchor=True,
        use_hero_r2e=True,
        use_region_r2e=True,
        use_quality_map_loop=True,
        use_boundary_coordination=True,
        use_hero_refine=True,
        use_region_refine=True,
        query_policy='hybrid',
        allow_image=True,
        allow_video=True,
    ),
    'D': AblationFlags(
        arm='D',
        use_global_anchor=True,
        use_hero_r2e=False,
        use_region_r2e=False,
        use_quality_map_loop=False,
        use_boundary_coordination=False,
        use_hero_refine=False,
        use_region_refine=False,
        query_policy='hybrid',
        allow_image=True,
    ),
    'E': AblationFlags(
        arm='E',
        use_global_anchor=True,
        use_hero_r2e=True,
        use_region_r2e=False,
        use_quality_map_loop=False,
        use_boundary_coordination=False,
        use_hero_refine=True,
        use_region_refine=False,
        query_policy='hybrid',
        allow_image=True,
    ),
    'F': AblationFlags(
        arm='F',
        use_global_anchor=True,
        use_hero_r2e=True,
        use_region_r2e=True,
        use_quality_map_loop=False,
        use_boundary_coordination=False,
        use_hero_refine=True,
        use_region_refine=True,
        query_policy='hybrid',
        allow_image=True,
    ),
    'G': AblationFlags(
        arm='G',
        use_global_anchor=True,
        use_hero_r2e=True,
        use_region_r2e=True,
        use_quality_map_loop=True,
        use_boundary_coordination=True,
        use_hero_refine=True,
        use_region_refine=True,
        query_policy='hybrid',
        allow_image=True,
    ),
}


class V5Config(Strict):
    """Token-only V5 run configuration (no call-count caps or fixed Hero limits)."""

    arm: AblationArm = 'G'
    backend: Literal['blender'] = 'blender'
    model_config_frozen: dict = Field(default_factory=dict)
    case: dict | None = None
    protocol_language: str | None = None
    budget_mode: Literal['track_only'] = 'track_only'
    max_depth: int = Field(default=3, ge=1, le=3)
    max_subdivisions: int = Field(default=12, ge=1, le=64)
    max_capture_attempts: int = Field(default=2, ge=1, le=10)
    max_failed_repairs: int = Field(default=2, ge=1, le=10)
    max_adaptive_rounds: int = Field(default=12, ge=1, le=64)
    target_score: float = Field(default=0.85, ge=0.0, le=1.0)
    min_coverage: float = Field(default=0.50, gt=0.0, le=1.0)
    min_gain_delta: float = Field(default=0.01, ge=0.0, le=1.0)
    promote_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    qwen_weights: str | None = None
    qwen_python: str | None = None
    qwen_steps: int = Field(default=28, ge=1, le=100)
    qwen_mock: bool = False
    shared_s3_baseline: str | None = None
    paired_q_limits: dict | None = None
    video_backend: Literal['solar_single_gpu', 'worldrender_single_gpu'] | None = None
    video_mock: bool = False
    extension_profile: Literal[
        'Q3_WM0',
        'W0', 'W1', 'W2', 'W3', 'W4', 'W5', 'W6', 'W7',
        'H1', 'H2', 'H3', 'H4', 'H5', 'H6', 'H7', 'H8',
    ] | None = None
    enable_counterfactual_diagnosis: bool = False
    enable_joint_transactions: bool = False
    p3: bool = False
    # Keep the serialized configuration and fingerprints of pre-P4 runs unchanged.
    perf: bool = Field(default=False, exclude_if=lambda v: not v)
    fast: bool = Field(default=False, exclude_if=lambda v: not v)
    p7: bool = Field(default=False, exclude_if=lambda v: not v)
    p9: bool = Field(default=False, exclude_if=lambda v: not v)
    p9_actions: int = Field(default=32, ge=1, le=256, exclude_if=lambda v: v == 32)
    p8: bool = Field(default=False, exclude_if=lambda v: not v)
    p6: bool = Field(default=False, exclude_if=lambda v: not v)
    p5: bool = Field(default=False, exclude_if=lambda v: not v)
    p4: Literal['A', 'B', 'C', 'D'] | None = Field(default=None, exclude_if=lambda v: v is None)

    @model_validator(mode='after')
    def p4_controls(self):
        if not self.p9 and self.p9_actions != 32:
            raise ValueError('p9_actions requires P9')
        if self.p9:
            if 'blender_capture_size' not in self.model_fields_set:
                self.blender_capture_size = [896, 512]
            if (self.arm not in ('E3', 'Q3') or self.p4 or self.p5 or self.p6 or self.p7 or self.p8
                    or self.shared_s3_baseline or self.extension_profile or self.paired_q_limits
                    or self.enable_joint_transactions or self.enable_counterfactual_diagnosis
                    or self.video_backend not in (None, 'solar_single_gpu')
                    or (self.arm == 'Q3' and self.video_backend)):
                raise ValueError('P9 requires a fresh Q3 or E3 profile without other experiment presets')
            self.enable_wm0 = self.fast = self.p3 = True
        if self.p8:
            self.p7 = True
        if self.p7:
            self.p6 = self.fast = True
        if self.fast:
            self.perf = True
        if self.p6:
            self.p5 = True
        if self.p5:
            if self.p4 not in (None, 'D') or self.arm not in ('Q3', 'E3'):
                raise ValueError('P5 requires Q3 or E3 and includes P4 D')
            self.p4 = 'D'
        if self.p4:
            self.p3 = True
        return self

    @property
    def active_views(self):
        return self.p4 in ('A', 'C', 'D')

    @property
    def graded_ab(self):
        return self.p4 in ('B', 'C', 'D')

    enable_wm0: bool = False
    flux_weights: str | None = None
    flux_python: str | None = None
    flux_mock: bool = False
    external_final: bool = False
    blender_capture_size: list[int] = Field(
        default_factory=lambda: [256, 192], min_length=2, max_length=2
    )
    blender_capture_samples: int = Field(default=6, ge=1, le=64)

    def flags(self) -> AblationFlags:
        return ABLATION_PROFILES[self.arm]


class V5State(Strict):
    """Persistent checkpoint state enabling exact stage-level resume without duplicate work."""

    schema_version: Literal[2] = 2
    elapsed_s: float = 0.0
    checkpoints: dict = Field(default_factory=dict)
    snapshot: str | None = None
    telemetry: dict = Field(default_factory=dict)
    workspace_hash: str | None = None
    fingerprint: str
    status: Literal['prepared', 'running', 'blocked', 'submitted', 'scored'] = 'prepared'
    current_stage: V5Stage = 'stage0_intent'
    completed_stages: list[str] = Field(default_factory=list)
    ablation_arm: AblationArm = 'G'
    backend: str | None = None
    backend_choice: dict | None = None
    workspace: str | None = None
    prototype_refs: dict[str, dict[str, str]] = Field(default_factory=dict)
    anchor_result: dict | None = None
    promoted_heroes: list[str] = Field(default_factory=list)
    refinement_outcomes: list[dict] = Field(default_factory=list)
    stop_decision: dict | None = None
    deliverable: dict | None = None
    independent_score: dict | None = None
    metrics: dict = Field(default_factory=dict)
    error: str | None = None
