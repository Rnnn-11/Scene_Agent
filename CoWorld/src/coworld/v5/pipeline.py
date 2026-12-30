"""Resumable native Blender stages with C–G ablations and token-only accounting."""

import inspect as py_inspect
import json
import os
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from ..performance import tracking, worker_limit
from ..backends import CameraSpec, CaptureBundle, make_backend
from ..backends.blender import source_hashes
from ..guidance import (
    FluxDevConfig,
    FluxDevT2IAdapter,
    GuidanceResult,
    NullWorldModelGuide,
    PhaseReadiness,
    ProposedDesignDelta,
    QwenDaemonClient,
    ReferenceAdoptionTrace,
    ReferenceReceipt,
    ReferenceRequest,
    ReferenceRouter,
    SingleGPUVideoAdapter,
    SingleGPUVideoConfig,
    VideoGenerationReceipt,
    decode_video_keyframes,
    ground_design_proposal,
    load_guidance_result,
    record_adoption_trace,
    run_visual_guidance,
)
from ..ledger import Ledger
from ..optimization import (
    BlindABVerdict,
    CounterfactualDiagnoser,
    JointTransactionCoordinator,
    QualityMap,
    coordinate_boundary,
    rebalance_heroes,
    refine_hero_prototype,
    refine_region,
)
from ..optimization.hero_refine import transact
from ..optimization.region_refine import region_exclusive_sources
from ..optimization.transaction import SingleCandidateTransaction
from ..scene_records import SceneIntent, ScenePlan
from ..workspace import Failure, canonical, digest, filehash, lock, read, write
from ..world.ir import (
    WorldIR,
    boundary_region_pairs,
    choose_backend,
    diagnose_repetition,
)
from ..world.lookdev import LookdevSnapshot, lookdev_from_intent
from ..world.massing import ir_conflicts
from ..world.placement import ObstacleBox, PlacementProblem, solve_placement
from ..world.recursive_plan import plan_recursively
from ..world.snapshot import (
    EnvironmentUnit,
    InterfaceUnit,
    ObjectUnit,
    SharedMaterialUnit,
    WorldSnapshot,
    compute_invalidation,
)
from ..world.style import StyleBible
from .evidence import (
    inspect_views,
    judge_final,
    lock_style,
    quality_map,
    unverified_targets,
)
from . import refinement, requirements
from .extensions import ResolvedExtensionConfig, resolve_extension_config
from .inspector import verify_rendered_frame
from .media_camera import (
    build_positive_render_prompt,
    plan_and_render_image_camera,
    plan_and_verify_video_trajectory,
)
from .paired_q import (
    PairedQLimits,
    audit_holdout_isolation,
    default_scheduled_manifest,
    export_shared_s3_baseline,
    load_and_verify_shared_s3_baseline,
    policy_for_arm,
)
from .protocol_align import verify_protocol_alignment
from .role_runner import ExperimentPolicy, RoleSpec, RoleTaskRunner
from .state import V5Config, V5State
from .walkthrough import MaterialPreviewCache, WalkthroughDeduplicator, WalkthroughRequest

CURRENT_RUNTIME_VERSIONS = {
    'v5_requirements.md': '5d7b41b624981b1fa1028cea72e16a20a227cf97e6102ee599b4fc36f7c54896',
    'v5_wm0_plan.md': 'f735e64d9ce20d021292d4f6fb41c88bb2e588410fd26d281573be18ad5b99fd',
    'v5_build.md': '226a9f9825a14ff27dd583f42be610008c0c25b9da9048699dad0ac66bce138f',
    'v5_runner.py': '618c59faa6f25e49695c73d84041c47b15647ff0dd1d64e1c59208473669e13c',
    'v5_scene.py': '351fceebfb0f63f242df361c8e64175155dff8bf2684668932b82bbee97d4970',
    'v5_final.md': '72d6007555603bc0019768a2aca43f1aba50ca8a97ea37f9cd480e10e633b5f9',
    'v5_kit.py': 'd0a4ccc4622a0cf6edfee8ea9fec6d8a82fb2c6f8db48191743dad080be4aad6',
    'v5_compare.md': '22c9cf5390757821c6b7c62ac574c1df7cfa4f85eccbddd8a49cb5af0be78391',
    'v5_lookdev.md': 'f8d4e4924c4fb14f169ec70812c89353d8da0eb0f739ddb80d8cb5c4091acfbd',
    'v5_plan.md': '5b5e8bf93f8d715dbf280a46b0838bab8b5d1955350fdd3045fad2ae72927a5b',
    'v5_active_query.md': 'ef9dd5ee66671884c5c1c92933f269a446b6e4dc8c17aaede8947c45371443be',
}

_PRIOR_GPU_CAPTURE_V5_RUNNER_SHA = 'fc20d564f3db5f6fcdfd6296cb9dc2b032168bc0c9e825f203ed28e58d14f9ed'
_PRE_GPU_CAPTURE_V5_RUNNER_SHA = 'a33d2f285527dbb013cc9d450adedd26700f56bc2eb9a698e91821d588083a17'
_PRE_BATCH_PRECHECK_V5_RUNNER_SHA = 'f877b2c9f46cddb17bf49ef55708f774270e711365dfce1dfa74c6cadfb85f47'
_PRE_FAST_PRECHECK_V5_RUNNER_SHA = 'a7eb1776acc5117b133b0eba739b705115aa372c837f6527b33de81718752cbb'
_FAST_MASK_PRIOR_V5_RUNNER_SHA = 'e373712773d565a627392060b52564e9d06aa62cb7cf3158a1c7ba4dc8e2cdd2'
_PRE_FAST_VALIDATE_V5_RUNNER_SHA = '3bccefd25b98101a9a35784218adb2e94b2dd9c872b5d2b353da872462dc55e0'
_OPEN_SHELL_CAM_PRIOR_V5_RUNNER_SHA = 'b687607713d0b3be571b69b1048865c9d86deb3eb7c7fb872134d63e3b303cfd'
_CYCLES_BOUNCE_PRIOR_V5_RUNNER_SHA = '4ee553dbae90538fdbc3c42aa7e3ae2db11e8c60da94f579ba7deb10d2abd9a3'
_CYCLES_BOUNCE_PRIOR_V5_ACTIVE_QUERY_SHA = '8186385aeba6a81719ccca8ba215e4eb39d350d15d386460fe85da8c3931ef1c'
_AABB_MIST_PRIOR_V5_RUNNER_SHA = '95b362c8cc133a644f9dfb01166f2348f5fccf1d7ebad9e8899bba5cfe427b00'
_AABB_MIST_PRIOR_V5_SCENE_SHA = '2b0a4ecff4a436bc1ff87903a0fa1c5840a1d90e6f709b6a8ccd1ebcedfb53bd'
_MEDIA_CAM_PRIOR_V5_RUNNER_SHA = '58e4648f8d8cc1947961a99a25242cb12af98083eb418bcd1e485c890a40a5ed'
_PREVIEW_FIX_PRIOR_V5_RUNNER_SHA = 'a48d0f9e83626e6740892fcf160c6ff0f7b0973c8462e183b96b93319811c256'
_SIG_CANON_PRIOR_V5_RUNNER_SHA = '8f537c92811bdd3d9f99b7ac07881af1f9207a915aad23cb4142f7b980700af8'
_FLOAT_CUTOUT_PRIOR_V5_SCENE_SHA = '4167b5a9462be10d45ac254dfaf675bc5e071104d70e9f1f40b25ebe440b4a24'
_P1_PRIOR_V5_RUNNER_SHA = 'e842b8a171ac21d9daa6ff681a48ffe61ad05cf44b9b78bd99d649308698ba00'
_P0_PRIOR_V5_RUNNER_SHA = '95bfd2a8baa06215662b5109f37f56f4b1bbc95683d443f8614702012f1f52d5'
_P0_PRIOR_V5_SCENE_SHA = '5024e02f450da7654d7cc730759647ea2da85d8436b79e180cd5a539883a7ccf'
_P0_PRIOR_V5_FINAL_SHA = '7840fbd288a66bd95c67ad9ff591c5b024b32d2d3882981908fcac29b0f79663'
_PRIOR_V5_RUNNER_SHA = '447d6e3cb9ddf66aebb0bbe2b3cbf8e7e46fb6a0ca038dba4a6080302eb8f5cc'
_PRIOR_V5_FINAL_SHA = '938a8ddc5afa5f11142b4ad800ed1d58d075e917b7d8cd9b46d3e0f4dc2698e4'
_R3_V5_FINAL_SHA = '4accb35c095a87f10cecb6a4a0f87c707c500617563ee11ff4331e02dc40eed5'

_PRE_P3_PROMPTS = {
    'v5_runner.py': _OPEN_SHELL_CAM_PRIOR_V5_RUNNER_SHA,
    'v5_plan.md': '336624129fd0c6930b6017596b5b64d0155974f1c68429d522c4f11ff4c5ef40',
    'v5_build.md': 'd154c103c55ae6ac519d5360ea6bfe2ad7d09dd798eb248c95d0201b750e2987',
    'v5_compare.md': 'bec3ec5d6b3bd3050c5d4620037658a0cf00c0f5561eb0deda3520023c4aa863',
}

KNOWN_PRIOR_RUNTIME_MANIFESTS: tuple[dict[str, str], ...] = (
    # Last release before GPU device filtering & capture device telemetry in v5_runner.py.
    {'v5_runner.py': _PRIOR_GPU_CAPTURE_V5_RUNNER_SHA},
    # Last release before opt-in GPU Cycles capture in v5_runner.py.
    {'v5_runner.py': _PRE_GPU_CAPTURE_V5_RUNNER_SHA},
    # Last release before frustum-culled batched NumPy precheck & material cache in v5_runner.py.
    {'v5_runner.py': _PRE_BATCH_PRECHECK_V5_RUNNER_SHA},
    # Last release before vectorized AABB-lazy precheck & static caching in v5_runner.py.
    {'v5_runner.py': _PRE_FAST_PRECHECK_V5_RUNNER_SHA},
    # Last release before ObjectInfo material_override mask pass & Cycles persistent_data in v5_runner.py.
    {'v5_runner.py': _FAST_MASK_PRIOR_V5_RUNNER_SHA},
    {'v5_runner.py': '342dca3cff782778b27deb95ee4e433fb1f8c59cdf073474e07f306d3160a923'},
    # Last release before vectorized geometry() & static-node cross-frame caching in v5_runner.py.
    {'v5_runner.py': _PRE_FAST_VALIDATE_V5_RUNNER_SHA},
    # Last release before open-shell camera containment parity fix & camera_collision diagnostics.
    {'v5_runner.py': _OPEN_SHELL_CAM_PRIOR_V5_RUNNER_SHA},
    _PRE_P3_PROMPTS,
    # Last release before Cycles bounce caps, adaptive sampling & cost-aware active query prompt.
    {
        'v5_runner.py': _CYCLES_BOUNCE_PRIOR_V5_RUNNER_SHA,
        'v5_active_query.md': _CYCLES_BOUNCE_PRIOR_V5_ACTIVE_QUERY_SHA,
    },
    # Last release before AABB BVH pruning & quadratic far-field Mist fix.
    {
        'v5_runner.py': _AABB_MIST_PRIOR_V5_RUNNER_SHA,
        'v5_scene.py': _AABB_MIST_PRIOR_V5_SCENE_SHA,
        'v5_active_query.md': _CYCLES_BOUNCE_PRIOR_V5_ACTIVE_QUERY_SHA,
    },
    # Last release before envelope-aware parametric assets and paired scoring.
    {
        'v5_runner.py': 'dc2b90ca963f2f5a725b747add855054facef8560e7f3e8e379b7a5983a0ac9d',
        'v5_scene.py': '427f89159cbf8b9d17179eb2001b75b62465507744e4bd50252468f341c344b3',
        'v5_kit.py': 'fc4d59a0ed88a9453f9a9b851d7a24954d1628e016c63efec217839ee4df24fa',
        'v5_compare.md': '7cdb2279cfbfd9a562aaed15fd304db1802213d20d984038ea8910b68f606b57',
        'v5_lookdev.md': '4e7624755419ad346e3273b9f395261b83c66d29ff38057496d9899c0bee3e40',
        'v5_plan.md': 'af5128125f50cfd6aa98aada5b7a48fee9e39c6bb6ab2860cc1b92b0d5af1c4e',
    },
    # Last runner before skip_masks/denoise/subframe capture upgrade.
    {'v5_runner.py': _MEDIA_CAM_PRIOR_V5_RUNNER_SHA},
    # Last runner before canonical open-shell signature fix.
    {'v5_runner.py': _SIG_CANON_PRIOR_V5_RUNNER_SHA},
    # Last scene builder before dynamic floats_on interior water cutout.
    {'v5_runner.py': _SIG_CANON_PRIOR_V5_RUNNER_SHA, 'v5_scene.py': _FLOAT_CUTOUT_PRIOR_V5_SCENE_SHA},
    {'v5_scene.py': _FLOAT_CUTOUT_PRIOR_V5_SCENE_SHA},
    # Last runner before P1 authored-camera near-field occlusion precheck.
    {'v5_runner.py': _P1_PRIOR_V5_RUNNER_SHA, 'v5_scene.py': _FLOAT_CUTOUT_PRIOR_V5_SCENE_SHA},
    {'v5_runner.py': _P1_PRIOR_V5_RUNNER_SHA},
    # Last manifest before P0 outdoor horizon backdrop + view_roles judge prompt update.
    {
        'v5_runner.py': _P0_PRIOR_V5_RUNNER_SHA,
        'v5_scene.py': _P0_PRIOR_V5_SCENE_SHA,
        'v5_final.md': _P0_PRIOR_V5_FINAL_SHA,
    },
    # Last runner before preview material color/scalar coercion + Landlock crash fast-exit.
    {'v5_runner.py': _PREVIEW_FIX_PRIOR_V5_RUNNER_SHA},
    # Last runner before separating structural bounds from contact samples.
    {'v5_runner.py': _PRIOR_V5_RUNNER_SHA},
    # Prior commit 3e7d2c2 (Round-3 v5_final.md before exact 20 official scene.yaml defects)
    {'v5_runner.py': _PRIOR_V5_RUNNER_SHA, 'v5_final.md': _R3_V5_FINAL_SHA},
    # Prior commit 8b42654 (pre-Scene-v2 v5_final.md prompt update)
    {'v5_runner.py': _PRIOR_V5_RUNNER_SHA, 'v5_final.md': _PRIOR_V5_FINAL_SHA},
    # Legacy runner-only diffs (both with current v5_final.md and prior v5_final.md)
    {'v5_runner.py': '311b6fec177ad6126827f65c039a1252fd3d3190fc50d649a25f308d3a8b1482'},
    {'v5_runner.py': '9077728cd95552343bcb4226227c0132fff4758b4490852ae79039ddf9e5ef74'},
    {'v5_runner.py': '311b6fec177ad6126827f65c039a1252fd3d3190fc50d649a25f308d3a8b1482', 'v5_final.md': _PRIOR_V5_FINAL_SHA},
    {'v5_runner.py': '9077728cd95552343bcb4226227c0132fff4758b4490852ae79039ddf9e5ef74', 'v5_final.md': _PRIOR_V5_FINAL_SHA},
    {
        'v5_runner.py': '311b6fec177ad6126827f65c039a1252fd3d3190fc50d649a25f308d3a8b1482',
        'v5_scene.py': '44c2ee13507155eaddbd48ef9ad094f89be5d8b48c7606a3a921cd78f779ca1d',
        'v5_final.md': _PRIOR_V5_FINAL_SHA,
    },
    {
        'v5_runner.py': '9077728cd95552343bcb4226227c0132fff4758b4490852ae79039ddf9e5ef74',
        'v5_scene.py': '44c2ee13507155eaddbd48ef9ad094f89be5d8b48c7606a3a921cd78f779ca1d',
        'v5_final.md': _PRIOR_V5_FINAL_SHA,
    },
    # Exact parent commit 915fa58 manifest (both v5_runner.py and v5_scene.py, with/without prior v5_final.md)
    {
        'v5_runner.py': '5b790455548715bceaf8c90a31ac0058cd32a1b54a12221dfa1beea768c7c2fc',
        'v5_scene.py': '44c2ee13507155eaddbd48ef9ad094f89be5d8b48c7606a3a921cd78f779ca1d',
    },
    {
        'v5_runner.py': '5b790455548715bceaf8c90a31ac0058cd32a1b54a12221dfa1beea768c7c2fc',
        'v5_scene.py': '44c2ee13507155eaddbd48ef9ad094f89be5d8b48c7606a3a921cd78f779ca1d',
        'v5_final.md': _PRIOR_V5_FINAL_SHA,
    },
    # Wave 1 commit d45b34f manifest
    {
        'v5_runner.py': '982c52b2f9129ad99837b238fc3738a29a08af8c479a655f4c9515eb4e47b278',
        'v5_scene.py': '5024e02f450da7654d7cc730759647ea2da85d8436b79e180cd5a539883a7ccf',
        'v5_final.md': _PRIOR_V5_FINAL_SHA,
    },
)


def _hero_queue(ir, qm, promoted):
    # Shared prototypes are edited exactly once per queue, with every instance
    # in scope. No region receives write access to another region's source.
    eligible = []
    for proto in ir.prototypes:
        entry = qm.entries.get(proto.id)
        if entry is None or not entry.editable:
            continue
        if proto.authoring_mode == 'parametric' and proto.id not in promoted:
            score = entry.overall_score(qm.min_coverage)
            if score is None or (not entry.unresolved_issues and score >= qm.target_score):
                continue
        eligible.append(proto.id)
    return sorted(eligible, key=lambda pid: (-qm.entries[pid].priority_score(qm.min_coverage), pid))


def _resolve_lookdev(ir: WorldIR) -> LookdevSnapshot:
    raw = ir.environment.get('lookdev') if isinstance(ir.environment, dict) else None
    if raw:
        return LookdevSnapshot.model_validate(raw)
    intent = (
        ir.style_bible.lighting
        if (ir.style_bible and getattr(ir.style_bible, 'lighting', None))
        else None
    )
    weather = (
        ir.style_bible.weather
        if (ir.style_bible and getattr(ir.style_bible, 'weather', None))
        else None
    )
    return lookdev_from_intent(intent, weather=weather, interior=ir.interior, sun=ir.environment.get('sun'))


def _rep_geometry_for_category(category: str) -> str:
    """Choose representative geometry for S6 dual-light material preview based on prototype category."""
    cat = (category or '').lower()
    if any(k in cat for k in ('pole', 'lamp', 'post', 'column', 'mast', 'tree', 'trunk', 'pipe')):
        return 'cylinder'
    if any(
        k in cat
        for k in (
            'building', 'house', 'wall', 'bridge', 'tower', 'beacon', 'dome', 'observatory',
            'facade', 'roof', 'plaza', 'courtyard', 'table', 'bench', 'deck', 'quay', 'monument',
            'structure', 'architecture', 'pavilion', 'arch',
        )
    ):
        return 'bevel_box'
    return 'sphere'


@dataclass(frozen=True)
class FrozenExperimentControl:
    """Single unified experiment control plane governing all V5.3.1 stages, modalities, and ablations."""

    arm: str
    is_paired_arm: bool
    policy: ExperimentPolicy
    ext_cfg: ResolvedExtensionConfig
    limits: PairedQLimits
    gpu_lock_path: Path
    use_hero_refine: bool
    use_region_refine: bool
    use_quality_map_loop: bool
    use_boundary_coordination: bool
    allow_image: bool
    allow_video: bool
    use_wm0: bool
    use_wm1: bool
    use_wm2: bool
    use_wm3: bool


def _build_experiment_control(cfg: V5Config, run: Path) -> FrozenExperimentControl:
    """Construct the ONE authoritative control plane from V5Config (eliminating flags/policy/ext drift)."""
    flags = cfg.flags()
    limits = _resolve_paired_limits(cfg)
    is_paired_arm = cfg.arm in ('Q0', 'Q1', 'Q2', 'Q3', 'E0', 'E1', 'E2', 'E3')
    base_allow_video = flags.allow_video or (cfg.arm in ('E2', 'E3') or bool(cfg.video_backend))
    base_policy = policy_for_arm(
        cfg.arm,
        limits=limits,
        allow_video=base_allow_video if cfg.arm not in ('Q0', 'E0', 'C', 'E1') else False,
        image_backend='qwen_image_edit' if flags.allow_image else None,
        video_backend=(cfg.video_backend or 'solar_single_gpu') if base_allow_video and cfg.arm not in ('Q0', 'E0', 'C', 'E1') else None,
    )
    ext_cfg = resolve_extension_config(
        arm=cfg.arm,
        extension_profile=cfg.extension_profile,
        enable_wm0=cfg.enable_wm0,
        enable_counterfactual_diagnosis=cfg.enable_counterfactual_diagnosis,
        enable_joint_transactions=cfg.enable_joint_transactions,
        base_policy=base_policy,
    )
    if ext_cfg.wm0 and cfg.shared_s3_baseline:
        raise Failure('invalid_extension', 'WM0 requires fresh planning without a shared S3 baseline')
    if cfg.p3:
        ext_cfg = ext_cfg.model_copy(update={'tier_bucket': 'tier2_extension'})
    any_wm = ext_cfg.wm0 or ext_cfg.wm1 or ext_cfg.wm2 or ext_cfg.wm3
    any_r2e_wm = ext_cfg.wm1 or ext_cfg.wm2 or ext_cfg.wm3
    eff_allow_image = bool(base_policy.allow_image and any_r2e_wm)
    eff_allow_video = bool(base_policy.allow_video and any_r2e_wm)
    eff_policy = base_policy.model_copy(
        update={
            'wm0': ext_cfg.wm0,
            'wm1': ext_cfg.wm1,
            'wm2': ext_cfg.wm2,
            'wm3': ext_cfg.wm3,
            'allow_image': eff_allow_image,
            'allow_video': eff_allow_video,
            'image_backend': base_policy.image_backend if eff_allow_image else None,
            'video_backend': base_policy.video_backend if eff_allow_video else None,
            'query_policy': 'off' if not any_wm else base_policy.query_policy,
        }
    )
    return FrozenExperimentControl(
        arm=cfg.arm,
        is_paired_arm=is_paired_arm,
        policy=eff_policy,
        ext_cfg=ext_cfg,
        limits=limits,
        gpu_lock_path=(run.parent / '.v531-gpu0.lock').resolve(),
        use_hero_refine=flags.use_hero_refine or flags.use_hero_r2e,
        use_region_refine=flags.use_region_refine or flags.use_region_r2e,
        use_quality_map_loop=flags.use_quality_map_loop,
        use_boundary_coordination=flags.use_boundary_coordination,
        allow_image=eff_allow_image,
        allow_video=eff_allow_video,
        use_wm0=ext_cfg.wm0,
        use_wm1=bool(ext_cfg.wm1 and (eff_allow_image or eff_allow_video)),
        use_wm2=bool(ext_cfg.wm2 and (eff_allow_image or eff_allow_video)),
        use_wm3=bool(ext_cfg.wm3 and (eff_allow_image or eff_allow_video)),
    )


def _run_s4_lookdev_verification(
    *,
    ir: WorldIR,
    coarse: CaptureBundle,
    run: Path,
    lookdev_fn: Callable | None = None,
) -> tuple[WorldIR, LookdevSnapshot, dict]:
    """Run real S3->S4 Lookdev verification over rendered coarse views; block S4 freeze if any view is unreadable."""
    trial = _resolve_lookdev(ir)
    view_checks: dict[str, dict] = {}
    for name, rgb_path in sorted(coarse.rgb_paths.items()):
        p = Path(rgb_path)
        if p.is_file():
            chk = verify_rendered_frame(p, camera_name=name, formal=True)
            view_checks[name] = chk.model_dump()

    # Optional Lookdev specialist revision hook based on real rendered coarse frames.
    initial_hash = trial.lookdev_hash()
    revised_by_hook = False
    if lookdev_fn is not None and not trial.frozen:
        sig = py_inspect.signature(lookdev_fn)
        if 'coarse_views' in sig.parameters or any(
            p.kind == py_inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        ):
            updated = lookdev_fn(ir, view_checks, trial, run, coarse_views=dict(coarse.rgb_paths))
        else:
            updated = lookdev_fn(ir, view_checks, trial, run)
        if updated is not None:
            cand = (
                updated
                if isinstance(updated, LookdevSnapshot)
                else LookdevSnapshot.model_validate(updated)
            )
            if cand.lookdev_hash() != initial_hash:
                trial = cand
                revised_by_hook = True

    views_checked = sorted(view_checks.keys())
    unreadable_views = [
        name
        for name, v in view_checks.items()
        if v.get('status') in ('scene_defect', 'capture_failure')
    ]
    all_readable = bool(view_checks) and not unreadable_views
    if all_readable and not revised_by_hook:
        result_ld = trial if trial.frozen else trial.freeze_at_s4(views_checked=views_checked)
        blocked_reason = None
    elif revised_by_hook:
        # Force rebuild + re-render + re-verify under the newly tuned Lookdev before freezing S4!
        result_ld = trial.model_copy(update={'frozen': False, 'stage': 'S3_trial', 'lookdev_views_checked': views_checked})
        blocked_reason = 'pending_reverify_after_lookdev_adjustment'
    else:
        # Never freeze Lookdev when real production views are black/unreadable/severely overexposed!
        result_ld = trial.model_copy(update={'frozen': False, 'stage': 'S3_trial', 'lookdev_views_checked': views_checked})
        blocked_reason = f'unreadable_s4_lookdev_views:{unreadable_views or ["no_views"]}'

    verification = {
        'stage': result_ld.stage,
        'frozen': result_ld.frozen,
        'lookdev_hash': result_ld.lookdev_hash(),
        'lighting_intent': result_ld.lighting_intent,
        'views_checked': views_checked,
        'frame_checks': view_checks,
        'all_views_readable': all_readable,
        'blocked_reason': blocked_reason,
    }
    write(run / 'v531/s4-lookdev-verification.json', verification)
    write(run / 'world/lookdev.json', result_ld.model_dump())
    updated_ir = ir.model_copy(
        update={'environment': {**dict(ir.environment or {}), 'lookdev': result_ld.model_dump()}}
    )
    return updated_ir, result_ld, verification


def _render_and_encode_structure_video(
    *,
    backend,
    ws: Path,
    ir: WorldIR,
    out_dir: Path,
    target_node_id: str | None = None,
    target_region: str | None = None,
    purpose: str = 'WM1',
    prompt_text: str = '',
    issues: list[str] | None = None,
    existing_views: dict[str, str] | None = None,
    locked_start_camera: dict[str, Any] | None = None,
    plan: Any = None,
    plan_fn: Callable | None = None,
    review_fn: Callable | None = None,
    num_frames: int = 4,
    fps: int = 8,
    width: int | None = None,
    height: int | None = None,
    samples: int | None = None,
    denoise: bool = False,
    crf: int = 16,
) -> tuple[Path, list[str], dict[str, Any]]:
    """Plan/verify trajectory, render mask-free denoised Blender frames, and encode ffprobe-verified H.264 MP4."""
    ffmpeg_bin = shutil.which('ffmpeg')
    ffprobe_bin = shutil.which('ffprobe')
    if not ffmpeg_bin or not ffprobe_bin:
        raise Failure('missing_video_encoder', 'ffmpeg and ffprobe are required to encode real structure videos')

    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    eff_w = int(width) if width is not None else int(getattr(backend, 'cfg', {}).get('size', [256, 192])[0])
    eff_h = int(height) if height is not None else int(getattr(backend, 'cfg', {}).get('size', [256, 192])[1])
    traj_cams, subframes, traj_plan = plan_and_verify_video_trajectory(
        backend=backend,
        ws=ws,
        ir=ir,
        out_dir=out,
        purpose=purpose,
        prompt_text=prompt_text,
        target_node_id=target_node_id,
        target_region=target_region,
        issues=issues,
        existing_views=existing_views,
        locked_start_camera=locked_start_camera,
        plan=plan,
        num_frames=num_frames,
        fps=fps,
        width=eff_w,
        height=eff_h,
        plan_fn=plan_fn,
        review_fn=review_fn,
        enable_visual_review=True,
    )

    # Bound Blender worker time and per-process RGB memory for full H3 clips; skip unused ID mask pass.
    # Render independent 16-frame batches concurrently (default 4 workers via COWORLD_BLENDER_WORKERS).
    batches = [(start, traj_cams[start : start + 16]) for start in range(0, num_frames, 16)]
    max_workers = worker_limit(backend, ws)
    workers = min(len(batches), max_workers)

    supports_parallel = (
        'parallel' in py_inspect.signature(backend.capture_views_and_masks).parameters
    )

    def _run_batch(item: tuple[int, list[CameraSpec]]) -> dict[str, str]:
        start, batch_cams = item
        folder = out / 'structure-frames'
        if num_frames > 16:
            folder /= f'batch-{start:03d}'
        batch_subs = {c.name: subframes[c.name] for c in batch_cams if c.name in subframes}
        extra_kw = {'parallel': False} if (workers > 1 and supports_parallel) else {}
        cap = backend.capture_views_and_masks(
            ws,
            folder,
            ir=ir,
            cameras=batch_cams,
            width=width,
            height=height,
            samples=samples,
            skip_masks=True,
            denoise=denoise,
            subframes=batch_subs or None,
            **extra_kw,
        )
        return dict(cap.rgb_paths)

    rgb_paths: dict[str, str] = {}
    if workers > 1:
        if hasattr(backend, '_ensure'):
            backend._ensure(ws, ir)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for part in pool.map(_run_batch, batches):
                rgb_paths.update(part)
    else:
        for item in batches:
            rgb_paths.update(_run_batch(item))
    seq_dir = out / 'seq-frames'
    seq_dir.mkdir(parents=True, exist_ok=True)
    frame_paths: list[str] = []
    for idx, cam in enumerate(traj_cams):
        src_png = Path(rgb_paths[cam.name])
        dst_png = seq_dir / f'frame_{idx:03d}.png'
        shutil.copyfile(src_png, dst_png)
        frame_paths.append(str(src_png))

    mp4_path = out / 'structure_trajectory.mp4'
    enc = subprocess.run(
        [
            ffmpeg_bin,
            '-y',
            '-framerate',
            str(fps),
            '-i',
            str(seq_dir / 'frame_%03d.png'),
            '-frames:v',
            str(num_frames),
            '-c:v',
            'libx264',
            '-preset',
            'medium',
            '-crf',
            str(int(crf)),
            '-pix_fmt',
            'yuv420p',
            '-movflags',
            '+faststart',
            str(mp4_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if enc.returncode != 0 or not mp4_path.is_file() or mp4_path.stat().st_size == 0:
        raise Failure('video_encode_failed', enc.stderr[-600:])

    probe = subprocess.run(
        [
            ffprobe_bin,
            '-v',
            'error',
            '-select_streams',
            'v:0',
            '-count_frames',
            '-show_entries',
            'stream=nb_read_frames,width,height,codec_name:format=format_name,duration',
            '-of',
            'json',
            str(mp4_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if probe.returncode != 0:
        raise Failure('video_verify_failed', probe.stderr[-400:])
    pdata = json.loads(probe.stdout)
    streams = pdata.get('streams') or []
    fmt = pdata.get('format') or {}
    if not streams:
        raise Failure('video_verify_failed', 'no video stream in encoded mp4')
    st0 = streams[0]
    nb_frames = int(st0.get('nb_read_frames') or 0)
    out_w = int(st0.get('width') or 0)
    out_h = int(st0.get('height') or 0)
    duration_s = float(fmt.get('duration') or 0.0)
    fmt_name = str(fmt.get('format_name') or '')
    if nb_frames != num_frames or out_w <= 0 or out_h <= 0 or duration_s <= 0.0 or 'mp4' not in fmt_name:
        raise Failure(
            'video_verify_failed',
            f'invalid encoded mp4: frames={nb_frames}/{num_frames}, {out_w}x{out_h}, dur={duration_s}, fmt={fmt_name}',
        )
    meta = {
        'mp4_path': str(mp4_path),
        'sha256': filehash(mp4_path),
        'nb_frames': nb_frames,
        'width': out_w,
        'height': out_h,
        'fps': fps,
        'duration_s': round(duration_s, 4),
        'codec_name': st0.get('codec_name'),
        'format_name': fmt_name,
        'denoise': bool(denoise),
        'skip_masks': True,
        'crf': int(crf),
        'trajectory_source': traj_plan.get('source'),
        'trajectory_mode': (traj_plan.get('spec') or {}).get('mode'),
        'render_prompt': traj_plan.get('render_prompt'),
    }
    write(out / 'structure-video-meta.json', meta)
    return mp4_path, frame_paths, meta


def _build_world_snapshot(revision: str, ir: WorldIR, ws: Path, lookdev: LookdevSnapshot, parent_revision: str | None = None) -> WorldSnapshot:
    protos = ir.prototype_map()
    objects: dict[str, ObjectUnit] = {}
    mat_bindings: dict[str, set[str]] = {}
    for node in ir.nodes:
        if node.authoring_mode == 'group' or not node.prototype_id:
            continue
        proto = protos[node.prototype_id]
        src_path = ws / 'assets' / f'{proto.id}.py'
        src_sha = filehash(src_path) if src_path.is_file() else (proto.source_sha256 or 'unbuilt')
        sz = node.effective_size()
        bmin = [round(node.base[0] - sz[0] * 0.5, 4), round(node.base[1], 4), round(node.base[2] - sz[2] * 0.5, 4)]
        bmax = [round(node.base[0] + sz[0] * 0.5, 4), round(node.base[1] + sz[1], 4), round(node.base[2] + sz[2] * 0.5, 4)]
        fam = (
            node.material_variant
            or (proto.parametric.material_family if proto.parametric else None)
            or proto.category
        )
        mat_bindings.setdefault(fam, set()).add(node.id)
        objects[node.id] = ObjectUnit(
            unit_id=node.id,
            prototype_id=proto.id,
            source_hash=src_sha,
            instance_ids=[node.id],
            bbox_min=bmin,
            bbox_max=bmax,
            material_families=[fam],
        )

    interfaces: dict[str, InterfaceUnit] = {}
    for rel in ir.spatial_relations:
        interfaces[rel.id] = InterfaceUnit(
            interface_id=rel.id,
            owner=rel.target,
            version=1,
            spec_hash=digest(canonical(rel.model_dump()))[:16],
            connected_objects=sorted({rel.subject, rel.target}),
        )

    shared_materials: dict[str, SharedMaterialUnit] = {}
    for fam, bound in sorted(mat_bindings.items()):
        mspec = ir.materials.get(fam, {'family': fam})
        shared_materials[fam] = SharedMaterialUnit(
            family_id=fam,
            material_hash=digest(canonical(mspec))[:16],
            uv_scale=float(mspec.get('uv_scale', 1.0)) if isinstance(mspec, dict) else 1.0,
            bound_objects=sorted(bound),
        )

    return WorldSnapshot(
        revision=revision,
        scene_type='committed',
        parent_revision=parent_revision,
        objects=objects,
        interfaces=interfaces,
        shared_materials=shared_materials,
        environment=EnvironmentUnit(
            lookdev_version=lookdev.version,
            lookdev_hash=lookdev.lookdev_hash(),
            sky_hash=digest(canonical(lookdev.sky.model_dump()))[:16],
            exposure=lookdev.color_management.exposure,
            view_transform=lookdev.color_management.view_transform,
            frozen=lookdev.frozen,
        ),
    )


def _run_placement_preflight(ir: WorldIR, out_path: Path) -> list[dict]:
    """Run deterministic solve_placement verification over leaf nodes with explicit support/clearance specs."""
    leaves = [n for n in ir.nodes if n.authoring_mode != 'group']
    clearance_map: dict[str, list[tuple[str, float]]] = {}
    for rel in ir.spatial_relations:
        if rel.relation == 'clearance_from':
            clearance_map.setdefault(rel.subject, []).append((rel.target, float(rel.min_clearance_m)))
    by_id = {n.id: n for n in leaves}
    reports: list[dict] = []
    for node in leaves:
        if node.support_y is None and node.id not in clearance_map:
            continue
        obstacles = []
        min_clr = 0.0
        for target_id, clr in clearance_map.get(node.id, []):
            min_clr = max(min_clr, clr)
            t = by_id.get(target_id)
            if t is not None:
                obstacles.append(ObstacleBox(id=t.id, base=list(t.base), size=t.effective_size()))
        prob = PlacementProblem(
            object_id=node.id,
            initial_base=list(node.base),
            size=node.effective_size(),
            initial_yaw=float(node.yaw),
            support_y=node.support_y,
            min_clearance_m=min_clr,
            obstacles=obstacles,
        )
        res = solve_placement(prob)
        reports.append(res.model_dump())
    write(out_path, {'checked': len(reports), 'results': reports})
    return reports


def _resolve_paired_limits(cfg: V5Config) -> PairedQLimits:
    if cfg.p3 and (cfg.arm not in ('Q3', 'E3') or cfg.paired_q_limits):
        raise Failure('invalid_config', 'P3 uses its own fixed profile on Q3 or E3')
    if cfg.paired_q_limits:
        return PairedQLimits.model_validate(cfg.paired_q_limits)
    return PairedQLimits(
        profile_name='p8' if cfg.p8 else 'p3' if cfg.p3 else 'paired_q',
        max_inspection_rounds=3 if cfg.p8 else 6,
        max_repair_rounds=12 if cfg.p8 else 18 if cfg.p3 else 12,
        max_adaptive_rounds=12 if cfg.p8 else 18 if cfg.p3 else cfg.max_adaptive_rounds,
        max_capture_attempts=cfg.max_capture_attempts,
        max_failed_repairs=cfg.max_failed_repairs,
        scheduled_manifest=default_scheduled_manifest(
            modality='video' if cfg.arm == 'E2' else 'image',
            include_joint_video=(cfg.arm == 'E3'),
        ),
    )


def _make_role_runner(run: Path, cfg: V5Config, limits: PairedQLimits | None = None) -> tuple[RoleTaskRunner, ExperimentPolicy]:
    flags = cfg.flags()
    policy = policy_for_arm(
        cfg.arm,
        limits=limits,
        allow_video=flags.allow_video or bool(cfg.video_backend),
        image_backend='qwen_image_edit' if flags.allow_image else None,
        video_backend=cfg.video_backend or ('solar_single_gpu' if flags.allow_video else None),
    )
    return RoleTaskRunner(run_dir=run, policy=policy, max_llm_concurrency=1), policy


@dataclass
class V5Drivers:
    """Pluggable stage callables (cleanly injectable for offline deterministic tests or live Codex runs)."""

    plan_fn: Callable[[str, dict, Path, Ledger], tuple[ScenePlan, WorldIR, StyleBible]]
    intent_fn: Callable | None = None
    author_global_fn: Callable | None = None
    repair_coarse_fn: Callable | None = None
    subdivide_call: Callable[..., Any] | None = None
    coarse_hero_fn: Callable[[WorldIR, ScenePlan, str, Path, Ledger], dict[str, str]] | None = None
    inspect_fn: Callable[[WorldIR, dict, Path, Ledger], dict[str, dict]] | None = None
    author_hero_fn: Callable[[dict, Path], None] | None = None
    author_region_fn: Callable[[dict, Path], None] | None = None
    author_boundary_fn: Callable[[dict, Path], None] | None = None
    ab_judge_fn: Callable[[dict[str, str], dict[str, str], dict], BlindABVerdict] | None = None
    independent_judge_fn: Callable[[dict, dict, list], dict] | None = None
    active_query_fn: Callable[..., Any] | None = None
    lookdev_fn: Callable[..., Any] | None = None
    diagnose_fn: Callable[..., Any] | None = None
    joint_edit_fn: Callable[..., Any] | None = None
    plan_video_trajectory_fn: Callable[..., Any] | None = None
    review_video_trajectory_fn: Callable[..., Any] | None = None
    plan_image_camera_fn: Callable[..., Any] | None = None
    review_image_camera_fn: Callable[..., Any] | None = None
    video_adapter: Any = None
    world_model_guide: Any = None
    backend_cfg: dict | None = None
    wm0_plan_fn: Callable | None = None
    requirements_fn: Callable | None = None
    observation_fn: Callable | None = None
    live_media: bool = False


def _default_ab_judge(_before, _after, _meta) -> BlindABVerdict:
    return BlindABVerdict(winner='tie', accepted=False, gain=0.0, reason='no_ab_judge_configured')


def _make_daemon_ctx(cfg: V5Config, run: Path, *, allow_image: bool, gpu_lock_path: Path):
    if not allow_image:
        return nullcontext(None)
    if cfg.qwen_mock:
        return QwenDaemonClient(
            lazy=True,
            mock=True,
            steps=min(4, cfg.qwen_steps),
            log_path=run / 'guidance/qwen-daemon.log',
            gpu_lock_path=gpu_lock_path,
        )
    if cfg.qwen_weights:
        return QwenDaemonClient(
            lazy=True,
            idle_release_s=180 if (cfg.p8 or cfg.p9) and os.getenv('COWORLD_IDLE_GPU_JOB') else 0,
            weights=cfg.qwen_weights,
            python_bin=cfg.qwen_python,
            ready_timeout_s=1800,
            steps=cfg.qwen_steps,
            log_path=run / 'guidance/qwen-daemon.log',
            gpu_lock_path=gpu_lock_path,
        )
    raise Failure('missing_guidance', 'supply Qwen weights or explicit offline mock')


def _compute_metrics(
    ir: WorldIR,
    plan: ScenePlan,
    state: V5State,
    qm: QualityMap | None,
    usage_summary: dict,
    gpu_telemetry: dict,
    wall_elapsed_s: float,
) -> dict:
    """Assemble the 10 research & ablation metrics without fabricating unavailable signals."""
    repetition = diagnose_repetition(ir)
    ir_errs = ir_conflicts(ir, plan, cameras=ir.camera_graph)

    # Accessible coverage & front/rear quality gap from QualityMap
    core_scores, secondary_scores = [], []
    accessible_verified, accessible_total = 0, 0
    if qm is not None:
        node_by_proto: dict[str, list] = {}
        for n in ir.nodes:
            if n.prototype_id:
                node_by_proto.setdefault(n.prototype_id, []).append(n)
        for tid, entry in qm.entries.items():
            nodes = node_by_proto.get(tid, [])
            if any(n.accessible for n in nodes):
                accessible_total += 1
                if entry.is_verified(qm.min_coverage):
                    accessible_verified += 1
            score = entry.overall_score(qm.min_coverage)
            if score is None:
                continue
            if any(n.layer == 'core' for n in nodes):
                core_scores.append(score)
            elif any(n.layer == 'secondary' for n in nodes):
                secondary_scores.append(score)

    front_rear_gap = (
        round(
            abs((sum(core_scores) / len(core_scores)) - (sum(secondary_scores) / len(secondary_scores))),
            4,
        )
        if core_scores and secondary_scores
        else None
    )
    accessible_completeness = (
        round(accessible_verified / accessible_total, 4) if accessible_total > 0 else None
    )

    qwen_calls = 0
    qwen_admitted = 0
    if state.anchor_result is not None:
        qwen_calls += 1 + state.anchor_result.get('generation_metrics', {}).get('rejected_attempts', 0)
        if state.anchor_result.get('admitted'):
            qwen_admitted += 1
    ref_edit_attempts = 0
    ref_edit_success = 0
    total_edits = len(state.refinement_outcomes)
    retained_edits = sum(1 for o in state.refinement_outcomes if o.get('accepted'))
    for o in state.refinement_outcomes:
        tier = o.get('guidance_tier', 'code_only')
        total_edits += o.get('gate_retries', 0)
        qwen_calls += o.get('reference_retries', 0)
        if o.get('stage') == 'global_refine':
            if tier != 'code_only':
                ref_edit_attempts += 1
                ref_edit_success += int(o['accepted'])
        elif tier == 'Video':
            ref_edit_attempts += 1
            if o.get('accepted'):
                ref_edit_success += 1
        elif tier != 'code_only':
            qwen_calls += 1
            if tier != 'Rejected':
                qwen_admitted += 1
                ref_edit_attempts += 1
                if o.get('accepted'):
                    ref_edit_success += 1

    ind = state.independent_score or {}
    return {
        'ablation_arm': state.ablation_arm,
        'backend': state.backend,
        'independent_overall': ind.get('overall'),
        'independent_passed': ind.get('passed'),
        'must_pass_rate': ind.get('must_pass_rate'),
        'front_rear_quality_gap': front_rear_gap,
        'accessible_completeness': accessible_completeness,
        'building_repetition_score': repetition['repetition_score'],
        'geometric_conflict_count': len(ir_errs),
        'motion_pass_rate': ind.get('motion_pass_rate'),
        'qwen_admission_rate': round(qwen_admitted / qwen_calls, 4) if qwen_calls > 0 else None,
        'reference_edit_success_rate': round(ref_edit_success / ref_edit_attempts, 4)
        if ref_edit_attempts > 0
        else None,
        'candidate_retention_rate': round(retained_edits / total_edits, 4) if total_edits > 0 else None,
        'tokens_overall': usage_summary.get('overall', {}),
        'tokens_by_role': usage_summary.get('by_role', {}),
        'gpu_telemetry': gpu_telemetry,
        'wall_elapsed_s': round(wall_elapsed_s, 3),
    }


def workspace_hash(ws):
    try:
        return digest(
            canonical([source_hashes(ws), filehash(ws / 'scene.blend'), filehash(ws / 'build.json')])
        )
    except OSError as exc:
        raise Failure('stale_revision', 'incomplete Blender workspace') from exc


def _brief(cfg, prompt):
    case = cfg.case or {}
    if case.get('prompt', prompt) != prompt:
        raise Failure('stale_revision', 'case prompt mismatch')
    return dict(
        prompt=prompt,
        must_have=case.get('must_have', []),
        dimensions_m=case.get('dimensions_m', {}),
        constraints=case.get('constraints', {}),
    )


def _selected_reference(receipt: ReferenceReceipt | None) -> tuple[GuidanceResult | None, dict | None]:
    """Resolve only the selected immutable receipt, both on first use and after a restart."""
    if not receipt or not receipt.allowed or receipt.outcome not in ('adopted', 'partially_adopted', 'reused'):
        return None, None
    try:
        path = Path(receipt.artifact_paths[0])
        if receipt.requested_modality == 'image':
            # Image receipts retain rejected attempts for auditing. Only the selected
            # bundle has both files bound by the receipt, including on cached replay.
            if len(receipt.artifact_paths) > 1:
                matches = [
                    folder for folder in map(Path, receipt.artifact_paths)
                    if str(folder / 'target.png') in receipt.artifact_hashes
                    and str(folder / 'guidance-result.json') in receipt.artifact_hashes
                ]
                if len(matches) != 1:
                    raise ValueError('missing or ambiguous image bundle binding')
                path = matches[0]
            result = load_guidance_result(path)
            target = path / 'target.png'
            if (result is None or not result.admitted or Path(result.bundle_dir).resolve() != path.resolve()
                    or read(path / 'generation.json')['target'] != filehash(target)):
                raise ValueError('image bundle missing, changed or rejected')
            files = [target, path / 'guidance-result.json']
            video = None
        else:
            meta = path.parent / 'video-receipt.json'
            video = VideoGenerationReceipt.model_validate(read(meta))
            if (Path(video.output_video).resolve() != path.resolve() or not video.keyframe_paths
                    or video.preview_frame_png != video.keyframe_paths[0] or not receipt.artifact_hashes):
                raise ValueError('unbound video or missing generated frames')
            files = [path, meta, *map(Path, video.keyframe_paths)]
            result = None
        if receipt.artifact_hashes and any(
            receipt.artifact_hashes.get(str(f)) != filehash(f) for f in files
        ):
            raise ValueError('artifact checksum mismatch')
        return result, video.model_dump() if video else None
    except (IndexError, KeyError, OSError, TypeError, ValueError, Failure) as exc:
        raise Failure('stale_revision', f'invalid reference {receipt.request_id}: {exc}') from exc


def _store(run, payload):
    key = digest(canonical(payload))
    file = run / 'receipts' / f'{key}.json'
    if not file.exists():
        write(file, payload)
    return key


def _load(run, key):
    data = read(run / 'receipts' / f'{key}.json')
    if digest(canonical(data)) != key:
        raise Failure('stale_revision', 'corrupt receipt')
    return data


def _build_coarse(run, ir, plan, state, cfg, drivers, backend, receipt, freeze):
    """Replay saved modules first. A validator migration keeps its own bounded receipts."""
    limit = cfg.max_failed_repairs
    upgraded = 'coarse-validator-migration' in state.checkpoints
    prefix = 'coarse-contact' if upgraded else 'coarse-repair'
    saved = ['coarse-sources']
    if upgraded:
        saved += [f'coarse-repair-{i}' for i in range(limit)]
    repaired = [f'{prefix}-{i}' for i in range(limit) if f'{prefix}-{i}' in state.checkpoints]
    saved.extend(repaired)
    best = None
    last = None

    def check(name, sources, out):
        nonlocal best, last
        with tempfile.TemporaryDirectory(dir=run) as tmp:
            ws = Path(tmp) / 'scene'
            try:
                backend.assemble(ir, plan, ws, custom_sources=sources)
                gate = backend.validate_gates(ws, run / 'stage2' / out, ir=ir)
            except Failure as exc:
                if exc.code not in {'coarse_gate_failed', 'blender_failed', 'missing_source'}:
                    raise
                last = exc
                return False
            if gate.passed:
                freeze(ws)
                return True
            last = Failure('coarse_gate_failed', str(gate.errors))
            conflicts = gate.l4_mesh_check.get('conflicts', [])
            if conflicts:
                # Prefer fewer distinct defective pairs, then fewer failing samples.
                kinds = {(c['kind'], tuple(c.get('ids', []))) for c in conflicts}
                rank = (len(kinds), len(conflicts))
                if best is None or rank < best[0]:
                    best = (rank, name, sources, last)
            return False

    for index in reversed(range(len(saved))):
        name = saved[index]
        sources = _load(run, state.checkpoints[name])
        out = f'contact-gates-{index}' if upgraded else f'gates-{index}'
        if check(name, sources, out):
            return
        if not upgraded and len(repaired) < limit:
            break

    if upgraded and best is None:
        raise last
    if best:
        _, name, sources, last = best
    if not drivers.repair_coarse_fn:
        raise last
    for attempt in range(len(repaired), limit):
        key = f'{prefix}-{attempt}'
        print('Coarse repair', key, 'from', name, flush=True)
        sources = receipt(
            key,
            lambda old=sources, error=str(last), index=attempt: (
                drivers.repair_coarse_fn(ir, plan, old, error, index)
            ),
        )
        name = key
        out = f'contact-gates-{limit+attempt+1}' if upgraded else f'gates-{attempt+1}'
        if check(name, sources, out):
            return
    raise best[3] if best else last


def run_v5(run_dir, prompt, cfg: V5Config, drivers: V5Drivers, *, resume=False, prepare_only=False):
    run = Path(run_dir).resolve()
    run.mkdir(parents=True, exist_ok=True)
    with lock(run.parent / f'.{run.name}.v5.lock'), ExitStack() as stack:
        state_path = run / 'v5-state.json'
        prompt_path = run / 'prompt.txt'
        config_path = run / 'v5-config.json'
        runtime = dict(size=cfg.blender_capture_size, samples=cfg.blender_capture_samples)
        runtime.update(drivers.backend_cfg or {})
        source_root = Path(__file__).resolve().parents[1]
        templates = list((source_root / 'prompts').glob('v5_*.md'))
        workers = list((source_root.parents[1] / 'runtime/blender').glob('v5_*.py'))
        if cfg.qwen_weights and not cfg.qwen_mock and cfg.flags().use_global_anchor:
            index = Path(cfg.qwen_weights) / 'model_index.json'
            if index.is_file():
                runtime['qwen_index_sha256'] = filehash(index)
        if cfg.p4:
            templates.extend((source_root / 'prompts').glob('p4_*.md'))
            workers.append(source_root.parents[1] / 'runtime/blender/p4_worker.py')
        if cfg.p5:
            templates.extend((source_root / 'prompts').glob('p5_*.md'))
        if cfg.p6:
            templates.extend((source_root / 'prompts').glob('p6_*.md'))
            workers.append(source_root.parents[1] / 'runtime/blender/p6_kit.py')
            runtime['p6'] = True
        if cfg.p9:
            runtime['p9'] = True
            templates.extend((source_root / 'prompts').glob('p9_*.md'))
            workers.extend((source_root / 'v5/p9').glob('*.py'))
        files = {p.name: filehash(p) for p in templates + workers}
        runtime['runtime_sha256'] = digest(canonical(files))
        if state_path.exists():
            if not resume and not prepare_only:
                raise Failure('run_exists', str(run))
            state = V5State.model_validate(read(state_path))
            stored = prompt_path.read_text()
            prompt = stored if prompt is None else prompt
            stored_cfg_raw = read(config_path)
            try:
                cfg_schema_compatible = (
                    stored_cfg_raw == cfg.model_dump()
                    or V5Config.model_validate(stored_cfg_raw) == cfg
                )
            except Exception:
                cfg_schema_compatible = False
            current = digest(canonical([prompt, cfg.model_dump(), runtime]))
            # Pure semantic-preserving precheck speedup (_PRE_FAST_PRECHECK_V5_RUNNER_SHA -> current)
            # leaves build, validate, capture and precheck semantics identical, so pre-delivery
            # Stage 3 checkpoints (blocked on multi-frame trajectory precheck timeout) may advance.
            _PRE_DELIVERY_PURE_SPEEDUP_MANIFESTS = (
                {'v5_runner.py': _PRIOR_GPU_CAPTURE_V5_RUNNER_SHA},
                {'v5_runner.py': _PRE_GPU_CAPTURE_V5_RUNNER_SHA},
                {'v5_runner.py': _PRE_BATCH_PRECHECK_V5_RUNNER_SHA},
                {'v5_runner.py': _PRE_FAST_PRECHECK_V5_RUNNER_SHA},
            )
            stage_migratable = (
                (
                    state.current_stage in ('stage1_plan', 'stage2_coarse')
                    and 'stage2_coarse' not in state.completed_stages
                )
                or state.current_stage == 'stage3_anchor'
            )
            if (
                state.fingerprint != current
                and resume
                and stage_migratable
                and not state.deliverable
                and stored == prompt
                and cfg_schema_compatible
                and all(files.get(k) == v for k, v in CURRENT_RUNTIME_VERSIONS.items())
            ):
                # Unbuilt Stage 2 checkpoints matching complete known prior runtime manifests
                # (and/or legacy V5Config schemas with only new default fields added) can advance.
                # Already-built Stage 2 checkpoints may advance ONLY from prior runner manifests
                # where build, validate, and precheck semantics are unchanged.
                # Stage 3 checkpoints may advance ONLY from _PRE_DELIVERY_PURE_SPEEDUP_MANIFESTS.
                _BUILT_STAGE2_ALLOWED_MANIFESTS = (
                    {'v5_runner.py': _PRIOR_GPU_CAPTURE_V5_RUNNER_SHA},
                    {'v5_runner.py': _PRE_GPU_CAPTURE_V5_RUNNER_SHA},
                    {'v5_runner.py': _PREVIEW_FIX_PRIOR_V5_RUNNER_SHA},
                    {'v5_runner.py': _FAST_MASK_PRIOR_V5_RUNNER_SHA},
                    {'v5_runner.py': _PRE_FAST_PRECHECK_V5_RUNNER_SHA},
                    {'v5_runner.py': _PRE_BATCH_PRECHECK_V5_RUNNER_SHA},
                )
                in_stage3 = state.current_stage == 'stage3_anchor'
                matched_prior = False
                for cfg_candidate in (stored_cfg_raw, cfg.model_dump()):
                    if (
                        not in_stage3
                        and not state.workspace
                        and state.fingerprint == digest(canonical([prompt, cfg_candidate, runtime]))
                    ):
                        matched_prior = True
                        break
                    for prior_manifest in KNOWN_PRIOR_RUNTIME_MANIFESTS:
                        if in_stage3 and prior_manifest not in _PRE_DELIVERY_PURE_SPEEDUP_MANIFESTS:
                            continue
                        if not in_stage3 and state.workspace and prior_manifest not in _BUILT_STAGE2_ALLOWED_MANIFESTS:
                            continue
                        old_files = files.copy()
                        old_files.update(prior_manifest)
                        if prior_manifest == _PRE_P3_PROMPTS:
                            old_files.pop('v5_requirements.md', None)
                            old_files.pop('v5_wm0_plan.md', None)
                        old_runtime = dict(runtime, runtime_sha256=digest(canonical(old_files)))
                        if state.fingerprint == digest(canonical([prompt, cfg_candidate, old_runtime])):
                            matched_prior = True
                            if (
                                prior_manifest.get('v5_runner.py') == _PRIOR_V5_RUNNER_SHA
                                and 'coarse-sources' in state.checkpoints
                                and all(f'coarse-repair-{i}' in state.checkpoints
                                        for i in range(cfg.max_failed_repairs))
                            ):
                                state.checkpoints['coarse-validator-migration'] = _store(
                                    run, dict(previous=state.fingerprint, current=current)
                                )
                            break
                    if matched_prior:
                        break
                if matched_prior:
                    state.fingerprint = current
                    if stored_cfg_raw != cfg.model_dump():
                        write(config_path, cfg.model_dump())
                        stored_cfg_raw = cfg.model_dump()
                    write(state_path, state.model_dump())
            if (
                stored != prompt
                or stored_cfg_raw != cfg.model_dump()
                or state.fingerprint != current
            ):
                raise Failure('stale_revision', 'prompt, configuration or backend changed')
        else:
            if not prompt or not prompt.strip():
                raise Failure('missing_prompt', 'prompt required')
            if any(run.iterdir()):
                raise Failure('run_exists', 'refusing to reuse foreign run')
            state = V5State(
                fingerprint=digest(canonical([prompt, cfg.model_dump(), runtime])), ablation_arm=cfg.arm
            )
            prompt_path.write_text(prompt)
            write(config_path, cfg.model_dump())
            write(state_path, state.model_dump())
        brief = _brief(cfg, prompt)
        if state.workspace and (
            Path(state.workspace) != run / 'versions' / state.workspace_hash
            or workspace_hash(Path(state.workspace)) != state.workspace_hash
        ):
            raise Failure('stale_revision', 'workspace changed')
        if state.deliverable:
            dest = Path(state.deliverable['deliverable_dir'])
            if dest != run / 'deliverable' or read(dest / 'manifest.json') != state.deliverable:
                raise Failure('stale_revision', 'delivery manifest changed')
            for rel, sha in state.deliverable['hashes'].items():
                if not (dest / rel).is_file() or filehash(dest / rel) != sha:
                    raise Failure('stale_revision', 'delivery changed')
        if state.snapshot:
            snapshot = _load(run, state.snapshot)
            for name, field in (('world/ir.json', 'ir'), ('world/scene-plan.json', 'plan')):
                if not (run / name).is_file() or read(run / name) != snapshot[field]:
                    # Projections are regenerated after an interrupted multi-file publication.
                    write(run / name, snapshot[field])
            ir = WorldIR.model_validate(snapshot['ir'])
            plan = ScenePlan.model_validate(snapshot['plan'])
            qm = QualityMap.model_validate(snapshot['qm']) if snapshot['qm'] else None
            if ir.style_bible and ir.style_bible.locked:
                if filehash(ir.style_bible.anchor_ref) != ir.style_bible.anchor_sha256:
                    raise Failure('stale_revision', 'anchor changed')
        else:
            ir = plan = qm = None
        if 'wm0' in state.checkpoints:
            from .wm0_ideation import wm0_shot_entries
            wm0 = _load(run, state.checkpoints['wm0'])
            bundle_path = run / 'v531/wm0-ideation.json'
            if not bundle_path.is_file() or read(bundle_path) != wm0:
                raise Failure('stale_revision', 'WM0 checkpoint mismatch')
            wm0_shot_entries(wm0)
        if state.current_stage == 'done':
            for key in state.checkpoints.values():
                _load(run, key)
            atlas = _load(run, state.checkpoints['atlas'])
            if any(
                not Path(path).is_file() or filehash(path) != sha
                for path, sha in atlas['hashes'].items()
            ):
                raise Failure('stale_revision', 'atlas changed')
        if prepare_only or state.current_stage == 'done':
            return state.model_dump()

        perf = stack.enter_context(tracking(run, cfg.perf))
        backend = make_backend('blender', runtime)
        if perf:
            perf.switch(state.current_stage)
            backend.configure_performance(perf, cfg.fast)
        control = _build_experiment_control(cfg, run)
        backend.gpu_lock_path = control.gpu_lock_path
        if (cfg.p8 or cfg.p9) and not cfg.qwen_mock and not cfg.video_mock and drivers.live_media:
            from ..guidance.idle_gpu import idle_gpu_job
            stack.enter_context(idle_gpu_job(run, control.gpu_lock_path))
        flags = cfg.flags()
        ledger = Ledger(run / 'ledger.sqlite')
        paired_limits = control.limits
        exp_policy = control.policy
        ext_cfg = control.ext_cfg
        is_paired_arm = control.is_paired_arm
        role_runner = RoleTaskRunner(run_dir=run, policy=exp_policy, max_llm_concurrency=1)
        diagnoser = CounterfactualDiagnoser(
            run_dir=run,
            enabled=ext_cfg.enable_counterfactual_diagnosis,
        )
        joint_coord = JointTransactionCoordinator(
            run_dir=run,
            enabled=ext_cfg.enable_joint_transactions,
        )
        router = ReferenceRouter(
            run_dir=run,
            policy=exp_policy,
            scheduled_manifest=paired_limits.scheduled_manifest,
            max_video_requests=paired_limits.max_video_requests,
            research_mode=True,
            allow_silent_backend_switch=False,
            allow_degraded=cfg.p8,
        )
        video_adapter = drivers.video_adapter
        if control.allow_video and video_adapter is None:
            v_backend = exp_policy.video_backend or 'solar_single_gpu'
            solar_paths = SingleGPUVideoConfig.solar_paths() if v_backend == 'solar_single_gpu' else {}
            v_cfg = SingleGPUVideoConfig(
                **solar_paths,
                qwen_weights=cfg.qwen_weights,
                backend=v_backend,
                mock=cfg.video_mock,
                gpu_lock_path=str(control.gpu_lock_path),
            )
            video_adapter = SingleGPUVideoAdapter(v_cfg)
        s3_baseline_hash: str | None = (
            read(run / 's3-baseline/s3-baseline.json').get('s3_baseline_hash')
            if (run / 's3-baseline/s3-baseline.json').is_file()
            else None
        )
        if s3_baseline_hash is None and cfg.shared_s3_baseline:
            s3_b_file = Path(cfg.shared_s3_baseline) / 's3-baseline.json'
            if s3_b_file.is_file():
                s3_baseline_hash = read(s3_b_file).get('s3_baseline_hash')
        mat_preview_cache = MaterialPreviewCache(run / 'v531/material-previews')
        walkthrough_dedup = WalkthroughDeduplicator(run / 'v531/walkthrough-cache')
        tx_committed_dir = run / 'tx-committed'
        tx_revision_store = run / 'tx-revision.json'
        inspector_spec = RoleSpec(
            role='Inspector',
            prompt_instructions='Deterministic Blender geometry, precheck and coverage capture.',
            allowed_tools=['inspect_geometry', 'render_local', 'render_global'],
            requires_llm=False,
        )
        builder_spec = RoleSpec(
            role='Builder',
            prompt_instructions='Author and refine Blender geometry within authorized write scope.',
            allowed_tools=['inspect_geometry', 'render_local'],
            requires_llm=False,
        )
        judge = drivers.ab_judge_fn or _default_ab_judge
        started, previous = time.monotonic(), state.elapsed_s
        daemon = None
        accumulated = state.telemetry.copy()

        def sync_tx_baseline(ws_path: Path, rev_key: str):
            lookdev = _resolve_lookdev(ir)
            if tx_committed_dir.exists():
                shutil.rmtree(tx_committed_dir)
            shutil.copytree(ws_path, tx_committed_dir)
            write(
                tx_revision_store,
                {
                    'revision': rev_key,
                    'parent_revision': None,
                    'dependencies': {'lookdev': lookdev.lookdev_hash()},
                    'workspace_hashes': {
                        str(p.relative_to(tx_committed_dir)): filehash(p)
                        for p in sorted(tx_committed_dir.rglob('*'))
                        if p.is_file()
                    },
                },
            )

        def record_world_snapshot(ws_path: Path, rev_key: str, prev_rev: str | None = None):
            lookdev = _resolve_lookdev(ir)
            write(run / 'world/lookdev.json', lookdev.model_dump())
            snap = _build_world_snapshot(rev_key, ir, ws_path, lookdev, parent_revision=prev_rev)
            snaps_dir = run / 'world/snapshots'
            latest_path = snaps_dir / 'latest.json'
            if latest_path.is_file():
                prev_snap = WorldSnapshot.model_validate(read(latest_path))
                if prev_snap.revision != snap.revision:
                    inv = compute_invalidation(prev_snap, snap, allow_environment_edit=True)
                    write(snaps_dir / f'invalidation-{rev_key}.json', inv.model_dump())
            write(snaps_dir / f'{rev_key}.json', snap.model_dump())
            write(latest_path, snap.model_dump())

        def save():
            state.elapsed_s = previous + time.monotonic() - started
            if daemon:
                state.telemetry = dict(daemon.telemetry)
                for key in ('requests', 'total_inference_s', 'load_s', 'restarts'):
                    state.telemetry[key] += accumulated.get(key, 0)
                state.telemetry['peak_allocated_mib'] = max(
                    accumulated.get('peak_allocated_mib', 0), state.telemetry['peak_allocated_mib']
                )
            if ir is not None and plan is not None:
                data = dict(
                    ir=ir.model_dump(), plan=plan.model_dump(), qm=qm.model_dump() if qm else None
                )
                state.snapshot = _store(run, data)
                write(run / 'world/ir.json', data['ir'])
                write(run / 'world/scene-plan.json', data['plan'])
                if qm:
                    write(run / 'optimization/quality-map.json', data['qm'])
            write(run / 'v531/role-runner-telemetry.json', role_runner.telemetry())
            write(state_path, state.model_dump())

        def finish(next_stage):
            if perf:
                perf.switch(next_stage)
            state.completed_stages.append(state.current_stage)
            state.current_stage = next_stage
            save()

        def receipt(name, fn):
            if name not in state.checkpoints:
                state.checkpoints[name] = _store(run, fn())
                save()
            return _load(run, state.checkpoints[name])

        def freeze(ws):
            nonlocal ir
            prev_rev = state.workspace_hash
            bound = []
            for p in ir.prototypes:
                rel = 'assets/' + p.id + '.py'
                ref = dict(source_ref=rel, source_sha256=filehash(ws / rel))
                state.prototype_refs[p.id] = ref
                bound.append(p.model_copy(update=ref))
            ir = ir.model_copy(update={'prototypes': bound})
            backend._ensure(ws, ir)
            key = workspace_hash(ws)
            dest = run / 'versions' / key
            dest.parent.mkdir(exist_ok=True)
            if not dest.exists():
                ws.rename(dest)
            if workspace_hash(dest) != key:
                raise Failure('stale_revision', 'version hash mismatch')
            state.workspace_hash, state.workspace = key, str(dest)
            sync_tx_baseline(dest, key)
            record_world_snapshot(dest, key, prev_rev=prev_rev)

        def inventory_for(scene):
            if not drivers.requirements_fn:
                raise Failure('missing_driver', 'P3 requires a count mapping driver')
            ctx = requirements.mapping_context(scene, brief)
            def extract():
                return requirements.Inventory.model_validate(
                    drivers.requirements_fn(ctx)
                ).validate_ids(ctx).model_dump()
            return requirements.Inventory.model_validate(receipt('inventory-' + digest(canonical(ctx)), extract))

        from . import p4_views, p4_quality, p4_review, p5_art, p5_overview, p5_refs, p5_scene, p6, p7, p8
        direction_type = p6.Direction if cfg.p6 else p5_art.Direction
        designs = {}
        risks = {}
        p5_optional: set[str] = (
            set(_load(run, state.checkpoints['p5-optional']))
            if 'p5-optional' in state.checkpoints
            else set()
        )
        p5_families: dict[str, Any] = (
            dict(_load(run, state.checkpoints['p5-families']))
            if 'p5-families' in state.checkpoints
            else {}
        )
        p5_placeholders: set[str] = (
            set(_load(run, state.checkpoints['p5-placeholders']))
            if 'p5-placeholders' in state.checkpoints
            else set()
        )
        p5_scene_changes: list[dict[str, Any]] = (
            list(_load(run, state.checkpoints['p5-scene-changes']))
            if 'p5-scene-changes' in state.checkpoints
            else []
        )
        p5_overviews: list[CameraSpec] | None = (
            [
                CameraSpec.model_validate(c)
                for c in _load(run, state.checkpoints['p5-overview-cameras']).get('cameras', [])
            ]
            if 'p5-overview-cameras' in state.checkpoints
            else None
        )

        def slots(*, final=False, reserve=0):
            if cfg.p8 and p8.stalled(state.refinement_outcomes):
                return 0
            return p5_art.capacity(paired_limits, state.refinement_outcomes, final=final, reserve=reserve)

        def promote_p5_scene(target_ws: Path, trial: WorldIR, *, layout=None, lighting=None):
            nonlocal ir, inventory
            ir = trial
            keep_pids = {p.id for p in ir.prototypes}
            for dead in set(state.prototype_refs) - keep_pids:
                state.prototype_refs.pop(dead, None)
            with tempfile.TemporaryDirectory(dir=run) as tmp:
                promoted = Path(tmp) / 'scene'
                shutil.copytree(target_ws, promoted)
                freeze(promoted)
            if layout is not None:
                for item in layout.add:
                    p5_optional.add(item.id)
                for nid in layout.remove:
                    p5_optional.discard(nid)
                state.checkpoints['p5-optional'] = _store(run, sorted(p5_optional))
                # A layout cannot reinterpret or drop the original count obligations.
                # Publish the resulting graph, inventory and outcome in one state save.
                ctx = requirements.mapping_context(ir, brief)
                inventory.validate_ids(ctx)
                state.checkpoints['inventory-' + digest(canonical(ctx))] = _store(run, inventory.model_dump())

        def run_p5_scene_proposal(key: str, *, layout=None, lighting=None):
            if key in state.checkpoints:
                return _load(run, state.checkpoints[key]).get('outcome')
            if not slots(final=key.startswith('p5-final-')):
                return None
            wd = run / 'optimization' / key
            parent = state.workspace_hash
            result = p5_scene.propose(
                ir=ir,
                plan=plan,
                inventory=inventory,
                optional=p5_optional,
                backend=backend,
                ws=Path(state.workspace),
                root=wd,
                brief=brief,
                author=drivers.author_global_fn,
                judge=judge,
                lighting=lighting,
                layout=layout,
                lookdev=_resolve_lookdev(ir),
                promote=lambda target_ws, trial: promote_p5_scene(
                    target_ws, trial, layout=layout, lighting=lighting
                ),
                overviews=p5_overviews,
            )
            outcome = result.model_dump()
            if cfg.p7 and qm and outcome['target_id'] in qm.entries:
                outcome['evidence_key'] = p7.evidence_key(qm.entries[outcome['target_id']])
            if cfg.p3:
                outcome['feedback'] = refinement.feedback(outcome, wd, parent, state.workspace_hash)
                write(wd / 'author-feedback.json', outcome['feedback'])
            state.refinement_outcomes.append(outcome)
            if cfg.p3:
                write(
                    run / 'optimization/refinement-memory.json',
                    [o['feedback'] for o in state.refinement_outcomes],
                )
            p5_scene_changes.append(
                dict(
                    key=key,
                    kind='lighting' if lighting is not None else 'layout',
                    target_id=outcome['target_id'],
                    status=outcome['status'],
                    accepted=bool(outcome['accepted']),
                    changed_files=list(outcome.get('changed_files') or []),
                    decision_reasons=list(outcome.get('decision_reasons') or []),
                    gate_errors=list(outcome.get('gate_errors') or []),
                    world_revision_before=parent,
                    world_revision_after=state.workspace_hash if outcome['accepted'] else None,
                )
            )
            write(run / 'v531/p5-scene-changes.json', p5_scene_changes)
            state.checkpoints['p5-scene-changes'] = _store(run, p5_scene_changes)
            state.checkpoints[key] = _store(
                run, dict(parent=parent, version=state.workspace_hash, outcome=outcome)
            )
            save()
            return outcome

        def edit(
            name,
            fn,
            *,
            trace_context: dict | None = None,
            trace_holder: dict | None = None,
            split_from_batch: bool = False,
            force_rescue: bool = False,
            **kwargs,
        ):
            if name in state.checkpoints:
                return
            if is_paired_arm:
                used_repairs = p5_art.counted_rounds(state.refinement_outcomes) if cfg.p5 else len(state.refinement_outcomes)
                used_commits = sum(1 for o in state.refinement_outcomes if o.get('accepted'))
                stage_reserve = paired_limits.reserved_repair_rounds_after(
                    state.current_stage, is_adaptive=name.startswith('adaptive-')
                )
                if state.current_stage == 'stage4_hero' and stage_reserve:
                    adaptive = paired_limits.reserved_repair_rounds_after('stage5_region')
                    regions = sum(e.editable and e.target_kind == 'region' for e in qm.entries.values())
                    stage_reserve = min(stage_reserve, adaptive + regions)
                if cfg.p5 and (name.startswith('p5-final-') or force_rescue):
                    stage_reserve = 0
                effective_repair_limit = max(1, paired_limits.max_repair_rounds - stage_reserve)
                if force_rescue:
                    pass  # Single bounded delivery rescue attempt before honest sign-off.
                elif split_from_batch:
                    if used_commits >= paired_limits.max_candidate_commits:
                        return
                elif (
                    (cfg.p5 and not slots(final=name.startswith('p5-final-')))
                    or used_repairs >= effective_repair_limit
                    or used_commits >= paired_limits.max_candidate_commits
                ):
                    return
            wd = run / 'optimization' / name
            parent = state.workspace_hash
            if not tx_revision_store.is_file() or not tx_committed_dir.is_dir():
                sync_tx_baseline(Path(state.workspace), parent)
            lookdev = _resolve_lookdev(ir)
            tx = SingleCandidateTransaction(
                tx_dir=wd / 'tx',
                committed_ws=tx_committed_dir,
                revision_store=tx_revision_store,
            )
            tx.recover_if_crashed()
            ws_files = sorted(
                {
                    *(f'assets/{p.id}.py' for p in ir.prototypes),
                    'scene.blend',
                    'build.json',
                    'world-ir-meta.json',
                }
            )
            tx.begin(tx_id=name, allowed_paths=ws_files, read_versions={'lookdev': lookdev.lookdev_hash()})

            holder: dict[str, Any] = {}
            review = None
            if cfg.p4:
                review = p4_review.EditReview(cfg, drivers.observation_fn, brief,
                    _load(run, state.checkpoints['wm0']) if 'wm0' in state.checkpoints else None,
                    trace_holder if trace_holder is not None else {})
                kwargs['p4'] = review
            if cfg.p3:
                field = 'author' if fn is transact else 'author_fn'
                author = kwargs[field]
                target = kwargs.get('prototype_id') or kwargs.get('target') or 'region/' + kwargs.get('region_id', '')

                def with_feedback(packet, candidate):
                    context = refinement.author_context(state.refinement_outcomes, target, packet, risks)
                    sent = author(context, candidate)
                    if review and isinstance(sent, list):
                        review.sent = [r['sha256'] for r in review.selected if r['sha256'] in sent]

                kwargs[field] = with_feedback
                kwargs['audit_swap'] = True

            def _run_edit_step(cand_ws: Path):
                if fn is transact:
                    holder['result'] = fn(
                        ir=ir,
                        plan=plan,
                        backend=backend,
                        ws=cand_ws,
                        wd=wd,
                        judge=judge,
                        qm=qm,
                        max_repairs=0 if kwargs.get('packet', {}).get('retain_only') else cfg.max_failed_repairs,
                        **kwargs,
                    )
                else:
                    holder['result'] = fn(
                        ir=ir,
                        plan=plan,
                        backend=backend,
                        workspace=cand_ws,
                        work_dir=wd,
                        ab_judge_fn=judge,
                        quality_map=qm,
                        max_repairs=cfg.max_failed_repairs,
                        **kwargs,
                    )

            started = time.monotonic()
            role_runner.run_task(
                spec=builder_spec,
                task_id=f'edit:{name}',
                context={'name': name, 'parent': parent},
                executor=lambda _: (
                    tx.apply_step(name, _run_edit_step, complete_for_quality=True).model_dump()
                ),
            )
            result = holder['result']
            if perf:
                perf.event('edit', time.monotonic()-started, status=result.status, accepted=result.accepted)
            if result.accepted:
                tx.commit(verify_fn=lambda _: (True, 'accepted_by_gate_and_ab'))
                with tempfile.TemporaryDirectory(dir=run) as tmp:
                    promoted = Path(tmp) / 'workspace'
                    shutil.copytree(tx_committed_dir, promoted)
                    freeze(promoted)
            else:
                tx.rollback(reason=result.status)
            effective_trace = trace_context or (trace_holder.get('trace_context') if trace_holder else None)
            if effective_trace is not None:
                rcpt = effective_trace['receipt']
                design = effective_trace['design']
                trace = ReferenceAdoptionTrace(
                    trace_id=f'trace-{name}',
                    request_id=rcpt.request_id,
                    receipt_dedup_key=rcpt.dedup_key,
                    design_id=effective_trace.get('design_id', f'design-{name}'),
                    target_node_id=design.target,
                    scope=design.scope,
                    component=design.component,
                    world_revision_before=parent,
                    world_revision_after=state.workspace_hash if result.accepted else None,
                    tx_id=name,
                    changed_files=list(result.changed_files),
                    reverify_gate_passed=result.status not in ('reverted_gate', 'reverted_diffusion'),
                    retained_in_committed=bool(result.accepted),
                    status='adopted_and_retained' if result.accepted else 'reverted_after_check',
                    reason=result.status,
                )
                record_adoption_trace(run_dir=run, trace=trace, ledger=ledger)
            outcome = result.model_dump()
            if split_from_batch:
                outcome['split_from_batch'] = True
            if review:
                outcome['visual_retry'] = review.visual_retry
                if cfg.p7 and not result.accepted:
                    outcome['repeated_failure'] = p7.repeated_failure(
                        review.rejected_candidates.values(), outcome)
                outcome['reference_usage'] = dict(
                    selected=[r['sha256'] for r in review.selected], sent=review.sent,
                    committed={p: filehash(Path(state.workspace)/p) for p in result.changed_files}
                    if result.accepted else {})
                write(wd / 'reference-usage.json', outcome['reference_usage'])
            outcome['gate_retries'] = sum(1 for _ in wd.rglob('rejected-edit.json'))
            outcome['reference_retries'] = sum(1 for _ in wd.glob('reference-repair-*/generation.json'))
            if cfg.p8 and kwargs.get('packet', {}).get('asset_design'):
                outcome['asset_batch'] = [t['prototype'] for t in kwargs['packet']['asset_design']]
            outcome['tx_journal'] = str(tx.journal_path)
            if cfg.p7 and qm and outcome['target_id'] in qm.entries:
                outcome['evidence_key'] = p7.evidence_key(qm.entries[outcome['target_id']])
            if cfg.p3:
                outcome['feedback'] = refinement.feedback(outcome, wd, parent, state.workspace_hash)
                write(wd / 'author-feedback.json', outcome['feedback'])
            state.refinement_outcomes.append(outcome)
            if cfg.p3:
                write(run / 'optimization/refinement-memory.json',
                      [o['feedback'] for o in state.refinement_outcomes])
            state.checkpoints[name] = _store(
                run, dict(parent=parent, version=state.workspace_hash, outcome=outcome,
                          **({'split_sources': review.split_sources} if cfg.p6 and review.split_sources else {}))
            )
            save()

        def inspect(cap, key, subject_ids=None):
            def analyze():
                packet = cap.model_dump()
                if subject_ids is not None:
                    packet['subject_ids'] = sorted(subject_ids)
                rows = drivers.inspect_fn(ir, packet, run, ledger) if drivers.inspect_fn else {}
                write(run / 'inspection' / f'{key}.json', rows)
                return rows

            return receipt('inspect-' + key, analyze)

        def diagnostic(folder, focus=(), *, periodic=False):
            seed = None
            incremental = cfg.p4 == 'D'
            fixed = 'p4-fixed-' + state.workspace_hash
            if cfg.p6:
                seed = art_capture()
                if cfg.p7 and periodic and focus:
                    from .evidence import _apply_post_render_gate
                    checks = []
                    bad = _apply_post_render_gate(seed, post_checks=checks)
                    if (not bad and len(checks) == len(seed.cameras)
                            and all(c['status'] == 'ok' for c in checks)
                            and p7.covered_by_regression(seed, focus)):
                        write(folder / 'observation.json', dict(fixed=list(seed.rgb_paths),
                              checks=checks, focus=focus, skipped='covered_by_current_regression'))
                        write(folder / 'capture-bundle.json', seed.model_dump())
                        return seed
            elif incremental:
                if fixed in state.checkpoints:
                    seed = checked_cap(fixed)
                else:
                    seed = backend.capture_views_and_masks(
                        Path(state.workspace),
                        folder / 'fixed',
                        ir=ir,
                        cameras=p4_views.regression(ir, overviews=p5_overviews),
                    )
                    keep_cap(fixed, seed)
                    save()
            cap, _ = p4_views.observe(
                backend, Path(state.workspace), folder, ir, drivers.observation_fn, brief,
                seed=seed, focus=focus, persistent=incremental, overviews=p5_overviews)
            return cap

        def refresh(cap, key, *, focus=()):
            nonlocal qm
            reuse = set()
            subjects = None
            if cfg.p4 == 'D':
                sources = {p.id: p.source_sha256 for p in ir.prototypes}
                visibility = {nid: [v for v, px in row['per_view'].items() if px >= 64]
                              for nid, row in cap.coverage.items()}
                now = dict(sources=sources, visibility=visibility, revision=state.workspace_hash,
                           layout=digest(canonical(ir.model_dump(exclude={'prototypes'}))))
                old_key = state.checkpoints.get('p4-quality-revision')
                prior = _load(run, old_key) if old_key else {}
                if qm and prior.get('layout') == now['layout']:
                    changed = {f'assets/{pid}.py' for pid,h in sources.items()
                               if not h or h != prior['sources'].get(pid)}
                    dirty = p4_quality.affected(ir, changed, prior['visibility'])
                    dirty |= p4_quality.affected(ir, changed, visibility)
                    dirty.update(t for n in ir.nodes if n.id in focus
                                 for t in (n.id, n.prototype_id, 'region/'+n.region))
                    if prior['revision'] == state.workspace_hash or changed:
                        reuse = {tid for tid, item in qm.entries.items()
                                 if tid not in dirty and item.is_verified(qm.min_coverage)}
                        subjects = {n.id for n in ir.nodes if n.prototype_id and
                                    (n.prototype_id not in reuse or 'region/'+n.region not in reuse)}
                write(run / 'inspection' / f'{key}-reuse.json', dict(reused=sorted(reuse),
                      parent=prior.get('revision'), revision=state.workspace_hash))
            measured = quality_map(ir, cfg, cap, inspect(cap, key, subjects))
            if cfg.p4 == 'D':
                state.checkpoints['p4-quality-revision'] = _store(run, now)
            if qm:
                measured.history, measured.recent_gains = qm.history, qm.recent_gains
                for tid, entry in measured.entries.items():
                    old = qm.entries.get(tid)
                    if old is None:
                        continue
                    if tid in reuse and not entry.unresolved_issues:
                        measured.entries[tid] = old.model_copy(deep=True)
                        continue
                    if cfg.p4:
                        entry.editable = old.editable
                    entry.failed_repairs, entry.repair_attempts = old.failed_repairs, old.repair_attempts
                    entry.capture_attempts = max(entry.capture_attempts, old.capture_attempts)
            qm = measured

        def inspection_available():
            return sum(k.startswith('inspect-') for k in state.checkpoints) < paired_limits.max_inspection_rounds

        def periodic_review():
            if not cfg.p3 or not refinement.refresh_due(
                state.refinement_outcomes, state.checkpoints, paired_limits.max_inspection_rounds
            ):
                return
            n = len(state.refinement_outcomes)
            key = f'periodic-{n}'
            focus = []
            if cfg.p4 == 'D':
                last = max((i for i in range(n+1) if f'p3-reviewed-{i}' in state.checkpoints), default=0)
                changes = {p for o in state.refinement_outcomes[last:] if o['accepted'] for p in o['changed_files']}
                prior = _load(run, state.checkpoints['p4-quality-revision'])
                if not changes and (not cfg.p7 or prior['revision'] == state.workspace_hash):
                    state.checkpoints[f'p3-reviewed-{n}'] = _store(run, dict(version=state.workspace_hash,
                                                                            skipped='unchanged'))
                    save()
                    return
                dirty = p4_quality.affected(ir, changes, prior['visibility'])
                focus = [node.id for node in ir.nodes if node.id in dirty]
            folder = run / 'inspection' / key
            cap = diagnostic(folder, focus, periodic=True) if cfg.active_views else inspect_views(
                backend, Path(state.workspace), folder, ir, cfg)
            refresh(cap, key, focus=focus)
            state.checkpoints[f'p3-reviewed-{n}'] = _store(run, dict(version=state.workspace_hash))
            save()

        def checked_cap(key):
            item = _load(run, state.checkpoints[key])
            if key in ('atlas', 'fixed-atlas') and item.get('revision', state.workspace_hash) != state.workspace_hash:
                raise Failure('stale_revision', 'atlas revision mismatch')
            if any(filehash(path) != sha for path, sha in item['hashes'].items()):
                raise Failure('stale_revision', 'capture changed')
            return CaptureBundle.model_validate(item['capture'])

        def keep_cap(key, cap):
            state.checkpoints[key] = _store(
                run,
                dict(
                    revision=state.workspace_hash,
                    capture=cap.model_dump(),
                    hashes={p: filehash(p) for p in [*cap.rgb_paths.values(), *cap.mask_paths.values()]},
                ),
            )

        def art_capture(extra=()):
            # Never reuse a render captured before an accepted batch, even on resume.
            cameras = p4_views.regression(ir, overviews=p5_overviews)
            known = {c.name for c in cameras}
            added = [CameraSpec.model_validate(c) for c in extra if c['name'] not in known]
            cameras.extend(added)
            key = 'p5-render-' + digest(canonical([state.workspace_hash, [c.model_dump() for c in cameras]]))
            if key not in state.checkpoints:
                if cfg.p6 and added:
                    # Reuse only exact, hash-checked parent frames. Extra close-ups alone need rendering.
                    cap = art_capture()
                    more = backend.capture_views_and_masks(
                        Path(state.workspace), run / 'inspection' / key, ir=ir,
                        cameras=added, interior=ir.interior)
                    p4_views.append_views(cap, more, list(more.rgb_paths))
                    keep_cap(key, cap)
                    save()
                    return checked_cap(key)
                cap = backend.capture_views_and_masks(
                    Path(state.workspace), run / 'inspection' / key, ir=ir,
                    cameras=cameras, interior=ir.interior)
                keep_cap(key, cap)
                save()
            return checked_cap(key)

        def direct(key, phase, prior, *, final=False):
            stage = 'stage6' if phase == 'delivery_review' else ('stage5' if final else 'stage3')
            folder = run / stage / key

            def evaluate():
                cap = diagnostic(folder / 'views') if final else art_capture()
                wm0 = _load(run, state.checkpoints['wm0']) if 'wm0' in state.checkpoints else None
                if cfg.p6:
                    result = p6.review(ir, cap, inventory, brief, drivers.observation_fn, folder,
                                       phase, prior, designs, backend, Path(state.workspace), wm0,
                                       revision=state.workspace_hash, bounded=cfg.p8)
                    if final:
                        env = p6.environment(ir, plan, art_capture(), brief, wm0, drivers.observation_fn,
                                             p5_optional, _resolve_lookdev(ir), phase, revision=state.workspace_hash)
                        result['direction'].update(env.model_dump())
                        write(folder / 'direction.json', result['direction'])
                else:
                    result = p5_art.review(
                        ir, plan, cap, inventory, brief, wm0, drivers.observation_fn, folder,
                        phase, prior, p5_optional, _resolve_lookdev(ir))
                cited = {t['view'] for t in result['direction']['treatments']}
                return dict(result, revision=state.workspace_hash,
                            cameras=[c.model_dump() for c in cap.cameras if c.name in cited])

            result = receipt(key, evaluate)
            # Older P5 reports predate version binding. Never reapply an already committed edit.
            return dict(result, revision=result.get('revision', state.workspace_hash))

        def craft(prefix, report, *, final=False, reserve=0, force_rescue=False):
            direction = direction_type.model_validate(report['direction'])
            batches = p5_art.batches(direction, report['families'])
            if cfg.p8:
                ids = receipt(prefix + '-p8-selection', lambda: p8.repair_plan(batches, state.refinement_outcomes))
                by_id = {t.prototype: t for t in direction.treatments}
                batches = [[by_id[pid] for pid in group] for group in ids]
            for idx, batch in enumerate(batches):
                name = f'{prefix}-batch-{idx}'
                def attempt(label, items, sources=None, *, split_from_batch=False):
                    if label in state.checkpoints:
                        return
                    if not force_rescue:
                        if split_from_batch:
                            if sum(1 for o in state.refinement_outcomes if o.get('accepted')) >= paired_limits.max_candidate_commits:
                                return
                        elif not slots(final=final, reserve=reserve):
                            return
                    allowed = {state.prototype_refs[t.prototype]['source_ref'] for t in items}
                    cited = {t.view for t in items}
                    before = art_capture([c for c in report.get('cameras', []) if c['name'] in cited])
                    packet = p5_art.author_packet(ir, before, items)
                    if cfg.p6:
                        if cfg.p8:
                            packet['production_instruction'] = p8.DESIGN + ' Build the measured repairs within existing solid bounds and preserve all contacts. Use reusable, seed-varied components.'
                        packet['family_designs'] = [designs[t.prototype] for t in items if t.prototype in designs]
                        packet['retain_only'] = bool(sources)
                    edit(label, transact, stage='global_refine', target=prefix,
                         before=before, allowed=allowed, author=drivers.author_global_fn,
                         packet=packet, tier='code_only', seed_sources=sources,
                         split_from_batch=split_from_batch, force_rescue=force_rescue)

                attempt(name, batch)
                if name not in state.checkpoints:
                    break
                if cfg.p6 and not cfg.p8 and len(batch) > 1:
                    parent = _load(run, state.checkpoints[name])
                    for i, treatment in enumerate(batch):
                        path = state.prototype_refs[treatment.prototype]['source_ref']
                        source = parent.get('split_sources', {}).get(path)
                        if source:
                            attempt(f'{name}-split-{i}', [treatment], {path: source}, split_from_batch=True)
                if force_rescue:
                    break

        try:
            state.status, state.error = 'running', None
            save()
            backend._require_blender()
            if (
                control.allow_image
                and not cfg.qwen_mock
                and not (cfg.qwen_weights and (Path(cfg.qwen_weights) / 'model_index.json').is_file())
            ):
                raise Failure('missing_guidance', 'Qwen weights or explicit --qwen-mock required')
            if control.allow_video:
                if video_adapter is None:
                    raise Failure('missing_video_backend', 'video arm requires local video backend or --video-mock')
                if (
                    drivers.video_adapter is None
                    and not cfg.video_mock
                    and (
                        not Path(video_adapter.cfg.python_bin).is_file()
                        or not Path(video_adapter.cfg.h3_dir).is_dir()
                    )
                ):
                    raise Failure(
                        'missing_video_backend',
                        f'video arm {cfg.arm} requires local H3 backend or explicit --video-mock',
                    )
            if 'stage0_intent' in state.completed_stages:
                if read(run / 'case.json') != (cfg.case or brief) or read(run / 'intent.json') != _load(
                    run, state.checkpoints['intent']
                ):
                    raise Failure('stale_revision', 'intent or case changed')
            if state.current_stage == 'stage0_intent':
                choice = choose_backend(
                    prompt, explicit=cfg.backend, protocol_language=cfg.protocol_language
                )
                state.backend, state.backend_choice = choice.backend, choice.model_dump()
                write(run / 'stage0/backend-choice.json', state.backend_choice)
                write(run / 'case.json', cfg.case or brief)
                default = dict(
                    prompt=prompt,
                    items=[
                        dict(
                            id='prompt',
                            text=prompt,
                            kind='requirement',
                            source=dict(start=0, end=len(prompt), quote=prompt),
                        )
                    ],
                    unresolved=[],
                )
                intent = SceneIntent.model_validate(
                    drivers.intent_fn(brief) if drivers.intent_fn else default
                )
                if intent.prompt != prompt or not intent.items:
                    raise Failure('invalid_intent', 'unanchored prompt')
                write(run / 'intent.json', intent.model_dump())
                state.checkpoints['intent'] = _store(run, intent.model_dump())
                if control.use_wm0:
                    # Tier-2 Q3_WM0: requires genuine local FLUX.1-dev or explicit offline mock (never faked by code).
                    flux_cfg = FluxDevConfig(
                        weights_dir=cfg.flux_weights or '/mnt/images-ks3-hd/models/vae/FLUX_1-dev',
                        python_bin=cfg.flux_python or '/tmp/coworld-media/bin/python',
                        mock=cfg.flux_mock,
                        gpu_lock_path=str(control.gpu_lock_path),
                    )
                    wm0_adapter = FluxDevT2IAdapter(flux_cfg)
                    from .wm0_ideation import run_flux_wm0_ideation
                    if cfg.p9 and not drivers.wm0_plan_fn:
                        raise Failure('missing_driver', 'P9 requires a concept planner')
                    wm0_rcpt = run_flux_wm0_ideation(
                        p9=cfg.p9,
                        adapter=wm0_adapter, out_dir=run / 'reference/wm0-ideation',
                        brief=brief, intent=intent.model_dump(), wm0_plan_fn=drivers.wm0_plan_fn,
                    )
                    write(run / 'v531/wm0-ideation.json', wm0_rcpt)
                    state.checkpoints['wm0'] = _store(run, wm0_rcpt)
                finish('stage1_plan')

            if cfg.p9 and state.current_stage not in ('stage6_deliver', 'stage7_independent', 'done'):
                from .p9.workflow import produce
                with _make_daemon_ctx(cfg, run, allow_image=True,
                                      gpu_lock_path=control.gpu_lock_path) as daemon:
                    ir, plan, selected, cap = produce(
                        run, prompt, brief, cfg, drivers, backend, daemon, video_adapter,
                        receipt, state, finish, ledger, _load(run, state.checkpoints['intent']),
                        _load(run, state.checkpoints['wm0']), inventory_for)
                    qm = quality_map(ir, cfg, cap, {})
                    with tempfile.TemporaryDirectory(dir=run) as tmp:
                        ws = Path(tmp)/'scene'
                        shutil.copytree(selected, ws)
                        freeze(ws)
                    finish('stage6_deliver')

            if state.current_stage == 'stage1_plan':
                if cfg.shared_s3_baseline:
                    s3_obj, raw_ir_s3, raw_plan_s3, raw_style_s3 = load_and_verify_shared_s3_baseline(
                        Path(cfg.shared_s3_baseline)
                    )
                    if s3_obj.prompt != prompt:
                        raise Failure('stale_revision', 'shared S3 baseline prompt mismatch')
                    plan = ScenePlan.model_validate(raw_plan_s3)
                    ir = WorldIR.model_validate(raw_ir_s3)
                    style = StyleBible.model_validate(raw_style_s3)
                    ir.style_bible = style
                    s3_baseline_hash = s3_obj.s3_baseline_hash
                    with tempfile.TemporaryDirectory(dir=run) as tmp:
                        ws = Path(tmp) / 'scene'
                        shutil.copytree(Path(s3_obj.workspace_dir), ws)
                        freeze(ws)
                    _run_placement_preflight(ir, run / 'world/placement-preflight.json')
                    write(run / 'world/repetition.json', diagnose_repetition(ir))
                    finish('stage2_coarse')
                else:
                    def initial(count_repair=None):
                        plan_ctx = dict(
                            state.backend_choice,
                            brief=brief,
                            intent=_load(run, state.checkpoints['intent']),
                        )
                        if count_repair:
                            plan_ctx['count_repair'] = count_repair
                        if 'wm0' in state.checkpoints:
                            plan_ctx['wm0_ideation'] = _load(run, state.checkpoints['wm0'])
                        return [
                            obj.model_dump()
                            for obj in drivers.plan_fn(
                                prompt,
                                plan_ctx,
                                run,
                                ledger,
                            )
                        ]

                    raw_plan, raw_ir, style = receipt('initial', initial)
                    plan = ScenePlan.model_validate(raw_plan)
                    seed = WorldIR.model_validate(raw_ir)
                    if cfg.p3 and not any(n.needs_subdivision for n in seed.nodes):
                        mapping = inventory_for(seed)
                        gaps = requirements.plan_gaps(seed, mapping)
                        if gaps:
                            request = dict(gaps=gaps, previous_plan=raw_plan, previous_ir=raw_ir,
                                           instruction='Repair only missing counts or contact paths. Keep all valid obligations.')
                            audit = dict(gaps=gaps, accepted=False)
                            try:
                                revised = receipt('quantity-replan', lambda: initial(request))
                                new_plan = ScenePlan.model_validate(revised[0])
                                new_seed = WorldIR.model_validate(revised[1])
                                new_seed.validate_tree(new_plan)
                                updated = inventory_for(new_seed)
                                if (requirements.preserves_contract(mapping, updated)
                                        and not requirements.plan_gaps(new_seed, updated)
                                        and not ir_conflicts(new_seed, new_plan, cameras=new_seed.camera_graph)):
                                    plan, seed, style = new_plan, new_seed, revised[2]
                                    audit['accepted'] = True
                            except Failure as exc:
                                if exc.code not in ('invalid_response', 'invalid_ir'):
                                    raise
                                audit['error'] = str(exc)[:600]
                            write(run / 'inspection/count-replan.json', audit)
                    style = StyleBible.model_validate(style)
                    if style.version != 'V0' or style.anchor_ref or style.anchor_sha256:
                        raise Failure('invalid_style', 'expected unanchored V0')
                    seed.style_bible = style
                    if drivers.subdivide_call and ext_cfg.switches.dynamic_expansion:

                        def subdivide(name, stage, context, images, schema, validate):
                            if name not in state.checkpoints:
                                draft, _ = drivers.subdivide_call(
                                    name, stage, context, images, schema, validate=validate
                                )
                                state.checkpoints[name] = _store(run, draft.model_dump())
                                save()
                            draft = schema.model_validate(_load(run, state.checkpoints[name]))
                            return draft, validate(draft)

                        ir, _, _ = plan_recursively(
                            run,
                            plan,
                            brief,
                            seed,
                            subdivide,
                            max_depth=cfg.max_depth,
                            max_subdivisions=cfg.max_subdivisions,
                            cameras=seed.camera_graph,
                        )
                    else:
                        ir = seed
                        ir.validate_tree(plan)
                        backend.render_proxy(ir, plan, run, cameras=ir.camera_graph)
                    errors = ir_conflicts(ir, plan, cameras=ir.camera_graph)
                    if errors:
                        raise Failure('invalid_ir', str(errors[:12]))
                    if any(c.method == 'temporal' and c.hard for c in plan.acceptance) and not (
                        ir.motion_graph or any(len(c['points']) > 1 for c in ir.camera_graph)
                    ):
                        raise Failure(
                            'missing_temporal', 'temporal acceptance requires motion or camera path'
                        )
                    # Attach UNFROZEN S3_trial Lookdev derived from declared lighting & weather intent;
                    # S4 freeze occurs ONLY after coarse whitebox renders are verified!
                    if is_paired_arm and not (isinstance(ir.environment, dict) and ir.environment.get('lookdev')):
                        trial_ld = lookdev_from_intent(
                            style.lighting, weather=style.weather, interior=ir.interior, sun=ir.environment.get('sun')
                        )
                        ir = ir.model_copy(
                            update={
                                'environment': {
                                    **dict(ir.environment or {}),
                                    'lookdev': trial_ld.model_dump(),
                                }
                            }
                        )
                    _run_placement_preflight(ir, run / 'world/placement-preflight.json')
                    write(run / 'world/repetition.json', diagnose_repetition(ir))
                    finish('stage2_coarse')

            inventory = None
            if cfg.p3:
                inventory = inventory_for(ir)
                write(run / 'inspection/count-inventory.json', inventory.model_dump())

            if cfg.p6 and not cfg.shared_s3_baseline:
                concepts = _load(run, state.checkpoints['wm0']) if 'wm0' in state.checkpoints else None
                designs = receipt('p6-design', lambda: p6.design(ir, brief, concepts, drivers.observation_fn, bounded=cfg.p8))
                write(run / 'stage2/p6-design.json', designs)
                backend.cfg['asset_designs'] = designs

            if state.current_stage == 'stage2_coarse' and not state.workspace:
                receipt(
                    'coarse-sources',
                    lambda: (
                        drivers.coarse_hero_fn(ir, plan, 'blender', run, ledger)
                        if drivers.coarse_hero_fn
                        else {}
                    ),
                )
                _build_coarse(run, ir, plan, state, cfg, drivers, backend, receipt, freeze)
                save()
            if state.current_stage == 'stage2_coarse':
                coarse_holder: dict[str, Any] = {}
                coarse_cfg = (
                    cfg
                    if ext_cfg.switches.active_exploration and not cfg.active_views
                    else cfg.model_copy(update={'max_capture_attempts': 0})
                )
                s4_probe_cfg = cfg.model_copy(update={'max_capture_attempts': 0})
                will_tune_lookdev = bool(drivers.lookdev_fn is not None and not _resolve_lookdev(ir).frozen)
                # Avoid running an expensive full focus-camera sweep TWICE when S4 Lookdev LLM tuning is active:
                # probe overviews/shots first for S4 Lookdev inspection, then run the full focus sweep ONCE after S4 freezes.
                initial_coarse_cfg = s4_probe_cfg if will_tune_lookdev else coarse_cfg
                role_runner.run_task(
                    spec=inspector_spec,
                    task_id='stage2:coarse_inspect',
                    context={'workspace': state.workspace},
                    executor=lambda _: (
                        coarse_holder.setdefault(
                            'cap',
                            inspect_views(
                                backend, Path(state.workspace), run / 'stage2/coarse-capture', ir, initial_coarse_cfg
                            ),
                        ).model_dump()
                    ),
                )
                coarse = coarse_holder['cap']
                # P1-2: Run deterministic 0-LLM near-field foreground occlusion precheck on formal authored shots.
                if hasattr(backend, 'precheck_cameras'):
                    formal_specs = [
                        dict(c.model_dump(), formal=True)
                        for c in coarse.cameras
                        if c.track is not None or c.name.startswith('shot_')
                    ]
                    if formal_specs:
                        authored_pc = backend.precheck_cameras(
                            Path(state.workspace),
                            run / 'stage2/authored-camera-precheck',
                            ir=ir,
                            camera_specs=formal_specs,
                            width=max(256, cfg.blender_capture_size[0]),
                            height=max(192, cfg.blender_capture_size[1]),
                        )
                        write(run / 'v531/authored-camera-precheck.json', authored_pc)
                # Separate S3 neutral baseline export from S4 Lookdev freeze (P1-4):
                # Export neutral S3_trial baseline BEFORE S4 Lookdev verification & freeze so
                # forked arms inherit neutral S3 whitebox & run their own S4 Lookdev gate cleanly.
                if s3_baseline_hash is None:
                    r_tel = router.telemetry()
                    zero_wm = (
                        r_tel['total_requests'] == 0
                        and r_tel['backend_calls'] == 0
                        and 'wm0' not in state.checkpoints
                    )
                    s3_exp = export_shared_s3_baseline(
                        dest_dir=run / 's3-baseline',
                        prompt=prompt,
                        ir_dict=ir.model_dump(),
                        plan_dict=plan.model_dump(),
                        style_dict=ir.style_bible.model_dump(),
                        source_ws=Path(state.workspace),
                        workspace_hash=state.workspace_hash,
                        lookdev_hash=_resolve_lookdev(ir).lookdev_hash(),
                        case_id=(cfg.case or {}).get('case_id'),
                        zero_wm_verified=zero_wm,
                    )
                    s3_baseline_hash = s3_exp.s3_baseline_hash

                # Real S3 -> S4 Lookdev verification over rendered coarse production views BEFORE freezing S4 Lookdev.
                prev_trial = _resolve_lookdev(ir)
                prev_ld_hash = prev_trial.lookdev_hash()
                was_frozen = prev_trial.frozen
                ir, lookdev_s4, s4_ver = _run_s4_lookdev_verification(
                    ir=ir,
                    coarse=coarse,
                    run=run,
                    lookdev_fn=drivers.lookdev_fn,
                )
                rerendered_for_s4 = False
                if not lookdev_s4.frozen and lookdev_s4.lookdev_hash() != prev_ld_hash:
                    # Lookdev specialist adjusted lights/sky/exposure -> rebuild & verify overview/shot readability BEFORE freezing!
                    prev_coarse = coarse
                    with tempfile.TemporaryDirectory(dir=run) as tmp:
                        ws_retry = Path(tmp) / 'scene'
                        shutil.copytree(Path(state.workspace), ws_retry)
                        freeze(ws_retry)
                    coarse = inspect_views(
                        backend, Path(state.workspace), run / 'stage2/coarse-capture-s4-retry', ir, s4_probe_cfg
                    )
                    rerendered_for_s4 = True
                    ir, lookdev_s4, s4_ver = _run_s4_lookdev_verification(
                        ir=ir,
                        coarse=coarse,
                        run=run,
                        lookdev_fn=None,
                    )
                    if not lookdev_s4.frozen:
                        # Tuned lighting degraded readability -> safely roll back to prior readable S3 Lookdev.
                        ir = ir.model_copy(
                            update={'environment': {**dict(ir.environment or {}), 'lookdev': prev_trial.model_dump()}}
                        )
                        with tempfile.TemporaryDirectory(dir=run) as tmp:
                            ws_rb = Path(tmp) / 'scene'
                            shutil.copytree(Path(state.workspace), ws_rb)
                            freeze(ws_rb)
                        coarse = prev_coarse
                        rerendered_for_s4 = False
                        ir, lookdev_s4, s4_ver = _run_s4_lookdev_verification(
                            ir=ir,
                            coarse=coarse,
                            run=run,
                            lookdev_fn=None,
                        )
                if is_paired_arm and not lookdev_s4.frozen:
                    raise Failure(
                        'lookdev_s4_gate_failed',
                        s4_ver.get('blocked_reason') or 'unreadable S4 lookdev views',
                    )
                if not was_frozen and lookdev_s4.frozen:
                    with tempfile.TemporaryDirectory(dir=run) as tmp:
                        ws_ld = Path(tmp) / 'scene'
                        shutil.copytree(Path(state.workspace), ws_ld)
                        freeze(ws_ld)
                    needs_full_focus = will_tune_lookdev and coarse_cfg.max_capture_attempts > 0
                    if needs_full_focus or (lookdev_s4.lookdev_hash() != prev_ld_hash and not rerendered_for_s4):
                        coarse = inspect_views(
                            backend, Path(state.workspace), run / 'stage2/coarse-capture-s4', ir, coarse_cfg
                        )
                # Seed S6 material-family dual-light preview cache & S7 walkthrough dedup index under frozen S4 Lookdev.
                material_preview_map: dict[str, dict[str, str]] = {}
                if is_paired_arm and hasattr(backend, 'render_material_preview'):
                    seen_fams: dict[str, tuple[dict, str]] = {}
                    for p in ir.prototypes:
                        fam = p.parametric.material_family if p.parametric else p.category
                        if fam not in seen_fams:
                            seen_fams[fam] = (
                                dict(ir.materials.get(fam, {'family': fam})),
                                _rep_geometry_for_category(p.category),
                            )
                    mat_long_edge = min(512, max(128, max(cfg.blender_capture_size)))
                    lookdev_payload = lookdev_s4.to_blender_payload()
                    lookdev_h_s6 = lookdev_s4.lookdev_hash()
                    mat_samples = min(4, cfg.blender_capture_samples)
                    mat_jobs: list[tuple[str, dict, str, float]] = []
                    for fam, (mspec, rep_geom) in sorted(seen_fams.items()):
                        raw_uv = mspec.get('uv_scale', 1.0) if isinstance(mspec, dict) else 1.0
                        if isinstance(raw_uv, (list, tuple)) and raw_uv:
                            uv_nums = [
                                float(x)
                                for x in raw_uv
                                if not isinstance(x, bool) and isinstance(x, (int, float))
                            ]
                            safe_uv = (sum(uv_nums) / len(uv_nums)) if uv_nums else 1.0
                        else:
                            try:
                                safe_uv = float(raw_uv) if not isinstance(raw_uv, bool) and raw_uv is not None else 1.0
                            except (TypeError, ValueError):
                                safe_uv = 1.0
                        if not (safe_uv > 0.0 and safe_uv < 1e6):
                            safe_uv = 1.0
                        mat_jobs.append((fam, mspec, rep_geom, safe_uv))

                    def _render_mat_job(job: tuple[str, dict, str, float]) -> tuple[str, dict[str, str]]:
                        fam, mspec, rep_geom, safe_uv = job
                        entry_p, _ = mat_preview_cache.get_or_render(
                            family_id=fam,
                            material_hash=digest(canonical(mspec))[:16],
                            uv_scale=safe_uv,
                            rep_geometry_hash=rep_geom,
                            lookdev_hash=lookdev_h_s6,
                            long_edge_px=mat_long_edge,
                            render_fn=lambda dest, ms=mspec: (
                                lambda r: (r['primary_rgb'], r['secondary_rgb'])
                            )(
                                backend.render_material_preview(
                                    dest,
                                    material_spec=ms,
                                    lookdev=lookdev_payload,
                                    long_edge_px=mat_long_edge,
                                    samples=mat_samples,
                                )
                            ),
                        )
                        return fam, {
                            'primary_rgb': entry_p.primary_rgb,
                            'secondary_rgb': entry_p.secondary_rgb,
                            'rep_geometry': rep_geom,
                        }

                    max_mat_workers = worker_limit(backend, state.workspace)
                    mat_workers = min(len(mat_jobs), max_mat_workers)
                    if mat_workers > 1:
                        with ThreadPoolExecutor(max_workers=mat_workers) as pool:
                            rendered_mats = list(pool.map(_render_mat_job, mat_jobs))
                    else:
                        rendered_mats = [_render_mat_job(job) for job in mat_jobs]
                    for fam, m_entry in rendered_mats:
                        material_preview_map[fam] = m_entry
                    write(run / 'v531/material-preview-map.json', material_preview_map)
                w_reqs = [
                    WalkthroughRequest(
                        camera_key=c.name,
                        frame=c.frame,
                        position=list(c.position),
                        target=list(c.target),
                        fov=c.fov,
                        track=c.track,
                        requester='stage2_coarse',
                    )
                    for c in coarse.cameras
                    if c.name in coarse.rgb_paths
                ]
                if w_reqs:
                    walkthrough_dedup.resolve_batch(
                        scene_version_hash=state.workspace_hash,
                        lookdev_hash=lookdev_s4.lookdev_hash(),
                        requests=w_reqs,
                        render_batch_fn=lambda batch, _out: {
                            req.camera_key: coarse.rgb_paths[req.camera_key] for req in batch
                        },
                    )
                write(
                    run / 'v531/preview-and-walkthrough.json',
                    {
                        'lookdev_hash': lookdev_s4.lookdev_hash(),
                        'material_preview_cache': mat_preview_cache.telemetry(),
                        'walkthrough_dedup': walkthrough_dedup.telemetry(),
                    },
                )
                keep_cap('coarse', coarse)
                finish('stage3_anchor')

            needs_guidance = state.current_stage in ('stage3_anchor', 'stage4_hero', 'stage5_region')
            with (
                _make_daemon_ctx(
                    cfg,
                    run,
                    allow_image=control.allow_image,
                    gpu_lock_path=control.gpu_lock_path,
                )
                if needs_guidance
                else nullcontext(None)
            ) as daemon:
                mat_preview_map_path = run / 'v531/material-preview-map.json'
                material_preview_map = read(mat_preview_map_path) if mat_preview_map_path.is_file() else {}

                def _proto_material_previews(pid: str) -> dict | None:
                    proto = ir.prototype_map().get(pid)
                    if not proto:
                        return None
                    fam = proto.parametric.material_family if proto.parametric else proto.category
                    return {fam: material_preview_map[fam]} if fam in material_preview_map else None

                def _region_material_previews(rid: str) -> dict | None:
                    out_m = {}
                    for n in ir.nodes:
                        if n.region != rid or not n.prototype_id:
                            continue
                        p = ir.prototype_map().get(n.prototype_id)
                        if not p:
                            continue
                        fam = p.parametric.material_family if p.parametric else p.category
                        if fam in material_preview_map:
                            out_m[fam] = material_preview_map[fam]
                    return out_m or None

                def _make_routed_image_executor(
                    *,
                    dest_dir: Path,
                    scope: str,
                    target_id: str,
                    source_image: str,
                    source_mask: str | None,
                    visible_context: str,
                    refinement_focus: str,
                    seed: int,
                    purpose: str = 'WM1',
                    target_node_id: str | None = None,
                    target_region: str | None = None,
                    issues: list[str] | None = None,
                    existing_views: dict[str, str] | None = None,
                ):
                    def _exec(req: ReferenceRequest) -> dict[str, Any]:
                        if daemon is None:
                            raise Failure('missing_guidance', 'image daemon not initialized')
                        # P0-1: Always inject active diagnostic question, unknowns, and defects into generation focus,
                        # and isolate output dir & seed per request so active queries never collide with scheduled cache!
                        focus_parts = [refinement_focus.strip()]
                        eff_issues = list(issues or [])
                        if req.trigger_kind == 'active' or req.concrete_defect:
                            if req.question:
                                focus_parts.append(f'Active query: {req.question.strip()}')
                            if req.unknown:
                                focus_parts.append(f'Target unknowns/defects: {", ".join(req.unknown)}')
                                eff_issues.extend(u for u in req.unknown if u not in eff_issues)
                            if req.concrete_defect:
                                focus_parts.append(f'Concrete defect to resolve: {req.concrete_defect.strip()}')
                                if req.concrete_defect not in eff_issues:
                                    eff_issues.append(req.concrete_defect)
                        effective_focus = ' '.join(p for p in focus_parts if p)
                        req_dest = dest_dir / req.request_id if req.trigger_kind == 'active' else dest_dir
                        req_seed = seed + (17 if req.trigger_kind == 'active' else 0)
                        eff_src_img = source_image
                        eff_src_mask = source_mask
                        if drivers.plan_image_camera_fn is not None:
                            real_qwen = not bool(getattr(daemon, 'mock', False))
                            ctx_views = dict(existing_views or {})
                            if source_image and 'default_view' not in ctx_views:
                                ctx_views.setdefault('default_view', source_image)
                            planned_rgb, planned_mask, _cam_rcpt = plan_and_render_image_camera(
                                backend=backend,
                                ws=Path(state.workspace),
                                ir=ir,
                                out_dir=req_dest,
                                purpose=req.purpose or purpose,
                                prompt_text=effective_focus,
                                target_node_id=target_node_id,
                                target_region=target_region,
                                issues=eff_issues,
                                existing_views=ctx_views,
                                plan=plan,
                                width=896 if real_qwen else 256,
                                height=512 if real_qwen else 192,
                                samples=12 if real_qwen else 4,
                                denoise=real_qwen,
                                plan_fn=drivers.plan_image_camera_fn,
                                review_fn=drivers.review_image_camera_fn,
                                enable_visual_review=True,
                            )
                            if planned_rgb:
                                eff_src_img = planned_rgb
                                eff_src_mask = planned_mask
                            if isinstance(_cam_rcpt, dict) and (_cam_rcpt.get('render_prompt') or '').strip():
                                effective_focus = str(_cam_rcpt['render_prompt']).strip()
                        p5_kwargs: dict[str, Any] = {}
                        if cfg.p5:
                            ref_mode = p5_refs.choose_reference_mode(
                                scope=scope,
                                target_id=target_id,
                                families=p5_families,
                                issues=eff_issues,
                                placeholder_targets=p5_placeholders,
                            )
                            p5_kwargs['reference_mode'] = ref_mode
                            if drivers.observation_fn is not None:
                                from .wm0_ideation import wm0_shot_entries
                                wm0_raw = _load(run, state.checkpoints['wm0']) if 'wm0' in state.checkpoints else None
                                wm0_paths = [s['path'] for s in wm0_shot_entries(wm0_raw)[:1]]
                                wm0_first = wm0_paths[0] if wm0_paths else None

                                def _p5_audit_cb(src_path, edited_path, mode_arg, attempt_dir, _wm0=wm0_first):
                                    return p5_refs.audit_reference(
                                        src_path,
                                        edited_path,
                                        mode='appearance' if mode_arg == 'palette' else mode_arg,
                                        scope=scope,
                                        target_id=target_id,
                                        brief=brief,
                                        call=drivers.observation_fn,
                                        out_dir=attempt_dir,
                                        wm0_path=_wm0,
                                        palette_only=mode_arg == 'palette',
                                    )

                                p5_kwargs['p5_audit_fn'] = _p5_audit_cb
                                if scope == 'global_anchor' and exp_policy.group == 'E3':
                                    def review_anchor(source, target, audit):
                                        return p5_refs.review_anchor_details(
                                            source, target, audit, call=drivers.observation_fn, brief=brief, relative=cfg.p8 and purpose == 'WM1')
                                    p5_kwargs['review_anchor_fn'] = review_anchor
                                    p5_kwargs['recover_palette'] = cfg.p8 and purpose == 'WM1'
                        g = run_visual_guidance(
                            daemon,
                            dest_dir=req_dest,
                            scope=scope,
                            target_id=target_id,
                            source_image=eff_src_img,
                            source_mask=eff_src_mask,
                            style_bible=ir.style_bible,
                            style_fallback=ir.style,
                            visible_context=visible_context,
                            refinement_focus=effective_focus,
                            steps=cfg.qwen_steps,
                            seed=req_seed,
                            max_repairs=(
                                min(2, cfg.max_failed_repairs)
                                if (cfg.p8 and scope == 'global_anchor')
                                else (1 if cfg.p8 else cfg.max_failed_repairs)
                            ),
                            lookdev_frozen=_resolve_lookdev(ir).frozen,
                            **p5_kwargs,
                        )
                        cache_hit = bool(g.generation_metrics.get('cache_hit', False))
                        internal_retries = int(g.generation_metrics.get('internal_retries', 0))
                        backend_execs = int(
                            g.generation_metrics.get('backend_executions', 0 if cache_hit else 1)
                        )
                        attempt_dirs = list(g.generation_metrics.get('attempt_dirs') or [g.bundle_dir])
                        if g.bundle_dir not in attempt_dirs:
                            attempt_dirs.append(g.bundle_dir)
                        bname = 'qwen_image_edit_mock' if daemon.mock else 'qwen_image_edit'
                        return {
                            'backend_name': bname,
                            'backend_called': backend_execs > 0,
                            'backend_succeeded': backend_execs > 0,
                            'backend_retries': internal_retries,
                            'backend_executions': backend_execs,
                            'sent': ['rgb', 'prompt'],
                            'accepted': ['rgb', 'prompt'],
                            'consumption_verified': ['rgb', 'prompt'],
                            'outcome': ('reused' if (cache_hit and backend_execs == 0) else 'adopted')
                            if g.admitted
                            else 'rejected',
                            'artifact_hashes': {
                                str(f): filehash(f) for f in (Path(g.bundle_dir) / 'target.png',
                                                             Path(g.bundle_dir) / 'guidance-result.json')
                            },
                            'artifact_paths': attempt_dirs,
                            'admission_attempts': g.generation_metrics.get('admission_attempts', []),
                            'reason': ' | '.join(g.admission.reasons) or g.tier,
                            'external_api_used': False,
                        }

                    return _exec

                def _make_routed_video_executor(
                    *,
                    dest_dir: Path,
                    source_image: str,
                    prompt_text: str,
                    first_frame: Path | None,
                    target_node_id: str | None = None,
                    target_region: str | None = None,
                    purpose: str = 'WM1',
                    issues: list[str] | None = None,
                    existing_views: dict[str, str] | None = None,
                ):
                    def _exec(req: ReferenceRequest) -> dict[str, Any]:
                        if video_adapter is None:
                            raise Failure('missing_video_backend', 'video adapter not configured')
                        # Release Qwen daemon & shared GPU lock before starting single-GPU video generation.
                        if daemon is not None:
                            daemon.close()
                        req_dest = dest_dir / req.request_id if req.trigger_kind == 'active' else dest_dir
                        # P0-2: Render sequential Blender trajectory frames and encode a real ffprobe-verified H.264 MP4!
                        real_solar = (isinstance(video_adapter, SingleGPUVideoAdapter)
                                      and video_adapter.cfg.backend == 'solar_single_gpu'
                                      and not video_adapter.cfg.mock)
                        if real_solar and exp_policy.group == 'E3' and first_frame is None:
                            raise Failure('missing_guidance', 'E3 requires an admitted first-frame anchor')
                        use_ff = None if exp_policy.group == 'E2' else first_frame
                        if cfg.p5 and (str(use_ff) if use_ff else None) != req.first_frame_ref:
                            raise Failure('stale_revision', 'video first frame does not match its request')
                        locked_start_cam = None
                        if use_ff is not None:
                            for cand in (
                                Path(use_ff).parent / 'image-camera-plan.json',
                                Path(use_ff).parent.with_name(Path(use_ff).parent.name.rsplit('-repair-', 1)[0])
                                / 'image-camera-plan.json',
                                Path(use_ff).parent.parent / 'image-camera-plan.json',
                            ):
                                if cand.is_file():
                                    cam_meta = read(cand)
                                    if isinstance(cam_meta.get('camera'), dict):
                                        locked_start_cam = cam_meta['camera']
                                        break
                        eff_issues = list(issues or [])
                        if req.unknown:
                            eff_issues.extend(u for u in req.unknown if u not in eff_issues)
                        if req.concrete_defect and req.concrete_defect not in eff_issues:
                            eff_issues.append(req.concrete_defect)
                        ctx_views = dict(existing_views or {})
                        if source_image and 'default_view' not in ctx_views:
                            ctx_views.setdefault('default_view', source_image)
                        mp4_path, structure_frames, vid_meta = _render_and_encode_structure_video(
                            backend=backend,
                            ws=Path(state.workspace),
                            ir=ir,
                            out_dir=req_dest,
                            target_node_id=target_node_id,
                            target_region=target_region,
                            purpose=req.purpose or purpose,
                            prompt_text=prompt_text,
                            issues=eff_issues,
                            existing_views=ctx_views,
                            locked_start_camera=locked_start_cam,
                            plan=plan,
                            plan_fn=drivers.plan_video_trajectory_fn,
                            review_fn=drivers.review_video_trajectory_fn,
                            num_frames=158 if real_solar else 4,
                            fps=24 if real_solar else 8,
                            width=672 if real_solar else None,
                            height=384 if real_solar else None,
                            samples=4 if real_solar else None,
                            denoise=real_solar,
                            crf=16,
                        )
                        effective_prompt = (
                            (vid_meta.get('render_prompt') or '').strip()
                            or build_positive_render_prompt(
                                ir,
                                purpose=req.purpose or purpose,
                                scene_prompt=prompt_text,
                                target_node_id=target_node_id,
                                target_region=target_region,
                                modality='video',
                            )
                        )
                        vrcpt = video_adapter.generate(
                            structure_video=mp4_path,
                            prompt=effective_prompt,
                            out_dir=req_dest / 'video',
                            first_frame=use_ff,
                            exported_conditions=list(req.exported_conditions or ['structure_video', 'prompt']),
                        )
                        # Custom adapters also have to demonstrate decoded output, independently of their preview.
                        gen_keyframes = decode_video_keyframes(
                            vrcpt.output_video, req_dest / 'video/verified-frames', max_frames=4,
                        )
                        if not gen_keyframes:
                            raise Failure('video_decode_failed', f'no decoded output for {req.request_id}')
                        gen_preview = gen_keyframes[0]
                        vrcpt_enriched = vrcpt.model_copy(
                            update={
                                'keyframe_paths': gen_keyframes,
                                'preview_frame_png': gen_preview,
                                'structure_frame_paths': structure_frames,
                                'structure_video_meta': vid_meta,
                            }
                        )
                        write(req_dest / 'video/video-receipt.json', vrcpt_enriched.model_dump())
                        artifact_files = [vrcpt.output_video, str(req_dest / 'video/video-receipt.json'), *gen_keyframes]
                        return {
                            'backend_name': vrcpt_enriched.backend_name,
                            'artifact_hashes': {f: filehash(f) for f in artifact_files},
                            'backend_called': True,
                            'backend_succeeded': True,
                            'sent': list(vrcpt_enriched.sent),
                            'accepted': list(vrcpt_enriched.accepted),
                            'consumption_verified': list(vrcpt_enriched.consumption_verified),
                            'outcome': 'adopted',
                            'artifact_paths': [vrcpt_enriched.output_video, str(mp4_path)]
                            + ([vrcpt_enriched.preview_frame_png] if vrcpt_enriched.preview_frame_png else []),
                            'used_first_frame': vrcpt_enriched.used_first_frame,
                            'external_api_used': vrcpt_enriched.external_api_used,
                        }

                    return _exec

                def _call_active_query_fn(
                    *,
                    target_id: str,
                    stage: str,
                    readiness: PhaseReadiness,
                    image_executor,
                    video_executor,
                    source_image_ref: str | None,
                    issues: list[str],
                    score: float | None,
                    first_frame_ref: str | None,
                    instance_id: str,
                ):
                    if drivers.active_query_fn is None:
                        return None
                    used_img = sum(1 for r in router.receipts if r.backend_called and r.requested_modality == 'image')
                    used_vid = sum(1 for r in router.receipts if r.backend_called and r.requested_modality == 'video')
                    rem_img = (
                        max(0, router.max_image_requests - used_img)
                        if router.max_image_requests is not None
                        else None
                    )
                    rem_vid = (
                        max(0, router.max_video_requests - used_vid)
                        if router.max_video_requests is not None
                        else None
                    )
                    if cfg.p4 == 'D' and video_executor is None:
                        rem_vid = 0
                    wm1_summary: dict[str, Any] = {'wm1_video_used': False, 'wm1_image_used': False}
                    wm1_vid_plan = run / 'reference/global-anchor-video/trajectory-plan.json'
                    if wm1_vid_plan.is_file():
                        vp = read(wm1_vid_plan)
                        sp = vp.get('spec') or {}
                        wm1_summary['wm1_video_used'] = True
                        wm1_summary['wm1_video_mode'] = sp.get('mode')
                        wm1_summary['wm1_video_rationale'] = sp.get('rationale')
                        wm1_summary['wm1_video_attach_node'] = sp.get('attach_node_id')
                        wm1_summary['wm1_video_target_node'] = sp.get('target_node_id')
                    wm1_img_plan = run / 'reference/global-anchor/image-camera-plan.json'
                    if wm1_img_plan.is_file():
                        ip = read(wm1_img_plan)
                        sp = ip.get('spec') or {}
                        wm1_summary['wm1_image_used'] = True
                        wm1_summary['wm1_image_rationale'] = sp.get('rationale')
                    q_entry = qm.entries.get(target_id) if qm else None
                    if q_entry is not None:
                        wm1_summary['target_evidence_coverage'] = round(float(q_entry.evidence_coverage), 4)
                        wm1_summary['target_view_count'] = int(q_entry.view_count)
                        wm1_summary['target_failed_repairs'] = int(q_entry.failed_repairs)

                    if cfg.p4 == 'D':
                        wm1_summary.update(
                            wm0_available='wm0' in state.checkpoints,
                            existing_references=[
                                dict(modality=r.requested_modality, outcome=r.outcome)
                                for r in router.receipts if r.world_revision == state.workspace_hash
                                and r.allowed and r.outcome in ('adopted', 'partially_adopted', 'reused')
                            ][-4:],
                            decision_rule='Use current evidence first. Only request video for a specific unresolved multi-view or temporal question.')
                    all_kwargs = dict(
                        ir=ir,
                        target_id=target_id,
                        stage=stage,
                        router=router,
                        readiness=readiness,
                        daemon=daemon if control.allow_image else None,
                        video_adapter=video_adapter if control.allow_video else None,
                        image_executor=image_executor if control.allow_image else None,
                        video_executor=video_executor if control.allow_video else None,
                        lookdev_hash=_resolve_lookdev(ir).lookdev_hash(),
                        source_image_ref=source_image_ref,
                        issues=issues,
                        score=score,
                        target_score=cfg.target_score,
                        wm1_coverage_summary=wm1_summary,
                        remaining_image_budget=rem_img,
                        remaining_video_budget=rem_vid,
                    )
                    if cfg.p5:
                        all_kwargs.update(first_frame_ref=first_frame_ref, instance_id=instance_id)
                    sig = py_inspect.signature(drivers.active_query_fn)
                    if any(p.kind == py_inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
                        return drivers.active_query_fn(**all_kwargs)
                    filtered = {k: v for k, v in all_kwargs.items() if k in sig.parameters}
                    return drivers.active_query_fn(**filtered)

                if state.current_stage == 'stage3_anchor':
                    coarse = checked_cap('coarse')
                    if cfg.p5:
                        if not drivers.observation_fn or not drivers.author_global_fn:
                            raise Failure('missing_driver', 'P5 requires visual review and asset authoring')
                        if 'coarse-original' not in state.checkpoints:
                            orig_ws = run / 'stage2/coarse-original'
                            if not orig_ws.exists():
                                shutil.copytree(Path(state.workspace), orig_ws)
                            keep_cap('coarse-original', coarse)
                            save()

                        def qualify():
                            report = p5_overview.qualify_overview_cameras(
                                ir=ir, plan=plan, backend=backend, ws=Path(state.workspace),
                                out_dir=run / 'stage3/p5-overview', brief=brief,
                                call=drivers.observation_fn, max_rounds=1 if cfg.p8 else 3,
                            )[2]
                            if not report['qualified'] and not cfg.p8:
                                raise Failure('invalid_inspection', 'P5 overview cameras failed review')
                            return report

                        if 'p5-overview-cameras' in state.checkpoints:
                            old_report = _load(run, state.checkpoints['p5-overview-cameras'])
                            if not old_report.get('qualified') and not cfg.p8:
                                del state.checkpoints['p5-overview-cameras']
                        ov_report = receipt('p5-overview-cameras', qualify)
                        if not ov_report.get('qualified') and not cfg.p8:
                            raise Failure('invalid_inspection', 'unqualified overview checkpoint')
                        p5_overviews = [CameraSpec.model_validate(c) for c in ov_report['cameras']]
                        if 'p5-art-ready' not in state.checkpoints and 'anchor' in state.checkpoints:
                            # A pre-upgrade anchor is immutable. Do not edit its inputs on replay.
                            keep_cap('p5-art-ready', art_capture())
                            save()
                        if 'p5-art-ready' not in state.checkpoints:
                            if cfg.p6:
                                def environment_pass():
                                    wm0 = _load(run, state.checkpoints['wm0']) if 'wm0' in state.checkpoints else None
                                    return p6.environment(ir, plan, art_capture(), brief, wm0, drivers.observation_fn,
                                                          p5_optional, _resolve_lookdev(ir), 'pre_anchor',
                                                          revision=state.workspace_hash).model_dump()
                                env = p6.Environment.model_validate(receipt('p6-environment', environment_pass))
                                write(run / 'stage3/p6-environment.json', env.model_dump())
                                if env.layout:
                                    run_p5_scene_proposal('p6-layout', layout=env.layout)
                                if env.lighting and not env.lighting.keep_current:
                                    run_p5_scene_proposal('p6-lighting', lighting=env.lighting)
                            pre = direct('p5-pre-anchor', 'pre_anchor', None)
                            pre_dir = direction_type.model_validate(pre['direction'])
                            # Budget grows with measured work, bounded by downstream reserves.
                            craft('p5-pre', pre, reserve=1)
                            if pre_dir.layout is not None:
                                run_p5_scene_proposal('p5-pre-layout', layout=pre_dir.layout)
                            if pre_dir.lighting and not pre_dir.lighting.keep_current:
                                run_p5_scene_proposal('p5-pre-lighting', lighting=pre_dir.lighting)
                            if (pre_dir.treatments or pre_dir.layout or pre_dir.lighting) and (
                                not cfg.p8 or state.workspace_hash != pre['revision']
                            ):
                                pre = direct('p5-pre-check', 'pre_check', pre['direction'])
                                check_dir = direction_type.model_validate(pre['direction'])
                                if p5_art.critical(check_dir, pre['families']) and (
                                    slots() or 'p5-rebuild-batch-0' in state.checkpoints
                                ):
                                    craft('p5-rebuild', pre)
                                    if not cfg.p8 or state.workspace_hash != pre['revision']:
                                        pre = direct('p5-pre-recheck', 'pre_recheck', pre['direction'])
                            check_dir = direction_type.model_validate(pre['direction'])
                            remaining = p5_art.critical(check_dir, pre['families'])
                            # Explicit recovery gets another budgeted attempt. A resume
                            # after a crash in the middle of the attempt replays its keys.
                            if remaining and resume and 'p5-needs-rebuild' in state.checkpoints:
                                craft('p5-resume', pre)
                                pre = direct('p5-resume-check', 'pre_recheck', pre['direction'])
                                check_dir = direction_type.model_validate(pre['direction'])
                                remaining = p5_art.critical(check_dir, pre['families'])
                            if remaining and not cfg.p8:
                                state.checkpoints['p5-needs-rebuild'] = _store(run, remaining)
                                save()
                                raise Failure('p5_unresolved_placeholder', ', '.join(remaining))
                            p5_families.clear()
                            p5_families.update(pre['families'])
                            p5_placeholders.clear()
                            p5_placeholders.update(t.prototype for t in check_dir.treatments if t.placeholder)
                            state.checkpoints['p5-families'] = _store(run, p5_families)
                            state.checkpoints['p5-placeholders'] = _store(run, sorted(p5_placeholders))
                            keep_cap('p5-art-ready', art_capture())
                            save()
                        coarse = checked_cap('p5-art-ready')
                    main = coarse.cameras[0].name
                    run_wm1 = (
                        control.use_wm1 and exp_policy.query_policy in ('scheduled', 'hybrid')
                        if is_paired_arm
                        else bool(daemon and flags.use_global_anchor)
                    )
                    if run_wm1:
                        wm1_modality = 'image' if control.allow_image else ('video' if control.allow_video else None)
                        anchor: GuidanceResult | None = None
                        wm1_vid_ref: dict | None = None
                        if is_paired_arm and wm1_modality is not None:
                            def _prior_wm1_receipt(req_id: str, expected_modality: str):
                                # On crash-resume after lock_style() advances state.workspace_hash,
                                # already-adopted WM1 receipts from the pre-lock S4 hash remain the
                                # immutable stage3_anchor references and must not be re-executed.
                                return next(
                                    (
                                        r
                                        for r in router.receipts
                                        if r.request_id == req_id
                                        and r.purpose == 'WM1'
                                        and r.requested_modality == expected_modality
                                        and r.allowed
                                        and r.outcome in ('adopted', 'partially_adopted', 'reused')
                                    ),
                                    None,
                                )

                            wm1_rcpt = _prior_wm1_receipt('rq-wm1-global', wm1_modality)
                            if wm1_rcpt is None:
                                wm1_req = ReferenceRequest(
                                    request_id='rq-wm1-global',
                                    task='scene_global',
                                    world_revision=state.workspace_hash,
                                    source_scene='committed',
                                    stage='S4',
                                    purpose='WM1',
                                    trigger_kind='scheduled',
                                    scheduled_slot_id='sched_wm1_global',
                                    question=f'Establish global architectural & lighting style anchor for: {prompt[:160]}',
                                    known=['coarse_whitebox', 's3_clearances'],
                                    unknown=['facade_detail_language', 'material_harmony'],
                                    already_checked=[main],
                                    requested_modality=wm1_modality,
                                    requested_views=[main],
                                    preserve=['world_bounds', 'clearances', 'motion_corridors'],
                                    decision_if_useful='Lock StyleBible V1 and guide S5/S6 refinement',
                                    fallback='Proceed with StyleBible V0 code-only design',
                                    source_image_ref=coarse.rgb_paths[main] if wm1_modality == 'image' else None,
                                    structure_video_ref=coarse.rgb_paths[main] if wm1_modality == 'video' else None,
                                    first_frame_ref=None,
                                    exported_conditions=['rgb', 'instance_mask']
                                    if wm1_modality == 'image'
                                    else ['structure_video', 'prompt'],
                                )
                                wm1_rcpt = router.request_design_reference(
                                    wm1_req,
                                    readiness=PhaseReadiness(
                                        current_world_revision=state.workspace_hash,
                                        coarse_whitebox_passed=True,
                                        structural_proxy_passed=False,
                                        lookdev_frozen=_resolve_lookdev(ir).frozen,
                                    ),
                                    image_executor=_make_routed_image_executor(
                                        dest_dir=run / 'reference/global-anchor',
                                        scope='global_anchor',
                                        target_id='scene_global',
                                        source_image=coarse.rgb_paths[main],
                                        source_mask=coarse.mask_paths[main],
                                        visible_context='Full scene',
                                        refinement_focus=prompt,
                                        seed=0,
                                        purpose='WM1',
                                        existing_views=dict(coarse.rgb_paths),
                                    )
                                    if control.allow_image
                                    else None,
                                    video_executor=_make_routed_video_executor(
                                        dest_dir=run / 'reference/global-anchor-video',
                                        source_image=coarse.rgb_paths[main],
                                        prompt_text=prompt,
                                        first_frame=None,
                                        purpose='WM1',
                                        existing_views=dict(coarse.rgb_paths),
                                    )
                                    if control.allow_video
                                    else None,
                                )
                            anchor, wm1_vid_ref = _selected_reference(wm1_rcpt)
                            if anchor is not None:
                                state.checkpoints['anchor'] = _store(run, anchor.model_dump())

                            # P0-2: E3 explicit Image + Video joint conditioning at WM1 (anchor.png -> first_frame_ref!).
                            if control.allow_image and control.allow_video and exp_policy.group == 'E3':
                                wm1_vid_rcpt = _prior_wm1_receipt('rq-wm1-global-video', 'video')
                                if wm1_vid_rcpt is None:
                                    anchor_png = (
                                        str(Path(anchor.bundle_dir) / 'target.png')
                                        if (anchor is not None and anchor.admitted)
                                        else None
                                    )
                                    if (not cfg.p8 and not anchor_png and isinstance(video_adapter, SingleGPUVideoAdapter)
                                            and video_adapter.cfg.backend == 'solar_single_gpu'
                                            and not video_adapter.cfg.mock):
                                        raise Failure(
                                            'missing_guidance',
                                            'E3 requires an admitted first-frame anchor. '
                                            f'Image decision: {wm1_rcpt.outcome}, {wm1_rcpt.reason[:350]}. '
                                            'See reference/global-anchor and anchor-detail-review.json if present.',
                                        )
                                    wm1_vid_req = ReferenceRequest(
                                        request_id='rq-wm1-global-video',
                                        task='scene_global',
                                        world_revision=state.workspace_hash,
                                        source_scene='committed',
                                        stage='S4',
                                        purpose='WM1',
                                        trigger_kind='scheduled',
                                        scheduled_slot_id='sched_wm1_global_video',
                                        question=f'Synthesize multi-view structural motion reference anchored to style image for: {prompt[:140]}',
                                        known=['coarse_whitebox', 's3_clearances', 'wm1_style_anchor'],
                                        unknown=['cross_view_consistency', 'camera_motion_parallax'],
                                        already_checked=[main],
                                        requested_modality='video',
                                        requested_views=[main],
                                        preserve=['world_bounds', 'clearances', 'motion_corridors'],
                                        decision_if_useful='Guide multi-view facade & lighting consistency across S5/S6',
                                        fallback='Proceed with image anchor alone',
                                        structure_video_ref=coarse.rgb_paths[main],
                                        first_frame_ref=anchor_png,
                                        exported_conditions=['structure_video', 'prompt']
                                        + (['first_frame'] if anchor_png else []),
                                    )
                                    wm1_vid_rcpt = router.request_design_reference(
                                        wm1_vid_req,
                                        readiness=PhaseReadiness(
                                            current_world_revision=state.workspace_hash,
                                            coarse_whitebox_passed=True,
                                            structural_proxy_passed=False,
                                            lookdev_frozen=_resolve_lookdev(ir).frozen,
                                        ),
                                        video_executor=_make_routed_video_executor(
                                            dest_dir=run / 'reference/global-anchor-video',
                                            source_image=coarse.rgb_paths[main],
                                            prompt_text=prompt,
                                            first_frame=Path(anchor_png) if anchor_png else None,
                                            purpose='WM1',
                                            existing_views=dict(coarse.rgb_paths),
                                        ),
                                    )
                                _, wm1_vid_ref = _selected_reference(wm1_vid_rcpt)
                        elif not is_paired_arm and daemon is not None:
                            def _run_legacy_wm1():
                                return run_visual_guidance(
                                    daemon,
                                    dest_dir=run / 'reference/global-anchor',
                                    scope='global_anchor',
                                    target_id='scene_global',
                                    source_image=coarse.rgb_paths[main],
                                    source_mask=coarse.mask_paths[main],
                                    style_bible=ir.style_bible,
                                    style_fallback=ir.style,
                                    visible_context='Full scene',
                                    refinement_focus=prompt,
                                    steps=cfg.qwen_steps,
                                    seed=0,
                                    max_repairs=cfg.max_failed_repairs,
                                ).model_dump()

                            anchor = GuidanceResult.model_validate(receipt('anchor', _run_legacy_wm1))

                        if anchor is not None:
                            state.anchor_result = anchor.model_dump()
                            if anchor.admitted and not ir.style_bible.locked:
                                ir.style_bible = lock_style(ir.style_bible, anchor)
                                with tempfile.TemporaryDirectory(dir=run) as tmp:
                                    ws = Path(tmp) / 'scene'
                                    shutil.copytree(state.workspace, ws)
                                    freeze(ws)
                                guide = drivers.world_model_guide or NullWorldModelGuide()
                                result = guide.explore_views(
                                    Path(ir.style_bible.anchor_ref),
                                    [],
                                    ir.style_bible,
                                    run / 'guidance/world-model',
                                )
                                write(run / 'guidance/world-model-status.json', result.model_dump())
                                save()
                        if (
                            ((anchor is not None and anchor.admitted) or wm1_vid_ref is not None)
                            and drivers.author_global_fn
                            and ext_cfg.switches.art_director
                        ):
                            if 'global-before' not in state.checkpoints:
                                coarse = backend.capture_views_and_masks(
                                    Path(state.workspace),
                                    run / 'stage3/global-before',
                                    ir=ir,
                                    **(
                                        {'cameras': p4_views.regression(ir, overviews=p5_overviews)}
                                        if cfg.active_views
                                        else {}
                                    ),
                                    interior=ir.interior,
                                )
                                keep_cap('global-before', coarse)
                                save()
                            else:
                                coarse = checked_cap('global-before')
                            global_packet: dict[str, Any] = dict(
                                real_views=coarse.rgb_paths,
                                style_bible=ir.style_bible.model_dump(),
                                qwen_reference=(
                                    dict(
                                        target_image=ir.style_bible.anchor_ref,
                                        admission_tier=anchor.tier,
                                        whitebox_has_priority=True,
                                        allowed_uses=anchor.admission.allowed_uses,
                                    )
                                    if (anchor is not None and anchor.admitted)
                                    else None
                                ),
                                video_reference=wm1_vid_ref,
                            )
                            global_tier = (
                                anchor.tier
                                if (anchor is not None and anchor.admitted)
                                else ('Video' if wm1_vid_ref is not None else 'code_only')
                            )
                            edit(
                                'global',
                                transact,
                                stage='global_refine',
                                target='global',
                                before=coarse,
                                allowed={
                                    v['source_ref']
                                    for pid, v in state.prototype_refs.items()
                                    if all(n.editable for n in ir.nodes if n.prototype_id == pid)
                                },
                                author=drivers.author_global_fn,
                                packet=global_packet,
                                tier=global_tier,
                            )
                            if 'global' not in state.checkpoints or not _load(run, state.checkpoints['global'])['outcome']['accepted']:
                                coarse = checked_cap('p5-art-ready' if cfg.p5 else 'coarse')
                            elif cfg.active_views:
                                pass  # Initial review captures the committed revision below.
                            elif 'global-after' in state.checkpoints:
                                coarse = checked_cap('global-after')
                            else:
                                coarse = inspect_views(
                                    backend, Path(state.workspace), run / 'stage3/views', ir, cfg
                                )
                                keep_cap('global-after', coarse)
                                save()
                    if (cfg.p4 == 'D' and drivers.observation_fn and 'camera-polish' not in state.checkpoints
                            and (not cfg.p5 or slots())
                            and any(len(t['points']) >= 3 for t in ir.camera_graph)):
                        from .p4_camera import refine as refine_camera
                        parent = state.workspace_hash

                        def promote_camera(trial, proposal):
                            nonlocal ir
                            ir = proposal
                            freeze(trial)

                        trials = refine_camera(
                            ir, backend, Path(state.workspace), run/'optimization/camera-polish', brief,
                            drivers.observation_fn, judge,
                            min(p8.NO_GAIN_LIMIT - p8.losses(state.refinement_outcomes) if cfg.p8 else 3,
                                slots() if cfg.p5 else paired_limits.max_repair_rounds - len(state.refinement_outcomes)),
                            promote_camera)
                        for i, trial in enumerate(trials):
                            outcome = trial.model_dump()
                            wd = run / 'optimization/camera-polish' / f'curve-{i}'
                            outcome['feedback'] = refinement.feedback(outcome, wd, parent, state.workspace_hash)
                            state.refinement_outcomes.append(outcome)
                        state.checkpoints['camera-polish'] = _store(run, dict(parent=parent, version=state.workspace_hash))
                        save()
                    if cfg.active_views:
                        coarse = diagnostic(run / 'inspection/initial')
                    refresh(coarse, 'initial')
                    if cfg.p3:
                        n = len(state.refinement_outcomes)
                        state.checkpoints[f'p3-reviewed-{n}'] = _store(run, dict(version=state.workspace_hash))
                    if control.use_quality_map_loop and ext_cfg.switches.art_director:
                        _, report = rebalance_heroes(ir, qm, promote_threshold=cfg.promote_threshold)
                        state.promoted_heroes = report['promoted_ids']
                        write(run / 'optimization/hero-rebalance.json', report)
                    else:
                        state.promoted_heroes = []
                    finish('stage4_hero')

                # Recompute on resume too. Old quality snapshots predate editability.
                if state.current_stage in ('stage4_hero', 'stage5_region'):
                    for tid, entry in qm.entries.items():
                        if entry.target_kind == 'region':
                            entry.editable = bool(region_exclusive_sources(ir, tid.split('/', 1)[1], state.prototype_refs))
                        elif entry.target_kind == 'prototype':
                            entry.editable = tid in state.prototype_refs and all(
                                n.editable for n in ir.nodes if n.prototype_id == tid
                            )

                def can_refine(pid):
                    if not cfg.p8:
                        return True
                    limit = 2 if p5_families.get(pid, {}).get('grade') == 'S' else 1
                    return p8.attempts(state.refinement_outcomes)[pid] < limit

                def hero(key, pid, seed, *, is_primary: bool = False):
                    if not qm.entries[pid].editable or not can_refine(pid):
                        return
                    trace_holder: dict[str, Any] = {}
                    mat_previews = _proto_material_previews(pid)
                    rep_node_id = p5_art.representative(ir, pid, p5_families, qm) if cfg.p5 else None

                    if not is_paired_arm:
                        edit(
                            key,
                            refine_hero_prototype,
                            prototype_id=pid,
                            source_ref=state.prototype_refs[pid]['source_ref'],
                            author_fn=drivers.author_hero_fn,
                            daemon=daemon if (control.use_wm2 and control.allow_image) else None,
                            material_previews=mat_previews,
                            design_synthesis_enabled=ext_cfg.switches.design_synthesis,
                            edit_grounding_enabled=ext_cfg.switches.edit_grounding,
                            focus_instance=rep_node_id,
                            seed=seed,
                        )
                        return

                    # V5.3.1 paired / unified mode: ReferenceRouter is the SOLE visual guidance gateway!
                    def _hero_guidance_executor(front_img: str, front_mask: str | None, ref_dir: Path) -> dict | None:
                        modality = 'image' if control.allow_image else ('video' if control.allow_video else None)
                        if not control.use_wm2 or modality is None:
                            return None
                        first_node = (
                            next((n for n in ir.nodes if n.id == rep_node_id and n.prototype_id == pid), None)
                            if rep_node_id
                            else None
                        ) or next((n for n in ir.nodes if n.prototype_id == pid), None)
                        if first_node is None:
                            return None
                        proto = ir.prototype_map()[pid]
                        lookdev_h = _resolve_lookdev(ir).lookdev_hash()
                        readiness = PhaseReadiness(
                            current_world_revision=state.workspace_hash,
                            coarse_whitebox_passed=True,
                            structural_proxy_passed=True,
                            lookdev_frozen=_resolve_lookdev(ir).frozen,
                        )
                        anchor_first_frame = (
                            Path(ir.style_bible.anchor_ref)
                            if (ir.style_bible and ir.style_bible.anchor_ref and Path(ir.style_bible.anchor_ref).is_file())
                            else None
                        )
                        hero_first_frame = (
                            p5_refs.preferred_first_frame(router, pid, revision=state.workspace_hash, fallback=anchor_first_frame)
                            if cfg.p5
                            else anchor_first_frame
                        )
                        hero_entry = qm.entries.get(pid) if qm else None
                        hero_issues = list(hero_entry.unresolved_issues) if hero_entry else []
                        hero_ctx_views: dict[str, str] = {'hero_front': front_img}
                        if 'coarse' in state.checkpoints:
                            context_cap = art_capture() if cfg.p5 else checked_cap('coarse')
                            for k_v, v_p in list(context_cap.rgb_paths.items())[:3]:
                                hero_ctx_views.setdefault(k_v, v_p)
                        img_exec = (
                            _make_routed_image_executor(
                                dest_dir=ref_dir,
                                scope='hero_prototype',
                                target_id=pid,
                                source_image=front_img,
                                source_mask=front_mask,
                                visible_context=f'Hero prototype {pid} ({proto.category}) rendered in scene context with neighbors.',
                                refinement_focus=f'{proto.brief}. Checks: {", ".join(proto.checks)}.',
                                seed=seed,
                                purpose='WM2',
                                target_node_id=first_node.id,
                                issues=hero_issues,
                                existing_views=hero_ctx_views,
                            )
                            if control.allow_image
                            else None
                        )

                        def _hero_vid_exec():
                            return _make_routed_video_executor(
                                dest_dir=ref_dir,
                                source_image=front_img,
                                prompt_text=proto.brief,
                                first_frame=hero_first_frame,
                                target_node_id=first_node.id,
                                purpose='WM2',
                                issues=hero_issues,
                                existing_views=hero_ctx_views,
                            )

                        vid_exec = _hero_vid_exec() if control.allow_video else None

                        chosen_rcpt: ReferenceReceipt | None = None
                        chosen_proposal: ProposedDesignDelta | None = None
                        joint_video_receipt = None

                        # 1. Scheduled manifest slot `sched_wm2_hero` runs IDENTICALLY in BOTH Q1 and Q3 (and E1/E2/E3)!
                        if is_primary and exp_policy.query_policy in ('scheduled', 'hybrid'):
                            wm2_req = ReferenceRequest(
                                request_id=f'rq-wm2-sched-{pid}',
                                task=first_node.id,
                                world_revision=state.workspace_hash,
                                source_scene='committed',
                                stage='S5',
                                purpose='WM2',
                                trigger_kind='scheduled',
                                scheduled_slot_id='sched_wm2_hero',
                                question=f'Detail structure & material craft for hero prototype {pid}',
                                known=['s4_proxy', 'lookdev_frozen'],
                                unknown=['surface_detail', 'component_articulation'],
                                already_checked=['hero_front'],
                                requested_modality=modality,
                                requested_views=['hero_front', 'hero_side'],
                                preserve=['whitebox_envelope', 'spatial_relations'],
                                decision_if_useful=f'Refine hero prototype {pid} geometry and materials',
                                fallback='Refine via code-only design',
                                source_image_ref=front_img if modality == 'image' else None,
                                structure_video_ref=front_img if modality == 'video' else None,
                                first_frame_ref=(
                                    str(hero_first_frame)
                                    if (modality == 'video' and exp_policy.group == 'E3' and hero_first_frame)
                                    else None
                                ),
                                exported_conditions=['rgb', 'instance_mask']
                                if modality == 'image'
                                else ['structure_video', 'prompt'],
                            )
                            sched_rcpt = router.request_design_reference(
                                wm2_req,
                                readiness=readiness,
                                image_executor=img_exec,
                                video_executor=vid_exec,
                            )
                            if sched_rcpt.allowed and sched_rcpt.outcome in ('adopted', 'partially_adopted', 'reused'):
                                chosen_rcpt = sched_rcpt
                                if ext_cfg.switches.design_synthesis:
                                    chosen_proposal = ProposedDesignDelta(
                                        design_id=f'design-wm2-sched-{pid}',
                                        request_id=sched_rcpt.request_id,
                                        source_world_revision=state.workspace_hash,
                                        source_lookdev_hash=lookdev_h,
                                        target_node_id=first_node.id,
                                        scope='G2',
                                        decision=f'Apply WM2 scheduled detail guidance to {pid}',
                                        next_check='l4_mesh_and_blind_ab',
                                    )
                            # P0-2: E3 explicit Image + Video joint conditioning on hero prototype!
                            if control.allow_image and control.allow_video and exp_policy.group == 'E3' and vid_exec is not None:
                                if cfg.p5:
                                    hero_first_frame = p5_refs.preferred_first_frame(
                                        router, pid, revision=state.workspace_hash, fallback=anchor_first_frame
                                    )
                                    vid_exec = _hero_vid_exec()
                                wm2_vid_req = ReferenceRequest(
                                    request_id=f'rq-wm2-sched-video-{pid}',
                                    task=first_node.id,
                                    world_revision=state.workspace_hash,
                                    source_scene='committed',
                                    stage='S5',
                                    purpose='WM2',
                                    trigger_kind='scheduled',
                                    scheduled_slot_id='sched_wm2_hero_video',
                                    question=f'Multi-angle structural video reference for hero prototype {pid}',
                                    known=['s4_proxy', 'lookdev_frozen', 'wm1_style_anchor'],
                                    unknown=['side_and_rear_continuity', 'silhouette_depth'],
                                    already_checked=['hero_front'],
                                    requested_modality='video',
                                    requested_views=['hero_front', 'hero_side'],
                                    preserve=['whitebox_envelope', 'spatial_relations'],
                                    decision_if_useful=f'Guide multi-angle hero refinement on {pid}',
                                    fallback='Use image reference alone',
                                    structure_video_ref=front_img,
                                    first_frame_ref=str(hero_first_frame) if hero_first_frame else None,
                                    exported_conditions=['structure_video', 'prompt']
                                    + (['first_frame'] if hero_first_frame else []),
                                )
                                joint_video_receipt = router.request_design_reference(
                                    wm2_vid_req,
                                    readiness=readiness,
                                    video_executor=vid_exec,
                                )
                        # 2. Active queries run ONLY in active (Q2) or hybrid (Q3/E1/E2/E3) policies.
                        # Avoid firing a redundant second 24-minute live single-GPU video generation on the exact
                        # same primary hero immediately after its scheduled WM2 video already succeeded.
                        real_solar_video = (
                            isinstance(video_adapter, SingleGPUVideoAdapter)
                            and video_adapter.cfg.backend == 'solar_single_gpu'
                            and not video_adapter.cfg.mock
                        )
                        skip_dup_video = chosen_rcpt is not None and modality == 'video' and real_solar_video
                        scheduled = chosen_rcpt
                        joint_ready = bool(
                            cfg.p4 == 'D' and joint_video_receipt and joint_video_receipt.allowed
                            and joint_video_receipt.outcome in ('adopted', 'partially_adopted', 'reused')
                        )
                        # Keep image queries available if only the video succeeded.
                        skip_dup_video |= joint_ready and chosen_rcpt is not None
                        if exp_policy.query_policy in ('active', 'hybrid') and not skip_dup_video:
                            entry = qm.entries.get(pid) if qm else None
                            issues = list(entry.unresolved_issues) if entry else []
                            cur_score = entry.overall_score(qm.min_coverage) if (entry and qm) else None
                            if drivers.active_query_fn is not None:
                                active_out = _call_active_query_fn(
                                    target_id=pid,
                                    stage='S6',
                                    readiness=readiness,
                                    image_executor=img_exec,
                                    video_executor=None if joint_ready else vid_exec,
                                    first_frame_ref=str(hero_first_frame) if hero_first_frame else None,
                                    instance_id=first_node.id,
                                    source_image_ref=front_img,
                                    issues=issues,
                                    score=cur_score,
                                )
                                if active_out is not None:
                                    a_rcpt, a_prop = active_out
                                    if a_rcpt.allowed and a_rcpt.outcome in ('adopted', 'partially_adopted', 'reused'):
                                        chosen_rcpt = a_rcpt
                                        if ext_cfg.switches.design_synthesis and a_prop is not None:
                                            chosen_proposal = a_prop
                            elif chosen_rcpt is None and (issues or (cur_score is not None and cur_score < cfg.target_score)):
                                # Default uncertainty-triggered active request (never fires when target has zero defects & meets target_score).
                                act_req = ReferenceRequest(
                                    request_id=f'rq-wm2-active-{key}-{pid}',
                                    task=first_node.id,
                                    world_revision=state.workspace_hash,
                                    source_scene='committed',
                                    stage='S6',
                                    purpose='WM2',
                                    trigger_kind='active',
                                    question=f'Resolve defects on {pid}: {", ".join(issues) or "score below target"}',
                                    known=['s4_proxy', 'lookdev_frozen'],
                                    unknown=issues or ['surface_craft'],
                                    already_checked=['hero_front'],
                                    requested_modality=modality,
                                    requested_views=['hero_front'],
                                    preserve=['whitebox_envelope', 'spatial_relations'],
                                    decision_if_useful=f'Refine {pid} craft to resolve detected defects',
                                    fallback='Proceed with code-only refinement',
                                    source_image_ref=front_img if modality == 'image' else None,
                                    structure_video_ref=front_img if modality == 'video' else None,
                                    first_frame_ref=(
                                        str(hero_first_frame)
                                        if (modality == 'video' and exp_policy.group == 'E3' and hero_first_frame)
                                        else None
                                    ),
                                    exported_conditions=['rgb', 'instance_mask']
                                    if modality == 'image'
                                    else ['structure_video', 'prompt'],
                                )
                                a_rcpt = router.request_design_reference(
                                    act_req,
                                    readiness=readiness,
                                    image_executor=img_exec,
                                    video_executor=vid_exec,
                                )
                                if a_rcpt.allowed and a_rcpt.outcome in ('adopted', 'partially_adopted', 'reused'):
                                    chosen_rcpt = a_rcpt
                                    if ext_cfg.switches.design_synthesis:
                                        chosen_proposal = ProposedDesignDelta(
                                            design_id=f'design-wm2-active-{key}-{pid}',
                                            request_id=a_rcpt.request_id,
                                            source_world_revision=state.workspace_hash,
                                            source_lookdev_hash=lookdev_h,
                                            target_node_id=first_node.id,
                                            scope='G2',
                                            decision=f'Apply active WM2 guidance to resolve {", ".join(issues) or "quality gap"} on {pid}',
                                            next_check='l4_mesh_and_blind_ab',
                                        )

                        final_guidance, video_reference = _selected_reference(chosen_rcpt)
                        if joint_video_receipt is not None:
                            _, joint_video = _selected_reference(joint_video_receipt)
                            video_reference = (video_reference or joint_video) if cfg.p4 == 'D' else joint_video
                        if cfg.p4 == 'D' and scheduled and chosen_rcpt is not scheduled:
                            image, video = _selected_reference(scheduled)
                            video_reference = video_reference or video
                            if image and not final_guidance:
                                final_guidance = image
                            elif image:
                                trace_holder['extra_images'] = [dict(path=str(Path(image.bundle_dir)/'target.png'),
                                    allowed_uses=image.admission.allowed_uses,
                                    forbidden_uses=image.admission.forbidden_uses)]

                        grounded_delta_dict: dict | None = None
                        if chosen_rcpt is not None and chosen_proposal is not None and ext_cfg.switches.edit_grounding:
                            design = ground_design_proposal(
                                chosen_proposal,
                                ir=ir,
                                receipt=chosen_rcpt,
                                current_world_revision=state.workspace_hash,
                                current_lookdev_hash=lookdev_h,
                            )
                            grounded_delta_dict = design.model_dump()
                            trace_holder['trace_context'] = {
                                'receipt': chosen_rcpt,
                                'design': design,
                                'design_id': chosen_proposal.design_id,
                            }

                        if final_guidance is None and video_reference is None:
                            return None
                        return {
                            'guidance': final_guidance,
                            'video_reference': video_reference,
                            'grounded_design_delta': grounded_delta_dict,
                        }

                    edit(
                        key,
                        refine_hero_prototype,
                        trace_holder=trace_holder,
                        prototype_id=pid,
                        source_ref=state.prototype_refs[pid]['source_ref'],
                        author_fn=drivers.author_hero_fn,
                        daemon=None,
                        guidance_executor=_hero_guidance_executor,
                        material_previews=mat_previews,
                        design_synthesis_enabled=ext_cfg.switches.design_synthesis,
                        edit_grounding_enabled=ext_cfg.switches.edit_grounding,
                        focus_instance=rep_node_id,
                        seed=seed,
                    )

                def region(key, rid, seed):
                    if not qm.entries['region/' + rid].editable:
                        write(run / 'optimization' / key / 'scope-skip.json', {
                            'region': rid, 'reason': 'no_exclusive_editable_source',
                            'shared_prototypes': sorted({
                                n.prototype_id for n in ir.nodes if n.region == rid and n.prototype_id
                                and qm.entries[n.prototype_id].editable
                            }),
                        })
                        return
                    trace_holder: dict[str, Any] = {}
                    mat_previews = _region_material_previews(rid)
                    if not is_paired_arm:
                        edit(
                            key,
                            refine_region,
                            region_id=rid,
                            prototype_refs=state.prototype_refs,
                            author_fn=drivers.author_region_fn,
                            daemon=daemon if (control.use_wm3 and control.allow_image) else None,
                            material_previews=mat_previews,
                            design_synthesis_enabled=ext_cfg.switches.design_synthesis,
                            edit_grounding_enabled=ext_cfg.switches.edit_grounding,
                            seed=seed,
                        )
                        return

                    # V5.3.1 paired / unified mode: WM3 routed strictly through ReferenceRouter & gated on concrete defect!
                    def _region_guidance_executor(main_img: str, main_mask: str | None, ref_dir: Path) -> dict | None:
                        modality = 'image' if control.allow_image else ('video' if control.allow_video else None)
                        if not control.use_wm3 or modality is None:
                            return None
                        entry = qm.entries.get('region/' + rid) if qm else None
                        issues = list(entry.unresolved_issues) if entry else []
                        cur_score = entry.overall_score(qm.min_coverage) if (entry and qm) else None
                        concrete_defect = (
                            ', '.join(issues)
                            if issues
                            else (f'region_score_below_target:{cur_score:.2f}' if (cur_score is not None and cur_score < cfg.target_score) else None)
                        )
                        if not concrete_defect:
                            return None
                        first_node = next(
                            (n for n in ir.nodes if n.region == rid and n.authoring_mode != 'group'), None
                        )
                        if first_node is None:
                            return None
                        lookdev_h = _resolve_lookdev(ir).lookdev_hash()
                        readiness = PhaseReadiness(
                            current_world_revision=state.workspace_hash,
                            coarse_whitebox_passed=True,
                            structural_proxy_passed=True,
                            lookdev_frozen=_resolve_lookdev(ir).frozen,
                        )
                        anchor_first_frame = (
                            Path(ir.style_bible.anchor_ref)
                            if (ir.style_bible and ir.style_bible.anchor_ref and Path(ir.style_bible.anchor_ref).is_file())
                            else None
                        )
                        reg_ctx_views: dict[str, str] = {'region_view': main_img}
                        if 'coarse' in state.checkpoints:
                            context_cap = art_capture() if cfg.p5 else checked_cap('coarse')
                            for k_v, v_p in list(context_cap.rgb_paths.items())[:3]:
                                reg_ctx_views.setdefault(k_v, v_p)
                        img_exec = (
                            _make_routed_image_executor(
                                dest_dir=ref_dir,
                                scope='region',
                                target_id=rid,
                                source_image=main_img,
                                source_mask=main_mask,
                                visible_context=f'Region {rid} rendered in full scene lighting.',
                                refinement_focus=f'Resolve concrete defects ({concrete_defect}) inside region {rid}.',
                                seed=seed,
                                purpose='WM3',
                                target_region=rid,
                                issues=issues,
                                existing_views=reg_ctx_views,
                            )
                            if control.allow_image
                            else None
                        )
                        region_first_frame = (
                            p5_refs.preferred_first_frame(router, rid, revision=state.workspace_hash, scope='region', fallback=anchor_first_frame)
                            if cfg.p5
                            else anchor_first_frame
                        )
                        vid_exec = (
                            _make_routed_video_executor(
                                dest_dir=ref_dir,
                                source_image=main_img,
                                prompt_text=prompt,
                                first_frame=region_first_frame,
                                target_region=rid,
                                purpose='WM3',
                                issues=issues,
                                existing_views=reg_ctx_views,
                            )
                            if control.allow_video
                            else None
                        )
                        is_sched = exp_policy.query_policy in ('scheduled', 'hybrid')
                        wm3_req = ReferenceRequest(
                            request_id=f'rq-wm3-{key}-{rid}',
                            task='scene_global' if is_sched else first_node.id,
                            world_revision=state.workspace_hash,
                            source_scene='committed',
                            stage='S10',
                            purpose='WM3',
                            trigger_kind='scheduled' if is_sched else 'active',
                            scheduled_slot_id='sched_wm3_polish' if is_sched else None,
                            question=f'Polish region {rid} to resolve defect: {concrete_defect}',
                            known=['s4_lookdev', 'assembled_region'],
                            unknown=issues or ['regional_cohesion'],
                            already_checked=['overview_main'],
                            requested_modality=modality,
                            requested_views=['overview_main'],
                            preserve=['whitebox_envelope', 'spatial_relations'],
                            decision_if_useful=f'Apply WM3 polish to region {rid}',
                            fallback='Retain committed region geometry',
                            source_image_ref=main_img if modality == 'image' else None,
                            structure_video_ref=main_img if modality == 'video' else None,
                            first_frame_ref=(
                                str(region_first_frame)
                                if (modality == 'video' and exp_policy.group == 'E3' and region_first_frame)
                                else None
                            ),
                            concrete_defect=concrete_defect,
                            exported_conditions=['rgb'] if modality == 'image' else ['structure_video', 'prompt'],
                        )
                        rcpt = router.request_design_reference(
                            wm3_req,
                            readiness=readiness,
                            image_executor=img_exec,
                            video_executor=vid_exec,
                        )
                        grounded_delta_dict: dict | None = None
                        if rcpt.allowed and rcpt.outcome in ('adopted', 'partially_adopted', 'reused'):
                            if ext_cfg.switches.design_synthesis and ext_cfg.switches.edit_grounding:
                                prop = ProposedDesignDelta(
                                    design_id=f'design-wm3-{key}-{rid}',
                                    request_id=rcpt.request_id,
                                    source_world_revision=state.workspace_hash,
                                    source_lookdev_hash=lookdev_h,
                                    target_node_id=first_node.id,
                                    scope='G2',
                                    decision=f'Apply WM3 polish to {rid} for {concrete_defect}',
                                    next_check='l4_mesh_and_blind_ab',
                                )
                                design = ground_design_proposal(
                                    prop,
                                    ir=ir,
                                    receipt=rcpt,
                                    current_world_revision=state.workspace_hash,
                                    current_lookdev_hash=lookdev_h,
                                )
                                grounded_delta_dict = design.model_dump()
                                trace_holder['trace_context'] = {
                                    'receipt': rcpt,
                                    'design': design,
                                    'design_id': prop.design_id,
                                }
                        final_guidance, video_reference = _selected_reference(rcpt)
                        if final_guidance is None and video_reference is None:
                            return None
                        return {
                            'guidance': final_guidance,
                            'video_reference': video_reference,
                            'grounded_design_delta': grounded_delta_dict,
                        }

                    edit(
                        key,
                        refine_region,
                        trace_holder=trace_holder,
                        region_id=rid,
                        prototype_refs=state.prototype_refs,
                        author_fn=drivers.author_region_fn,
                        daemon=None,
                        guidance_executor=_region_guidance_executor,
                        material_previews=mat_previews,
                        design_synthesis_enabled=ext_cfg.switches.design_synthesis,
                        edit_grounding_enabled=ext_cfg.switches.edit_grounding,
                        seed=seed,
                    )

                if state.current_stage == 'stage4_hero':
                    if control.use_hero_refine and drivers.author_hero_fn:
                        ids = receipt('heroes', lambda: _hero_queue(ir, qm, state.promoted_heroes))
                        remaining = list(ids)
                        for idx in range(len(ids)):
                            if cfg.p5 and not slots():
                                break
                            periodic_review()
                            if cfg.p3:
                                pid = receipt(f'hero-choice-{idx}', lambda: max(
                                    remaining, key=lambda x: qm.entries[x].priority_score(qm.min_coverage)
                                ))
                            else:
                                pid = ids[idx]
                            remaining.remove(pid)
                            hero('hero-' + pid, pid, idx + 1, is_primary=(idx == 0))
                    finish('stage5_region')

                if state.current_stage == 'stage5_region':
                    if control.use_region_refine and ext_cfg.switches.contextual_refinement and drivers.author_region_fn:
                        for idx, reg in enumerate(plan.regions):
                            if cfg.p5 and not slots():
                                break
                            if 'region/' + reg.id in qm.entries:
                                periodic_review()
                                region('region-' + reg.id, reg.id, 200 + idx)
                    if cfg.p3 and any(inventory.rules()):
                        # The last three slots reserved by the paired profile go to evidence gaps first.
                        def preflight():
                            folder = run / 'inspection/count-preflight'
                            ws = Path(state.workspace)
                            gate = backend.validate_gates(ws, folder / 'gates', ir=ir)
                            if not gate.passed:
                                raise Failure('invalid_parent', str(gate.errors))
                            samples = gate.checks['blender_reopen_and_bvh']['samples']
                            cap = inspect_views(backend, ws, folder, ir, cfg)
                            requirements.supplement(backend, ws, folder / 'groups', ir, inventory, cap)
                            if cfg.active_views:
                                gaps = requirements.measure(ir, inventory, cap.coverage, samples)
                                requirements.supplement(backend, ws, folder / 'count-detail', ir, inventory, cap, gaps=gaps)
                            write(folder / 'capture-bundle.json', cap.model_dump())
                            rows = requirements.measure(ir, inventory, cap.coverage, samples)
                            write(folder / 'counts.json', rows)
                            return dict(version=state.workspace_hash, rows=rows)

                        check = receipt('count-preflight', preflight)
                        risks = refinement.actionable(check['rows'])
                        if drivers.author_hero_fn and control.use_hero_refine:
                            targets = sorted(risks, key=lambda pid: (-len(risks[pid]), pid))
                            def eligible():
                                return [pid for pid in targets if pid in qm.entries and qm.entries[pid].editable
                                        and qm.entries[pid].failed_repairs < cfg.max_failed_repairs][:3]
                            for idx, pid in enumerate(receipt('proof-targets', eligible)):
                                if cfg.p5 and not slots():
                                    break
                                hero(f'adaptive-proof-{idx}', pid, 300 + idx)

                    if control.use_quality_map_loop:
                        for rnd in range(paired_limits.max_adaptive_rounds if cfg.p3 else cfg.max_adaptive_rounds):
                            key = f'adaptive-{rnd}'
                            if key in state.checkpoints:
                                continue
                            if cfg.p3 and (
                                (cfg.p5 and not slots())
                                or len(state.refinement_outcomes) >= paired_limits.max_repair_rounds
                                or sum(o['accepted'] for o in state.refinement_outcomes) >= paired_limits.max_candidate_commits
                            ):
                                break
                            periodic_review()
                            if qm.evaluate_stop().should_stop:
                                break
                            selection = qm
                            if cfg.p3 and not inspection_available():
                                selection = qm.model_copy(update={'max_capture_attempts': 0})
                            if cfg.p8:
                                eligible_entries = {k: v for k, v in selection.entries.items()
                                                    if v.target_kind != 'prototype' or can_refine(k)}
                                if not eligible_entries:
                                    break
                                selection = selection.model_copy(update={'entries': eligible_entries})
                            probe = None
                            if cfg.p7:
                                protected = p7.protected_targets(
                                    ir, inventory, risks, p5_placeholders, p5_families)
                                selection, paused, probe = p7.schedule_repairs(
                                    selection, state.refinement_outcomes, state.workspace_hash, protected)
                                write(run / 'optimization' / key / 'schedule.json',
                                      dict(revision=state.workspace_hash, paused=paused,
                                           probe=probe.model_dump() if probe else None))
                            action = probe or selection.next_action()
                            if action is None:
                                break
                            if cfg.p3 and not probe and state.refinement_outcomes:
                                # Give another eligible target a turn after a rollback.
                                last = state.refinement_outcomes[-1]
                                if not last['accepted'] and last['target_id'] == action.target_id:
                                    others = {k: v for k, v in selection.entries.items() if k != action.target_id}
                                    alternative = selection.model_copy(update={'entries': others}).next_action()
                                    action = alternative or action
                            tid = action.target_id
                            if action.kind == 'capture_more_views':
                                if not ext_cfg.switches.active_exploration:
                                    # H4 ablation: active exploration disabled -> no auto focus recapture.
                                    entry = qm.entries[tid]
                                    entry.capture_attempts = cfg.max_capture_attempts
                                else:
                                    focus = [n.id for n in ir.nodes if tid in (n.prototype_id, 'region/'+n.region)]
                                    cap = diagnostic(run / 'stage5' / key, focus) if cfg.active_views else inspect_views(
                                        backend, Path(state.workspace), run / 'stage5' / key, ir, cfg,
                                        view_offset=(rnd + 1) * cfg.max_capture_attempts,
                                    )
                                    refresh(cap, key, focus=focus)
                                    if cfg.p3:
                                        n = len(state.refinement_outcomes)
                                        state.checkpoints[f'p3-reviewed-{n}'] = _store(run, dict(version=state.workspace_hash))
                                    entry = qm.entries[tid]
                                    qm.record_capture_attempt(
                                        tid,
                                        new_coverage=entry.evidence_coverage,
                                        view_count=entry.view_count,
                                    )
                            elif not ext_cfg.switches.active_redesign:
                                # H8 ablation: active visual redesign disabled -> stop soft-score redesign loop.
                                qm.record_repair_outcome(
                                    tid, accepted=False, gain=0.0, remaining_issues=['active_redesign_disabled']
                                )
                                break
                            elif action.target_kind == 'prototype' and drivers.author_hero_fn:
                                hero(key, tid, 100 + rnd, is_primary=False)
                            elif action.target_kind == 'region' and drivers.author_region_fn and ext_cfg.switches.contextual_refinement:
                                region(key, tid.split('/', 1)[1], 100 + rnd)
                            else:
                                qm.record_repair_outcome(
                                    tid, accepted=False, gain=0.0, remaining_issues=['no_author_driver']
                                )
                            if key not in state.checkpoints:
                                state.checkpoints[key] = _store(run, action.model_dump())
                                save()
                        state.stop_decision = qm.evaluate_stop().model_dump()
                        if not state.stop_decision['should_stop']:
                            state.stop_decision.update(
                                should_stop=True, reason='round_limit', accepted=False
                            )
                        write(run / 'optimization/stop-decision.json', state.stop_decision)
                    if cfg.p5 and drivers.observation_fn and 'p5-final-review-done' not in state.checkpoints:
                        prior_pre = _load(run, state.checkpoints['p5-pre-anchor'])['direction']
                        fin = direct('p5-final-review', 'final_review', prior_pre, final=True)
                        p5_families.clear()
                        p5_families.update(fin['families'])
                        state.checkpoints['p5-families'] = _store(run, p5_families)
                        fin_dir = direction_type.model_validate(fin['direction'])
                        fin_rev_before = fin['revision']
                        lighting = fin_dir.lighting and not fin_dir.lighting.keep_current
                        craft('p5-final', fin, final=True,
                              reserve=int(bool(fin_dir.layout)) + int(bool(lighting)))
                        if fin_dir.layout is not None and drivers.author_global_fn:
                            run_p5_scene_proposal('p5-final-layout', layout=fin_dir.layout)
                        if lighting:
                            run_p5_scene_proposal('p5-final-lighting', lighting=fin_dir.lighting)
                        if state.workspace_hash != fin_rev_before and cfg.p3 and any(inventory.rules()):
                            folder = run / 'inspection/p5-final-counts'
                            ws_fin = Path(state.workspace)
                            gate_fin = backend.validate_gates(ws_fin, folder / 'gates', ir=ir, use_cache=False)
                            if gate_fin.passed:
                                samples_fin = gate_fin.checks['blender_reopen_and_bvh']['samples']
                                cap_fin = inspect_views(
                                    backend, ws_fin, folder, ir, cfg, overview_cameras=p5_overviews
                                )
                                requirements.supplement(backend, ws_fin, folder / 'groups', ir, inventory, cap_fin)
                                if cfg.active_views:
                                    gaps_fin = requirements.measure(ir, inventory, cap_fin.coverage, samples_fin)
                                    requirements.supplement(
                                        backend, ws_fin, folder / 'count-detail', ir, inventory, cap_fin, gaps=gaps_fin
                                    )
                                write(folder / 'capture-bundle.json', cap_fin.model_dump())
                                rows_fin = requirements.measure(ir, inventory, cap_fin.coverage, samples_fin)
                                write(folder / 'counts.json', rows_fin)
                        state.checkpoints['p5-final-review-done'] = _store(
                            run, dict(version=state.workspace_hash, changed=(state.workspace_hash != fin_rev_before))
                        )
                        save()
                    if cfg.p8 and p8.stalled(state.refinement_outcomes):
                        state.stop_decision = dict(state.stop_decision or {}, should_stop=True,
                                                   reason='no_gain_3', accepted=False)
                        write(run / 'optimization/stop-decision.json', state.stop_decision)
                        save()
                    if drivers.diagnose_fn is not None:
                        d_kwargs = dict(
                            ir=ir,
                            world_revision=state.workspace_hash,
                            committed_ws=Path(state.workspace),
                            diagnoser=diagnoser,
                            quality=qm,
                            target_score=cfg.target_score,
                            backend=backend,
                        )
                        d_sig = py_inspect.signature(drivers.diagnose_fn)
                        if any(p.kind == py_inspect.Parameter.VAR_KEYWORD for p in d_sig.parameters.values()):
                            drivers.diagnose_fn(**d_kwargs)
                        else:
                            drivers.diagnose_fn(**{k: v for k, v in d_kwargs.items() if k in d_sig.parameters})
                    finish('stage5_5_boundary')

            if state.current_stage == 'stage5_5_boundary':
                if control.use_boundary_coordination and ext_cfg.switches.transition_nodes and drivers.author_boundary_fn:
                    for idx, pair in enumerate(boundary_region_pairs(ir)):
                        a, b = pair['regions']
                        edit(
                            f'boundary-{idx}-{a}-{b}',
                            coordinate_boundary,
                            region_a=a,
                            region_b=b,
                            prototype_refs=state.prototype_refs,
                            author_fn=drivers.author_boundary_fn,
                        )
                if drivers.joint_edit_fn is not None:
                    if not tx_revision_store.is_file() or not tx_committed_dir.is_dir():
                        sync_tx_baseline(Path(state.workspace), state.workspace_hash)
                    j_kwargs = dict(
                        ir=ir,
                        world_revision=state.workspace_hash,
                        committed_ws=tx_committed_dir,
                        revision_store=tx_revision_store,
                        coordinator=joint_coord,
                        backend=backend,
                    )
                    j_sig = py_inspect.signature(drivers.joint_edit_fn)
                    if any(p.kind == py_inspect.Parameter.VAR_KEYWORD for p in j_sig.parameters.values()):
                        jres = drivers.joint_edit_fn(**j_kwargs)
                    else:
                        jres = drivers.joint_edit_fn(**{k: v for k, v in j_kwargs.items() if k in j_sig.parameters})
                    if jres is not None and getattr(jres, 'status', None) == 'committed':
                        with tempfile.TemporaryDirectory(dir=run) as tmp:
                            promoted = Path(tmp) / 'workspace'
                            shutil.copytree(tx_committed_dir, promoted)
                            freeze(promoted)
                finish('stage6_deliver')

            # Independently collected delivery and holdout evidence must never use the working cache.
            if cfg.fast:
                backend.render_cache = None
            if state.current_stage == 'stage6_deliver':
                ws = Path(state.workspace)
                v_sig = py_inspect.signature(backend.validate_gates)
                gate_kw = {'use_cache': False} if 'use_cache' in v_sig.parameters else {}
                gate = backend.validate_gates(ws, run / 'stage6/final-gates', ir=ir, **gate_kw)
                if not gate.passed:
                    raise Failure('final_gate_failed', str(gate.errors))
                p6_signoff_record = None
                if cfg.p6:
                    # The last review may precede accepted craft, layout, lighting or seam edits.
                    # Sign off only the selected version; if critical placeholders remain, allow one
                    # bounded targeted rescue before honest sign-off recording and Stage 7 scoring.
                    revision = state.workspace_hash
                    if workspace_hash(ws) != revision:
                        raise Failure('stale_revision', 'selected workspace changed before sign-off')
                    key = 'p5-final-review'
                    report = _load(run, state.checkpoints[key]) if key in state.checkpoints else {}
                    if report.get('revision') != revision:
                        key = 'p6-delivery-review-' + revision
                        report = direct(key, 'delivery_review', report.get('direction'), final=True)
                    remaining = p5_art.critical(
                        direction_type.model_validate(report['direction']), report['families']
                    )
                    if remaining and not cfg.p8 and 'p6-delivery-rescue-done' not in state.checkpoints and drivers.author_global_fn:
                        rescue_dir = dict(
                            report['direction'],
                            treatments=[
                                t for t in report['direction'].get('treatments', [])
                                if t.get('prototype') in remaining
                            ],
                            layout=None,
                            lighting=None,
                        )
                        craft(
                            'p6-delivery-rescue',
                            dict(report, direction=rescue_dir),
                            final=True,
                            force_rescue=True,
                        )
                        state.checkpoints['p6-delivery-rescue-done'] = _store(
                            run, dict(before=revision, after=state.workspace_hash, targets=remaining)
                        )
                        save()
                        if state.workspace_hash != revision:
                            ws = Path(state.workspace)
                            revision = state.workspace_hash
                            gate = backend.validate_gates(ws, run / 'stage6/final-gates', ir=ir, **gate_kw)
                            if not gate.passed:
                                raise Failure('final_gate_failed', str(gate.errors))
                            key = 'p6-delivery-review-' + revision
                            report = direct(key, 'delivery_review', report.get('direction'), final=True)
                    p6_signoff_record = p6.sign_off(
                        report, revision, key, run / 'stage6/p6-signoff.json', strict=False
                    )
                dest = run / 'deliverable'
                if not dest.exists():
                    backend.export_deliverable(ws, dest)
                if workspace_hash(dest) != state.workspace_hash:
                    raise Failure('stale_revision', 'delivery differs from selected version')
                state.deliverable = read(dest / 'manifest.json')
                if p6_signoff_record is not None:
                    state.deliverable['p6_signoff_passed'] = bool(p6_signoff_record['passed'])
                    state.deliverable['p6_unresolved_placeholders'] = list(
                        p6_signoff_record['unresolved_placeholders']
                    )
                if cfg.case:
                    state.deliverable['case_id'] = cfg.case.get('case_id')
                    state.deliverable['case_sha256'] = cfg.case.get('content_sha256')
                atlas_cfg = (
                    cfg
                    if ext_cfg.switches.active_exploration
                    else cfg.model_copy(update={'max_capture_attempts': 0})
                )
                final = inspect_views(
                    backend,
                    dest,
                    run / 'atlas',
                    ir,
                    atlas_cfg,
                    overview_cameras=p5_overviews,
                    denoise=True,
                    samples=16,
                    focus_samples=10,
                )
                if cfg.p3:
                    requirements.supplement(
                        backend, dest, run / 'atlas/groups', ir, inventory, final,
                        denoise=True, samples=12,
                    )
                    if cfg.active_views:
                        gaps = requirements.measure(
                            ir, inventory, final.coverage, gate.checks['blender_reopen_and_bvh']['samples'])
                        requirements.supplement(
                            backend, dest, run / 'atlas/count-detail', ir, inventory, final,
                            gaps=gaps, denoise=True, samples=12,
                        )
                    write(run / 'atlas/capture-bundle.json', final.model_dump())
                    counts = requirements.measure(
                        ir, inventory, final.coverage, gate.checks['blender_reopen_and_bvh']['samples']
                    )
                    write(run / 'atlas/count-evidence.json', counts)
                    state.deliverable['unverified_counts'] = sorted({
                        r['index'] for r in counts if r['status'] == 'unverified'
                    })
                state.deliverable['unverified'] = unverified_targets(final)
                write(dest / 'manifest.json', state.deliverable)
                samples = gate.checks['blender_reopen_and_bvh']['samples']
                write(run / 'atlas/temporal.json', samples)
                keep_cap('atlas', final)
                if cfg.shared_s3_baseline and cfg.p3 and not cfg.external_final:
                    import inspect as _py_inspect
                    from .evidence import paired_cameras
                    _, baseline_ir, *_ = load_and_verify_shared_s3_baseline(Path(cfg.shared_s3_baseline))
                    fixed_kw = {}
                    _cap_p = _py_inspect.signature(backend.capture_views_and_masks).parameters
                    if 'denoise' in _cap_p:
                        fixed_kw['denoise'] = True
                    if 'samples' in _cap_p:
                        fixed_kw['samples'] = 16
                    fixed = backend.capture_views_and_masks(
                        dest, run / 'atlas/fixed', ir=ir,
                        cameras=paired_cameras(WorldIR.model_validate(baseline_ir)),
                        interior=ir.interior, **fixed_kw)
                    keep_cap('fixed-atlas', fixed)
                state.checkpoints['samples'] = _store(run, samples)
                write(run / 'completion/delivery.json', state.deliverable)
                # Rebind visibility to the selected version, even when the last edit changed occlusion.
                measurements = quality_map(ir, cfg, final, {})
                for tid in list(qm.entries):
                    if tid not in measurements.entries:
                        del qm.entries[tid]
                for tid, current in measurements.entries.items():
                    entry = qm.entries.get(tid)
                    if entry is None:
                        qm.entries[tid] = current
                        continue
                    if cfg.active_views:
                        entry.instance_evidence = current.instance_evidence
                    qm.record_evidence(
                        tid,
                        evidence_coverage=current.evidence_coverage,
                        view_count=current.view_count,
                        multiview_visibility=current.multiview_visibility,
                    )
                if not cfg.p9 and state.stop_decision and state.stop_decision['accepted'] and (
                    qm.collect_unresolved() or state.deliverable.get('unverified_counts')
                ):
                    state.stop_decision.update(
                        accepted=False,
                        reason='evidence_exhausted',
                        unresolved_issues=qm.collect_unresolved() + [
                            dict(kind='unverified_count', index=i)
                            for i in state.deliverable.get('unverified_counts', [])
                        ],
                    )
                    write(run / 'optimization/stop-decision.json', state.stop_decision)
                write(
                    run / 'inspection/final.json',
                    dict(gate=gate.model_dump(), measurements=final.coverage),
                )
                write(
                    run / 'quality.json', dict(measurements=final.coverage, optimization=qm.model_dump())
                )
                finish('stage7_independent')

            if state.current_stage == 'stage7_independent':
                atlas_cap = checked_cap('atlas')
                samples_data = _load(run, state.checkpoints['samples'])
                deliverable_dir = Path(state.deliverable['deliverable_dir'])
                blend_sha = (
                    filehash(deliverable_dir / 'scene.blend')
                    if (deliverable_dir / 'scene.blend').is_file()
                    else None
                )
                case_sha = (cfg.case or {}).get('content_sha256')
                if not cfg.external_final:
                    state.independent_score = receipt(
                        'verdict',
                        lambda: judge_final(
                            drivers.independent_judge_fn,
                            brief,
                            atlas_cap,
                            samples_data,
                            coworld_root=source_root.parents[1],
                            deliverable_blend_sha256=blend_sha,
                            case_sha256=case_sha,
                            require_scene_v2=bool(cfg.case and is_paired_arm),
                        ),
                    )
                    write(run / 'independent/verdict.json', state.independent_score)
                if 'fixed-atlas' in state.checkpoints and not cfg.external_final:
                    from .evidence import paired_samples
                    fixed_cap = checked_cap('fixed-atlas')
                    fixed_score = receipt('fixed-verdict', lambda: judge_final(
                        drivers.independent_judge_fn, brief, fixed_cap,
                        paired_samples(fixed_cap, samples_data),
                        coworld_root=source_root.parents[1],
                        deliverable_blend_sha256=blend_sha, case_sha256=case_sha,
                        require_scene_v2=bool(cfg.case and is_paired_arm)))
                    write(run / 'independent/fixed-verdict.json', fixed_score)
                from .evidence import verify_final_evidence
                view_ids, temporal_ok, isolated = verify_final_evidence(
                    run, state.checkpoints, brief, state.independent_score
                )
                alignment = verify_protocol_alignment(
                    coworld_root=source_root.parents[1],
                    case_id=(cfg.case or {}).get('case_id'),
                    case_entry=cfg.case,
                    deliverable_dir=deliverable_dir,
                    run_dir=run,
                    score_record=state.independent_score,
                    verified_view_ids=view_ids,
                    has_camera_evidence=bool(view_ids),
                    has_temporal_evidence=temporal_ok,
                    independent_judge_isolated=isolated,
                )
                if cfg.p8:
                    degraded = p8.guidance_gaps(cfg.arm, router.receipts)
                    if degraded:
                        alignment.checks['p8_guidance_complete'] = False
                        alignment.gaps.extend(degraded)
                        if alignment.status == 'aligned':
                            alignment.status = 'diagnostic_only'
                    write(run / 'v531/p8-quality.json', dict(
                        guidance_gaps=degraded,
                        overview_qualified=_load(run, state.checkpoints['p5-overview-cameras']).get('qualified')
                            if 'p5-overview-cameras' in state.checkpoints else None,
                        signoff=read(run / 'stage6/p6-signoff.json'),
                        repair_batches=[o['asset_batch'] for o in state.refinement_outcomes if o.get('asset_batch')],
                    ))
                write(run / 'v531/protocol-alignment.json', alignment.model_dump())
                usage = read(ledger.export_usage(run)[1])
                state.metrics = _compute_metrics(
                    ir, plan, state, qm, usage, state.telemetry, previous + time.monotonic() - started
                )
                r_tel = router.telemetry()
                traces = ledger.list_reference_traces()
                r_tel['retained_reference_edits'] = sum(bool(t.get('retained_in_committed')) for t in traces)
                r_tel['reverted_reference_edits'] = sum(t.get('status') == 'reverted_after_check' for t in traces)
                if cfg.p3:
                    retained = refinement.retained_sources(run, Path(state.workspace), traces)
                    write(run / 'v531/reference-source-retention.json', retained)
                    r_tel['unchanged_reference_edits_at_delivery'] = sum(
                        bool(row['unchanged']) and not row['changed_or_missing'] for row in retained
                    )
                write(run / 'v531/reference-router-summary.json', r_tel)
                holdout_audit = audit_holdout_isolation(run)
                write(run / 'v531/holdout-audit.json', holdout_audit)

                # Derive honest guidance label strictly from actual executed backend receipts (never guess from config!).
                executed_receipts = [r for r in router.receipts if r.backend_called]
                wm0_data = _load(run, state.checkpoints['wm0']) if 'wm0' in state.checkpoints else None
                if not (control.allow_image or control.allow_video or control.use_wm0):
                    guidance_label = 'disabled'
                elif is_paired_arm:
                    has_mock = any(
                        (r.backend_name or '').endswith('_mock')
                        for r in executed_receipts
                    ) or (wm0_data is not None and wm0_data.get('mode') == 'offline_mock')
                    has_local = any(
                        not (r.backend_name or '').endswith('_mock')
                        for r in executed_receipts
                    ) or (wm0_data is not None and wm0_data.get('mode') == 'local_single_gpu')
                    if has_mock:
                        guidance_label = 'offline_mock'
                    elif has_local:
                        guidance_label = 'local_weights'
                    else:
                        guidance_label = 'not_triggered'
                else:
                    guidance_label = 'offline_mock' if (cfg.qwen_mock or cfg.video_mock) else 'local_weights'

                paired_report = {
                    **(dict(fixed_camera_overall=fixed_score['overall'])
                       if 'fixed-verdict' in state.checkpoints and not cfg.external_final else {}),
                    'profile': 'p8' if cfg.p8 else 'p7' if cfg.p7 else 'p6' if cfg.p6 else 'p5' if cfg.p5 else (f'p4-{cfg.p4}' if cfg.p4 else paired_limits.profile_name),
                    **(dict(p5_scene_changes=p5_scene_changes, p5_optional_additions=sorted(p5_optional))
                       if cfg.p5 else {}),
                    **(dict(reference_retention=p4_review.retention(state.refinement_outcomes, Path(state.workspace)),
                            visual_retries=sum(bool(o.get('visual_retry')) for o in state.refinement_outcomes))
                       if cfg.p4 else {}),
                    **(dict(wm0=control.use_wm0, unverified_counts=state.deliverable.get('unverified_counts', []))
                       if cfg.p3 or control.use_wm0 else {}),
                    's3_baseline_hash': s3_baseline_hash,
                    'limits_hash': paired_limits.limits_hash(),
                    'scheduled_manifest_hash': paired_limits.scheduled_manifest_hash(),
                    'inspection_rounds_used': sum(
                        1 for k in state.checkpoints if k.startswith('inspect-')
                    ),
                    'max_inspection_rounds': paired_limits.max_inspection_rounds,
                    **(dict(max_adaptive_rounds=paired_limits.max_adaptive_rounds,
                            max_video_requests=paired_limits.max_video_requests,
                            wm0_images=len((wm0_data or {}).get('shots', []))) if cfg.p3 else {}),
                    'repair_rounds_used': len(state.refinement_outcomes),
                    'max_repair_rounds': paired_limits.max_repair_rounds,
                    'candidate_commits_used': sum(
                        1 for o in state.refinement_outcomes if o.get('accepted')
                    ),
                    'max_candidate_commits': paired_limits.max_candidate_commits,
                    'rollbacks': sum(1 for o in state.refinement_outcomes if o.get('reverted')),
                    'holdout_audit_verified': holdout_audit['audit_verified'],
                    'holdout_leaked': holdout_audit['holdout_leaked'],
                    'holdout_files_scanned': holdout_audit['files_scanned'],
                }
                if cfg.p9:
                    details = read(run/'p9/summary.json')
                    refs = details['references']
                    images = sum(r['qwen_attempts'] for r in refs)
                    videos = sum(r['solar'] for r in refs)
                    guidance_label = ('offline_mock' if cfg.flux_mock or cfg.qwen_mock or
                                      (videos and cfg.video_mock) else 'local_weights')
                    r_tel = dict(group=cfg.arm, query_policy='p9_agent', qwen_attempts=images,
                                 selected_images=len(refs), solar_calls=videos, wm0_images=len(wm0_data['shots']))
                    r_tel.update(backend_succeeded=images+videos, adopted=len(refs)+videos)
                    write(run / 'v531/reference-router-summary.json', r_tel)
                    state.metrics.update(
                        p9_references=r_tel,
                        qwen_admission_rate=round(len(refs) / images, 4) if images else 0.0,
                    )
                    paired_report = {k:v for k,v in paired_report.items()
                                     if k.startswith('holdout_') or k in ('rollbacks', 'candidate_commits_used',
                                        'unverified_counts','wm0','wm0_images','repair_rounds_used')}
                    paired_report.update(profile='p9', **details)
                write(
                    run / 'experiment-report.json',
                    dict(
                        schema_version=2,
                        ablation_arm=cfg.arm,
                        backend='blender',
                        guidance=guidance_label,
                        comparison='independent_blender',
                        billing='not_obtained',
                        tier_bucket=ext_cfg.tier_bucket,
                        wave3_extensions=ext_cfg.model_dump(),
                        protocol_alignment_status=alignment.status,
                        **(dict(p8_quality=read(run / 'v531/p8-quality.json')) if cfg.p8 else {}),
                        role_runner=role_runner.telemetry(),
                        reference_router=r_tel,
                        reference_traces_count=len(ledger.list_reference_traces()),
                        paired_q=paired_report,
                        stop_decision=state.stop_decision,
                        deliverable=state.deliverable,
                        independent_score=state.independent_score,
                        metrics=state.metrics,
                    ),
                )
                state.status = 'submitted' if cfg.external_final else 'scored'
                finish('done')
            return state.model_dump()
        except (Exception, KeyboardInterrupt) as exc:
            # Never publish a partially modified in-memory snapshot on failure.
            last = V5State.model_validate(read(state_path))
            last.status = 'blocked'
            last.elapsed_s = previous + time.monotonic() - started
            if daemon:
                last.telemetry = dict(daemon.telemetry)
                for key in ('requests', 'total_inference_s', 'load_s', 'restarts'):
                    last.telemetry[key] += accumulated.get(key, 0)
            last.error = f'{getattr(exc, "code", type(exc).__name__)}: {exc}'
            write(state_path, last.model_dump())
            ledger.export_usage(run)
            raise
