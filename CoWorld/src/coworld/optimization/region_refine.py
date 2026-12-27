"""Stage 5 Adaptive Single-Region Refinement with strict scope isolation and real-3D blind A/B."""

from pathlib import Path
from typing import Callable

from ..backends import build_inspection_cameras
from ..guidance import GuidanceResult, run_visual_guidance
from ..workspace import Failure, write
from ..world.ir import WorldIR
from .hero_refine import (
    BlindABVerdict,
    RefinementOutcome,
    guidance_view,
    transact,
)


def region_exclusive_sources(
    ir: WorldIR, region_id: str, prototype_refs: dict[str, dict[str, str]]
) -> set[str]:
    """Return prototype source paths owned exclusively by region_id (protects cross-region shared prototypes)."""
    proto_regions: dict[str, set[str]] = {}
    for node in ir.nodes:
        if node.authoring_mode == 'group' or not node.prototype_id:
            continue
        proto_regions.setdefault(node.prototype_id, set()).add(node.region)
    allowed = set()
    for pid, regs in proto_regions.items():
        if (
            regs == {region_id}
            and pid in prototype_refs
            and all(n.editable for n in ir.nodes if n.prototype_id == pid)
        ):
            if prototype_refs[pid]['source_ref'] != f'assets/{pid}.py':
                raise Failure('invalid_source_ref', pid)
            allowed.add(prototype_refs[pid]['source_ref'])
    return allowed


def refine_region(
    *,
    ir: WorldIR,
    plan,
    backend,
    workspace: Path,
    work_dir: Path,
    region_id: str,
    prototype_refs: dict[str, dict[str, str]],
    author_fn: Callable[[dict, Path], None],
    ab_judge_fn: Callable[[dict[str, str], dict[str, str], dict], BlindABVerdict],
    daemon=None,
    guidance_executor: Callable[[str, str | None, Path], dict | None] | None = None,
    material_previews: dict | None = None,
    design_synthesis_enabled: bool = True,
    edit_grounding_enabled: bool = True,
    quality_map=None,
    max_repairs=0,
    audit_swap=False,
    p4=None,
    seed: int = 0,
) -> RefinementOutcome:
    """Execute one scoped Stage 5 region refinement with anti-diffusion, L4 gate check and real-3D A/B."""
    ws = Path(workspace)
    wd = Path(work_dir)
    wd.mkdir(parents=True, exist_ok=True)
    allowed_paths = region_exclusive_sources(ir, region_id, prototype_refs)

    region_nodes = [n for n in ir.nodes if n.region == region_id and n.authoring_mode != 'group']
    if not region_nodes:
        raise Failure('invalid_region', region_id)
    if not allowed_paths:
        return RefinementOutcome(
            stage='region_refine', target_id='region/' + region_id,
            status='skipped_no_scope', accepted=False, reverted=False,
            decision_reasons=['no_exclusive_editable_source'],
        )
    local = ir.model_copy(update={'nodes': region_nodes})
    _, cams = build_inspection_cameras(local, interior=ir.interior)
    _, overview = build_inspection_cameras(ir, interior=ir.interior)
    for cam in cams:
        cam.name = 'local_' + cam.name
    before_cap = backend.capture_views_and_masks(ws, wd / 'before-views', ir=ir, cameras=cams + overview)
    guidance: GuidanceResult | None = None
    video_reference: dict | None = None
    grounded_delta: dict | None = None
    main_img, main_mask = guidance_view(before_cap, [
        n.id for n in region_nodes if f'assets/{n.prototype_id}.py' in allowed_paths
    ])
    if guidance_executor is not None and main_img and Path(main_img).is_file():
        routed = guidance_executor(main_img, main_mask, wd / 'reference')
        if routed:
            guidance = routed.get('guidance')
            video_reference = routed.get('video_reference')
            grounded_delta = routed.get('grounded_design_delta')
    elif daemon is not None and main_img and Path(main_img).is_file():
        guidance = run_visual_guidance(
            daemon,
            dest_dir=wd / 'reference',
            scope='region',
            target_id=region_id,
            source_image=main_img,
            style_bible=ir.style_bible,
            style_fallback=ir.style,
            visible_context=f'Region {region_id} containing {len(region_nodes)} assembled elements in full scene lighting.',
            refinement_focus=f'Harmonize materials, facade details, grounding and visual richness inside region {region_id}.',
            seed=seed,
            max_repairs=max_repairs,
        )

    qwen_ref = (
        {
            'target_image': str(Path(guidance.bundle_dir) / 'target.png'),
            'admission_tier': guidance.admission.tier,
            'whitebox_has_priority': True,
            'allowed_uses': guidance.admission.allowed_uses,
            'forbidden_uses': guidance.admission.forbidden_uses,
        }
        if guidance is not None and guidance.admitted
        else None
    )
    has_visual = bool(qwen_ref or video_reference)
    packet = {
        'region_id': region_id,
        'allowed_paths': sorted(allowed_paths),
        'style_bible': ir.style_bible.model_dump() if ir.style_bible else None,
        'real_views': dict(before_cap.rgb_paths),
        'qwen_reference': qwen_ref,
        'video_reference': video_reference,
        'material_previews': material_previews,
        'grounded_design_delta': grounded_delta if (design_synthesis_enabled and edit_grounding_enabled) else None,
        'design_synthesis_enabled': design_synthesis_enabled,
        'edit_grounding_enabled': edit_grounding_enabled,
        'visual_advice_mode': (
            'grounded_design_delta'
            if (has_visual and design_synthesis_enabled and edit_grounding_enabled and grounded_delta)
            else 'raw_reference_direct'
            if (has_visual and not design_synthesis_enabled)
            else 'ungrounded_visual_advice'
            if (has_visual and not edit_grounding_enabled)
            else 'code_only'
        ),
        'mode': 'render_to_edit' if has_visual else 'code_only',
    }
    write(wd / 'region-packet.json', packet)

    return transact(
        ir=ir,
        plan=plan,
        backend=backend,
        ws=ws,
        wd=wd,
        packet=packet,
        allowed=allowed_paths,
        author=author_fn,
        judge=ab_judge_fn,
        before=before_cap,
        stage='region_refine',
        target='region/' + region_id,
        qm=quality_map,
        audit_swap=audit_swap,
        p4=p4,
        max_repairs=max_repairs,
        tier=guidance.tier if guidance else ('Video' if video_reference else 'code_only'),
    )
