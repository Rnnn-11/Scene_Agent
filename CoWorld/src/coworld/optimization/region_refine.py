"""Stage 5 Adaptive Single-Region Refinement with strict scope isolation and real-3D blind A/B."""
from pathlib import Path
from typing import Callable

from ..guidance import GuidanceResult, run_visual_guidance
from ..workspace import write
from ..world.ir import WorldIR
from .hero_refine import (
    BlindABVerdict,
    RefinementOutcome,
    backup_files,
    check_scope_diffusion,
    restore_files,
    snapshot_source_hashes,
)


def region_exclusive_sources(ir: WorldIR, region_id: str, prototype_refs: dict[str, dict[str, str]]) -> set[str]:
    """Return prototype source paths owned exclusively by region_id (protects cross-region shared prototypes)."""
    proto_regions: dict[str, set[str]] = {}
    for node in ir.nodes:
        if node.authoring_mode == 'group' or not node.prototype_id:
            continue
        proto_regions.setdefault(node.prototype_id, set()).add(node.region)
    allowed = set()
    for pid, regs in proto_regions.items():
        if regs == {region_id} and pid in prototype_refs:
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
    quality_map=None,
    seed: int = 0,
) -> RefinementOutcome:
    """Execute one scoped Stage 5 region refinement with anti-diffusion, L4 gate check and real-3D A/B."""
    ws = Path(workspace)
    wd = Path(work_dir)
    wd.mkdir(parents=True, exist_ok=True)
    allowed_paths = region_exclusive_sources(ir, region_id, prototype_refs)

    before_cap = backend.capture_views_and_masks(ws, wd / 'before-views', ir=ir, interior=ir.interior)
    guidance: GuidanceResult | None = None
    main_img = next(iter(before_cap.rgb_paths.values()), None)
    if daemon is not None and main_img and Path(main_img).is_file():
        region_nodes = [n for n in ir.nodes if n.region == region_id and n.authoring_mode != 'group']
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
        )

    packet = {
        'region_id': region_id,
        'allowed_paths': sorted(allowed_paths),
        'style_bible': ir.style_bible.model_dump() if ir.style_bible else None,
        'real_views': dict(before_cap.rgb_paths),
        'qwen_reference': (
            {
                'target_image': str(Path(guidance.bundle_dir) / 'target.png'),
                'admission_tier': guidance.admission.tier,
                'whitebox_has_priority': True,
                'allowed_uses': guidance.admission.allowed_uses,
                'forbidden_uses': guidance.admission.forbidden_uses,
            }
            if guidance is not None and guidance.admitted
            else None
        ),
        'mode': 'render_to_edit' if (guidance is not None and guidance.admitted) else 'code_only',
    }
    write(wd / 'region-packet.json', packet)

    before_hashes = snapshot_source_hashes(ws)
    backup = backup_files(ws, list(before_hashes))
    author_fn(packet, ws)
    after_hashes = snapshot_source_hashes(ws)
    changed, unauthorized = check_scope_diffusion(before_hashes, after_hashes, allowed_paths)

    if unauthorized:
        restore_files(ws, backup, extra_created=changed)
        if quality_map is not None and region_id in quality_map.entries:
            quality_map.record_repair_outcome(
                region_id, accepted=False, gain=0.0,
                remaining_issues=[f'unauthorized_diffusion: {unauthorized}'],
            )
        return RefinementOutcome(
            stage='region_refine',
            target_id=region_id,
            accepted=False,
            reverted=True,
            status='reverted_diffusion',
            guidance_tier=guidance.tier if guidance else 'code_only',
            changed_files=changed,
            unauthorized_files=unauthorized,
        )

    if backend.backend == 'blender' and (ws / 'scene.blend').is_file():
        (ws / 'scene.blend').unlink()
    gate = backend.validate_gates(ws, wd / 'after-gates', ir=ir)
    if not gate.passed:
        restore_files(ws, backup, extra_created=changed)
        if backend.backend == 'blender' and getattr(backend, 'blender_bin', None):
            backend.validate_gates(ws, wd / 'restored-gates', ir=ir)
        if quality_map is not None and region_id in quality_map.entries:
            quality_map.record_repair_outcome(
                region_id, accepted=False, gain=0.0, remaining_issues=list(gate.errors),
            )
        return RefinementOutcome(
            stage='region_refine',
            target_id=region_id,
            accepted=False,
            reverted=True,
            status='reverted_gate',
            guidance_tier=guidance.tier if guidance else 'code_only',
            changed_files=changed,
            gate_errors=list(gate.errors),
        )

    after_cap = backend.capture_views_and_masks(ws, wd / 'after-views', ir=ir, interior=ir.interior)
    verdict = ab_judge_fn(before_cap.rgb_paths, after_cap.rgb_paths, {
        'stage': 'region_refine',
        'target_id': region_id,
    })
    write(wd / 'ab-verdict.json', verdict.model_dump())

    if not verdict.accepted:
        restore_files(ws, backup, extra_created=changed)
        if backend.backend == 'blender' and getattr(backend, 'blender_bin', None):
            if (ws / 'scene.blend').is_file():
                (ws / 'scene.blend').unlink()
            backend.validate_gates(ws, wd / 'restored-gates', ir=ir)
        if quality_map is not None and region_id in quality_map.entries:
            quality_map.record_repair_outcome(
                region_id, accepted=False, gain=0.0, remaining_issues=list(verdict.remaining_issues),
            )
        return RefinementOutcome(
            stage='region_refine',
            target_id=region_id,
            accepted=False,
            reverted=True,
            status='reverted_ab',
            guidance_tier=guidance.tier if guidance else 'code_only',
            changed_files=changed,
            ab_verdict=verdict,
        )

    if quality_map is not None and region_id in quality_map.entries:
        quality_map.record_repair_outcome(
            region_id,
            accepted=True,
            gain=verdict.gain,
            geometry=verdict.geometry,
            material=verdict.material,
            spatial=verdict.spatial,
            motion=verdict.motion,
            remaining_issues=list(verdict.remaining_issues),
        )
    return RefinementOutcome(
        stage='region_refine',
        target_id=region_id,
        accepted=True,
        reverted=False,
        status='accepted',
        guidance_tier=guidance.tier if guidance else 'code_only',
        changed_files=changed,
        ab_verdict=verdict,
    )
