"""Stage 4 Multi-View Hero Prototype Refinement with anti-diffusion, L4 gates, and real-3D blind A/B."""
import shutil
from pathlib import Path
from typing import Callable, Literal

from pydantic import Field

from ..contracts import Strict
from ..guidance import GuidanceResult, run_visual_guidance
from ..workspace import Failure, filehash, write
from ..world.ir import WorldIR


class BlindABVerdict(Strict):
    """Real 3D render-only blind A/B decision (Qwen target images are never passed to the judge)."""
    winner: Literal['after', 'before', 'tie']
    accepted: bool
    gain: float = 0.0
    geometry: float | None = Field(default=None, ge=0.0, le=1.0)
    material: float | None = Field(default=None, ge=0.0, le=1.0)
    spatial: float | None = Field(default=None, ge=0.0, le=1.0)
    motion: float | None = Field(default=None, ge=0.0, le=1.0)
    remaining_issues: list[str] = Field(default_factory=list)
    reason: str = ''


class RefinementOutcome(Strict):
    stage: Literal['hero_refine', 'region_refine', 'boundary_refine']
    target_id: str
    accepted: bool
    reverted: bool
    status: Literal['accepted', 'reverted_diffusion', 'reverted_gate', 'reverted_ab']
    guidance_tier: str = 'code_only'
    changed_files: list[str] = Field(default_factory=list)
    unauthorized_files: list[str] = Field(default_factory=list)
    gate_errors: list[str] = Field(default_factory=list)
    ab_verdict: BlindABVerdict | None = None


def snapshot_source_hashes(workspace: Path) -> dict[str, str]:
    ws = Path(workspace)
    out = {}
    for p in sorted(ws.rglob('*')):
        if not p.is_file():
            continue
        if '__pycache__' in p.parts or p.suffix in ('.pyc', '.blend', '.log', '.png'):
            continue
        if p.name in ('build.json', 'world-ir-meta.json', 'v5-gates.json'):
            continue
        out[str(p.relative_to(ws))] = filehash(p)
    return out


def backup_files(workspace: Path, rel_paths: list[str]) -> dict[str, bytes | None]:
    ws = Path(workspace)
    snap: dict[str, bytes | None] = {}
    for rel in rel_paths:
        p = ws / rel
        snap[rel] = p.read_bytes() if p.is_file() else None
    return snap


def restore_files(workspace: Path, backup: dict[str, bytes | None], extra_created: list[str] = ()) -> None:
    ws = Path(workspace)
    for rel in extra_created:
        if rel not in backup:
            p = ws / rel
            if p.is_file():
                p.unlink()
    for rel, raw in backup.items():
        p = ws / rel
        if raw is None:
            if p.is_file():
                p.unlink()
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(raw)


def check_scope_diffusion(before: dict[str, str], after: dict[str, str], allowed_paths: set[str]) -> tuple[list[str], list[str]]:
    changed = sorted(
        rel for rel in (set(before) | set(after))
        if before.get(rel) != after.get(rel)
    )
    unauthorized = [rel for rel in changed if rel not in allowed_paths]
    return changed, unauthorized


def build_hero_refinement_packet(
    *,
    ir: WorldIR,
    prototype_id: str,
    source_ref: str,
    source_code: str,
    real_views: dict[str, str],
    guidance: GuidanceResult | None,
) -> dict:
    """Assemble the full multi-view Hero Refinement Input: source + whitebox + StyleBible + neighbors + 4 real views + Qwen target."""
    proto = ir.prototype_map()[prototype_id]
    instances = [n for n in ir.nodes if n.prototype_id == prototype_id]
    regions = {n.region for n in instances}
    neighbors = [
        {'id': n.id, 'region': n.region, 'base': n.base, 'size': n.size, 'yaw': n.yaw}
        for n in ir.nodes
        if n.region in regions and n.prototype_id != prototype_id and n.authoring_mode != 'group'
    ]
    whitebox_constraints = [
        {
            'node_id': n.id,
            'region': n.region,
            'base': n.base,
            'size': n.size,
            'yaw': n.yaw,
            'volumes': [v.model_dump() for v in n.effective_volumes()],
        }
        for n in instances
    ]
    relations = [
        r.model_dump() for r in ir.spatial_relations
        if r.subject in {n.id for n in instances} or r.target in {n.id for n in instances}
    ]
    qwen_block = None
    if guidance is not None and guidance.admitted:
        qwen_block = {
            'target_image': str(Path(guidance.bundle_dir) / 'target.png'),
            'admission_tier': guidance.admission.tier,
            'whitebox_has_priority': True,
            'allowed_uses': guidance.admission.allowed_uses,
            'forbidden_uses': guidance.admission.forbidden_uses,
        }
    return {
        'prototype_id': prototype_id,
        'source_ref': source_ref,
        'current_source': source_code,
        'prototype': proto.model_dump(),
        'whitebox_constraints': whitebox_constraints,
        'spatial_relations': relations,
        'style_bible': ir.style_bible.model_dump() if ir.style_bible else None,
        'neighbors': neighbors,
        'real_views': dict(real_views),  # front / back / side / top real 3D renders
        'qwen_reference': qwen_block,
        'mode': 'render_to_edit' if qwen_block else 'code_only',
    }


def refine_hero_prototype(
    *,
    ir: WorldIR,
    plan,
    backend,
    workspace: Path,
    work_dir: Path,
    prototype_id: str,
    source_ref: str,
    author_fn: Callable[[dict, Path], None],
    ab_judge_fn: Callable[[dict[str, str], dict[str, str], dict], BlindABVerdict],
    daemon=None,
    quality_map=None,
    seed: int = 0,
) -> RefinementOutcome:
    """Execute Stage 4 Hero multi-view refinement with anti-diffusion, L4 gate check and real-3D blind A/B."""
    ws = Path(workspace)
    wd = Path(work_dir)
    wd.mkdir(parents=True, exist_ok=True)
    target_file = ws / source_ref
    if not target_file.is_file():
        raise Failure('missing_source', f'Hero prototype source not found: {target_file}')

    # 1. Capture real 4-view (front/back/side/top) renders + masks BEFORE editing.
    before_cap = backend.capture_views_and_masks(ws, wd / 'before-views', ir=ir, hero_target=prototype_id)

    # 2. Optional Qwen-Image-Edit on hero_front real render (with full ReferenceValidator & code-only fallback).
    guidance: GuidanceResult | None = None
    front_img = before_cap.rgb_paths.get('hero_front') or next(iter(before_cap.rgb_paths.values()), None)
    if daemon is not None and front_img and Path(front_img).is_file():
        proto = ir.prototype_map()[prototype_id]
        front_mask = before_cap.mask_paths.get('hero_front')
        guidance = run_visual_guidance(
            daemon,
            dest_dir=wd / 'reference',
            scope='hero_prototype',
            target_id=prototype_id,
            source_image=front_img,
            source_mask=front_mask,
            style_bible=ir.style_bible,
            style_fallback=ir.style,
            visible_context=f'Hero prototype {prototype_id} ({proto.category}) rendered in scene context with neighbors.',
            refinement_focus=f'{proto.brief}. Checks: {", ".join(proto.checks)}.',
            seed=seed,
        )

    packet = build_hero_refinement_packet(
        ir=ir,
        prototype_id=prototype_id,
        source_ref=source_ref,
        source_code=target_file.read_text(encoding='utf-8'),
        real_views=before_cap.rgb_paths,
        guidance=guidance,
    )
    write(wd / 'hero-packet.json', {k: v for k, v in packet.items() if k != 'current_source'})

    # 3. Snapshot workspace hashes and backup authorized file before invoking coding agent.
    before_hashes = snapshot_source_hashes(ws)
    backup = backup_files(ws, list(before_hashes))
    author_fn(packet, ws)
    after_hashes = snapshot_source_hashes(ws)
    changed, unauthorized = check_scope_diffusion(before_hashes, after_hashes, {source_ref})

    if unauthorized:
        restore_files(ws, backup, extra_created=changed)
        if quality_map is not None and prototype_id in quality_map.entries:
            quality_map.record_repair_outcome(
                prototype_id, accepted=False, gain=0.0,
                remaining_issues=[f'unauthorized_diffusion: {unauthorized}'],
            )
        return RefinementOutcome(
            stage='hero_refine',
            target_id=prototype_id,
            accepted=False,
            reverted=True,
            status='reverted_diffusion',
            guidance_tier=guidance.tier if guidance else 'code_only',
            changed_files=changed,
            unauthorized_files=unauthorized,
        )

    # 4. Rebuild & validate engineering + L4 mesh gates.
    if backend.backend == 'blender':
        # Rebuild scene.blend from updated native python module before gate validation.
        if (ws / 'scene.blend').is_file():
            (ws / 'scene.blend').unlink()
    gate = backend.validate_gates(ws, wd / 'after-gates', ir=ir)
    if not gate.passed:
        restore_files(ws, backup, extra_created=changed)
        if backend.backend == 'blender' and getattr(backend, 'blender_bin', None):
            backend.validate_gates(ws, wd / 'restored-gates', ir=ir)
        if quality_map is not None and prototype_id in quality_map.entries:
            quality_map.record_repair_outcome(
                prototype_id, accepted=False, gain=0.0, remaining_issues=list(gate.errors),
            )
        return RefinementOutcome(
            stage='hero_refine',
            target_id=prototype_id,
            accepted=False,
            reverted=True,
            status='reverted_gate',
            guidance_tier=guidance.tier if guidance else 'code_only',
            changed_files=changed,
            gate_errors=list(gate.errors),
        )

    # 5. Capture real 4-view renders AFTER editing and run strict real-3D-only Blind A/B (never pass Qwen!).
    after_cap = backend.capture_views_and_masks(ws, wd / 'after-views', ir=ir, hero_target=prototype_id)
    verdict = ab_judge_fn(before_cap.rgb_paths, after_cap.rgb_paths, {
        'stage': 'hero_refine',
        'target_id': prototype_id,
        'checks': ir.prototype_map()[prototype_id].checks,
    })
    write(wd / 'ab-verdict.json', verdict.model_dump())

    if not verdict.accepted:
        restore_files(ws, backup, extra_created=changed)
        if backend.backend == 'blender' and getattr(backend, 'blender_bin', None):
            if (ws / 'scene.blend').is_file():
                (ws / 'scene.blend').unlink()
            backend.validate_gates(ws, wd / 'restored-gates', ir=ir)
        if quality_map is not None and prototype_id in quality_map.entries:
            quality_map.record_repair_outcome(
                prototype_id, accepted=False, gain=0.0, remaining_issues=list(verdict.remaining_issues),
            )
        return RefinementOutcome(
            stage='hero_refine',
            target_id=prototype_id,
            accepted=False,
            reverted=True,
            status='reverted_ab',
            guidance_tier=guidance.tier if guidance else 'code_only',
            changed_files=changed,
            ab_verdict=verdict,
        )

    if quality_map is not None and prototype_id in quality_map.entries:
        quality_map.record_repair_outcome(
            prototype_id,
            accepted=True,
            gain=verdict.gain,
            geometry=verdict.geometry,
            material=verdict.material,
            spatial=verdict.spatial,
            motion=verdict.motion,
            remaining_issues=list(verdict.remaining_issues),
        )
    return RefinementOutcome(
        stage='hero_refine',
        target_id=prototype_id,
        accepted=True,
        reverted=False,
        status='accepted',
        guidance_tier=guidance.tier if guidance else 'code_only',
        changed_files=changed,
        ab_verdict=verdict,
    )
