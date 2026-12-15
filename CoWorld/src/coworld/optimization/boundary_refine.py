"""Stage 5.5 Cross-Region Coordination via explicit Boundary Contracts."""
from pathlib import Path
from typing import Callable

from pydantic import Field

from ..contracts import Strict
from ..workspace import Failure, write
from ..world.ir import WorldIR, boundary_region_pairs
from ..world.massing import ir_conflicts
from .hero_refine import (
    BlindABVerdict,
    RefinementOutcome,
    backup_files,
    check_scope_diffusion,
    restore_files,
    snapshot_source_hashes,
)


class BoundaryContract(Strict):
    """Temporary scoped joint-edit grant strictly for explicitly related neighbor regions."""
    contract_id: str = Field(min_length=1)
    regions: list[str] = Field(min_length=2, max_length=2)
    relation_ids: list[str] = Field(min_length=1)
    authorized_paths: list[str] = Field(default_factory=list)


def issue_boundary_contract(
    ir: WorldIR,
    region_a: str,
    region_b: str,
    prototype_refs: dict[str, dict[str, str]],
) -> BoundaryContract:
    """Issue a scoped joint-edit contract ONLY if (region_a, region_b) has an explicit SpatialRelation."""
    target_pair = sorted([region_a, region_b])
    pairs = boundary_region_pairs(ir)
    match = next((p for p in pairs if p['regions'] == target_pair), None)
    if match is None:
        raise Failure(
            'unauthorized_boundary_contract',
            f'Regions {target_pair} have no explicit cross-region SpatialRelation in WorldIR',
        )
    allowed_regions = set(target_pair)
    proto_regions: dict[str, set[str]] = {}
    for node in ir.nodes:
        if node.authoring_mode == 'group' or not node.prototype_id:
            continue
        proto_regions.setdefault(node.prototype_id, set()).add(node.region)

    authorized = sorted({
        prototype_refs[pid]['source_ref']
        for pid, regs in proto_regions.items()
        if regs.issubset(allowed_regions) and pid in prototype_refs
    })
    return BoundaryContract(
        contract_id=f'boundary__{target_pair[0]}__{target_pair[1]}',
        regions=target_pair,
        relation_ids=list(match['relation_ids']),
        authorized_paths=authorized,
    )


def coordinate_boundary(
    *,
    ir: WorldIR,
    plan,
    backend,
    workspace: Path,
    work_dir: Path,
    region_a: str,
    region_b: str,
    prototype_refs: dict[str, dict[str, str]],
    author_fn: Callable[[dict, Path], None],
    ab_judge_fn: Callable[[dict[str, str], dict[str, str], dict], BlindABVerdict],
    quality_map=None,
) -> RefinementOutcome:
    """Execute Stage 5.5 cross-region seam/alignment repair with dual-region & whole-scene revalidation."""
    contract = issue_boundary_contract(ir, region_a, region_b, prototype_refs)
    ws = Path(workspace)
    wd = Path(work_dir)
    wd.mkdir(parents=True, exist_ok=True)
    write(wd / 'boundary-contract.json', contract.model_dump())

    before_cap = backend.capture_views_and_masks(ws, wd / 'before-views', ir=ir, interior=ir.interior)
    packet = {
        'contract': contract.model_dump(),
        'relations': [r.model_dump() for r in ir.spatial_relations if r.id in contract.relation_ids],
        'style_bible': ir.style_bible.model_dump() if ir.style_bible else None,
        'real_views': dict(before_cap.rgb_paths),
    }

    before_hashes = snapshot_source_hashes(ws)
    backup = backup_files(ws, list(before_hashes))
    author_fn(packet, ws)
    after_hashes = snapshot_source_hashes(ws)
    changed, unauthorized = check_scope_diffusion(before_hashes, after_hashes, set(contract.authorized_paths))

    if unauthorized:
        restore_files(ws, backup, extra_created=changed)
        if quality_map is not None and contract.contract_id in quality_map.entries:
            quality_map.record_repair_outcome(
                contract.contract_id, accepted=False, gain=0.0,
                remaining_issues=[f'unauthorized_diffusion: {unauthorized}'],
            )
        return RefinementOutcome(
            stage='boundary_refine',
            target_id=contract.contract_id,
            accepted=False,
            reverted=True,
            status='reverted_diffusion',
            changed_files=changed,
            unauthorized_files=unauthorized,
        )

    # Dual-region + whole-scene IR conflict & native gate revalidation.
    dual_conflicts = ir_conflicts(ir, plan, regions=set(contract.regions))
    whole_conflicts = ir_conflicts(ir, plan)
    if backend.backend == 'blender' and (ws / 'scene.blend').is_file():
        (ws / 'scene.blend').unlink()
    gate = backend.validate_gates(ws, wd / 'after-gates', ir=ir)
    gate_errors = list(gate.errors)
    if dual_conflicts or whole_conflicts:
        gate_errors.append(f'ir_conflicts: dual={len(dual_conflicts)}, whole={len(whole_conflicts)}')

    if gate_errors:
        restore_files(ws, backup, extra_created=changed)
        if backend.backend == 'blender' and getattr(backend, 'blender_bin', None):
            backend.validate_gates(ws, wd / 'restored-gates', ir=ir)
        if quality_map is not None and contract.contract_id in quality_map.entries:
            quality_map.record_repair_outcome(
                contract.contract_id, accepted=False, gain=0.0, remaining_issues=gate_errors,
            )
        return RefinementOutcome(
            stage='boundary_refine',
            target_id=contract.contract_id,
            accepted=False,
            reverted=True,
            status='reverted_gate',
            changed_files=changed,
            gate_errors=gate_errors,
        )

    after_cap = backend.capture_views_and_masks(ws, wd / 'after-views', ir=ir, interior=ir.interior)
    verdict = ab_judge_fn(before_cap.rgb_paths, after_cap.rgb_paths, {
        'stage': 'boundary_refine',
        'target_id': contract.contract_id,
        'regions': contract.regions,
    })
    write(wd / 'ab-verdict.json', verdict.model_dump())

    if not verdict.accepted:
        restore_files(ws, backup, extra_created=changed)
        if backend.backend == 'blender' and getattr(backend, 'blender_bin', None):
            if (ws / 'scene.blend').is_file():
                (ws / 'scene.blend').unlink()
            backend.validate_gates(ws, wd / 'restored-gates', ir=ir)
        if quality_map is not None and contract.contract_id in quality_map.entries:
            quality_map.record_repair_outcome(
                contract.contract_id, accepted=False, gain=0.0, remaining_issues=list(verdict.remaining_issues),
            )
        return RefinementOutcome(
            stage='boundary_refine',
            target_id=contract.contract_id,
            accepted=False,
            reverted=True,
            status='reverted_ab',
            changed_files=changed,
            ab_verdict=verdict,
        )

    if quality_map is not None and contract.contract_id in quality_map.entries:
        quality_map.record_repair_outcome(
            contract.contract_id,
            accepted=True,
            gain=verdict.gain,
            geometry=verdict.geometry,
            material=verdict.material,
            spatial=verdict.spatial,
            motion=verdict.motion,
            remaining_issues=list(verdict.remaining_issues),
        )
    return RefinementOutcome(
        stage='boundary_refine',
        target_id=contract.contract_id,
        accepted=True,
        reverted=False,
        status='accepted',
        changed_files=changed,
        ab_verdict=verdict,
    )
