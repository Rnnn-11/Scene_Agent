"""Stage 5.5 Cross-Region Coordination via explicit Boundary Contracts."""

from pathlib import Path
from typing import Callable

from pydantic import Field

from ..contracts import Strict
from ..workspace import Failure, write
from ..world.ir import WorldIR, boundary_region_pairs
from .hero_refine import (
    BlindABVerdict,
    RefinementOutcome,
    transact,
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

    for pid in proto_regions:
        if pid in prototype_refs and prototype_refs[pid]['source_ref'] != f'assets/{pid}.py':
            raise Failure('invalid_source_ref', pid)
    endpoints = {
        nid
        for rel in ir.spatial_relations
        if rel.id in match['relation_ids']
        for nid in (rel.subject, rel.target)
    }
    participants = {
        n.prototype_id
        for n in ir.nodes
        if n.id in endpoints or n.region in endpoints or n.parent in endpoints
    }
    authorized = sorted(
        {
            prototype_refs[pid]['source_ref']
            for pid, regs in proto_regions.items()
            if regs.issubset(allowed_regions)
            and pid in prototype_refs
            and pid in participants
            and all(n.editable for n in ir.nodes if n.prototype_id == pid)
        }
    )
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
    max_repairs=0,
    audit_swap=False,
    p4=None,
) -> RefinementOutcome:
    """Execute Stage 5.5 cross-region seam/alignment repair with dual-region & whole-scene revalidation."""
    contract = issue_boundary_contract(ir, region_a, region_b, prototype_refs)
    neighbors = {r.id: r.neighbors for r in plan.regions}
    if region_a not in neighbors.get(region_b, []) or region_b not in neighbors.get(region_a, []):
        raise Failure('unauthorized_boundary_contract', 'expected adjacent regions')
    ws = Path(workspace)
    wd = Path(work_dir)
    wd.mkdir(parents=True, exist_ok=True)
    write(wd / 'boundary-contract.json', contract.model_dump())

    from ..v5.p4_views import regression
    before_cap = backend.capture_views_and_masks(ws, wd / 'before-views', ir=ir, interior=ir.interior,
        **({'cameras': regression(ir)} if p4 and p4.cfg.active_views else {}))
    packet = {
        'contract': contract.model_dump(),
        'relations': [r.model_dump() for r in ir.spatial_relations if r.id in contract.relation_ids],
        'style_bible': ir.style_bible.model_dump() if ir.style_bible else None,
        'real_views': dict(before_cap.rgb_paths),
    }

    return transact(
        ir=ir,
        plan=plan,
        backend=backend,
        ws=ws,
        wd=wd,
        packet=packet,
        allowed=set(contract.authorized_paths),
        author=author_fn,
        judge=ab_judge_fn,
        before=before_cap,
        stage='boundary_refine',
        target=contract.contract_id,
        qm=quality_map,
        audit_swap=audit_swap,
        p4=p4,
        max_repairs=max_repairs,
    )
