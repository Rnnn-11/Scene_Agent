"""Three-tier Prototype Family -> Prototype -> Instance variation and deterministic repetition diagnostics."""
from typing import Annotated, Literal

from pydantic import Field, model_validator

from ..contracts import Strict

HexColor = Annotated[str, Field(pattern=r'^#[0-9a-fA-F]{6}$')]


class ParametricControls(Strict):
    """Executable part of an asset design. All controls stay within the planned envelope."""
    projection: float = Field(ge=0.7, le=1.0)
    detail_density: float = Field(ge=0.75, le=1.25)
    roughness: float = Field(ge=0.1, le=0.9)
    shape_variation: float = Field(ge=0.0, le=1.0)


class InstanceVariation(Strict):
    """Per-instance deterministic variation knobs across geometry, roof, facade, material, weathering and decor."""
    width_scale: float = Field(default=1.0, gt=0.2, lt=3.0)
    height_scale: float = Field(default=1.0, gt=0.2, lt=3.0)
    floors: int | None = Field(default=None, ge=1, le=64)
    roof_style: Literal[
        'default', 'flat', 'pitched', 'hip', 'gable', 'stepped', 'mansard', 'shed', 'none'
    ] = 'default'
    window_bays: int | None = Field(default=None, ge=0, le=24)
    door_position: Literal['default', 'left', 'center', 'right', 'none'] = 'default'
    balcony: bool = False
    facade_detail: str | None = None
    material_variant: str | None = None
    primary_color: HexColor | None = None
    trim_color: HexColor | None = None
    accent_color: HexColor | None = None
    weathering: float = Field(default=0.15, ge=0.0, le=1.0)
    decor_tags: list[str] = Field(default_factory=list, max_length=8)
    interior_hint: Literal['none', 'dark_depth', 'curtains', 'warm_lit', 'mixed'] = 'dark_depth'
    seed: int = Field(default=0, ge=0)


class PrototypeFamily(Strict):
    """Top-level family grouping multiple distinct Prototypes (A/B/C) with shared parametric variation rules."""
    id: str = Field(pattern=r'^[a-z][a-z0-9_]{0,47}$')
    category: str = Field(min_length=1)
    brief: str = Field(min_length=1)
    prototype_ids: list[str] = Field(min_length=1, max_length=16)
    variation_rules: dict[str, list[str | int | float]] = Field(default_factory=dict)

    @model_validator(mode='after')
    def unique_prototypes(self):
        if len(set(self.prototype_ids)) != len(self.prototype_ids):
            raise ValueError('prototype_ids within a PrototypeFamily must be unique')
        return self


def _instance_signature(node, proto, family_id):
    var = node.variation
    param = proto.parametric
    roof = (
        var.roof_style
        if var and var.roof_style != 'default'
        else (param.archetype if param else 'custom')
    )
    color = (
        (var.primary_color if var and var.primary_color else None)
        or (var.material_variant if var and var.material_variant else None)
        or node.material_variant
        or (param.primary_color if param else 'none')
    )
    facade = (
        (var.facade_detail if var and var.facade_detail else None)
        or (param.facade_detail if param else 'none')
    )
    bays = var.window_bays if var and var.window_bays is not None else round(node.size[0] / 2.2)
    decor = tuple(sorted(var.decor_tags)) if var else ()
    return {
        'id': node.id,
        'prototype_id': node.prototype_id,
        'family_id': family_id,
        'size': [round(node.effective_size()[i], 2) for i in range(3)],
        'roof': roof,
        'color': str(color).lower(),
        'facade': facade,
        'bays': int(bays),
        'decor': decor,
    }


def _pair_similarity(a: dict, b: dict) -> float:
    """Weighted similarity in [0, 1] across prototype identity, silhouette, roof, color/material and fenestration."""
    proto_sim = 1.0 if a['prototype_id'] == b['prototype_id'] else 0.0
    size_ratios = [
        min(a['size'][i], b['size'][i]) / max(a['size'][i], b['size'][i], 1e-6)
        for i in range(3)
    ]
    silhouette_sim = sum(size_ratios) / 3.0
    roof_sim = 1.0 if a['roof'] == b['roof'] else 0.0
    color_sim = 1.0 if a['color'] == b['color'] else 0.0
    fenestration_sim = 1.0 if (a['facade'] == b['facade'] and a['bays'] == b['bays']) else (
        0.5 if a['facade'] == b['facade'] or a['bays'] == b['bays'] else 0.0
    )
    return round(
        0.25 * proto_sim
        + 0.25 * silhouette_sim
        + 0.15 * roof_sim
        + 0.20 * color_sim
        + 0.15 * fenestration_sim,
        4,
    )


def diagnose_repetition(ir, *, window: int = 3, max_similarity: float = 0.85) -> dict:
    """Deterministic zero-token repetition check across consecutive sibling instances in every region."""
    protos = ir.prototype_map()
    family_of: dict[str, str] = {}
    for fam in ir.prototype_families:
        for pid in fam.prototype_ids:
            family_of[pid] = fam.id
    for proto in ir.prototypes:
        if proto.family_id and proto.id not in family_of:
            family_of[proto.id] = proto.family_id

    groups: dict[tuple[str, str], list] = {}
    for node in ir.nodes:
        if node.authoring_mode == 'group' or not node.prototype_id:
            continue
        proto = protos.get(node.prototype_id)
        if proto is None:
            continue
        group_key = family_of.get(proto.id) or f'cat:{proto.category}'
        groups.setdefault((node.region, group_key), []).append((node, proto))

    warnings = []
    adjacent_scores = []
    for (region, group_key), members in sorted(groups.items()):
        if len(members) < 2:
            continue
        # Sort along the dominant horizontal axis (X vs Z) so rows in any orientation are ordered naturally.
        xs = [m[0].base[0] for m in members]
        zs = [m[0].base[2] for m in members]
        axis = 0 if (max(xs) - min(xs)) >= (max(zs) - min(zs)) else 2
        ordered = sorted(members, key=lambda m: (m[0].base[axis], m[0].id))
        sigs = [_instance_signature(n, p, group_key) for n, p in ordered]
        sims = [_pair_similarity(sigs[i], sigs[i + 1]) for i in range(len(sigs) - 1)]
        adjacent_scores.extend(sims)

        if len(ordered) >= window:
            run_start = 0
            while run_start <= len(sigs) - window:
                run_end = run_start
                while run_end < len(sims) and sims[run_end] >= max_similarity:
                    run_end += 1
                run_len = (run_end - run_start) + 1
                if run_len >= window:
                    ids = [sigs[k]['id'] for k in range(run_start, run_end + 1)]
                    mean_sim = round(sum(sims[run_start:run_end]) / max(1, run_end - run_start), 4)
                    warnings.append({
                        'region': region,
                        'group': group_key,
                        'node_ids': ids,
                        'consecutive_count': run_len,
                        'mean_similarity': mean_sim,
                        'reason': 'Consecutive instances have overly similar silhouette, roof, color and fenestration.',
                    })
                    run_start = run_end + 1
                else:
                    run_start += 1

    repetition_score = round(sum(adjacent_scores) / len(adjacent_scores), 4) if adjacent_scores else 0.0
    return {
        'repetition_score': repetition_score,
        'checked_pairs': len(adjacent_scores),
        'warnings': warnings,
        'passed': len(warnings) == 0,
    }
