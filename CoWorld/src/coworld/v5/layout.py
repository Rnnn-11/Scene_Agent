"""Compile bounded declarative layouts before applying the ordinary WorldIR gates."""

from collections import Counter

from pydantic import Field, FiniteFloat

from ..contracts import Strict
from ..workspace import canonical
from ..world.ir import WorldIR
from ..world.massing import _corners, _to_local, corners, ir_conflicts
from ..world.placement import PlacementProblem, SearchAxis, solve_placement
from .local_patch import translation_scope


class Array(Strict):
    """The existing static leaves form cell (0,0). Counts include that cell."""

    members: list[str] = Field(min_length=1, max_length=64)
    count_x: int = Field(default=1, ge=1, le=512)
    count_z: int = Field(default=1, ge=1, le=512)
    gap_x: FiniteFloat = Field(default=0, ge=0)
    gap_z: FiniteFloat = Field(default=0, ge=0)


class Slide(Strict):
    """Allow individual conflict repairs along a single axis, including generated copies."""

    member: str
    axis: str = Field(pattern='^[xz]$')
    step_m: FiniteFloat = Field(ge=0.001, le=1)
    steps: int = Field(ge=1, le=8)


class Layout(Strict):
    seat_on_support: list[str] = Field(default_factory=list, max_length=512)
    arrays: list[Array] = Field(default_factory=list, max_length=128)
    slides: list[Slide] = Field(default_factory=list, max_length=64)


INSTRUCTIONS = (
    'Use full XYZ dimensions for region.extents (center +/- extents/2), nodes and volumes. '
    'For regular repetitions prefer layout.arrays. Put only the first cell in ir.nodes. '
    'Example: {"members":["unit","trim"],"count_x":3,"count_z":2,"gap_x":0.2,"gap_z":1}. '
    'Counts include the original. The host computes pitch from the combined rotated footprint '
    'plus edge gap in metres, stepping along positive world X/Z. A cell may contain different '
    'prototypes. Use only static leaves, relative asset geometry and absolute seed volumes. '
    'Copies use IDs <id>_<x>_<z> starting at zero, with original IDs at (0,0). '
    'Each relation whose subject is a member repeats, remapping internal targets and supports. '
    'Keep moving objects explicit. layout.seat_on_support lists grounded static seed IDs '
    'to place at terrain or a single rectangular support top. Set node.support to terrain '
    'or a leaf ID and omit support_y. All copies must fit. No stacked seat requests. '
    'For individually movable decorations optionally supply '
    'layout.slides, e.g. {"member":"unit","axis":"x","step_m":0.1,"steps":3} permits '
    'up to three steps either way per instance to resolve conflicts. Omit for fixed layouts. '
    'Represent contact faces with actual solids, including lateral supports. '
    'Return data only, never Python expressions.'
)


def _pitch(members, array):
    points = []
    for n in members:
        points.extend(_corners(n.base, n.effective_size(), n.yaw))
        for v in n.volumes:
            points.extend(corners(v))
    xs, zs = zip(*points)
    return max(xs) - min(xs) + array.gap_x, max(zs) - min(zs) + array.gap_z


def _move(node, dx, dz):
    for obj in (node, *node.volumes):
        obj.base = [obj.base[0] + dx, obj.base[1], obj.base[2] + dz]


def _seat(scene, members, moving):
    nodes = {n.id: n for n in scene.nodes}
    for k in sorted(members):
        n = nodes[k]
        if (
            not n.grounded
            or not n.editable
            or n.id in moving
            or n.support in moving
            or n.authoring_mode in ('group', 'motion_code')
            or n.support in members
        ):
            raise ValueError(f'invalid seating dependency for {k}')
        if n.support in ('terrain', 'ground'):
            y = scene.terrain.elevation(n.base[0], n.base[2], region=n.region)
        else:
            host = nodes.get(n.support)
            if not host or host.authoring_mode == 'group' or len(host.effective_volumes()) != 1:
                raise ValueError(f'{k} needs a single solid support or terrain')
            v = host.effective_volumes()[0]
            if v.kind != 'solid':
                raise ValueError(f'{k} cannot rest on a void')
            footprint = _corners(n.base, n.effective_size(), n.yaw)
            for bound in n.volumes:
                if bound.kind == 'solid':
                    footprint.extend(corners(bound))
            for x, z in footprint:
                u, _, w = _to_local([x, 0, z], v)
                if abs(u) > v.size[0] / 2 + 0.001 or abs(w) > v.size[2] / 2 + 0.001:
                    raise ValueError(f'{k} footprint exceeds {host.id}')
            y = v.base[1] + v.size[1]
        if n.support_y is not None and abs(n.support_y - y) > 0.001:
            raise ValueError(f'{k} conflicts with locked support_y')
        dy = y - n.base[1]
        n.base[1] = n.support_y = y
        for v in n.volumes:
            v.base[1] += dy


def _rel_signature(r):
    """Canonical geometric constraint key; distinct clearances/tolerances/regions stay distinct."""
    return (
        r.subject,
        r.relation,
        r.target,
        tuple(r.allowed_immersion_m) if r.allowed_immersion_m is not None else None,
        r.min_clearance_m,
        tuple(sorted(r.allowed_regions)),
        r.tolerance_m,
        bool(r.boundary_contract),
    )


def expand(scene, layout):
    """Return a new, flat instance list with unchanged hierarchy and explicit relations."""
    if not layout.arrays and not layout.slides and not layout.seat_on_support:
        return scene, {}
    seeds = {n.id: n for n in scene.nodes}
    if len(seeds) != len(scene.nodes):
        raise ValueError('duplicate layout seed IDs')
    added = sum(len(a.members) * (a.count_x * a.count_z - 1) for a in layout.arrays)
    if (
        sum(
            len(seeds[k].volumes) * (a.count_x * a.count_z - 1)
            for a in layout.arrays
            for k in a.members
            if k in seeds
        )
        > 4096
    ):
        raise ValueError('expanded layout exceeds 4096 additional volumes')
    if len(seeds) + added > 512:
        raise ValueError('expanded layout exceeds 512 nodes')
    if any(not isinstance(t.get('node_id'), str) for t in scene.motion_graph):
        raise ValueError('layout needs a valid motion node_id')
    moving = {t['node_id'] for t in scene.motion_graph}
    used = set()
    ids = set(seeds)
    relation_ids = {r.id for r in scene.spatial_relations}
    relation_keys = {_rel_signature(r) for r in scene.spatial_relations}
    volumes = {v.id for n in scene.nodes for v in n.volumes}
    trial = scene.model_copy(deep=True)
    copies = {k: [k] for k in seeds}
    for a in layout.arrays:
        for k in a.members:
            if (
                k not in seeds
                or k in used
                or k in moving
                or seeds[k].authoring_mode in ('motion_code', 'group')
            ):
                raise ValueError(f'array member must be a unique static seed leaf: {k}')
            used.add(k)
        members = [seeds[k] for k in a.members]
        dx, dz = _pitch(members, a)
        seen_seed_rels = set()
        relations = []
        for r in scene.spatial_relations:
            if r.subject not in a.members:
                continue
            rkey = _rel_signature(r)
            if rkey in seen_seed_rels:
                continue
            seen_seed_rels.add(rkey)
            relations.append(r)
        if len(trial.spatial_relations) + len(relations) * (a.count_x * a.count_z - 1) > 4096:
            raise ValueError('expanded layout exceeds 4096 relations')
        for z in range(a.count_z):
            for x in range(a.count_x):
                if x == z == 0:
                    continue
                suffix = f'_{x}_{z}'
                mapping = {k: k + suffix for k in a.members}
                for source in members:
                    n = source.model_copy(deep=True)
                    n.id = mapping[source.id]
                    if n.id in moving:
                        raise ValueError(f'motion requires an explicit seed: {n.id}')
                    if n.id in ids:
                        raise ValueError(f'array ID collision: {n.id}')
                    ids.add(n.id)
                    copies[source.id].append(n.id)
                    n.support = mapping.get(n.support, n.support)
                    _move(n, x * dx, z * dz)
                    for i, v in enumerate(n.volumes):
                        v.id = f'{n.id}/v{i}'
                        if v.id in volumes:
                            raise ValueError(f'array volume ID collision: {v.id}')
                        volumes.add(v.id)
                    trial.nodes.append(n)
                for rel in relations:
                    r = rel.model_copy(deep=True)
                    r.subject = mapping[r.subject]
                    r.target = mapping.get(r.target, r.target)
                    rkey = _rel_signature(r)
                    if rkey in relation_keys:
                        continue
                    relation_keys.add(rkey)
                    cand_id = f'{r.id[:max(1, 64 - len(suffix))]}{suffix}'
                    if cand_id in relation_ids:
                        idx = 2
                        while True:
                            tag = f'{suffix}_{idx}'
                            cand_id = f'{r.id[:max(1, 64 - len(tag))]}{tag}'
                            if cand_id not in relation_ids:
                                break
                            idx += 1
                    r.id = cand_id
                    relation_ids.add(r.id)
                    trial.spatial_relations.append(r)
    if set(layout.seat_on_support) - seeds.keys():
        raise ValueError('seat_on_support must name seed nodes')
    _seat(trial, {k for source in layout.seat_on_support for k in copies[source]}, moving)
    slides = {}
    for s in layout.slides:
        if s.member not in copies or s.member in slides or s.member in layout.seat_on_support:
            raise ValueError(f'slide must name a unique non-seated seed: {s.member}')
        slides.update(dict.fromkeys(copies[s.member], s))
    return WorldIR.model_validate(trial.model_dump()), slides


def solve_slides(proposal, errors, slides):
    """Accept only strict conflict reductions using full scene checks, including cameras."""
    if not errors or not slides:
        return proposal, errors, []
    trial = proposal.model_copy(deep=True)
    scene = trial.ir
    changed = []
    budget = 64
    for original, n in enumerate(scene.nodes):
        s = slides.get(n.id)
        if not s or not errors or budget < 2 * s.steps + 2:
            continue
        allowed, _ = translation_scope(scene, errors)
        if n.id not in allowed:
            continue
        # Do not shift off a named supporting surface lacking a measured contact constraint.
        if (
            n.support
            and n.support not in ('ground', 'terrain')
            and not any(
                r.subject == n.id
                and r.target == n.support
                and r.relation in ('supported_by', 'floats_on')
                for r in scene.spatial_relations
            )
        ):
            continue
        before = Counter(map(canonical, errors))
        seed = n.model_copy(deep=True)
        radius = s.steps * s.step_m
        axis = SearchAxis(name=s.axis, min_val=-radius, max_val=radius, step=s.step_m, preferred=0)
        problem = PlacementProblem(
            object_id=n.id,
            initial_base=[0.0, 0.0, 0.0],
            size=n.effective_size(),
            axes=[axis],
            max_evaluations=2 * s.steps + 2,
        )

        def evaluate(base, size, yaw):
            candidate = seed.model_copy(deep=True)
            _move(candidate, base[0], base[2])
            scene.nodes[original] = candidate
            after = ir_conflicts(scene, trial.plan, cameras=scene.camera_graph)
            ok = (
                not any(seed.id in e['ids'] for e in after)
                and Counter(map(canonical, after)) < before
            )
            return ok, None, [] if ok else ['layout_conflict']

        result = solve_placement(problem, exact_evaluator=evaluate)
        budget -= result.evaluations
        scene.nodes[original] = seed
        if result.selected:
            dx, _, dz = result.selected.base
            _move(seed, dx, dz)
            errors = ir_conflicts(scene, trial.plan, cameras=scene.camera_graph)
            changed.append(dict(node=seed.id, dx=dx, dz=dz))
    return trial, errors, changed
