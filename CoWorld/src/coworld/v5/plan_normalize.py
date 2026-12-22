"""Conservative conversions from declared planning conventions to executable bounds."""

from collections import Counter
import re

from ..workspace import Failure, canonical
from ..world.ir import Volume
from ..world.massing import _box_separation_3d, _contained_in_box, _node_top_y, ir_conflicts
from ..world.spatial import SpatialRelation, passage_role


def _dimensions(plan, scene, errors):
    # An explicit global convention and independent centered footprint witnesses
    # are both required. Never infer a convention merely because a layout is large.
    declaration = re.compile(
        r'^\s*region extents are half[- ](?:sizes|dimensions|lengths|extents)(?=\.|$)', re.I
    )
    notes = [s for s in plan.assumptions if re.search(r'\bextents\b', s, re.I)]
    if (
        len(notes) != 1
        or not declaration.match(notes[0])
        or re.search(r'\bextents\b', declaration.sub('', notes[0]), re.I)
    ):
        return []
    regions = {r.id: r for r in plan.regions}
    witnesses = set()
    for n in scene.nodes:
        r = regions[n.region]
        if n.yaw or n.depth != 1 or any(abs(n.base[i] - r.center[i]) > 0.001 for i in (0, 2)):
            continue
        for factor in (1, 2):
            if all(abs(n.effective_size()[i] - factor * r.extents[i]) <= 0.001 for i in (0, 2)):
                if factor == 1:
                    return []
                witnesses.add(r.id)
    if len(witnesses) < 2:
        return []
    for region in plan.regions:
        region.extents = [2 * d for d in region.extents]
    plan.assumptions = [declaration.sub('Region extents are full sizes', s) for s in plan.assumptions]
    return ['full region dimensions']


def _rect(obj):
    size = obj.effective_size() if hasattr(obj, 'effective_size') else obj.size
    return tuple(obj.base[i] + sign * size[i] / 2 for i in (0, 2) for sign in (-1, 1))


def _box(name, rect, y, height, grounded):
    x, X, z, Z = rect
    return Volume(
        id=name,
        kind='solid',
        base=[(x + X) / 2, y, (z + Z) / 2],
        size=[X - x, height, Z - z],
        grounded=grounded,
    )


def _subtract(rect, cut):
    x, X, z, Z = rect
    a, b, c, d = cut
    a, b, c, d = max(x, a), min(X, b), max(z, c), min(Z, d)
    if a >= b or c >= d:
        return [rect]
    return [
        r
        for r in ((x, X, z, c), (x, X, d, Z), (x, a, c, d), (b, X, c, d))
        if r[0] < r[1] and r[2] < r[3]
    ]


def _surface(plan, scene, errors):
    # Only a tracked floating subject crossing a declared passage establishes
    # continuity of its carrier. Cut around the actual solid obstructions.
    nodes = {n.id: n for n in scene.nodes}
    tracks = {t['node_id']: t['points'] for t in scene.motion_graph}
    rels = scene.spatial_relations
    for e in errors:
        if e['kind'] != 'void_intrusion' or not passage_role(e['role']):
            continue
        sheet, owner = (nodes[k] for k in e['ids'])
        proto = scene.prototype_map().get(sheet.prototype_id)
        if (
            not proto
            or not proto.parametric
            or proto.parametric.archetype != 'surface_patch'
            or sheet.authoring_mode != 'parametric'
            or sheet.volumes
            or sheet.grounded
            or sheet.yaw
            or not sheet.editable
            or sheet.effective_size()[1] > 0.05
            or sheet.id in tracks
            or owner.id in tracks
            or not any(
                r.subject == owner.id and r.relation == 'crosses' and r.target == sheet.region
                for r in rels
            )
        ):
            continue
        voids = [v for v in owner.volumes if v.kind == 'void']
        if len(voids) != 1 or voids[0].yaw:
            continue
        opening = voids[0]
        x, X, z, Z = _rect(opening)
        y, h = sheet.base[1], sheet.effective_size()[1]
        if not opening.base[1] < y < y + h < opening.base[1] + opening.size[1]:
            continue
        floats = {r.subject for r in rels if r.relation == 'floats_on' and r.target == sheet.id}
        if not any(
            r.relation == 'passes_through'
            and r.target == owner.id
            and r.subject in floats
            and any(
                x < p[0] < X and z < p[2] < Z and opening.base[1] < p[1] <= y + h
                for p in tracks.get(r.subject, [])
            )
            for r in rels
        ):
            continue
        cuts = {
            v
            for err in errors
            if err['kind'] == 'overlapping_solids' and set(err['ids']) == {sheet.id, owner.id}
            for k, v in zip(err['ids'], err['volumes'])
            if k == owner.id
        }
        obstacles = [v for v in owner.volumes if v.id in cuts]
        if not obstacles or any(
            v.yaw or not v.grounded or v.base[1] > y or v.base[1] + v.size[1] < y + h for v in obstacles
        ):
            continue
        panels = [_rect(sheet)]
        for v in obstacles:
            panels = [part for rect in panels for part in _subtract(rect, _rect(v))]
            if len(panels) > 32:
                return []
        if (
            not panels
            or sum((b - a) * (d - c) for a, b, c, d in panels)
            < 0.9 * sheet.effective_size()[0] * sheet.effective_size()[2]
        ):
            continue
        sheet.volumes = [
            _box(f'{sheet.id}/panel{i}', rect, y, h, False) for i, rect in enumerate(panels)
        ]
        rels.append(SpatialRelation(subject=sheet.id, relation='passes_through', target=owner.id))
        return [sheet.id]
    return []


def _braces(plan, scene, errors):
    """Complete a sparse support proxy up to a shared side face, never move its foot."""
    nodes = {n.id: n for n in scene.nodes}
    gaps = {tuple(e['ids']) for e in errors if e['kind'] == 'adjacency_gap'}
    moving = {t['node_id'] for t in scene.motion_graph}
    changed = []
    for rel in scene.spatial_relations:
        if rel.relation != 'supported_by' or (rel.subject, rel.target) not in gaps:
            continue
        a, b = nodes[rel.subject], nodes[rel.target]
        if a.support != b.support or a.support not in nodes or len(b.volumes) != 1:
            continue
        floor = _node_top_y(nodes[a.support])
        foot = b.volumes[0]
        if (
            not _contained_in_box(foot, b)
            or foot.kind != 'solid'
            or foot.yaw
            or not foot.grounded
            or abs(foot.base[1] - floor) > 0.001
            or any(
                n.yaw
                or not n.grounded
                or not n.editable
                or n.id in moving
                or abs(n.base[1] - floor) > 0.001
                or n.support_y not in (None, floor)
                for n in (a, b)
            )
        ):
            continue
        # Find a unique horizontal separating face inside the nominal support.
        options = []
        for v in a.effective_volumes():
            if v.kind != 'solid' or v.yaw:
                continue
            for i in range(4):
                bounds = list(_rect(b))
                face = _rect(v)[i ^ 1]
                if not bounds[i & ~1] < face < bounds[i | 1]:
                    continue
                bounds[i] = face
                if any(
                    (s - t) * sign < -1e-6 for s, t, sign in zip(_rect(foot), bounds, (1, -1, 1, -1))
                ):
                    continue
                extension = _box(f'{b.id}/brace', bounds, floor, b.effective_size()[1], True)
                if _box_separation_3d(v, extension) <= 0.001:
                    options.append(extension)
        if len(options) == 1:
            a.support_y = b.support_y = floor
            b.volumes.append(options[0])
            changed.append(b.id)
    return changed


def normalize(proposal, errors):
    actions = []
    for convert in (_dimensions, _surface, _braces):
        if not errors:
            break
        trial = proposal.model_copy(deep=True)
        scene = trial.ir
        try:
            changes = convert(trial.plan, scene, errors)
            if not changes:
                continue
            if convert != _dimensions:
                # A generic solid primitive cannot implement these custom bounds.
                for p in scene.prototypes:
                    members = [n for n in scene.nodes if n.prototype_id == p.id]
                    if not any(n.id in changes for n in members) or p.authoring_mode == 'hero_code':
                        continue
                    if (
                        p.authoring_mode != 'parametric'
                        or p.source_ref
                        or p.source_sha256
                        or any(
                            not n.editable or n.id in {t['node_id'] for t in scene.motion_graph}
                            for n in members
                        )
                    ):
                        raise ValueError('protected prototype')
                    p.authoring_mode = 'hero_code'
                    p.interface_spec.setdefault('original_parametric_style', p.parametric.model_dump())
                    p.parametric = None
                    for n in members:
                        n.authoring_mode = 'hero_code'
            trial = type(proposal).model_validate(trial.model_dump())
            scene = trial.ir
            scene.validate_tree(
                trial.plan, allow_pending_groups=any(n.needs_subdivision for n in scene.nodes)
            )
            after = ir_conflicts(scene, trial.plan, cameras=scene.camera_graph)
        except (ValueError, Failure):
            continue
        if Counter(map(canonical, after)) < Counter(map(canonical, errors)):
            actions.append(
                dict(
                    operation=convert.__name__[1:], changes=changes, before=len(errors), after=len(after)
                )
            )
            proposal, errors = trial, after
    return proposal, errors, actions
