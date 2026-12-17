"""Resolve static boat-to-bollard attachments through physical mooring lines."""

from ..world.ir import Prototype, RecursiveNode, Volume, WorldIR
from ..world.massing import ir_conflicts
from ..world.spatial import SpatialRelation


def route_lines(scene, plan, errors, *, debug=False):
    if not 1 <= len(errors) <= 8 or len(scene.nodes) + len(errors) > 512:
        return None
    nodes = {n.id: n for n in scene.nodes}
    moving = {t['node_id'] for t in scene.motion_graph}
    pid = 'mooring_line'
    if pid in scene.prototype_map():
        return None
    trial = scene.model_copy(deep=True)
    paths = {}
    radius = 0.022
    for index, error in enumerate(errors):
        if error['kind'] != 'adjacency_gap' or not 0 < error['measured_m'] <= 2:
            return None
        a, b = (nodes[k] for k in error['ids'])
        if not ('boat' in a.id.split('_') and {'bitt', 'bollard'} & set(b.id.split('_'))):
            return None
        if moving & {a.id, b.id} or a.authoring_mode == 'group' or b.authoring_mode == 'group':
            return None
        rel = next(
            (
                r
                for r in trial.spatial_relations
                if r.id == error['relation']
                and r.relation == 'attached_to'
                and (r.subject, r.target) == (a.id, b.id)
            ),
            None,
        )
        if not rel:
            return None
        solids = [[v for v in n.effective_volumes() if v.kind == 'solid'] for n in (a, b)]
        if any(len(v) != 1 or v[0].yaw % 180 != 0 for v in solids):
            return None
        hull, post = (v[0] for v in solids)
        axis = max(
            (0, 2),
            key=lambda i: abs(post.base[i] - hull.base[i]) - (post.size[i] + hull.size[i]) / 2,
        )
        side = 2 - axis
        direction = 1 if post.base[axis] > hull.base[axis] else -1
        if abs(post.base[side] - hull.base[side]) > hull.size[side] / 2 - radius:
            return None
        start = list(hull.base)
        start[side] = post.base[side]
        start[axis] += direction * (hull.size[axis] / 2 - 0.045)
        start[1] += hull.size[1] - 0.025
        end = list(post.base)
        end[1] += post.size[1] * 0.85
        end[axis] -= direction * (post.size[axis] / 2 - 0.045)
        if direction * (end[axis] - start[axis]) <= 0 or end[1] <= start[1]:
            return None
        nid = f'mooring_{index}'
        if nid in nodes or any(nid == r.id for r in plan.regions):
            return None
        trial.spatial_relations.remove(rel)
        for target in (a, b):
            trial.spatial_relations.append(
                SpatialRelation(
                    subject=nid,
                    target=target.id,
                    relation='attached_to',
                    tolerance_m=rel.tolerance_m,
                    note=f'Line for {rel.id}',
                    boundary_contract=rel.boundary_contract,
                )
            )
        if a.region != b.region:
            trial.spatial_relations.append(
                SpatialRelation(
                    subject=nid,
                    target=b.region,
                    relation='crosses',
                    allowed_regions=[a.region, b.region],
                )
            )
        # Try a direct line, then guide it over the quay edge.
        for fraction in (None, 0.5, 0.3, 0.15):
            points = [start, end]
            if fraction:
                guide = list(start)
                guide[axis] += (end[axis] - start[axis]) * fraction
                guide[1] = end[1] - 0.06
                points.insert(1, guide)

            def bounds(pts):
                low = [min(p[i] for p in pts) - radius for i in range(3)]
                size = [max(p[i] for p in pts) + radius - low[i] for i in range(3)]
                return {'base': [low[0] + size[0] / 2, low[1], low[2] + size[2] / 2], 'size': size}

            volumes = [
                Volume(
                    id=f'{nid}/span_{i}',
                    kind='solid',
                    role='rope',
                    grounded=False,
                    **bounds(points[i : i + 2]),
                )
                for i in range(len(points) - 1)
            ]
            line = RecursiveNode(
                id=nid,
                parent=a.region,
                region=a.region,
                depth=1,
                layer='boundary',
                accessible=False,
                grounded=False,
                authoring_mode='parametric',
                prototype_id=pid,
                brief=f'Moor {a.id} to {b.id}',
                checks=['Line touches hull and post'],
                volumes=volumes,
                **bounds(points),
            )
            trial.nodes.append(line)
            after = ir_conflicts(trial, plan, cameras=trial.camera_graph)
            if after == errors[index + 1 :]:
                paths[nid] = [[x - y for x, y in zip(p, line.base, strict=True)] for p in points]
                break
            trial.nodes.pop()
            if debug:
                print('Blocked line', nid, fraction, [e for e in after if e not in errors][:3])
        else:
            return None
    trial.prototypes.append(
        Prototype(
            id=pid,
            category='mooring_rope',
            authoring_mode='parametric',
            brief='Dock lines',
            checks=['Connected at both ends'],
            parametric={
                'archetype': 'prop_solid',
                'material_family': 'fabric',
                'primary_color': '#805734',
            },
            interface_spec={'paths': paths, 'radius': radius},
        )
    )
    result = WorldIR.model_validate(trial.model_dump())
    if ir_conflicts(result, plan, cameras=result.camera_graph):
        return None
    print('Routed mooring lines', len(paths), flush=True)
    return result
