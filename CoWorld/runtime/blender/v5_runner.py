"""Blender worker. Build and evidence collection run in separate sandboxes."""

import hashlib
import json
import math
import os
import re
import sys
import time
import traceback
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

AXIS = Matrix.Rotation(math.pi / 2, 4, 'X')
ROOT, OUT = (Path(p) for p in sys.argv[-3:-1])


def world(pt):
    return AXIS @ Vector(pt)


def logical(pt):
    return AXIS.inverted() @ pt


def _logical_array(pts_np):
    """Exact inverse of AXIS (+90 deg X): (wx, wy, wz) -> (wx, wz, -wy)."""
    out = np.empty_like(pts_np)
    out[:, 0] = pts_np[:, 0]
    out[:, 1] = pts_np[:, 2]
    out[:, 2] = -pts_np[:, 1]
    return out


def _world_array(log_np):
    """Exact AXIS (+90 deg X): (x, y, z) -> (x, -z, y)."""
    out = np.empty_like(log_np)
    out[:, 0] = log_np[:, 0]
    out[:, 1] = -log_np[:, 2]
    out[:, 2] = log_np[:, 1]
    return out


def _aabb_point_dist_sq(p, bounds):
    dx = bounds[0][0] - p[0] if p[0] < bounds[0][0] else (p[0] - bounds[0][1] if p[0] > bounds[0][1] else 0.0)
    dy = bounds[1][0] - p[1] if p[1] < bounds[1][0] else (p[1] - bounds[1][1] if p[1] > bounds[1][1] else 0.0)
    dz = bounds[2][0] - p[2] if p[2] < bounds[2][0] else (p[2] - bounds[2][1] if p[2] > bounds[2][1] else 0.0)
    return dx * dx + dy * dy + dz * dz


def _animated(block):
    ad = getattr(block, 'animation_data', None)
    return bool(ad and (ad.action or ad.drivers or ad.nla_tracks))


def _is_dynamic_object(obj):
    # Cache only self-contained meshes. A stationary object can depend on a
    # moving Boolean cutter, a collection, a simulation or a procedural graph.
    if obj.type != 'MESH' or obj.modifiers or obj.particle_systems:
        return True
    cur = obj
    while cur is not None:
        data = cur.data
        if (_animated(cur) or cur.constraints or cur.rigid_body or cur.parent_type != 'OBJECT'
                or _animated(data) or _animated(getattr(data, 'shape_keys', None))):
            return True
        cur = cur.parent
    for slot in obj.material_slots:
        mat = slot.material
        tree = getattr(mat, 'node_tree', None)
        if _animated(mat) or _animated(tree) or (tree and any(n.type == 'GROUP' for n in tree.nodes)):
            return True
    return False


def signature(obj):
    tree = obj.node_tree
    if not tree:
        return list(getattr(obj, 'diffuse_color', getattr(obj, 'color', ())))

    def value(x):
        if hasattr(x, 'name'):
            return x.name
        return list(x) if hasattr(x, '__iter__') else str(x)

    return [
        [
            n.type,
            getattr(getattr(n, 'image', None), 'name', None),
            [
                value(i.default_value)
                for i in list(n.inputs) + list(n.outputs)
                if hasattr(i, 'default_value')
            ],
        ]
        for n in tree.nodes
    ] + [
        [link.from_node.name, link.from_socket.name, link.to_node.name, link.to_socket.name]
        for link in tree.links
    ]


def groups():
    result = {}
    for obj in bpy.context.scene.objects:
        if obj.type == 'MESH' and not obj.hide_render and not obj.get('coworld_backdrop'):
            result.setdefault(str(obj.get('coworld_id', '')), []).append(obj)
    return result


def geometry(obj, graph):
    evaluated = obj.evaluated_get(graph)
    mesh = evaluated.to_mesh()
    try:
        mesh.calc_loop_triangles()
        n_verts = len(mesh.vertices)
        n_lt = len(mesh.loop_triangles)
        if n_verts == 0 or n_lt == 0:
            raise ValueError('empty or invalid mesh ' + obj.name)
        co = np.empty(n_verts * 3, dtype=np.float64)
        mesh.vertices.foreach_get('co', co)
        co = co.reshape((n_verts, 3))
        mat_w = np.asarray(evaluated.matrix_world, dtype=np.float64)
        pts_np = co @ mat_w[:3, :3].T + mat_w[:3, 3]
        if not np.all(np.isfinite(pts_np)):
            raise ValueError('empty or invalid mesh ' + obj.name)

        areas = np.empty(n_lt, dtype=np.float64)
        mesh.loop_triangles.foreach_get('area', areas)
        tri_idx = np.empty(n_lt * 3, dtype=np.int32)
        mesh.loop_triangles.foreach_get('vertices', tri_idx)
        tri_np = tri_idx.reshape((n_lt, 3))[areas > 1e-12]
        if tri_np.shape[0] == 0:
            raise ValueError('empty or invalid mesh ' + obj.name)

        tree = BVHTree.FromPolygons(pts_np.tolist(), tri_np.tolist(), all_triangles=True)
        mins = pts_np.min(axis=0)
        maxs = pts_np.max(axis=0)
        bounds = [(float(mins[i]), float(maxs[i])) for i in range(3)]

        mats = [
            (signature(s.material), list(s.material.diffuse_color)) if s.material else None
            for s in obj.material_slots
        ]

        # Canonicalized deterministic hash (0.01 mm quantization, winding/diagonal-flip invariant).
        h = hashlib.sha256()
        h.update(b'v2:')
        q_pts = np.rint(pts_np * 100000.0).astype(np.int64)
        h.update(q_pts.tobytes())

        n_polys = len(mesh.polygons)
        if n_polys:
            loop_totals = np.empty(n_polys, dtype=np.int32)
            mesh.polygons.foreach_get('loop_total', loop_totals)
            mat_indices = np.empty(n_polys, dtype=np.int32)
            mesh.polygons.foreach_get('material_index', mat_indices)
            first_k = int(loop_totals[0])
            if np.all(loop_totals == first_k):
                poly_verts = np.empty(n_polys * first_k, dtype=np.int32)
                mesh.polygons.foreach_get('vertices', poly_verts)
                pv = np.sort(poly_verts.reshape((n_polys, first_k)), axis=1)
                row_view = np.ascontiguousarray(pv).view(np.dtype((np.void, pv.dtype.itemsize * first_k))).ravel()
                pv_sorted = np.sort(row_view)
                h.update(pv_sorted.tobytes())
            else:
                canon_polys = sorted(tuple(sorted(p.vertices)) for p in mesh.polygons)
                h.update(repr(canon_polys).encode())
            h.update(mat_indices.tobytes())

        for layer in mesh.uv_layers:
            n_uv = len(layer.data)
            if n_uv:
                uv_buf = np.empty(n_uv * 2, dtype=np.float64)
                layer.data.foreach_get('uv', uv_buf)
                h.update(np.rint(uv_buf * 100000.0).astype(np.int64).tobytes())
        h.update(repr(mats).encode())
        key = h.hexdigest()

        # Vectorized closed-manifold edge parity check (every undirected edge appears an even >=2 times).
        edges = np.vstack((tri_np[:, [0, 1]], tri_np[:, [1, 2]], tri_np[:, [2, 0]]))
        edges.sort(axis=1)
        stride = np.int64(n_verts + 1)
        edge_keys = edges[:, 0].astype(np.int64) * stride + edges[:, 1].astype(np.int64)
        _, counts = np.unique(edge_keys, return_counts=True)
        is_closed = bool(counts.size) and bool(np.all((counts >= 2) & ((counts & 1) == 0)))
        return tree, pts_np, bounds, key, obj.name, tri_np, is_closed
    finally:
        evaluated.to_mesh_clear()


def inside(tree, point):
    # Ray parity also detects a closed surface entirely enclosed by another.
    direction = Vector((1, 0.271, 0.613)).normalized()
    point = Vector(point)
    hits = 0
    while hits < 512:
        hit, _, _, dist = tree.ray_cast(point, direction)
        if hit is None:
            break
        if hits == 0 and dist < 1e-5:
            return False
        point = hit + direction * 0.00001
        hits += 1
    return hits % 2 == 1


def overlap(a, b):
    if any(min(x[1], y[1]) - max(x[0], y[0]) <= 0.001 for x, y in zip(a[2], b[2])):
        return 0
    return len(a[0].overlap(b[0])) or int(inside(a[0], b[1][0]) or inside(b[0], a[1][0]))


def _in_volume_mask(log_pts, v):
    """Vectorized version of in_volume for (N, 3) logical XYZ array."""
    bx, by, bz = v['base']
    sx, sy, sz = v['size']
    dx = log_pts[:, 0] - bx
    dy = log_pts[:, 1] - by
    dz = log_pts[:, 2] - bz
    yaw = math.radians(v['yaw'])
    if yaw != 0.0:
        c, s = math.cos(-yaw), math.sin(-yaw)
        lx = c * dx + s * dz
        lz = -s * dx + c * dz
    else:
        lx, lz = dx, dz
    return (
        (np.abs(lx) <= sx * 0.5 + 0.005)
        & (dy >= -0.005)
        & (dy <= sy + 0.005)
        & (np.abs(lz) <= sz * 0.5 + 0.005)
    )


def in_volume(p, v):
    local = Matrix.Rotation(-math.radians(v['yaw']), 3, 'Y') @ (p - Vector(v['base']))
    x, y, z = v['size']
    return (
        abs(local.x) <= x / 2 + 0.005
        and -0.005 <= local.y <= y + 0.005
        and abs(local.z) <= z / 2 + 0.005
    )


def void_mesh(v):
    w, h, d = v['size']
    rot = Matrix.Rotation(math.radians(v['yaw']), 3, 'Y')
    points = [
        world(Vector(v['base']) + rot @ Vector((x * w * 0.499, y * h, z * d * 0.499)))
        for y in (0.001, 0.999)
        for x, z in ((-1, -1), (1, -1), (1, 1), (-1, 1))
    ]
    faces = [(0, 1, 2, 3), (7, 6, 5, 4)] + [(i, i + 4, (i + 1) % 4 + 4, (i + 1) % 4) for i in range(4)]
    bounds = [(min(p[i] for p in points), max(p[i] for p in points)) for i in range(3)]
    return BVHTree.FromPolygons(points, faces), np.asarray([tuple(p) for p in points], dtype=np.float64), bounds


def cameras():
    return {
        obj['track']: obj for obj in bpy.context.scene.objects if obj.type == 'CAMERA' and 'track' in obj
    }


def nearest_surface(moving, others):
    """Prune part pairs and vertices whose box distance already exceeds the best exact distance."""
    best = math.inf
    pairs = []
    for part in moving:
        for other in others:
            lower = sum(max(0.0, x[0] - y[1], y[0] - x[1]) ** 2 for x, y in zip(part[2], other[2]))
            pairs.append((lower, part, other))
    pairs.sort(key=lambda item: item[0])
    for lower, part, other in pairs:
        if lower >= best * best:
            break
        pts_np = part[1]
        if math.isfinite(best):
            b = other[2]
            dx = np.maximum(0.0, np.maximum(b[0][0] - pts_np[:, 0], pts_np[:, 0] - b[0][1]))
            dy = np.maximum(0.0, np.maximum(b[1][0] - pts_np[:, 1], pts_np[:, 1] - b[1][1]))
            dz = np.maximum(0.0, np.maximum(b[2][0] - pts_np[:, 2], pts_np[:, 2] - b[2][1]))
            cand_pts = pts_np[(dx * dx + dy * dy + dz * dz) < best * best]
        else:
            cand_pts = pts_np
        for row in cand_pts.tolist():
            pt = Vector(row)
            hit = (
                other[0].find_nearest(pt, best)
                if math.isfinite(best)
                else other[0].find_nearest(pt)
            )
            if hit[0] is not None:
                best = min(best, hit[3])
                if best == 0.0:
                    return 0.0
    return best if math.isfinite(best) else None


def contact_evidence(left, right):
    """Bound the intersecting triangle pairs in logical XYZ. This is not penetration depth."""
    pairs = left[0].overlap(right[0])
    evidence = dict(meshes=[left[4], right[4]], intersection='triangles' if pairs else 'containment')
    if pairs:
        limits = [[math.inf, -math.inf] for _ in range(3)]
        for i, j in pairs:
            a = [logical(Vector(left[1][k])) for k in left[5][i]]
            b = [logical(Vector(right[1][k])) for k in right[5][j]]
            for axis, (u, v) in enumerate(zip(zip(*a), zip(*b))):
                limits[axis][0] = min(limits[axis][0], max(min(u), min(v)))
                limits[axis][1] = max(limits[axis][1], min(max(u), max(v)))
        evidence['hit_bounds_xyz_m'] = [[round(c, 5) for c in pair] for pair in limits]
    return evidence


def structural_envelopes(data, nodes):
    """Identify static structures whose solid samples describe bearings or braces.

    Keep the union-of-solids rule for ordinary assets, moving parts, nested
    leaves and links. For a sampled structure, require the full mesh to stay
    inside both its oriented node box and its region. Every sample, reserved
    void, physical contact and pairwise mesh collision is checked separately.
    """
    regions = {r['id']: r for r in data['plan']['regions']}
    moving = {t['node_id'] for t in data['motion']}
    crossings = set()
    braced = set()
    for rel in data['ir']['spatial_relations']:
        a, b = nodes.get(rel['subject']), nodes.get(rel['target'])
        if rel['relation'] == 'crosses':
            crossings.add(rel['subject'])
        if (
            rel['relation'] == 'supported_by'
            and a
            and b
            and a['grounded']
            and b['grounded']
            and a['support']
            and a['support'] == b['support']
            and a['support_y'] is not None
            and b['support_y'] is not None
            and abs(a['support_y'] - b['support_y']) <= 0.001
            and abs(a['base'][1] - b['base'][1]) <= 0.015
        ):
            braced.add(b['prototype_id'])
    envelopes = {}
    for nid, n in nodes.items():
        if (
            n['authoring_mode'] != 'hero_code'
            or not n['grounded']
            or nid in moving
            or n['parent'] != n['region']
            or not n['volumes']
        ):
            continue
        solids = [v for v in n['bounds'] if v['kind'] == 'solid']
        bearings = [
            v for v in solids if v['grounded'] and abs(v['base'][1] - n['base'][1]) <= 0.015
        ]
        span = (
            nid in crossings
            and len(bearings) >= 2
            and any(v.get('passage') for v in n['bounds'] if v['kind'] == 'void')
        )
        brace = (
            n['prototype_id'] in braced
            and n['support']
            and bearings
            and any(v['size'][1] < n['size'][1] for v in bearings)
        )
        if span or brace:
            envelopes[nid] = regions[n['region']]
    return envelopes


def envelope_violation(points, node, solids, region):
    if isinstance(points, np.ndarray):
        if region is None:
            inside_any = np.zeros(points.shape[0], dtype=bool)
            for v in solids:
                inside_any |= _in_volume_mask(points, v)
            bad = np.flatnonzero(~inside_any)
            return Vector(points[int(bad[0])].tolist()) if bad.size else None
        center, size = region['center'], region['extents']
        ok = (
            _in_volume_mask(points, node)
            & (np.abs(points[:, 0] - center[0]) <= size[0] * 0.5 + 0.001)
            & (np.abs(points[:, 2] - center[2]) <= size[2] * 0.5 + 0.001)
        )
        bad = np.flatnonzero(~ok)
        return Vector(points[int(bad[0])].tolist()) if bad.size else None
    if region is None:
        return next((p for p in points if not any(in_volume(p, v) for v in solids)), None)
    center, size = region['center'], region['extents']
    for p in points:
        if not in_volume(p, node) or any(
            abs(p[i] - center[i]) > size[i] / 2 + 0.001 for i in (0, 2)
        ):
            return p
    return None


def validate(data):
    scene = bpy.context.scene
    nodes = {n['id']: n for n in data['instances']}
    meshes = groups()
    missing = sorted(set(nodes) ^ set(meshes))
    errors, stamps, samples = [], {}, []
    relations = data['ir']['spatial_relations']
    contacts = {
        frozenset((r['subject'], r['target'])): r
        for r in relations
        if r['relation'] in ('embedded_in', 'attached_to', 'floats_on')
    }
    voids = [
        (n['id'], v, void_mesh(v))
        for n in nodes.values()
        for v in n['bounds']
        if v['kind'] == 'void'
    ]
    through = {(r['subject'], r['target']) for r in relations if r['relation'] == 'passes_through'}
    envelopes = structural_envelopes(data, nodes)
    supports = {}
    for r in relations:
        if r['relation'] == 'supported_by':
            supports.setdefault(r['subject'], []).append(r['target'])
    motion_by_id = {t['node_id']: t for t in data['motion']}
    dynamic_nids = set(motion_by_id) | {
        nid for nid, objs in meshes.items() if any(_is_dynamic_object(o) for o in objs)
    }
    starts = {}
    static_parts = {}
    static_stamps = {}
    static_support = {}
    static_node_errors = {}
    static_overlap_errors = None
    static_rel_cache = {}
    static_rel_errors = None
    for frame_idx, frame in enumerate(data['frames']):
        print('[V5] validating frame', frame, flush=True)
        scene.frame_set(frame)
        graph = bpy.context.evaluated_depsgraph_get()
        if frame_idx == 0:
            parts = {k: [geometry(o, graph) for o in v] for k, v in meshes.items()}
            for k, plist in parts.items():
                if k not in dynamic_nids:
                    static_parts[k] = plist
                    static_stamps[k] = sorted(p[3] for p in plist)
        else:
            parts = dict(static_parts)
            for k in dynamic_nids:
                if k in meshes:
                    parts[k] = [geometry(o, graph) for o in meshes[k]]
        print('[V5] evaluated mesh parts', sum(map(len, parts.values())), flush=True)
        if frame_idx == 0:
            stamps[str(frame)] = {k: sorted(p[3] for p in v) for k, v in parts.items()}
        else:
            frame_stamps = dict(static_stamps)
            for k in dynamic_nids:
                if k in parts:
                    frame_stamps[k] = sorted(p[3] for p in parts[k])
            stamps[str(frame)] = frame_stamps
        sample = {'frame': frame, 'motion': {}, 'cameras': {}, 'support': {}, 'clearance': {}}
        sorted_valid_nids = sorted(set(parts) & set(nodes))
        for nid in sorted_valid_nids:
            node = nodes[nid]
            targets = supports.get(nid, [])
            is_static_check = (
                frame_idx > 0
                and nid not in dynamic_nids
                and nid in static_support
                and not (set(targets) & dynamic_nids)
                and node.get('support') not in dynamic_nids
            )
            if is_static_check:
                sample['support'][nid] = dict(static_support[nid])
                for err in static_node_errors.get(nid, ()):
                    errors.append(dict(err, frame=frame) if 'frame' in err else dict(err))
                continue

            node_errs = []
            pts_world = np.vstack([part[1] for part in parts[nid]])
            pts_log = _logical_array(pts_world)
            center = Vector(pts_log.mean(axis=0).tolist())
            starts.setdefault(nid, center)
            delta = center - starts[nid]
            track = motion_by_id.get(nid)
            if track:
                others = [tree for other in parts if other != nid for tree in parts[other]]
                sample['motion'][nid] = dict(
                    center=list(center),
                    displacement_m=delta.length,
                    nearest_vertex_to_surface_m=nearest_surface(parts[nid], others),
                )
                if frame in track['frames']:
                    expected = Vector(track['points'][track['frames'].index(frame)]) - Vector(
                        track['points'][0]
                    )
                    if (delta - expected).length > 0.005:
                        node_errs.append(dict(kind='motion_mismatch', ids=[nid], frame=frame))
            else:
                delta = Vector((0, 0, 0))
            for owner, v, void in voids:
                if v['role'] == 'motion_corridor' and owner == nid:
                    continue
                if (nid, owner) in through and v.get('passage'):
                    continue
                if any(overlap(part, void) for part in parts[nid]):
                    node_errs.append(
                        dict(
                            kind='mesh_void_intrusion',
                            ids=[nid, owner],
                            frame=frame,
                            void=v['id'],
                            role=v['role'],
                        )
                    )
            base = float(pts_log[:, 1].min())
            grounded = any(
                v.get('ground_y') is not None and abs(v['base'][1] - base) <= 0.015
                for v in node['bounds']
            )
            support = targets[-1] if targets else (None if grounded else node.get('support'))
            sample['support'][nid] = dict(base_y=base)
            # A multi-bearing structure can rest on terrain and touch other
            # hosts higher up. Check its declared base, then every mesh pair below.
            primary = node.get('support')
            if (
                len(targets) > 1
                and primary in targets
                and node['grounded']
                and (primary in parts or node.get('support_y') is not None)
            ):
                support = primary
                if primary in ('terrain', 'ground') and node.get('support_y') is not None:
                    gap = abs(base - node['support_y'])
                    sample['support'][nid]['gap_m'] = gap
                    if gap > 0.015:
                        node_errs.append(dict(kind='ground_gap', ids=[nid], frame=frame, gap_m=gap))
            if support in parts and node['grounded']:
                contacts_below = pts_world[np.abs(pts_log[:, 1] - base) < 0.002]
                gap = math.inf
                sup_parts = parts[support]
                for row in contacts_below.tolist():
                    wpt = Vector(row)
                    for part in sup_parts:
                        if math.isfinite(gap) and _aabb_point_dist_sq(row, part[2]) >= gap * gap:
                            continue
                        hit = (
                            part[0].find_nearest(wpt, gap)
                            if math.isfinite(gap)
                            else part[0].find_nearest(wpt)
                        )
                        if hit[0] is not None and hit[3] < gap:
                            gap = hit[3]
                            if gap == 0.0:
                                break
                    if gap == 0.0:
                        break
                # A shared explicit floor allows lateral bracing. Require actual
                # mesh contact at the same strict distance as a bottom support.
                other = nodes[support]
                if (
                    gap > 0.015
                    and node.get('support_y') is not None
                    and other.get('support_y') is not None
                    and other['grounded']
                    and abs(base - node['support_y']) <= 0.015
                    and abs(other['support_y'] - node['support_y']) <= 0.001
                    and abs(min(p[2][2][0] for p in parts[support]) - other['support_y']) <= 0.015
                ):
                    side = min(
                        nearest_surface(parts[nid], parts[support]),
                        nearest_surface(parts[support], parts[nid]),
                    )
                    sample['support'][nid].update(bottom_gap_m=gap, lateral_gap_m=side)
                    gap = min(gap, side)
                sample['support'][nid]['gap_m'] = gap
                if gap > 0.015:
                    node_errs.append(
                        dict(
                            kind='support_gap',
                            ids=[nid, support],
                            frame=frame,
                            **sample['support'][nid],
                        )
                    )
            solids = [v for v in node['bounds'] if v['kind'] == 'solid']
            pts_shifted = (
                pts_log - np.array([delta.x, delta.y, delta.z], dtype=np.float64)
                if (delta.x or delta.y or delta.z)
                else pts_log
            )
            violation = envelope_violation(pts_shifted, node, solids, envelopes.get(nid))
            if violation is not None:
                node_errs.append(
                    dict(
                        kind='outside_envelope',
                        ids=[nid],
                        frame=frame,
                        point=[round(x, 5) for x in violation],
                        envelope='node_and_region' if nid in envelopes else 'solids',
                    )
                )
            for volume in solids:
                mask = _in_volume_mask(pts_shifted, volume)
                has_subset = bool(np.any(mask))
                min_sub_y = float(pts_shifted[mask, 1].min()) if has_subset else None
                if has_subset and volume.get('ground_y') is not None:
                    gap = min_sub_y - volume['ground_y']
                    sample['support'][nid].setdefault('ground_gap_m', {})[volume['id']] = gap
                    if abs(gap) > 0.015:
                        node_errs.append(dict(kind='ground_gap', ids=[nid], frame=frame, gap_m=gap))
                # A single long face can span a small structural sample without
                # placing a vertex inside it. Require actual BVH occupancy in
                # that case. Grounded samples still need measured foot heights.
                if not has_subset and nid in envelopes and not volume['grounded']:
                    probe = void_mesh(volume)
                    if any(overlap(part, probe) for part in parts[nid]):
                        continue
                if not has_subset or (
                    volume['grounded']
                    and node['grounded']
                    and abs(min_sub_y - volume['base'][1]) > 0.015
                ):
                    node_errs.append(
                        dict(kind='unsupported_or_missing_solid', ids=[nid], volume=volume['id'])
                    )
            errors.extend(node_errs)
            if (
                frame_idx == 0
                and nid not in dynamic_nids
                and not (set(targets) & dynamic_nids)
                and node.get('support') not in dynamic_nids
            ):
                static_support[nid] = dict(sample['support'][nid])
                static_node_errors[nid] = list(node_errs)

        part_names = sorted(parts)
        if frame_idx == 0:
            static_overlap_errors = []
            for i, a in enumerate(part_names):
                for b in part_names[i + 1 :]:
                    rel = contacts.get(frozenset((a, b)))
                    pair_static = a not in dynamic_nids and b not in dynamic_nids
                    for left in parts[a]:
                        for right in parts[b]:
                            hits = overlap(left, right)
                            if not hits:
                                continue
                            if rel and rel['relation'] == 'floats_on':
                                continue
                            if rel:
                                depths = [
                                    min(x[1], y[1]) - max(x[0], y[0]) for x, y in zip(left[2], right[2])
                                ]
                                lower, upper = rel['allowed_immersion_m'] or (0, 0)
                                depth = min(depths)
                                if lower - rel['tolerance_m'] <= depth <= upper + rel['tolerance_m']:
                                    continue
                            err = dict(
                                kind='l4_mesh_overlap', ids=[a, b], triangle_hits=hits, frame=frame,
                                **contact_evidence(left, right)
                            )
                            errors.append(err)
                            if pair_static:
                                static_overlap_errors.append(err)
        else:
            for err in static_overlap_errors:
                errors.append(dict(err, frame=frame))
            for i, a in enumerate(part_names):
                a_dyn = a in dynamic_nids
                for b in part_names[i + 1 :]:
                    if not a_dyn and b not in dynamic_nids:
                        continue
                    rel = contacts.get(frozenset((a, b)))
                    for left in parts[a]:
                        for right in parts[b]:
                            hits = overlap(left, right)
                            if not hits:
                                continue
                            if rel and rel['relation'] == 'floats_on':
                                continue
                            if rel:
                                depths = [
                                    min(x[1], y[1]) - max(x[0], y[0]) for x, y in zip(left[2], right[2])
                                ]
                                lower, upper = rel['allowed_immersion_m'] or (0, 0)
                                depth = min(depths)
                                if lower - rel['tolerance_m'] <= depth <= upper + rel['tolerance_m']:
                                    continue
                            errors.append(
                                dict(
                                    kind='l4_mesh_overlap', ids=[a, b], triangle_hits=hits, frame=frame,
                                    **contact_evidence(left, right)
                                )
                            )

        if frame_idx == 0:
            static_rel_errors = []
        else:
            for err in static_rel_errors:
                errors.append(dict(err, frame=frame))
        for rel in relations:
            a, b = rel['subject'], rel['target']
            if (
                a not in parts
                or b not in parts
                or rel['relation']
                not in (
                    'clearance_from',
                    'supported_by',
                    'attached_to',
                    'adjacent_to',
                    'floats_on',
                    'embedded_in',
                )
            ):
                continue
            rel_static = a not in dynamic_nids and b not in dynamic_nids
            if frame_idx > 0 and rel_static and rel['id'] in static_rel_cache:
                cached_dist, cached_draft = static_rel_cache[rel['id']]
                sample['clearance'][rel['id']] = cached_dist
                if cached_draft is not None:
                    sample.setdefault('immersion', {})[rel['id']] = cached_draft
                continue
            distance = min(nearest_surface(parts[a], parts[b]), nearest_surface(parts[b], parts[a]))
            sample['clearance'][rel['id']] = distance
            draft = None
            if rel['relation'] == 'floats_on':
                # Blender world Z is logical Y. Use the declared target as surface.
                draft = max(p[2][2][1] for p in parts[b]) - min(p[2][2][0] for p in parts[a])
                sample.setdefault('immersion', {})[rel['id']] = draft
                lo, hi = rel['allowed_immersion_m'] or (0.05, 0.5)
                tol = rel['tolerance_m']
                if not lo - tol - 1e-6 <= draft <= hi + tol + 1e-6:
                    err = dict(kind='invalid_immersion', ids=[a, b], frame=frame,
                               measured_m=draft, allowed_m=[lo, hi])
                    errors.append(err)
                    if frame_idx == 0 and rel_static:
                        static_rel_errors.append(err)
            if rel['relation'] == 'clearance_from':
                failed = distance + 0.001 < rel['min_clearance_m']
            else:
                failed = distance > rel['tolerance_m'] + 0.001 and not any(
                    overlap(left, right) for left in parts[a] for right in parts[b]
                )
            if failed:
                err = dict(kind='mesh_clearance', ids=[a, b], measured_m=distance, frame=frame)
                errors.append(err)
                if frame_idx == 0 and rel_static:
                    static_rel_errors.append(err)
            if frame_idx == 0 and rel_static:
                static_rel_cache[rel['id']] = (distance, draft)
        if set(cameras()) != set(range(len(data['cameras']))):
            errors.append(dict(kind='missing_camera'))
        for i, cam in cameras().items():
            p = cam.matrix_world.translation
            p_xyz = (float(p[0]), float(p[1]), float(p[2]))
            path = data['cameras'][i]
            if frame in path['frames']:
                planned = path['points'][path['frames'].index(frame)]
                if (world(planned) - p).length > 0.001:
                    errors.append(dict(kind='camera_mismatch', camera=i, frame=frame))
            nearest_dist = math.inf
            nearest_nid = None
            nearest_obj = None
            inside_nid = None
            inside_obj = None
            for oid, objects in parts.items():
                for t in objects:
                    in_bb = _in_bbox(p, t[2])
                    if not in_bb and math.isfinite(nearest_dist):
                        if _aabb_point_dist_sq(p_xyz, t[2]) >= nearest_dist * nearest_dist:
                            continue
                    hit = (
                        t[0].find_nearest(p, nearest_dist)
                        if math.isfinite(nearest_dist)
                        else t[0].find_nearest(p)
                    )
                    if hit[0] is not None and hit[3] < nearest_dist:
                        nearest_dist = hit[3]
                        nearest_nid = oid
                        nearest_obj = t[4]
                    if inside_nid is None and t[6] and in_bb:
                        parities = [_ray_parity(t[0], p, ray_dir) for ray_dir in PARITY_DIRS]
                        valid_p = [val for val in parities if val is not None]
                        if valid_p and all(valid_p):
                            inside_nid = oid
                            inside_obj = t[4]
            clearance = nearest_dist
            sample['cameras'][str(i)] = dict(position=list(logical(p)), clearance_m=clearance)
            if clearance < 0.35 or inside_nid is not None:
                is_inside = inside_nid is not None
                culprit = inside_nid if is_inside else nearest_nid
                errors.append(
                    dict(
                        kind='camera_collision',
                        camera=i,
                        frame=frame,
                        ids=[culprit] if culprit else [],
                        mesh=inside_obj if is_inside else nearest_obj,
                        clearance_m=round(clearance, 4),
                        position=[round(float(c), 4) for c in logical(p)],
                        reason='inside_closed_solid' if is_inside else 'clearance',
                    )
                )
        samples.append(sample)
    for track in data['motion']:
        if not any(
            s['motion'].get(track['node_id'], {}).get('displacement_m', 0) > 0.0001 for s in samples
        ):
            errors.append(dict(kind='no_displacement', ids=[track['node_id']]))
    passed = bool(meshes) and not missing and not errors
    return dict(
        status='pass' if passed else 'fail',
        missing_nodes=missing,
        verified_nodes=len(meshes),
        structural_envelopes=sorted(envelopes),
        signatures=stamps,
        samples=samples,
        environment=repr(
            (
                signature(scene.world),
                [
                    (o.data.type, list(o.data.color), o.data.energy, list(map(tuple, o.matrix_world)))
                    for o in scene.objects
                    if o.type == 'LIGHT'
                ],
                (
                    scene.view_settings.view_transform,
                    scene.view_settings.look,
                    round(float(scene.view_settings.exposure), 6),
                    round(float(scene.view_settings.gamma), 6),
                ),
            )
        ),
        l4_mesh_check=dict(
            source='blender_bvhtree', status='verified' if passed else 'failed', conflicts=errors
        ),
    )


def _point_camera(cam_obj, pos, target, fov_deg):
    p = world(pos)
    t = world(target)
    cam_obj.location = p
    direction = t - p
    if direction.length < 1e-6:
        direction = Vector((0.0, 1.0, 0.0))
    cam_obj.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
    cam_obj.data.angle = math.radians(float(fov_deg))


def _make_id_material(name, rgb01):
    mat = bpy.data.materials.new(name)
    if not getattr(mat, 'use_nodes', True):
        mat.use_nodes = True
    if hasattr(mat, 'cycles') and hasattr(mat.cycles, 'emission_sampling'):
        mat.cycles.emission_sampling = 'NONE'
    nt = mat.node_tree
    nt.nodes.clear()
    em = nt.nodes.new('ShaderNodeEmission')
    em.inputs['Color'].default_value = (rgb01[0], rgb01[1], rgb01[2], 1.0)
    em.inputs['Strength'].default_value = 1.0
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    nt.links.new(em.outputs['Emission'], out.inputs['Surface'])
    return mat


def _make_object_id_material(name):
    """Single shared flat-emission ID shader reading per-object `obj.color`.

    Avoids duplicating instanced meshes, iterating polygons in Python, compiling
    hundreds of per-object shaders, and building a Cycles emissive light tree.
    """
    mat = bpy.data.materials.new(name)
    if not getattr(mat, 'use_nodes', True):
        mat.use_nodes = True
    if hasattr(mat, 'cycles') and hasattr(mat.cycles, 'emission_sampling'):
        mat.cycles.emission_sampling = 'NONE'
    nt = mat.node_tree
    nt.nodes.clear()
    info = nt.nodes.new('ShaderNodeObjectInfo')
    em = nt.nodes.new('ShaderNodeEmission')
    em.inputs['Strength'].default_value = 1.0
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    nt.links.new(info.outputs['Color'], em.inputs['Color'])
    nt.links.new(em.outputs['Emission'], out.inputs['Surface'])
    return mat


def _id_to_rgb255(idx: int):
    if not 1 <= idx <= 63**3:
        raise ValueError('mask capacity exceeded')
    return tuple(4 * (1 + (idx - 1) // (63**i) % 63) for i in range(3))


def capture(req):
    out_dir = OUT
    cameras = req.get('cameras', [])
    width = int(req.get('width', 256))
    height = int(req.get('height', 192))
    samples = int(req.get('samples', 8))
    skip_masks = bool(req.get('skip_masks', False))
    denoise = bool(req.get('denoise', False))
    interior = req.get('interior')
    if interior is None:
        meta_file = ROOT / 'world-ir-meta.json'
        if meta_file.is_file():
            try:
                interior = bool(json.loads(meta_file.read_text()).get('ir', {}).get('interior', False))
            except Exception:
                interior = False
        else:
            interior = False
    interior = bool(interior)
    out_dir.mkdir(parents=True, exist_ok=True)

    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    cycles_device = 'CPU'
    cycles_gpu_names = []
    if bool(req.get('use_gpu', False)):
        gpu_enabled = False
        try:
            prefs = bpy.context.preferences.addons['cycles'].preferences
            for backend_type in ('OPTIX', 'CUDA'):
                try:
                    prefs.compute_device_type = backend_type
                    # Probe only the targeted NVIDIA backend so Intel SYCL/HIP probes never run.
                    if hasattr(prefs, 'get_devices_for_type'):
                        gpus = [d for d in prefs.get_devices_for_type(backend_type) if d.type == backend_type]
                    else:
                        prefs.get_devices()
                        gpus = [d for d in prefs.devices if d.type == backend_type]
                    if gpus:
                        for d in prefs.devices:
                            d.use = (d.type == backend_type)
                        scene.cycles.device = 'GPU'
                        cycles_device = backend_type
                        cycles_gpu_names = [str(d.name) for d in gpus]
                        gpu_enabled = True
                        print(f'[V5] capture using Cycles GPU ({backend_type}, {cycles_gpu_names})', flush=True)
                        break
                except Exception:
                    continue
        except Exception as exc:
            print(f'[V5] capture GPU probe failed, falling back to CPU: {exc}', flush=True)
        if not gpu_enabled:
            scene.cycles.device = 'CPU'
            cycles_device = 'CPU'
            cycles_gpu_names = []
            print('[V5] capture GPU unavailable, falling back to CPU', flush=True)
    scene.cycles.samples = samples
    scene.cycles.max_bounces = 6 if interior else 4
    scene.cycles.diffuse_bounces = 3 if interior else 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.transmission_bounces = 4
    scene.cycles.transparent_max_bounces = 4
    scene.cycles.volume_bounces = 0
    if hasattr(scene.cycles, 'caustics_reflective'):
        scene.cycles.caustics_reflective = False
    if hasattr(scene.cycles, 'caustics_refractive'):
        scene.cycles.caustics_refractive = False
    if hasattr(scene.cycles, 'use_adaptive_sampling'):
        scene.cycles.use_adaptive_sampling = samples >= 4
        if samples >= 4 and hasattr(scene.cycles, 'adaptive_threshold'):
            scene.cycles.adaptive_threshold = 0.05
    if hasattr(scene.cycles, 'use_denoising'):
        scene.cycles.use_denoising = denoise
        if denoise and hasattr(scene.cycles, 'denoiser'):
            try:
                scene.cycles.denoiser = 'OPENIMAGEDENOISE'
            except Exception:
                pass
    if hasattr(scene.render, 'use_persistent_data'):
        scene.render.use_persistent_data = True
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGB'

    cam_data = bpy.data.cameras.new('V5CaptureCam')
    cam_data.clip_start = float(req.get('clip_start', 0.10))
    cam_obj = bpy.data.objects.new('V5CaptureCam', cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    temporal = {}
    tracks = {obj['track']: obj for obj in scene.objects if 'track' in obj}

    def select(cam):
        subframe = float(cam.get('subframe', 0.0) or 0.0)
        if subframe > 0.0:
            scene.frame_set(int(cam['frame']), subframe=subframe)
        else:
            scene.frame_set(int(cam['frame']))
        if cam.get('track') is None:
            scene.camera = cam_obj
            _point_camera(cam_obj, cam['position'], cam['target'], cam['fov'])
            if 'coworld_horizon_radius' in scene:
                reach = (cam_obj.location - Vector(scene['coworld_horizon_center'])).length
                cam_data.clip_end = max(cam_data.clip_end, reach + 1.1 * scene['coworld_horizon_radius'])
        else:
            scene.camera = tracks[cam['track']]
        bpy.context.view_layer.update()
        temporal[cam['name']] = dict(
            frame=cam['frame'], position=list(logical(scene.camera.matrix_world.translation))
        )

    rgb_paths = {}
    for cam in cameras:
        select(cam)
        rgb_file = out_dir / f'{cam["name"]}_rgb.png'
        scene.render.filepath = str(rgb_file)
        bpy.ops.render.render(write_still=True)
        rgb_paths[cam['name']] = str(rgb_file)

    if skip_masks:
        return dict(
            rgb_paths=rgb_paths,
            mask_paths={},
            id_palette={},
            owners={},
            temporal=temporal,
            cycles_device=cycles_device,
            cycles_gpu_names=cycles_gpu_names,
        )

    # Instance mask pass: single ObjectInfo flat-emission override with zero bounces,
    # no world/volume/light-tree work, and Raw color management (preserves mesh instancing).
    scene.render.use_compositing = False
    for obj in bpy.context.scene.objects:
        if obj.get('coworld_backdrop') or obj.type == 'LIGHT':
            obj.hide_render = True
        else:
            obj.color = (0.0, 0.0, 0.0, 1.0)
    id_palette, owners = {}, {}
    for nid, objects in sorted(groups().items()):
        for obj in objects:
            idx = len(id_palette) + 1
            rgb = _id_to_rgb255(idx)
            id_palette[obj.name] = list(rgb)
            owners[obj.name] = nid
            obj.color = (rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0, 1.0)

    mask_mat = _make_object_id_material('V5MaskID')
    for vl in scene.view_layers:
        vl.material_override = mask_mat
    scene.world = None
    if hasattr(scene.cycles, 'use_light_tree'):
        scene.cycles.use_light_tree = False
    if hasattr(scene.cycles, 'use_denoising'):
        scene.cycles.use_denoising = False
    scene.cycles.samples = 1
    scene.cycles.max_bounces = 0
    scene.cycles.diffuse_bounces = 0
    scene.cycles.glossy_bounces = 0
    scene.cycles.transmission_bounces = 0
    scene.cycles.transparent_max_bounces = 0
    scene.cycles.volume_bounces = 0
    if hasattr(scene.cycles, 'use_adaptive_sampling'):
        scene.cycles.use_adaptive_sampling = False
    scene.view_settings.view_transform = 'Raw'
    scene.view_settings.look = 'None'
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    scene.render.dither_intensity = 0.0

    mask_paths = {}
    for cam in cameras:
        select(cam)
        mask_file = out_dir / f'{cam["name"]}_mask.png'
        scene.render.filepath = str(mask_file)
        bpy.ops.render.render(write_still=True)
        mask_paths[cam['name']] = str(mask_file)

    return dict(
        rgb_paths=rgb_paths,
        mask_paths=mask_paths,
        id_palette=id_palette,
        owners=owners,
        temporal=temporal,
        cycles_device=cycles_device,
        cycles_gpu_names=cycles_gpu_names,
    )


PARITY_DIRS = (
    Vector((1.0, 0.271, 0.613)).normalized(),
    Vector((-0.731, 0.519, 0.442)).normalized(),
    Vector((0.317, -0.893, 0.319)).normalized(),
    Vector((-0.412, -0.371, -0.832)).normalized(),
    Vector((0.629, 0.713, -0.309)).normalized(),
)


def _reachable_shader_nodes(nt):
    """Return nodes reachable upstream from the active Material Output node."""
    outputs = [n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL']
    if not outputs:
        return list(nt.nodes)
    active = next((n for n in outputs if getattr(n, 'is_active_output', False)), outputs[0])
    visited = set()
    stack = [active]
    while stack:
        node = stack.pop()
        if node in visited:
            continue
        visited.add(node)
        for inp in node.inputs:
            for link in inp.links:
                if link.from_node not in visited:
                    stack.append(link.from_node)
    return list(visited)


def _is_material_transparent(mat):
    """Determine true transparency from shader graph/alpha/transmission (never Blender 5.2 default HASHED)."""
    if mat is None:
        return False
    if mat.get('coworld_transparent'):
        return True
    nt = getattr(mat, 'node_tree', None)
    if not nt:
        return len(mat.diffuse_color) >= 4 and mat.diffuse_color[3] < 0.95
    for node in _reachable_shader_nodes(nt):
        if node.type in ('BSDF_TRANSPARENT', 'BSDF_GLASS', 'BSDF_REFRACTION'):
            return True
        if node.type == 'BSDF_PRINCIPLED':
            for key in ('Transmission', 'Transmission Weight'):
                inp = node.inputs.get(key)
                if inp is not None and (inp.is_linked or float(inp.default_value) > 0.1):
                    return True
            alpha = node.inputs.get('Alpha')
            if alpha is not None and (alpha.is_linked or float(alpha.default_value) < 0.95):
                return True
    return False


def _tris_is_closed(tris_np) -> bool:
    """Vectorized closed-manifold edge-count parity check (exact match to dict loop)."""
    if tris_np is None or len(tris_np) == 0:
        return False
    e0 = tris_np[:, [0, 1]]
    e1 = tris_np[:, [1, 2]]
    e2 = tris_np[:, [2, 0]]
    edges = np.concatenate((e0, e1, e2), axis=0)
    lo = np.minimum(edges[:, 0], edges[:, 1]).astype(np.int64)
    hi = np.maximum(edges[:, 0], edges[:, 1]).astype(np.int64)
    stride = int(tris_np.max()) + 1
    keys = lo * stride + hi
    _, cnts = np.unique(keys, return_counts=True)
    return bool(cnts.size) and bool(np.all((cnts >= 2) & ((cnts & 1) == 0)))


def _ensure_precheck_closed(rec) -> bool:
    val = rec.get('is_closed')
    if val is None:
        val = _tris_is_closed(rec.get('tris_np'))
        rec['is_closed'] = val
        rec.pop('tris_np', None)
    return bool(val)


def _is_material_transparent_cached(mat, cache):
    if mat is None:
        return False
    if cache is None:
        return _is_material_transparent(mat)
    key = mat.as_pointer()
    val = cache.get(key)
    if val is None:
        val = _is_material_transparent(mat)
        cache[key] = val
    return val


def _mesh_eval_for_precheck(obj, graph, mat_cache=None):
    evaluated = obj.evaluated_get(graph)
    mesh = evaluated.to_mesh()
    try:
        mesh.calc_loop_triangles()
        n_verts = len(mesh.vertices)
        n_lt = len(mesh.loop_triangles)
        if n_verts == 0 or n_lt == 0:
            return None
        areas = np.empty(n_lt, dtype=np.float64)
        mesh.loop_triangles.foreach_get('area', areas)
        valid_mask = areas > 1e-12
        if not np.any(valid_mask):
            return None
        co = np.empty(n_verts * 3, dtype=np.float64)
        mesh.vertices.foreach_get('co', co)
        co = co.reshape((n_verts, 3))
        mat_w = np.asarray(evaluated.matrix_world, dtype=np.float64)
        pts_np = co @ mat_w[:3, :3].T + mat_w[:3, 3]
        tri_idx = np.empty(n_lt * 3, dtype=np.int32)
        mesh.loop_triangles.foreach_get('vertices', tri_idx)
        tris_np = tri_idx.reshape((n_lt, 3))[valid_mask]
        tree = BVHTree.FromPolygons(pts_np.tolist(), tris_np.tolist(), all_triangles=True)
        mn = pts_np.min(axis=0)
        mx = pts_np.max(axis=0)
        bounds = [
            (float(mn[0]), float(mx[0])),
            (float(mn[1]), float(mx[1])),
            (float(mn[2]), float(mx[2])),
        ]
        transparent = bool(obj.get('coworld_transparent')) or any(
            _is_material_transparent_cached(slot.material, mat_cache) for slot in obj.material_slots
        )
        # Deterministic evenly spaced surface sample points (triangle centroids) for hollow/concave targets.
        n_valid = len(tris_np)
        step = max(1, n_valid // 24)
        sample_tris = tris_np[::step][:24]
        centroids = (pts_np[sample_tris[:, 0]] + pts_np[sample_tris[:, 1]] + pts_np[sample_tris[:, 2]]) / 3.0
        sample_pts = [Vector((float(c[0]), float(c[1]), float(c[2]))) for c in centroids]
        return dict(
            name=obj.name,
            nid=str(obj.get('coworld_id', '')),
            tree=tree,
            bounds=bounds,
            is_closed=None,
            tris_np=tris_np,
            transparent=transparent,
            sample_pts=sample_pts,
            empty=False,
        )
    finally:
        evaluated.to_mesh_clear()


def _mesh_stub_for_precheck(obj, graph, mat_cache=None):
    """Cheap conservative world-AABB stub; builds full BVH lazily only when a ray or probe intersects."""
    evaluated = obj.evaluated_get(graph)
    bb = getattr(evaluated, 'bound_box', None)
    if not bb:
        return _mesh_eval_for_precheck(obj, graph, mat_cache=mat_cache)
    mw = evaluated.matrix_world
    corners = [mw @ Vector(c) for c in bb]
    bounds = [
        (min(p[0] for p in corners), max(p[0] for p in corners)),
        (min(p[1] for p in corners), max(p[1] for p in corners)),
        (min(p[2] for p in corners), max(p[2] for p in corners)),
    ]
    transparent = bool(obj.get('coworld_transparent')) or any(
        _is_material_transparent_cached(slot.material, mat_cache) for slot in obj.material_slots
    )
    return dict(
        obj=obj,
        name=obj.name,
        nid=str(obj.get('coworld_id', '')),
        tree=None,
        bounds=bounds,
        is_closed=None,
        tris_np=None,
        transparent=transparent,
        sample_pts=None,
        empty=False,
    )


def _ray_parity(tree, origin, direction):
    pt = origin
    hits = 0
    while hits < 256:
        hit, _, _, dist = tree.ray_cast(pt, direction)
        if hit is None:
            break
        if hits == 0 and dist < 1e-5:
            return None  # On boundary surface
        pt = hit + direction * 1e-5
        hits += 1
    return hits % 2 == 1


def _in_bbox(p, bounds, eps=1e-4):
    return all(bounds[i][0] - eps <= p[i] <= bounds[i][1] + eps for i in range(3))


def _point_aabb_dist_sq(p, bounds):
    d2 = 0.0
    for i in range(3):
        v = p[i]
        lo, hi = bounds[i]
        if v < lo:
            dv = lo - v
            d2 += dv * dv
        elif v > hi:
            dv = v - hi
            d2 += dv * dv
    return d2


def _inv_ray(rdir):
    return (
        1.0 / rdir.x if abs(rdir.x) > 1e-12 else (1e18 if rdir.x >= 0.0 else -1e18),
        1.0 / rdir.y if abs(rdir.y) > 1e-12 else (1e18 if rdir.y >= 0.0 else -1e18),
        1.0 / rdir.z if abs(rdir.z) > 1e-12 else (1e18 if rdir.z >= 0.0 else -1e18),
    )


def _ray_hits_aabb(ox, oy, oz, ix, iy, iz, max_d, bounds, eps=1e-4):
    lo0, hi0 = bounds[0]
    t1 = (lo0 - eps - ox) * ix
    t2 = (hi0 + eps - ox) * ix
    if t1 < t2:
        tmin, tmax = t1, t2
    else:
        tmin, tmax = t2, t1
    if tmax < 0.0 or tmin > max_d:
        return False

    lo1, hi1 = bounds[1]
    t1 = (lo1 - eps - oy) * iy
    t2 = (hi1 + eps - oy) * iy
    if t1 < t2:
        if t1 > tmin:
            tmin = t1
        if t2 < tmax:
            tmax = t2
    else:
        if t2 > tmin:
            tmin = t2
        if t1 < tmax:
            tmax = t1
    if tmax < 0.0 or tmin > tmax or tmin > max_d:
        return False

    lo2, hi2 = bounds[2]
    t1 = (lo2 - eps - oz) * iz
    t2 = (hi2 + eps - oz) * iz
    if t1 < t2:
        if t1 > tmin:
            tmin = t1
        if t2 < tmax:
            tmax = t2
    else:
        if t2 > tmin:
            tmin = t2
        if t1 < tmax:
            tmax = t1
    return tmax >= 0.0 and tmin <= tmax and tmin <= max_d


def _frustum_indices(pos_arr, forward, right_v, up_v, tan_half_x, tan_half_y, c_arr, h_arr, eps=1e-3):
    """Conservative 5-plane camera frustum AABB cull; zero false negatives for any ray inside |ndc|<=1, z>0."""
    if len(c_arr) == 0:
        return np.empty(0, dtype=np.intp)
    fwd = np.array([forward.x, forward.y, forward.z], dtype=np.float64)
    rgt = np.array([right_v.x, right_v.y, right_v.z], dtype=np.float64)
    upn = np.array([up_v.x, up_v.y, up_v.z], dtype=np.float64)
    planes = np.array(
        [
            fwd,
            rgt + fwd * tan_half_x,
            -rgt + fwd * tan_half_x,
            upn + fwd * tan_half_y,
            -upn + fwd * tan_half_y,
        ],
        dtype=np.float64,
    )
    dc = c_arr - pos_arr
    proj = dc @ planes.T + h_arr @ np.abs(planes.T)
    return np.flatnonzero(np.all(proj >= -eps, axis=1))


def _iter_batch_aabb_hits(pos_arr, lo_sub, hi_sub, sub_idx, rdirs_np, max_d_np, *, eps=1e-4, chunk=64):
    """Vectorized float64 ray-AABB slab test yielding (entry_indices, tmin_values) sorted by tmin ascending."""
    n_rays = len(rdirs_np)
    if n_rays == 0:
        return
    if len(sub_idx) == 0:
        for _ in range(n_rays):
            yield (), ()
        return
    dx0 = lo_sub[:, 0] - eps - pos_arr[0]
    dx1 = hi_sub[:, 0] + eps - pos_arr[0]
    dy0 = lo_sub[:, 1] - eps - pos_arr[1]
    dy1 = hi_sub[:, 1] + eps - pos_arr[1]
    dz0 = lo_sub[:, 2] - eps - pos_arr[2]
    dz1 = hi_sub[:, 2] + eps - pos_arr[2]
    nz = np.abs(rdirs_np) > 1e-12
    safe = np.where(nz, rdirs_np, 1.0)
    inv = np.where(nz, 1.0 / safe, np.where(rdirs_np >= 0.0, 1e18, -1e18))
    for s in range(0, n_rays, chunk):
        e = min(n_rays, s + chunk)
        ix = inv[s:e, 0:1]
        iy = inv[s:e, 1:2]
        iz = inv[s:e, 2:3]
        tx1 = dx0 * ix
        tx2 = dx1 * ix
        tmin = np.minimum(tx1, tx2)
        tmax = np.maximum(tx1, tx2)
        ty1 = dy0 * iy
        ty2 = dy1 * iy
        tmin = np.maximum(tmin, np.minimum(ty1, ty2))
        tmax = np.minimum(tmax, np.maximum(ty1, ty2))
        tz1 = dz0 * iz
        tz2 = dz1 * iz
        tmin = np.maximum(tmin, np.minimum(tz1, tz2))
        tmax = np.minimum(tmax, np.maximum(tz1, tz2))
        hit = (tmax >= 0.0) & (tmin <= tmax) & (tmin <= max_d_np[s:e, None])
        for row_i in range(e - s):
            cols = np.flatnonzero(hit[row_i])
            if cols.size == 0:
                yield (), ()
            elif cols.size == 1:
                c0 = int(cols[0])
                yield (int(sub_idx[c0]),), (float(tmin[row_i, c0]),)
            else:
                t_vals = tmin[row_i, cols]
                ord_i = np.argsort(t_vals, kind='mergesort')
                yield sub_idx[cols[ord_i]].tolist(), t_vals[ord_i].tolist()


def precheck(req):
    """Pure-script deterministic camera precheck with AABB-lazy BVH, frustum-culled NumPy ray tests, and static caching."""
    t_total = time.perf_counter()
    scene = bpy.context.scene
    cameras_req = req.get('cameras', [])
    width = int(req.get('width', 256))
    height = int(req.get('height', 192))
    aspect = max(1e-3, width / float(max(1, height)))

    meshes_by_id = groups()
    dynamic_objs = {
        obj.name: _is_dynamic_object(obj)
        for objs in meshes_by_id.values()
        for obj in objs
    }
    tracks = {obj['track']: obj for obj in scene.objects if obj.type == 'CAMERA' and 'track' in obj}
    static_cache = {}
    mat_trans_cache = {}
    eval_ms = 0.0
    bvh_ms = 0.0
    per_cam_ms = []
    results = [None] * len(cameras_req)

    # Group cameras by (frame, subframe) so depsgraph stays valid during lazy BVH builds
    # and static meshes are evaluated at most once across all frames.
    by_fkey = {}
    for orig_idx, cam in enumerate(cameras_req):
        frame = int(cam.get('frame', 1))
        subframe = float(cam.get('subframe', 0.0) or 0.0)
        fkey = (frame, round(subframe, 4))
        by_fkey.setdefault(fkey, []).append((orig_idx, cam))

    def ensure_bvh(rec, graph):
        nonlocal bvh_ms
        if rec.get('empty'):
            return None
        tree = rec.get('tree')
        if tree is not None:
            return tree
        tb0 = time.perf_counter()
        built = _mesh_eval_for_precheck(rec['obj'], graph, mat_cache=mat_trans_cache)
        bvh_ms += (time.perf_counter() - tb0) * 1000.0
        if built is None:
            rec['empty'] = True
            return None
        rec.update(built)
        return rec['tree']

    for (frame, subframe), group_cams in by_fkey.items():
        t0 = time.perf_counter()
        if subframe > 0.0:
            scene.frame_set(frame, subframe=subframe)
        else:
            scene.frame_set(frame)
        graph = bpy.context.evaluated_depsgraph_get()
        eval_ms += (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        entries = []
        by_nid = {}
        for nid, objs in sorted(meshes_by_id.items()):
            for obj in objs:
                if not dynamic_objs[obj.name]:
                    rec = static_cache.get(obj.name)
                    if rec is None:
                        rec = _mesh_stub_for_precheck(obj, graph, mat_cache=mat_trans_cache)
                        if rec is not None:
                            static_cache[obj.name] = rec
                else:
                    rec = _mesh_stub_for_precheck(obj, graph, mat_cache=mat_trans_cache)
                if rec is not None and not rec.get('empty'):
                    entries.append(rec)
                    by_nid.setdefault(nid, []).append(rec)
        if entries:
            lo_arr = np.array(
                [[r['bounds'][0][0], r['bounds'][1][0], r['bounds'][2][0]] for r in entries],
                dtype=np.float64,
            )
            hi_arr = np.array(
                [[r['bounds'][0][1], r['bounds'][1][1], r['bounds'][2][1]] for r in entries],
                dtype=np.float64,
            )
            c_arr = 0.5 * (lo_arr + hi_arr)
            h_arr = 0.5 * (hi_arr - lo_arr)
            opaque_mask = np.array([not r['transparent'] for r in entries], dtype=bool)
        else:
            lo_arr = np.empty((0, 3), dtype=np.float64)
            hi_arr = np.empty((0, 3), dtype=np.float64)
            c_arr = np.empty((0, 3), dtype=np.float64)
            h_arr = np.empty((0, 3), dtype=np.float64)
            opaque_mask = np.empty(0, dtype=bool)
        bvh_ms += (time.perf_counter() - t1) * 1000.0

        for orig_idx, cam in group_cams:
            tc0 = time.perf_counter()
            formal = bool(cam.get('formal')) or cam.get('track') is not None
            clip_start = float(cam.get('clip_start', req.get('clip_start', 0.10)))
            if cam.get('track') is not None and cam['track'] in tracks:
                cobj = tracks[cam['track']]
                pos_w = cobj.matrix_world.translation.copy()
                forward = (cobj.matrix_world.to_quaternion() @ Vector((0.0, 0.0, -1.0))).normalized()
                up_v = (cobj.matrix_world.to_quaternion() @ Vector((0.0, 1.0, 0.0))).normalized()
                right_v = forward.cross(up_v).normalized()
                fov_rad = float(cobj.data.angle)
                clip_start = float(getattr(cobj.data, 'clip_start', clip_start))
            else:
                pos_w = world(cam['position'])
                tgt_w = world(cam['target'])
                diff = tgt_w - pos_w
                if diff.length < 1e-6:
                    diff = Vector((0.0, 1.0, 0.0))
                forward = diff.normalized()
                quat = diff.to_track_quat('-Z', 'Y')
                right_v = (quat @ Vector((1.0, 0.0, 0.0))).normalized()
                up_v = (quat @ Vector((0.0, 1.0, 0.0))).normalized()
                fov_rad = math.radians(float(cam.get('fov', 50.0)))

            reasons = []
            uncertain_reasons = []

            # 1. Multi-direction ray parity containment check & nearest surface distance.
            # Vectorized AABB lower-bound distance so distant objects are pruned without BVH builds.
            ox, oy, oz = pos_w.x, pos_w.y, pos_w.z
            pos_arr = np.array([ox, oy, oz], dtype=np.float64)
            nearest_dist = math.inf
            nearest_sq = math.inf
            if entries:
                d_lo = np.maximum(0.0, lo_arr - pos_arr)
                d_hi = np.maximum(0.0, pos_arr - hi_arr)
                d2_arr = np.sum((d_lo + d_hi) ** 2, axis=1)
                order = np.argsort(d2_arr, kind='mergesort')
            else:
                d2_arr = np.empty(0, dtype=np.float64)
                order = ()
            for ei in order:
                d2_lb = float(d2_arr[ei])
                if d2_lb > 1e-7 and d2_lb >= nearest_sq:
                    break
                rec = entries[int(ei)]
                if rec.get('empty'):
                    continue
                tree = ensure_bvh(rec, graph)
                if tree is None:
                    continue
                if _point_aabb_dist_sq(pos_w, rec['bounds']) < nearest_sq:
                    hit = tree.find_nearest(pos_w)
                    if hit[0] is not None and float(hit[3]) < nearest_dist:
                        nearest_dist = float(hit[3])
                        nearest_sq = nearest_dist * nearest_dist
                if not _in_bbox(pos_w, rec['bounds']):
                    continue
                parities = [_ray_parity(tree, pos_w, d) for d in PARITY_DIRS]
                valid_p = [p for p in parities if p is not None]
                odd_count = sum(1 for p in valid_p if p)
                if _ensure_precheck_closed(rec):
                    if valid_p and odd_count == len(valid_p):
                        reasons.append('inside_closed_solid:' + rec['nid'])
                    elif 0 < odd_count < len(valid_p):
                        uncertain_reasons.append('parity_conflict:' + rec['nid'])
                elif odd_count > 0:
                    uncertain_reasons.append('open_mesh_parity:' + rec['nid'])

            # 2. Adaptive near-plane & 4 frustum-corner penetration check (uses actual clip_start, not rigid 0.35m).
            tan_half_x = math.tan(fov_rad * 0.5)
            tan_half_y = tan_half_x / aspect
            half_w = tan_half_x * clip_start
            half_h = tan_half_y * clip_start
            corner_rays = [
                (forward * clip_start + right_v * sx * half_w + up_v * sy * half_h)
                for sx in (-1.0, 1.0)
                for sy in (-1.0, 1.0)
            ]
            near_penetration = False
            if math.isfinite(nearest_dist) and nearest_dist < clip_start * 0.9:
                near_penetration = True
                reasons.append('near_clip_penetration')
            elif entries:
                max_corner_lim = max(vec.length for vec in corner_rays) * 1.05
                near_clip_idx = np.flatnonzero(opaque_mask & (d2_arr <= (max_corner_lim + 1e-3) ** 2))
                if near_clip_idx.size:
                    near_clip_entries = [entries[int(i)] for i in near_clip_idx]
                    for vec in corner_rays:
                        d_len = vec.length
                        d_dir = vec.normalized()
                        ix, iy, iz = _inv_ray(d_dir)
                        d_lim = d_len * 1.05
                        for rec in near_clip_entries:
                            if rec.get('empty') or not _ray_hits_aabb(ox, oy, oz, ix, iy, iz, d_lim, rec['bounds']):
                                continue
                            tree = ensure_bvh(rec, graph)
                            if tree is None:
                                continue
                            hloc, _, _, hdist = tree.ray_cast(pos_w, d_dir, d_lim)
                            if hloc is not None and hdist < d_len:
                                near_penetration = True
                                reasons.append('near_plane_corner_clipped:' + rec['nid'])
                                break
                        if near_penetration:
                            break

            # Precompute frustum subset lazily only if step 3 or step 4 runs.
            vis_idx = None
            lo_vis = None
            hi_vis = None

            def ensure_frustum():
                nonlocal vis_idx, lo_vis, hi_vis
                if vis_idx is None:
                    vis_idx = _frustum_indices(
                        pos_arr, forward, right_v, up_v, tan_half_x, tan_half_y, c_arr, h_arr
                    )
                    lo_vis = lo_arr[vis_idx]
                    hi_vis = hi_arr[vis_idx]

            # 3. Multi-point visible surface check for target_node_id (supports hollow/concave targets & transparent occluders).
            target_nid = cam.get('target_node_id')
            in_frustum_ratio = None
            visible_ratio = None
            transparent_ratio = None
            projected_px = None
            if target_nid and target_nid in by_nid:
                target_recs = [rec for rec in by_nid[target_nid] if ensure_bvh(rec, graph) is not None]
                sample_pts = [pt for rec in target_recs for pt in (rec['sample_pts'] or ())]
                if sample_pts:
                    ensure_frustum()
                    in_frustum = 0
                    visible = 0
                    trans_hits = 0
                    xs, ys = [], []
                    ray_vecs = []
                    ray_dirs = []
                    ray_max_d = []
                    for pt in sample_pts:
                        rel = pt - pos_w
                        z = rel.dot(forward)
                        if z <= clip_start:
                            continue
                        x_ndc = rel.dot(right_v) / (z * tan_half_x)
                        y_ndc = rel.dot(up_v) / (z * tan_half_y)
                        if abs(x_ndc) <= 1.0 and abs(y_ndc) <= 1.0:
                            in_frustum += 1
                            xs.append((x_ndc * 0.5 + 0.5) * width)
                            ys.append((y_ndc * 0.5 + 0.5) * height)
                            dist_pt = rel.length
                            rdir = rel / dist_pt
                            ray_vecs.append(rdir)
                            ray_dirs.append((rdir.x, rdir.y, rdir.z))
                            ray_max_d.append(dist_pt + 0.02)
                    if ray_dirs:
                        rdirs_np = np.array(ray_dirs, dtype=np.float64)
                        max_d_np = np.array(ray_max_d, dtype=np.float64)
                        for r_idx, (cands, tmins) in enumerate(
                            _iter_batch_aabb_hits(pos_arr, lo_vis, hi_vis, vis_idx, rdirs_np, max_d_np)
                        ):
                            rdir = ray_vecs[r_idx]
                            best_d = ray_max_d[r_idx]
                            best_rec = None
                            for k_idx, t_entry in zip(cands, tmins):
                                if t_entry > best_d:
                                    break
                                rec = entries[k_idx]
                                if rec.get('empty'):
                                    continue
                                tree = ensure_bvh(rec, graph)
                                if tree is None:
                                    continue
                                hloc, _, _, hdist = tree.ray_cast(pos_w, rdir, best_d)
                                if hloc is not None and hdist < best_d:
                                    best_d = hdist
                                    best_rec = rec
                            if best_rec is None or best_rec['nid'] == target_nid:
                                visible += 1
                            elif best_rec['transparent']:
                                trans_hits += 1
                    total_pts = float(len(sample_pts))
                    # Also cast a 3x3 screen-space frustum ray grid so close-ups of large flat faces
                    # (whose triangle centroids lie outside the narrow frustum) are detected accurately.
                    g3_ndc = []
                    g3_vecs = []
                    g3_dirs = []
                    for sy_ndc in (-0.35, 0.0, 0.35):
                        for sx_ndc in (-0.35, 0.0, 0.35):
                            rdir = (
                                forward
                                + right_v * (sx_ndc * tan_half_x)
                                + up_v * (sy_ndc * tan_half_y)
                            ).normalized()
                            g3_ndc.append((sx_ndc, sy_ndc))
                            g3_vecs.append(rdir)
                            g3_dirs.append((rdir.x, rdir.y, rdir.z))
                    g3_rdirs_np = np.array(g3_dirs, dtype=np.float64)
                    g3_max_np = np.full(len(g3_dirs), np.inf, dtype=np.float64)
                    for r_idx, (cands, tmins) in enumerate(
                        _iter_batch_aabb_hits(pos_arr, lo_vis, hi_vis, vis_idx, g3_rdirs_np, g3_max_np)
                    ):
                        sx_ndc, sy_ndc = g3_ndc[r_idx]
                        rdir = g3_vecs[r_idx]
                        best_d = math.inf
                        best_rec = None
                        for k_idx, t_entry in zip(cands, tmins):
                            if t_entry > best_d:
                                break
                            rec = entries[k_idx]
                            if rec.get('empty'):
                                continue
                            tree = ensure_bvh(rec, graph)
                            if tree is None:
                                continue
                            hloc, _, _, hdist = (
                                tree.ray_cast(pos_w, rdir, best_d)
                                if math.isfinite(best_d)
                                else tree.ray_cast(pos_w, rdir)
                            )
                            if hloc is not None and hdist > clip_start and hdist < best_d:
                                best_d = hdist
                                best_rec = rec
                        if best_rec is not None and best_rec['nid'] == target_nid:
                            in_frustum += 1
                            visible += 1
                            total_pts += 1.0
                            xs.append((sx_ndc * 0.5 + 0.5) * width)
                            ys.append((sy_ndc * 0.5 + 0.5) * height)
                        elif best_rec is not None and best_rec['transparent']:
                            # Check if target sits behind this transparent occluder along the same screen ray.
                            for trec in target_recs:
                                thit, _, _, tdist = trec['tree'].ray_cast(pos_w, rdir)
                                if thit is not None and tdist > best_d:
                                    in_frustum += 1
                                    trans_hits += 1
                                    total_pts += 1.0
                                    break
                    in_frustum_ratio = round(in_frustum / total_pts, 4)
                    visible_ratio = round(visible / total_pts, 4)
                    transparent_ratio = round(trans_hits / total_pts, 4)
                    if xs and ys:
                        projected_px = [round(max(xs) - min(xs), 2), round(max(ys) - min(ys), 2)]
                    else:
                        projected_px = [0.0, 0.0]
                    if in_frustum == 0:
                        reasons.append('target_out_of_frustum')
                    elif visible == 0 and trans_hits > 0:
                        uncertain_reasons.append('transparent_occluder')
                    elif visible == 0:
                        reasons.append('target_occluded')

            # 4. Near-field foreground occlusion probe for authored/formal cameras (detects posts/parapets blocking the lens).
            near_occlusion_ratio = None
            near_occluders = []
            foreground_occlusion_warning = False
            if (formal and target_nid is None) or req.get('check_near_occlusion'):
                near_thresh = float(req.get('near_occlusion_dist_m', 0.65 if req.get('interior') else 1.8))
                cam_floor_y = logical(pos_w).y - 1.2
                occ_counts = {}
                near_hits = 0
                grid = (-0.70, -0.35, 0.0, 0.35, 0.70)
                if entries:
                    ensure_frustum()
                    near_sel = vis_idx[opaque_mask[vis_idx] & (d2_arr[vis_idx] <= (near_thresh + 1e-3) ** 2)]
                else:
                    near_sel = np.empty(0, dtype=np.intp)
                if near_sel.size:
                    lo_near = lo_arr[near_sel]
                    hi_near = hi_arr[near_sel]
                    g5_vecs = []
                    g5_dirs = []
                    for sy_ndc in grid:
                        for sx_ndc in grid:
                            rdir = (
                                forward
                                + right_v * (sx_ndc * tan_half_x)
                                + up_v * (sy_ndc * tan_half_y)
                            ).normalized()
                            g5_vecs.append(rdir)
                            g5_dirs.append((rdir.x, rdir.y, rdir.z))
                    g5_rdirs_np = np.array(g5_dirs, dtype=np.float64)
                    g5_max_np = np.full(len(g5_dirs), near_thresh, dtype=np.float64)
                    for r_idx, (cands, tmins) in enumerate(
                        _iter_batch_aabb_hits(pos_arr, lo_near, hi_near, near_sel, g5_rdirs_np, g5_max_np)
                    ):
                        rdir = g5_vecs[r_idx]
                        best_d = near_thresh
                        best_rec = None
                        best_hit = None
                        for k_idx, t_entry in zip(cands, tmins):
                            if t_entry > best_d:
                                break
                            rec = entries[k_idx]
                            if rec.get('empty'):
                                continue
                            tree = ensure_bvh(rec, graph)
                            if tree is None:
                                continue
                            hloc, _, _, hdist = tree.ray_cast(pos_w, rdir, best_d)
                            if hloc is not None and hdist > clip_start and hdist < best_d:
                                best_d = hdist
                                best_rec = rec
                                best_hit = hloc
                        if best_rec is not None and best_hit is not None and logical(best_hit).y > cam_floor_y:
                            near_hits += 1
                            occ_counts[best_rec['nid']] = occ_counts.get(best_rec['nid'], 0) + 1
                near_occlusion_ratio = round(near_hits / float(len(grid) * len(grid)), 4)
                near_occluders = [
                    k for k, _ in sorted(occ_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
                ]
                if near_occlusion_ratio >= 0.32 and near_occluders:
                    foreground_occlusion_warning = True
                    uncertain_reasons.append(
                        f'foreground_near_occlusion:{near_occluders[0]}({near_occlusion_ratio:.2f})'
                    )

            if reasons:
                status = 'invalid'
            elif uncertain_reasons:
                status = 'uncertain'
            else:
                status = 'valid'

            per_cam_ms.append((time.perf_counter() - tc0) * 1000.0)
            results[orig_idx] = dict(
                name=cam['name'],
                frame=frame,
                formal=formal,
                auto_replaceable=not formal,
                status=status,
                reasons=reasons + uncertain_reasons,
                target_node_id=target_nid,
                nearest_surface_m=round(nearest_dist, 5) if math.isfinite(nearest_dist) else None,
                clip_start_m=clip_start,
                in_frustum_ratio=in_frustum_ratio,
                visible_ratio=visible_ratio,
                transparent_ratio=transparent_ratio,
                projected_px=projected_px,
                human_scale_clearance_warning=bool(math.isfinite(nearest_dist) and nearest_dist < 0.35),
                near_occlusion_ratio=near_occlusion_ratio,
                near_occluders=near_occluders,
                foreground_occlusion_warning=foreground_occlusion_warning,
            )

    return dict(
        results=results,
        timings_ms=dict(
            eval_ms=round(eval_ms, 3),
            bvh_build_ms=round(bvh_ms, 3),
            per_camera_avg_ms=round(sum(per_cam_ms) / max(1, len(per_cam_ms)), 3),
            total_ms=round((time.perf_counter() - t_total) * 1000.0, 3),
        ),
    )


def _render_software_clay_png(entries, cam, width, height, dest_path):
    """Deterministic BVH-raycast clay/silhouette preview requiring zero OpenGL/EGL."""
    pos_w = world(cam['position'])
    tgt_w = world(cam['target'])
    diff = tgt_w - pos_w
    if diff.length < 1e-6:
        diff = Vector((0.0, 1.0, 0.0))
    quat = diff.to_track_quat('-Z', 'Y')
    forward = diff.normalized()
    right_v = (quat @ Vector((1.0, 0.0, 0.0))).normalized()
    up_v = (quat @ Vector((0.0, 1.0, 0.0))).normalized()
    tan_x = math.tan(math.radians(float(cam.get('fov', 50.0))) * 0.5)
    tan_y = tan_x / max(1e-3, width / float(max(1, height)))
    light_dir = Vector((0.4, 0.6, 0.7)).normalized()

    pixels = [0.0] * (width * height * 4)
    for py in range(height):
        ndc_y = (py + 0.5) / height * 2.0 - 1.0
        for px in range(width):
            ndc_x = (px + 0.5) / width * 2.0 - 1.0
            rdir = (forward + right_v * (ndc_x * tan_x) + up_v * (ndc_y * tan_y)).normalized()
            best_d = math.inf
            best_n = None
            for rec in entries:
                hloc, hnorm, _, hdist = rec['tree'].ray_cast(pos_w, rdir)
                if hloc is not None and hdist < best_d:
                    best_d = hdist
                    best_n = hnorm
            idx = (py * width + px) * 4
            if best_n is None:
                pixels[idx : idx + 4] = [0.12, 0.14, 0.17, 1.0]
            else:
                shade = 0.25 + 0.70 * max(0.0, abs(best_n.normalized().dot(light_dir)))
                pixels[idx : idx + 4] = [shade, shade, shade, 1.0]

    img = bpy.data.images.new('SoftwareClay', width=width, height=height, alpha=False)
    if hasattr(img.pixels, 'foreach_set'):
        img.pixels.foreach_set(pixels)
    else:
        img.pixels[:] = pixels
    img.filepath_raw = str(dest_path)
    img.file_format = 'PNG'
    img.save()
    bpy.data.images.remove(img)


def _srgb_to_linear(channel: float) -> float:
    c = max(0.0, min(1.0, float(channel)))
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _coerce_float(val, default: float, *, lo: float | None = None, hi: float | None = None) -> float:
    out = None
    if isinstance(val, bool) or val is None:
        out = None
    elif isinstance(val, (int, float)):
        if math.isfinite(val):
            out = float(val)
    elif isinstance(val, str):
        try:
            parsed = float(val.strip())
            if math.isfinite(parsed):
                out = parsed
        except ValueError:
            out = None
    elif isinstance(val, (list, tuple)) and val:
        nums = [
            float(x)
            for x in val
            if not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(x)
        ]
        if nums:
            out = sum(nums) / len(nums)
    elif isinstance(val, dict):
        for key in ('value', 'default', 'mean'):
            if key in val:
                return _coerce_float(val[key], default, lo=lo, hi=hi)
        if 'min' in val and 'max' in val:
            a = _coerce_float(val['min'], default)
            b = _coerce_float(val['max'], default)
            out = 0.5 * (a + b)
    if out is None or not math.isfinite(out):
        out = float(default)
    if lo is not None:
        out = max(lo, out)
    if hi is not None:
        out = min(hi, out)
    return out


def _coerce_rgba(val, default=(0.65, 0.52, 0.42, 1.0)) -> tuple[float, float, float, float]:
    fallback = tuple(float(c) for c in default)
    if val is None or isinstance(val, bool):
        return fallback
    if isinstance(val, dict):
        for key in ('rgba', 'rgb', 'hex', 'hex_color', 'base_color', 'color', 'value'):
            if key in val and val[key] is not None:
                return _coerce_rgba(val[key], fallback)
        if all(k in val for k in ('r', 'g', 'b')):
            seq = [val['r'], val['g'], val['b']]
            if 'a' in val and val['a'] is not None:
                seq.append(val['a'])
            return _coerce_rgba(seq, fallback)
        return fallback
    if isinstance(val, str):
        s = val.strip()
        m_hex = re.fullmatch(r'(?:#|0x)?([0-9a-fA-F]{3}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})', s)
        if m_hex:
            h = m_hex.group(1)
            if len(h) == 3:
                h = ''.join(ch * 2 for ch in h)
            r = _srgb_to_linear(int(h[0:2], 16) / 255.0)
            g = _srgb_to_linear(int(h[2:4], 16) / 255.0)
            b = _srgb_to_linear(int(h[4:6], 16) / 255.0)
            a = int(h[6:8], 16) / 255.0 if len(h) == 8 else 1.0
            return (r, g, b, max(0.0, min(1.0, a)))
        m_rgb = re.fullmatch(r'rgba?\s*\(([^)]+)\)', s, flags=re.IGNORECASE)
        if m_rgb:
            parts = [p.strip() for p in m_rgb.group(1).split(',')]
            try:
                nums = [float(p) for p in parts]
            except ValueError:
                return fallback
            return _coerce_rgba(nums, fallback)
        return fallback
    if isinstance(val, (list, tuple)) and len(val) in (3, 4):
        if not all(
            not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(x)
            for x in val
        ):
            return fallback
        nums = [float(x) for x in val]
        if any(c > 1.0 for c in nums[:3]):
            r, g, b = (_srgb_to_linear(c / 255.0) for c in nums[:3])
            a = (nums[3] / 255.0 if nums[3] > 1.0 else nums[3]) if len(nums) == 4 else 1.0
        else:
            r, g, b = (max(0.0, min(1.0, c)) for c in nums[:3])
            a = nums[3] if len(nums) == 4 else 1.0
        return (r, g, b, max(0.0, min(1.0, a)))
    return fallback


def _material_base_color(mspec: dict) -> tuple[float, float, float, float]:
    for key in ('base_color', 'color', 'albedo', 'base_color_hex', 'hex', 'hex_color', 'rgba', 'rgb'):
        if key in mspec and mspec[key] is not None:
            return _coerce_rgba(mspec[key])
    return (0.65, 0.52, 0.42, 1.0)


def preview(req):
    """Tiered S6 preview: clay (Workbench/EEVEE with headless software fallback) or dual-light material preview."""
    t_init = time.perf_counter()
    kind = req.get('kind', 'clay')
    OUT.mkdir(parents=True, exist_ok=True)

    if kind == 'material_dual_light':
        bpy.ops.wm.read_factory_settings(use_empty=True)
        t_load_done = time.perf_counter()
        scene = bpy.context.scene
        long_edge = int(req.get('long_edge_px', 512))
        samples = int(req.get('samples', 6))
        scene.render.engine = 'CYCLES'
        scene.cycles.device = 'CPU'
        scene.cycles.samples = samples
        scene.cycles.max_bounces = 4
        scene.cycles.diffuse_bounces = 2
        scene.cycles.glossy_bounces = 2
        scene.cycles.transmission_bounces = 4
        scene.cycles.transparent_max_bounces = 4
        scene.cycles.volume_bounces = 0
        if hasattr(scene.cycles, 'caustics_reflective'):
            scene.cycles.caustics_reflective = False
        if hasattr(scene.cycles, 'caustics_refractive'):
            scene.cycles.caustics_refractive = False
        if hasattr(scene.cycles, 'use_adaptive_sampling'):
            scene.cycles.use_adaptive_sampling = samples >= 4
            if samples >= 4 and hasattr(scene.cycles, 'adaptive_threshold'):
                scene.cycles.adaptive_threshold = 0.05
        scene.render.resolution_x = long_edge
        scene.render.resolution_y = max(64, int(round(long_edge * 0.75)))
        scene.render.resolution_percentage = 100
        scene.render.image_settings.file_format = 'PNG'
        scene.render.image_settings.color_mode = 'RGB'

        # Apply full S4 lookdev sky, color management, and lights inside isolated preview without modifying formal scene.
        lookdev = req.get('lookdev') or {}
        cm = lookdev.get('color_management') or {}
        if cm.get('view_transform'):
            for cand in (cm['view_transform'], 'Filmic', 'Standard'):
                try:
                    scene.view_settings.view_transform = cand
                    break
                except (TypeError, ValueError):
                    continue
        if cm.get('look'):
            try:
                scene.view_settings.look = cm['look']
            except (TypeError, ValueError):
                pass
        if cm.get('exposure') is not None:
            scene.view_settings.exposure = float(cm['exposure'])
        if cm.get('gamma') is not None:
            scene.view_settings.gamma = float(cm['gamma'])

        scene.world = bpy.data.worlds.new('MatPreviewWorld')
        scene.world.use_nodes = True
        wnt = scene.world.node_tree
        bg = wnt.nodes.get('Background')
        sky = lookdev.get('sky') or {}
        sky_mode = sky.get('mode', 'solid')
        sky_col = sky.get('color_rgba', [0.35, 0.38, 0.42, 1.0])
        if bg:
            bg.inputs[0].default_value = sky_col
            bg.inputs[1].default_value = float(sky.get('strength', 1.0))
        if sky_mode == 'gradient' and bg and sky.get('horizon_rgba'):
            coord = wnt.nodes.new('ShaderNodeTexCoord')
            sep = wnt.nodes.new('ShaderNodeSeparateXYZ')
            ramp = wnt.nodes.new('ShaderNodeValToRGB')
            ramp.color_ramp.elements[0].position = 0.0
            ramp.color_ramp.elements[0].color = sky['horizon_rgba']
            ramp.color_ramp.elements[1].position = 0.45
            ramp.color_ramp.elements[1].color = sky_col
            wnt.links.new(coord.outputs['Generated'], sep.inputs['Vector'])
            wnt.links.new(sep.outputs['Z'], ramp.inputs['Fac'])
            wnt.links.new(ramp.outputs['Color'], bg.inputs['Color'])
        elif sky_mode == 'sky_texture' and bg:
            try:
                tex = wnt.nodes.new('ShaderNodeTexSky')
                for candidate in ('NISHITA', 'HOSEK_WILKIE', 'PREETHAM'):
                    try:
                        tex.sky_type = candidate
                        break
                    except (TypeError, ValueError):
                        continue
                if sky.get('sun_elevation_deg') is not None and hasattr(tex, 'sun_elevation'):
                    tex.sun_elevation = math.radians(float(sky['sun_elevation_deg']))
                if sky.get('sun_rotation_deg') is not None and hasattr(tex, 'sun_rotation'):
                    tex.sun_rotation = math.radians(float(sky['sun_rotation_deg']))
                if hasattr(tex, 'turbidity'):
                    tex.turbidity = float(sky.get('turbidity', 2.2))
                wnt.links.new(tex.outputs['Color'], bg.inputs['Color'])
            except Exception:
                pass

        mspec = req.get('material_spec') or {}
        rep_geom = req.get('rep_geometry', mspec.get('rep_geometry', 'sphere'))
        if rep_geom == 'bevel_box':
            bpy.ops.mesh.primitive_cube_add(size=1.3, location=(0, 0, 0.8))
            sample_obj = bpy.context.active_object
            bev = sample_obj.modifiers.new('Bevel', 'BEVEL')
            bev.width = 0.08
            bev.segments = 3
        elif rep_geom == 'cylinder':
            bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.7, depth=1.4, location=(0, 0, 0.8))
            sample_obj = bpy.context.active_object
        else:
            bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=16, radius=0.8, location=(0, 0, 0.8))
            sample_obj = bpy.context.active_object

        mat = bpy.data.materials.new('PreviewMat')
        mat.use_nodes = True
        mnt = mat.node_tree
        bsdf = mnt.nodes.get('Principled BSDF')
        if bsdf:
            base_col = _material_base_color(mspec)
            bsdf.inputs['Base Color'].default_value = base_col
            if 'Roughness' in bsdf.inputs:
                bsdf.inputs['Roughness'].default_value = _coerce_float(
                    mspec.get('roughness'), 0.55, lo=0.0, hi=1.0
                )
            if 'Metallic' in bsdf.inputs:
                bsdf.inputs['Metallic'].default_value = _coerce_float(
                    mspec.get('metallic'), 0.0, lo=0.0, hi=1.0
                )
            if 'IOR' in bsdf.inputs and mspec.get('ior') is not None:
                bsdf.inputs['IOR'].default_value = _coerce_float(
                    mspec.get('ior'), 1.45, lo=1.0, hi=3.0
                )
            bump_strength = _coerce_float(mspec.get('bump_strength'), 0.0, lo=0.0, hi=1.0)
            uv_scale = _coerce_float(
                req.get('uv_scale', mspec.get('uv_scale', 1.0)), 1.0, lo=0.01, hi=100.0
            )
            if bump_strength > 0.0:
                tcoord = mnt.nodes.new('ShaderNodeTexCoord')
                mapping = mnt.nodes.new('ShaderNodeMapping')
                mapping.inputs['Scale'].default_value = (uv_scale, uv_scale, uv_scale)
                noise = mnt.nodes.new('ShaderNodeTexNoise')
                noise.inputs['Scale'].default_value = 6.0
                bump = mnt.nodes.new('ShaderNodeBump')
                bump.inputs['Strength'].default_value = bump_strength
                mnt.links.new(tcoord.outputs['Object'], mapping.inputs['Vector'])
                mnt.links.new(mapping.outputs['Vector'], noise.inputs['Vector'])
                mnt.links.new(noise.outputs['Fac'], bump.inputs['Height'])
                mnt.links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])
        sample_obj.data.materials.append(mat)

        cam_data = bpy.data.cameras.new('MatPreviewCam')
        cam_obj = bpy.data.objects.new('MatPreviewCam', cam_data)
        scene.collection.objects.link(cam_obj)
        scene.camera = cam_obj
        cam_obj.location = Vector((0.0, -2.6, 1.25))
        cam_obj.rotation_euler = (Vector((0.0, 0.0, 0.8)) - cam_obj.location).to_track_quat('-Z', 'Y').to_euler()

        # Inherit ALL lookdev lights with their true type/energy/color, selecting role=='primary' as the primary check key.
        raw_lights = list(lookdev.get('lights') or [])
        if not raw_lights:
            raw_lights = [
                {
                    'name': 'DefaultSun',
                    'light_type': 'SUN',
                    'color_rgb': [1.0, 0.96, 0.9],
                    'energy': 3.5,
                    'rotation_euler': [0.65, 0.15, 0.45],
                    'role': 'primary',
                }
            ]
        created_lights = []
        primary_entry = None
        for idx_l, lspec in enumerate(raw_lights):
            ltype = lspec.get('light_type', 'SUN')
            ldata = bpy.data.lights.new(lspec.get('name', f'Light_{idx_l}'), ltype)
            ldata.color = tuple(lspec.get('color_rgb', [1.0, 1.0, 1.0]))
            ldata.energy = float(lspec.get('energy', 3.0))
            if ltype == 'SUN' and hasattr(ldata, 'angle') and lspec.get('angle_deg') is not None:
                ldata.angle = math.radians(float(lspec['angle_deg']))
            if ltype == 'AREA' and hasattr(ldata, 'size') and lspec.get('size_m') is not None:
                ldata.size = float(lspec['size_m'])
            lobj = bpy.data.objects.new(lspec.get('name', f'Light_{idx_l}'), ldata)
            lobj.rotation_euler = tuple(lspec.get('rotation_euler', [0.65, 0.15, 0.45]))
            if lspec.get('location') is not None:
                lobj.location = AXIS @ Vector(lspec['location'])
            elif ltype != 'SUN':
                lobj.location = Vector((2.2, -2.0, 2.4))
            scene.collection.objects.link(lobj)
            created_lights.append((lspec, lobj))
            if primary_entry is None and lspec.get('role') == 'primary':
                primary_entry = (lspec, lobj)
        if primary_entry is None:
            primary_entry = created_lights[0]

        t_ren = time.perf_counter()
        p1 = OUT / 'material_primary.png'
        scene.render.filepath = str(p1)
        bpy.ops.render.render(write_still=True)

        # Secondary raking check light (+95 deg azimuth on the primary light only) isolated to preview.
        pspec, pobj = primary_entry
        if pspec.get('light_type', 'SUN') == 'SUN':
            prim_rot = tuple(pobj.rotation_euler)
            pobj.rotation_euler = (min(1.35, prim_rot[0] + 0.35), prim_rot[1], prim_rot[2] + math.radians(95.0))
        else:
            pivot = Vector((0.0, 0.0, 0.8))
            rel = pobj.location - pivot
            if rel.length < 0.5:
                rel = Vector((2.2, -2.0, 1.6))
            pobj.location = pivot + Matrix.Rotation(math.radians(95.0), 3, 'Z') @ rel
            pobj.rotation_euler = (pivot - pobj.location).to_track_quat('-Z', 'Y').to_euler()
        p2 = OUT / 'material_secondary.png'
        scene.render.filepath = str(p2)
        bpy.ops.render.render(write_still=True)
        render_ms = (time.perf_counter() - t_ren) * 1000.0
        return dict(
            kind='material_dual_light',
            engine_used='CYCLES',
            primary_light_name=pobj.name,
            primary_light_type=pspec.get('light_type', 'SUN'),
            primary_rgb=str(p1),
            secondary_rgb=str(p2),
            long_edge_px=long_edge,
            timings_ms=dict(
                init_ms=round((t_load_done - t_init) * 1000.0, 3),
                render_ms=round(render_ms, 3),
            ),
        )

    # Clay geometry preview (S6): attempt Workbench / EEVEE, fall back cleanly on headless Linux.
    bpy.ops.wm.open_mainfile(filepath=str(ROOT / 'scene.blend'), use_scripts=False)
    t_load_done = time.perf_counter()
    scene = bpy.context.scene
    cams = req.get('cameras', [])
    width = int(req.get('width', 256))
    height = int(req.get('height', 192))
    requested_engine = req.get('engine', 'BLENDER_WORKBENCH')
    fallback_used = False
    fallback_reason = None
    engine_used = requested_engine
    image_paths = {}

    t_ren = time.perf_counter()
    try:
        if requested_engine == 'software_silhouette':
            raise RuntimeError(req.get('fallback_reason') or 'requested_software_silhouette')
        # Blender < 4.0 Workbench/EEVEE require an X11 display and terminate the process via GHOST if DISPLAY is unset.
        if (
            requested_engine in ('BLENDER_WORKBENCH', 'BLENDER_EEVEE', 'BLENDER_EEVEE_NEXT')
            and bpy.app.version < (4, 0, 0)
            and not os.environ.get('DISPLAY')
            and not os.environ.get('WAYLAND_DISPLAY')
        ):
            raise RuntimeError('headless_display_unavailable_for_opengl_engine')
        if requested_engine == 'BLENDER_EEVEE':
            for eng in ('BLENDER_EEVEE_NEXT', 'BLENDER_EEVEE'):
                try:
                    scene.render.engine = eng
                    engine_used = eng
                    break
                except (TypeError, ValueError):
                    continue
        else:
            scene.render.engine = requested_engine
        scene.render.resolution_x = width
        scene.render.resolution_y = height
        scene.render.resolution_percentage = 100
        scene.render.image_settings.file_format = 'PNG'
        cam_data = bpy.data.cameras.new('ClayCam')
        cam_obj = bpy.data.objects.new('ClayCam', cam_data)
        scene.collection.objects.link(cam_obj)
        scene.camera = cam_obj
        for cam in cams:
            scene.frame_set(int(cam.get('frame', 1)))
            _point_camera(cam_obj, cam['position'], cam['target'], cam.get('fov', 50.0))
            dest = OUT / f'{cam["name"]}_clay.png'
            scene.render.filepath = str(dest)
            bpy.ops.render.render(write_still=True)
            if not dest.is_file() or dest.stat().st_size == 0:
                raise RuntimeError('empty preview output')
            image_paths[cam['name']] = str(dest)
    except Exception as exc:
        fallback_used = True
        fallback_reason = str(exc).splitlines()[0][:240] or 'headless_opengl_unavailable'
        engine_used = 'software_silhouette'
        image_paths = {}
        frame_cache = {}
        meshes_by_id = groups()
        for cam in cams:
            frame = int(cam.get('frame', 1))
            if frame not in frame_cache:
                scene.frame_set(frame)
                graph = bpy.context.evaluated_depsgraph_get()
                entries = []
                for objs in meshes_by_id.values():
                    for obj in objs:
                        rec = _mesh_eval_for_precheck(obj, graph)
                        if rec is not None:
                            entries.append(rec)
                frame_cache[frame] = entries
            dest = OUT / f'{cam["name"]}_clay.png'
            _render_software_clay_png(frame_cache[frame], cam, min(width, 192), min(height, 144), dest)
            image_paths[cam['name']] = str(dest)

    render_ms = (time.perf_counter() - t_ren) * 1000.0
    return dict(
        kind='clay',
        engine_requested=requested_engine,
        engine_used=engine_used,
        fallback_used=fallback_used,
        fallback_reason=fallback_reason,
        image_paths=image_paths,
        timings_ms=dict(
            load_ms=round((t_load_done - t_init) * 1000.0, 3),
            render_ms=round(render_ms, 3),
        ),
    )


def main():
    action = sys.argv[-1]
    print('[V5] worker entered', flush=True)
    sys.dont_write_bytecode = True
    if action == 'build':
        bpy.ops.wm.read_factory_settings(use_empty=True)
        print('[V5] factory reset complete', flush=True)
        sys.path.insert(0, str(ROOT))
        import scene_main

        print('[V5] building scene', flush=True)
        scene_main.build_scene(bpy.context.scene)
        print('[V5] saving scene.blend', flush=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(OUT / 'scene.blend'))
        report = dict(status='built')
    elif action == 'preview':
        report = preview(json.loads((ROOT / 'request.json').read_text()))
    else:
        print('[V5] reopening scene.blend', flush=True)
        bpy.ops.wm.open_mainfile(filepath=str(ROOT / 'scene.blend'), use_scripts=False)
        if action == 'validate':
            report = validate(json.loads((ROOT / 'world-ir-meta.json').read_text()))
        elif action == 'precheck':
            report = precheck(json.loads((ROOT / 'request.json').read_text()))
        else:
            report = capture(json.loads((ROOT / 'request.json').read_text()))
    print('[V5] writing report', flush=True)
    (OUT / 'report.json').write_text(json.dumps(report, allow_nan=False))
    print('[V5] worker finished', flush=True)


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        # Avoid PulseAudio teardown deadlock when seccomp blocks its wakeup socket.
        if os.environ.get('COWORLD_LANDLOCK_WORKER') == '1':
            os._exit(1)
        raise
    # PulseAudio teardown can deadlock when seccomp blocks its wakeup socket.
    # Only skip native teardown after synchronous saves and report close succeed.
    if os.environ.get('COWORLD_LANDLOCK_WORKER') == '1':
        print('[V5] exiting Landlock worker', flush=True)
        os._exit(0)
