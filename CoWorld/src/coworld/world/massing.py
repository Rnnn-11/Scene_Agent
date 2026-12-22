"""Geometric preflight for the director's volumes, before native module authoring."""
import math
from itertools import combinations

from ..scene_records import artifact
from ..workspace import read, write
from .prototype import diagnose_repetition
from .spatial import attachment_regions, boundary_region_pairs, camera_for_reference, passage_role

CORRIDOR_MIN_HEIGHT = 2.5
CAMERA_CLEARANCE = 0.35


def _corners(base, size, yaw):
    x, _, z = base
    w, _, d = size
    a = math.radians(yaw)
    c, s = math.cos(a), math.sin(a)
    return [(x + i*w*c/2 + j*d*s/2, z - i*w*s/2 + j*d*c/2)
            for i, j in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]


def corners(node):
    return _corners(node.base, node.size, node.yaw)


def _aabb_bounds(base, size, yaw):
    """Level 1 axis-aligned bounding box around an oriented volume."""
    pts = _corners(base, size, yaw)
    xs = [p[0] for p in pts]
    zs = [p[1] for p in pts]
    return (min(xs), base[1], min(zs)), (max(xs), base[1] + size[1], max(zs))


def _aabb_intersects(base_a, size_a, yaw_a, base_b, size_b, yaw_b, tol=0.001):
    """Level 1 fast AABB pre-filter before Level 2 OBB SAT."""
    amin, amax = _aabb_bounds(base_a, size_a, yaw_a)
    bmin, bmax = _aabb_bounds(base_b, size_b, yaw_b)
    return all(min(amax[i], bmax[i]) > max(amin[i], bmin[i]) + tol for i in range(3))


def _obb_intersects(base_a, size_a, yaw_a, base_b, size_b, yaw_b, tol=0.001):
    # Level 1 AABB quick reject before Level 2 separating axes of both oriented footprints.
    if not _aabb_intersects(base_a, size_a, yaw_a, base_b, size_b, yaw_b, tol=tol):
        return False
    first = _corners(base_a, size_a, yaw_a)
    second = _corners(base_b, size_b, yaw_b)
    for yaw in (yaw_a, yaw_b):
        angle = math.radians(yaw)
        s, c = math.sin(angle), math.cos(angle)
        for dx, dz in [(c, -s), (s, c)]:
            u = [dx*x + dz*z for x, z in first]
            v = [dx*x + dz*z for x, z in second]
            if min(max(u), max(v)) <= max(min(u), min(v)) + tol:
                return False
    return True


def intersects(a, b):
    return _obb_intersects(a.base, a.size, a.yaw, b.base, b.size, b.yaw)


def _to_local(point, node):
    dx = point[0] - node.base[0]
    dy = point[1] - node.base[1]
    dz = point[2] - node.base[2]
    a = math.radians(node.yaw)
    c, s = math.cos(a), math.sin(a)
    # Exact inverse of _corners rotation (wx = bx + u*c + v*s, wz = bz - u*s + v*c).
    return (dx * c - dz * s, dy, dx * s + dz * c)


def point_in_volume(point, node, margin=0.0):
    u, y, v = _to_local(point, node)
    hw = node.size[0] / 2 + margin
    hd = node.size[2] / 2 + margin
    return abs(u) < hw and abs(v) < hd and (-margin < y < node.size[1] + margin)


def segment_hits_volume(start, end, node, margin=0.0):
    p0 = _to_local(start, node)
    p1 = _to_local(end, node)
    bounds = (
        (-node.size[0] / 2 - margin, node.size[0] / 2 + margin),
        (-margin, node.size[1] + margin),
        (-node.size[2] / 2 - margin, node.size[2] / 2 + margin),
    )
    near, far = 0.0, 1.0
    for o, q, (lo, hi) in zip(p0, p1, bounds):
        d = q - o
        if abs(d) < 1e-9:
            if o <= lo or o >= hi:
                return False
        else:
            t1, t2 = (lo - o) / d, (hi - o) / d
            if t1 > t2:
                t1, t2 = t2, t1
            near = max(near, t1)
            far = min(far, t2)
            if near >= far:
                return False
    return True


def _vec3(value):
    if isinstance(value, (list, tuple)) and len(value) == 3:
        try:
            return [float(value[0]), float(value[1]), float(value[2])]
        except (TypeError, ValueError):
            return None
    return None


def planned_cameras(run):
    """Extract planned native camera viewpoints (and optional trajectory points) from plan.json."""
    path = run / 'planning/workspace/plan.json'
    if not path.is_file():
        return []
    raw = read(path)
    out = []
    for idx, cam in enumerate(raw.get('cameras') or []):
        if not isinstance(cam, dict):
            continue
        name = str(cam.get('name') or f'camera-{idx}')
        points = []
        pos = _vec3(cam.get('position'))
        if pos is not None:
            points.append(pos)
        for key in ('keyframes', 'positions', 'path'):
            for item in cam.get(key) or []:
                pt = _vec3(item.get('position') if isinstance(item, dict) else item)
                if pt is not None and pt not in points:
                    points.append(pt)
        if points:
            out.append(dict(name=name, points=points))
    return out


def clearance_advisories(world, regions=None):
    """Surface custom-vs-motion bounding overlaps that need runtime vaulted-opening verification."""
    pool = world.nodes if regions is None else [n for n in world.nodes if n.region in regions]
    customs = [n for n in pool if n.kind == 'custom']
    movers = [n for n in pool if n.kind == 'motion']
    advisories = []
    for custom in customs:
        for mover in movers:
            if intersects(custom, mover):
                advisories.append(dict(
                    kind='custom_motion_overlap',
                    ids=[custom.id, mover.id],
                    note='Bounding boxes overlap; verify vaulted opening and runtime clearance during assembly.',
                ))
    return advisories


def conflicts(world, plan, regions, *, cameras=()):
    limits = {r.id: r for r in plan.regions}
    scoped = [n for n in world.nodes if n.region in regions]
    houses = [n for n in scoped if n.kind == 'building']
    solids = [n for n in scoped if n.kind in ('building', 'tree')]
    paths = [n for n in scoped if n.kind == 'path']
    movers = [n for n in scoped if n.kind == 'motion']
    errors = []
    for n in houses:
        r = limits[n.region]
        if any(abs(x - r.center[0]) > r.extents[0]/2 + .001 or
               abs(z - r.center[2]) > r.extents[2]/2 + .001 for x, z in corners(n)):
            errors.append(dict(kind='outside_region', ids=[n.id]))
    for a, b in combinations(houses, 2):
        if intersects(a, b):
            errors.append(dict(kind='overlapping_buildings', ids=[a.id, b.id]))
    for house in houses:
        for route in paths:
            corridor_size = [route.size[0], max(route.size[1], CORRIDOR_MIN_HEIGHT), route.size[2]]
            if _obb_intersects(house.base, house.size, house.yaw, route.base, corridor_size, route.yaw):
                errors.append(dict(kind='path_blocked', ids=[house.id, route.id]))
    for solid in solids:
        for mover in movers:
            if intersects(solid, mover):
                errors.append(dict(kind='motion_blocked', ids=[solid.id, mover.id]))
    for cam in cameras or ():
        name = str(cam.get('name', 'camera'))
        pts = cam.get('points') or ([cam['position']] if 'position' in cam else [])
        for house in houses:
            hit = any(point_in_volume(pt, house, CAMERA_CLEARANCE) for pt in pts)
            if not hit and len(pts) >= 2:
                hit = any(segment_hits_volume(pts[i], pts[i + 1], house, CAMERA_CLEARANCE)
                          for i in range(len(pts) - 1))
            if hit:
                errors.append(dict(kind='camera_collision', ids=[house.id], camera=name))
    return errors


def save_whitebox(run, world, plan, *, cameras=None):
    """Openable OBJ, +Y up, separate objects in metres. Excludes logical groups."""
    if cameras is None:
        cameras = planned_cameras(run)
    directory = run / 'world/whitebox'
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'scene.obj'
    lines = ['# CoWorld volumes in metres. +Y up.']
    ids = []
    for n in world.order(plan):
        if n.kind == 'group':
            continue
        offset = len(ids) * 8 + 1
        ids.append(n.id)
        lines.append('o ' + n.id)
        for y in (n.base[1], n.base[1]+n.size[1]):
            lines.extend(f'v {x:.8f} {y:.8f} {z:.8f}' for x, z in corners(n))
        for face in [(0,1,2,3), (7,6,5,4), (0,4,5,1), (1,5,6,2), (2,6,7,3), (3,7,4,0)]:
            lines.append('f ' + ' '.join(str(offset+i) for i in face))
    path.write_text('\n'.join(lines) + '\n')
    verified = ['region_origins', 'building_footprints', 'building_intersections']
    unverified = []
    if any(n.kind == 'path' for n in world.nodes):
        verified.append('route_clearance')
    else:
        unverified.append('route_clearance')
    if any(n.kind == 'motion' for n in world.nodes):
        verified.append('motion_volume_clearance')
    if cameras:
        verified.append('camera_clearance')
    else:
        unverified.append('camera_clearance')
    unverified.extend(['custom_geometry', 'animation', 'visual_quality'])
    advisories = clearance_advisories(world)
    report = directory / 'review.json'
    write(report, dict(
        graph_sha256=world.fingerprint(),
        objects=ids,
        obj=artifact(run, path).model_dump(),
        checked_cameras=len(cameras),
        advisories=advisories,
        verified=verified,
        unverified=unverified,
    ))
    return [path, report]


def _contained_in_box(vol, container, tol=0.001):
    """Return True if all 8 corners of oriented volume vol lie inside oriented box container."""
    y0, y1 = vol.base[1], vol.base[1] + vol.size[1]
    size = container.effective_size()
    cy0, cy1 = container.base[1], container.base[1] + size[1]
    if y0 < cy0 - tol or y1 > cy1 + tol:
        return False
    hw = size[0] / 2 + tol
    hd = size[2] / 2 + tol
    for cx, cz in _corners(vol.base, vol.size, vol.yaw):
        u, _, v = _to_local((cx, y0, cz), container)
        if abs(u) > hw or abs(v) > hd:
            return False
    return True


def _support_elevation(node, by_id, terrain, x, z):
    cur = node
    while cur is not None:
        if cur.support_y is not None:
            return float(cur.support_y)
        cur = by_id.get(cur.parent)
    return terrain.elevation(x, z, region=node.region)


def _point_in_region(x, z, region, tol=0.001):
    return (
        abs(x - region.center[0]) <= region.extents[0] / 2 + tol
        and abs(z - region.center[2]) <= region.extents[2] / 2 + tol
    )


def _in_attachment_regions(points, owner, host):
    """Cover the footprint with two rectangles, including edges across their seam."""
    def covered(x, z):
        return _point_in_region(x, z, owner) or _point_in_region(x, z, host)

    if not all(covered(*pt) for pt in points):
        return False
    # Any uncovered portion of a convex footprint must leave the owner through
    # a side. Check the outer vertices and where each edge exits that side.
    for axis, i in ((0, 0), (1, 2)):
        for sign in (-1, 1):
            edge = owner.center[i] + sign * (owner.extents[i] / 2 + 0.001)
            for a, b in zip(points, points[1:] + points[:1]):
                if (sign * (a[axis] - edge) > 0) == (sign * (b[axis] - edge) > 0):
                    continue
                t = (edge - a[axis]) / (b[axis] - a[axis])
                x, z = (u + (v - u) * t for u, v in zip(a, b))
                if not _point_in_region(x, z, host):
                    return False
    return True


def _point_to_segment_2d(px, pz, ax, az, bx, bz):
    vx, vz = bx - ax, bz - az
    denom = vx * vx + vz * vz
    if denom <= 1e-12:
        return math.hypot(px - ax, pz - az)
    t = max(0.0, min(1.0, ((px - ax) * vx + (pz - az) * vz) / denom))
    return math.hypot(px - (ax + t * vx), pz - (az + t * vz))


def _box_separation_3d(vol_a, vol_b) -> float:
    """Minimum Euclidean separation in metres between two oriented 3D volumes (0.0 if intersecting/touching)."""
    if _obb_intersects(vol_a.base, vol_a.size, vol_a.yaw, vol_b.base, vol_b.size, vol_b.yaw, tol=0.0):
        return 0.0
    ya0, ya1 = vol_a.base[1], vol_a.base[1] + vol_a.size[1]
    yb0, yb1 = vol_b.base[1], vol_b.base[1] + vol_b.size[1]
    dy = max(0.0, ya0 - yb1, yb0 - ya1)
    # Check if 2D footprints overlap (using infinite Y overlap).
    overlap_2d = _obb_intersects(
        [vol_a.base[0], 0.0, vol_a.base[2]], [vol_a.size[0], 1.0, vol_a.size[2]], vol_a.yaw,
        [vol_b.base[0], 0.0, vol_b.base[2]], [vol_b.size[0], 1.0, vol_b.size[2]], vol_b.yaw,
        tol=0.0,
    )
    if overlap_2d:
        return dy
    ca = _corners(vol_a.base, vol_a.size, vol_a.yaw)
    cb = _corners(vol_b.base, vol_b.size, vol_b.yaw)
    d2d = float('inf')
    for p in ca:
        for i in range(4):
            d2d = min(d2d, _point_to_segment_2d(p[0], p[1], cb[i][0], cb[i][1], cb[(i + 1) % 4][0], cb[(i + 1) % 4][1]))
    for p in cb:
        for i in range(4):
            d2d = min(d2d, _point_to_segment_2d(p[0], p[1], ca[i][0], ca[i][1], ca[(i + 1) % 4][0], ca[(i + 1) % 4][1]))
    return math.hypot(d2d, dy)


def _node_top_y(node) -> float:
    solids = [v for v in node.effective_volumes() if v.kind == 'solid']
    if solids:
        return max(v.base[1] + v.size[1] for v in solids)
    return float(node.base[1] + node.size[1] * node.scale[1])


def ir_conflicts(ir, plan, regions=None, *, cameras=(), support_tol=0.15):
    """Level 1-3 scene-agnostic whitebox verification: AABB -> OBB -> Solid/Void + SpatialRelation rules."""
    limits = {r.id: r for r in plan.regions}
    by_id = {n.id: n for n in ir.nodes}
    active = set(limits) if regions is None else set(regions)
    scoped_nodes = [n for n in ir.nodes if n.region in active]

    relations = getattr(ir, 'spatial_relations', ()) or ()
    rels_by_subject: dict[str, list] = {}
    attachments = attachment_regions(ir)
    exempt_solid_pairs: set[frozenset[str]] = set()
    exempt_void_pairs: set[tuple[str, str]] = set()
    for rel in relations:
        rels_by_subject.setdefault(rel.subject, []).append(rel)
        if rel.relation in ('embedded_in', 'floats_on', 'attached_to', 'contained_in'):
            if rel.target in by_id:
                exempt_solid_pairs.add(frozenset((rel.subject, rel.target)))
        if rel.relation == 'passes_through' and rel.target in by_id:
            exempt_void_pairs.add((rel.subject, rel.target))

    solids = []
    voids = []
    solids_by_node: dict[str, list] = {}
    for node in scoped_nodes:
        for vol in node.effective_volumes():
            if vol.kind == 'solid':
                solids.append((node, vol))
                solids_by_node.setdefault(node.id, []).append(vol)
            else:
                voids.append((node, vol))

    errors = []
    checked_float: set[str] = set()
    checked_embed: set[str] = set()
    # 1. Region bounds & parent containment + 4. Terrain/support/immersion/embed elevation
    for node, vol in solids:
        node_rels = rels_by_subject.get(node.id, [])
        cross_rels = [rel for rel in node_rels if rel.relation == 'crosses']
        if cross_rels:
            allowed_reg_ids = set()
            for rel in cross_rels:
                allowed_reg_ids.update(rel.allowed_regions)
                if rel.target in limits:
                    allowed_reg_ids.add(rel.target)
                elif rel.target in by_id:
                    allowed_reg_ids.add(by_id[rel.target].region)
            allowed_reg_ids.add(node.region)
            permitted = [limits[rid] for rid in allowed_reg_ids if rid in limits]
            if any(not any(_point_in_region(x, z, r) for r in permitted)
                   for x, z in _corners(vol.base, vol.size, vol.yaw)):
                errors.append(dict(kind='outside_region', ids=[node.id], volume=vol.id))
        else:
            r = limits[node.region]
            points = corners(vol)
            if not all(_point_in_region(x, z, r) for x, z in points) and not any(
                _in_attachment_regions(points, r, limits[host])
                for host in attachments.get(node.id, ())
            ):
                errors.append(dict(kind='outside_region', ids=[node.id], volume=vol.id))

        parent = by_id.get(node.parent)
        if parent is not None and not cross_rels and not _contained_in_box(vol, parent):
            errors.append(dict(kind='outside_parent', ids=[node.id, parent.id], volume=vol.id))

        float_rel = next((rel for rel in node_rels if rel.relation == 'floats_on'), None)
        embed_ground_rel = next(
            (rel for rel in node_rels if rel.relation == 'embedded_in' and rel.target in ('terrain', 'ground')),
            None,
        )
        attach_rel = next((rel for rel in node_rels if rel.relation == 'attached_to'), None)
        support_rel = next(
            (rel for rel in node_rels if rel.relation == 'supported_by' and rel.target in by_id),
            None,
        )
        if float_rel is not None:
            # Immersion/draft applies to the floating node's keel (lowest solid volume),
            # matching v5_runner.py's mesh gate rather than demanding upper decks/rigging be submerged.
            if node.id not in checked_float:
                keel = min(solids_by_node[node.id], key=lambda v: v.base[1])
                if vol is keel:
                    checked_float.add(node.id)
                    target_node = by_id.get(float_rel.target)
                    surface_y = _node_top_y(target_node) if target_node is not None else ir.terrain.elevation(
                        keel.base[0], keel.base[2], region=node.region
                    )
                    draft = surface_y - keel.base[1]
                    lo, hi = float_rel.allowed_immersion_m or [0.05, 0.5]
                    if draft < lo - float_rel.tolerance_m or draft > hi + float_rel.tolerance_m:
                        errors.append(dict(
                            kind='invalid_immersion',
                            ids=[node.id, float_rel.target],
                            volume=keel.id,
                            immersion_m=round(draft, 4),
                            allowed_immersion_m=[lo, hi],
                        ))
        elif embed_ground_rel is not None:
            # Ground embed depth likewise applies to the node's lowest footing solid volume.
            if node.id not in checked_embed:
                footing = min(solids_by_node[node.id], key=lambda v: v.base[1])
                if vol is footing:
                    checked_embed.add(node.id)
                    ground_y = _support_elevation(node, by_id, ir.terrain, footing.base[0], footing.base[2])
                    depth = ground_y - footing.base[1]
                    lo, hi = embed_ground_rel.allowed_immersion_m or [0.0, 1.5]
                    if depth < lo - embed_ground_rel.tolerance_m or depth > hi + embed_ground_rel.tolerance_m:
                        errors.append(dict(
                            kind='invalid_embed_depth',
                            ids=[node.id],
                            volume=footing.id,
                            embed_depth_m=round(depth, 4),
                            allowed_immersion_m=[lo, hi],
                        ))
        elif attach_rel is not None:
            # Surface-attached fixtures (wall lamps, shutters, canopies) do not require ground contact.
            pass
        elif vol.grounded and node.grounded:
            if support_rel is not None:
                other = by_id[support_rel.target]
                expected_y = _node_top_y(other)
                tol = max(support_tol, support_rel.tolerance_m)
                # Same-level bracing must still make contact in the mesh gate.
                if (node.support_y is not None and other.support_y is not None and other.grounded
                        and abs(node.support_y - other.support_y) <= 0.001
                        and abs(other.base[1] - other.support_y) <= 0.015
                        and abs(vol.base[1] - node.support_y) <= 0.015):
                    expected_y, tol = node.support_y, 0.015
            elif node.support and node.support in by_id:
                expected_y = _node_top_y(by_id[node.support])
                tol = support_tol
            else:
                expected_y = _support_elevation(node, by_id, ir.terrain, vol.base[0], vol.base[2])
                tol = support_tol
            if abs(vol.base[1] - expected_y) > tol:
                errors.append(dict(
                    kind='unsupported_base',
                    ids=[node.id],
                    volume=vol.id,
                    base_y=round(vol.base[1], 4),
                    expected_y=round(expected_y, 4),
                ))

    # 2. Solid non-overlap across distinct nodes (shared touching walls and declared spatial relations allowed)
    for (na, va), (nb, vb) in combinations(solids, 2):
        if na.id == nb.id or frozenset((na.id, nb.id)) in exempt_solid_pairs:
            continue
        if _obb_intersects(va.base, va.size, va.yaw, vb.base, vb.size, vb.yaw):
            errors.append(dict(kind='overlapping_solids', ids=[na.id, nb.id], volumes=[va.id, vb.id]))

    # 3. Void clearance: no solid may intrude into any void (except own motion_corridor or passes_through pair)
    for ns, vs in solids:
        for nv, vv in voids:
            if vv.role == 'motion_corridor' and ns.id == nv.id:
                continue
            if (ns.id, nv.id) in exempt_void_pairs and passage_role(vv.role):
                continue
            if _obb_intersects(vs.base, vs.size, vs.yaw, vv.base, vv.size, vv.yaw):
                errors.append(dict(
                    kind='void_intrusion',
                    ids=[ns.id, nv.id],
                    solid=vs.id,
                    void=vv.id,
                    role=vv.role,
                ))

    # 3b. Explicit containment and separation. Check declared camera tracks even
    # when a caller supplies only a subset of diagnostic views.
    for rel in relations:
        if rel.relation == 'contained_in' and rel.subject in limits and rel.target in limits:
            inner, outer = limits[rel.subject], limits[rel.target]
            if any(abs(a - b) + w / 2 > d / 2 + rel.tolerance_m
                   for a, b, w, d in zip(inner.center, outer.center, inner.extents, outer.extents)):
                errors.append(dict(kind='region_outside_container',
                                   ids=[rel.subject, rel.target], relation=rel.id))
            continue
        if rel.relation == 'clearance_from' and rel.subject not in by_id:
            cam = camera_for_reference(ir.camera_graph, rel.subject)
            if cam is None:
                errors.append(dict(kind='unknown_camera', ids=[rel.subject], relation=rel.id))
                continue
            pts = cam['points']
            margin = max(CAMERA_CLEARANCE, rel.min_clearance_m or 0)
            for vol in solids_by_node.get(rel.target, []):
                if (any(point_in_volume(pt, vol, margin) for pt in pts)
                        or any(segment_hits_volume(a, b, vol, margin) for a, b in zip(pts, pts[1:]))):
                    errors.append(dict(kind='camera_clearance', ids=[rel.target], camera=rel.subject,
                                       relation=rel.id, volume=vol.id, min_clearance_m=margin))
            continue
        if rel.subject not in solids_by_node or rel.target not in solids_by_node:
            continue
        min_sep = min(
            _box_separation_3d(va, vb)
            for va in solids_by_node[rel.subject]
            for vb in solids_by_node[rel.target]
        )
        if rel.relation == 'clearance_from' and rel.min_clearance_m is not None:
            if min_sep + 1e-4 < rel.min_clearance_m:
                errors.append(dict(
                    kind='clearance_violation',
                    ids=[rel.subject, rel.target],
                    relation=rel.id,
                    measured_m=round(min_sep, 4),
                    min_clearance_m=rel.min_clearance_m,
                ))
        elif rel.relation in ('adjacent_to', 'attached_to', 'supported_by', 'embedded_in', 'floats_on'):
            if min_sep > rel.tolerance_m + 1e-4:
                errors.append(dict(
                    kind='adjacency_gap',
                    ids=[rel.subject, rel.target],
                    relation=rel.id,
                    measured_m=round(min_sep, 4),
                    tolerance_m=rel.tolerance_m,
                ))

    # 3c. Camera viewpoint and trajectory clearance against all solids
    for cam in cameras or ():
        name = str(cam.get('name', 'camera'))
        pts = cam.get('points') or ([cam['position']] if 'position' in cam else [])
        for node, vol in solids:
            hit = any(point_in_volume(pt, vol, CAMERA_CLEARANCE) for pt in pts)
            if not hit and len(pts) >= 2:
                hit = any(segment_hits_volume(pts[i], pts[i + 1], vol, CAMERA_CLEARANCE)
                          for i in range(len(pts) - 1))
            if hit:
                errors.append(dict(kind='camera_collision', ids=[node.id], volume=vol.id, camera=name))

    return errors


def save_ir_whitebox(run, ir, plan, *, cameras=None):
    """Export an openable +Y-up OBJ with separate solid and void objects plus honest review.json."""
    if cameras is None:
        cameras = planned_cameras(run)
    ordered = ir.validate_tree(plan)
    directory = run / 'world/whitebox'
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'scene.obj'
    lines = ['# CoWorld V5 Solid/Void whitebox in metres. +Y up.']
    solid_ids, void_ids = [], []
    count = 0
    for node in ordered:
        for vol in node.effective_volumes():
            offset = count * 8 + 1
            count += 1
            label = vol.id if vol.kind == 'solid' else f'void/{vol.id}'
            (solid_ids if vol.kind == 'solid' else void_ids).append(vol.id)
            lines.append('o ' + label)
            for y in (vol.base[1], vol.base[1] + vol.size[1]):
                lines.extend(f'v {x:.8f} {y:.8f} {z:.8f}' for x, z in _corners(vol.base, vol.size, vol.yaw))
            for face in [(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]:
                lines.append('f ' + ' '.join(str(offset + i) for i in face))
    path.write_text('\n'.join(lines) + '\n')

    verified = ['L1_aabb', 'L2_obb', 'region_bounds', 'parent_containment', 'solid_intersections', 'terrain_support']
    unverified = []
    if getattr(ir, 'spatial_relations', None):
        verified.append('L3_spatial_relations')
    if void_ids:
        verified.append('void_clearance')
    else:
        unverified.append('void_clearance')
    if cameras:
        verified.append('camera_clearance')
    else:
        unverified.append('camera_clearance')
    unverified.extend(['L4_mesh_bvh', 'coarse_geometry', 'animation_dynamics', 'visual_quality'])

    repetition = diagnose_repetition(ir)
    boundaries = boundary_region_pairs(ir)
    report = directory / 'review.json'
    write(report, dict(
        schema_version=3,
        ir_sha256=ir.fingerprint(),
        solids=solid_ids,
        voids=void_ids,
        obj=artifact(run, path).model_dump(),
        checked_cameras=len(cameras),
        repetition=repetition,
        boundary_contracts=boundaries,
        verified=verified,
        unverified=unverified,
    ))
    return [path, report]

