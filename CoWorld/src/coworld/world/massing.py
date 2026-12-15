"""Geometric preflight for the director's volumes, before native module authoring."""
import math
from itertools import combinations

from ..scene_records import artifact
from ..workspace import read, write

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


def _obb_intersects(base_a, size_a, yaw_a, base_b, size_b, yaw_b, tol=0.001):
    # Separating axes of both oriented footprints. Shared party walls are legal.
    if min(base_a[1] + size_a[1], base_b[1] + size_b[1]) <= max(base_a[1], base_b[1]) + tol:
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
