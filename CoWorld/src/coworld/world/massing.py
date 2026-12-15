"""Geometric preflight for the director's volumes, before native module authoring."""
import math
from itertools import combinations

from ..scene_records import artifact
from ..workspace import write


def corners(node):
    x, _, z = node.base
    w, _, d = node.size
    a = math.radians(node.yaw)
    c, s = math.cos(a), math.sin(a)
    return [(x + i*w*c/2 + j*d*s/2, z - i*w*s/2 + j*d*c/2)
            for i, j in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]


def intersects(a, b):
    # Separating axes of both oriented footprints. Shared party walls are legal.
    if min(a.base[1]+a.size[1], b.base[1]+b.size[1]) <= max(a.base[1], b.base[1]) + .001:
        return False
    first, second = corners(a), corners(b)
    for node in (a, b):
        angle = math.radians(node.yaw)
        s, c = math.sin(angle), math.cos(angle)
        for dx, dz in [(c, -s), (s, c)]:
            u = [dx*x + dz*z for x, z in first]
            v = [dx*x + dz*z for x, z in second]
            if min(max(u), max(v)) <= max(min(u), min(v)) + .001:
                return False
    return True


def conflicts(world, plan, regions):
    limits = {r.id: r for r in plan.regions}
    houses = [n for n in world.nodes if n.kind == 'building' and n.region in regions]
    errors = []
    for n in houses:
        r = limits[n.region]
        if any(abs(x - r.center[0]) > r.extents[0]/2 + .001 or
               abs(z - r.center[2]) > r.extents[2]/2 + .001 for x, z in corners(n)):
            errors.append(dict(kind='outside_region', ids=[n.id]))
    for a, b in combinations(houses, 2):
        if intersects(a, b):
            errors.append(dict(kind='overlapping_buildings', ids=[a.id, b.id]))
    return errors


def save_whitebox(run, world, plan):
    """Openable OBJ, +Y up, separate objects in metres. Excludes logical groups."""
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
    report = directory / 'review.json'
    write(report, dict(graph_sha256=world.fingerprint(), objects=ids, obj=artifact(run, path).model_dump(),
                       verified=['region_origins', 'building_footprints', 'building_intersections'],
                       unverified=['route_clearance', 'custom_geometry', 'animation', 'visual_quality']))
    return [path, report]
