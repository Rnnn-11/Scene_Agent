"""Blender worker. Build and evidence collection run in separate sandboxes."""

import hashlib
import json
import math
import os
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

AXIS = Matrix.Rotation(math.pi / 2, 4, 'X')
ROOT, OUT = (Path(p) for p in sys.argv[-3:-1])


def world(pt):
    return AXIS @ Vector(pt)


def logical(pt):
    return AXIS.inverted() @ pt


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
        if obj.type == 'MESH' and not obj.hide_render:
            result.setdefault(str(obj.get('coworld_id', '')), []).append(obj)
    return result


def geometry(obj, graph):
    evaluated = obj.evaluated_get(graph)
    mesh = evaluated.to_mesh()
    try:
        mesh.calc_loop_triangles()
        points = [evaluated.matrix_world @ v.co for v in mesh.vertices]
        triangles = [tuple(t.vertices) for t in mesh.loop_triangles if t.area > 1e-12]
        if not triangles or not all(math.isfinite(v) for p in points for v in p):
            raise ValueError('empty or invalid mesh ' + obj.name)
        tree = BVHTree.FromPolygons(points, triangles, all_triangles=True)
        bounds = [(min(p[i] for p in points), max(p[i] for p in points)) for i in range(3)]
        mats = [
            (signature(s.material), list(s.material.diffuse_color)) if s.material else None
            for s in obj.material_slots
        ]
        uv = [[tuple(pt.uv) for pt in layer.data] for layer in mesh.uv_layers]
        key = hashlib.sha256(
            repr(
                (
                    [tuple(p) for p in points],
                    triangles,
                    mats,
                    uv,
                    [p.material_index for p in mesh.polygons],
                )
            ).encode()
        ).hexdigest()
        return tree, points, bounds, key
    finally:
        evaluated.to_mesh_clear()


def inside(tree, point):
    # Ray parity also detects a closed surface entirely enclosed by another.
    direction = Vector((1, 0.271, 0.613)).normalized()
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
    return BVHTree.FromPolygons(points, faces), points, bounds


def cameras():
    return {
        obj['track']: obj for obj in bpy.context.scene.objects if obj.type == 'CAMERA' and 'track' in obj
    }


def nearest_surface(moving, others):
    """Prune part pairs whose box distance already exceeds the best exact distance."""
    best = math.inf
    for part in moving:
        for other in others:
            lower = sum(max(0, x[0] - y[1], y[0] - x[1]) ** 2 for x, y in zip(part[2], other[2]))
            if lower > best * best:
                continue
            for pt in part[1]:
                hit = (
                    other[0].find_nearest(pt, best)
                    if math.isfinite(best)
                    else other[0].find_nearest(pt)
                )
                if hit[0] is not None:
                    best = min(best, hit[3])
                    if best == 0:
                        return 0.0
    return best if math.isfinite(best) else None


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
    supports = {r['subject']: r['target'] for r in relations if r['relation'] == 'supported_by'}
    starts = {}
    for frame in data['frames']:
        print('[V5] validating frame', frame, flush=True)
        scene.frame_set(frame)
        graph = bpy.context.evaluated_depsgraph_get()
        parts = {k: [geometry(o, graph) for o in v] for k, v in meshes.items()}
        print('[V5] evaluated mesh parts', sum(map(len, parts.values())), flush=True)
        stamps[str(frame)] = {k: sorted(p[3] for p in v) for k, v in parts.items()}
        sample = {'frame': frame, 'motion': {}, 'cameras': {}, 'support': {}, 'clearance': {}}
        for nid in sorted(set(parts) & set(nodes)):
            node = nodes[nid]
            points = [logical(pt) for part in parts[nid] for pt in part[1]]
            center = sum(points, Vector((0, 0, 0))) / len(points)
            starts.setdefault(nid, center)
            delta = center - starts[nid]
            track = next((t for t in data['motion'] if t['node_id'] == nid), None)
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
                        errors.append(dict(kind='motion_mismatch', ids=[nid], frame=frame))
            else:
                delta = Vector((0, 0, 0))
            for owner, v, void in voids:
                if v['role'] == 'motion_corridor' and owner == nid:
                    continue
                if (nid, owner) in through and v.get('passage'):
                    continue
                if any(overlap(part, void) for part in parts[nid]):
                    errors.append(
                        dict(
                            kind='mesh_void_intrusion',
                            ids=[nid, owner],
                            frame=frame,
                            void=v['id'],
                            role=v['role'],
                        )
                    )
            base = min(p.y for p in points)
            grounded = any(
                v.get('ground_y') is not None and abs(v['base'][1] - base) <= 0.015
                for v in node['bounds']
            )
            support = supports.get(nid, None if grounded else node.get('support'))
            sample['support'][nid] = dict(base_y=base)
            if support in parts and node['grounded']:
                contacts_below = [p for p in points if abs(p.y - base) < 0.002]
                gap = min(
                    part[0].find_nearest(world(p))[3]
                    for p in contacts_below
                    for part in parts[support]
                )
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
                    errors.append(
                        dict(
                            kind='support_gap',
                            ids=[nid, support],
                            frame=frame,
                            **sample['support'][nid],
                        )
                    )
            solids = [v for v in node['bounds'] if v['kind'] == 'solid']
            if any(not any(in_volume(p - delta, v) for v in solids) for p in points):
                errors.append(dict(kind='outside_envelope', ids=[nid], frame=frame))
            for volume in solids:
                subset = [p.y - delta.y for p in points if in_volume(p - delta, volume)]
                if subset and volume.get('ground_y') is not None:
                    gap = min(subset) - volume['ground_y']
                    sample['support'][nid].setdefault('ground_gap_m', {})[volume['id']] = gap
                    if abs(gap) > 0.015:
                        errors.append(dict(kind='ground_gap', ids=[nid], frame=frame, gap_m=gap))
                if not subset or (
                    volume['grounded']
                    and node['grounded']
                    and abs(min(subset) - volume['base'][1]) > 0.015
                ):
                    errors.append(
                        dict(kind='unsupported_or_missing_solid', ids=[nid], volume=volume['id'])
                    )
        for i, a in enumerate(sorted(parts)):
            for b in sorted(parts)[i + 1 :]:
                rel = contacts.get(frozenset((a, b)))
                for left in parts[a]:
                    for right in parts[b]:
                        hits = overlap(left, right)
                        if not hits:
                            continue
                        if rel and rel['relation'] == 'floats_on':
                            # Validate draft once per object below. A thin surface's
                            # intersection thickness does not measure immersion.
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
                                kind='l4_mesh_overlap', ids=[a, b], triangle_hits=hits, frame=frame
                            )
                        )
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
            distance = min(nearest_surface(parts[a], parts[b]), nearest_surface(parts[b], parts[a]))
            sample['clearance'][rel['id']] = distance
            if rel['relation'] == 'floats_on':
                # Blender world Z is logical Y. Use the declared target as surface.
                draft = max(p[2][2][1] for p in parts[b]) - min(p[2][2][0] for p in parts[a])
                sample.setdefault('immersion', {})[rel['id']] = draft
                lo, hi = rel['allowed_immersion_m'] or (0.05, 0.5)
                tol = rel['tolerance_m']
                if not lo - tol - 1e-6 <= draft <= hi + tol + 1e-6:
                    errors.append(dict(kind='invalid_immersion', ids=[a, b], frame=frame,
                                       measured_m=draft, allowed_m=[lo, hi]))
            if rel['relation'] == 'clearance_from':
                failed = distance + 0.001 < rel['min_clearance_m']
            else:
                failed = distance > rel['tolerance_m'] + 0.001 and not any(
                    overlap(left, right) for left in parts[a] for right in parts[b]
                )
            if failed:
                errors.append(dict(kind='mesh_clearance', ids=[a, b], measured_m=distance, frame=frame))
        if set(cameras()) != set(range(len(data['cameras']))):
            errors.append(dict(kind='missing_camera'))
        for i, cam in cameras().items():
            p = cam.matrix_world.translation
            path = data['cameras'][i]
            if frame in path['frames']:
                planned = path['points'][path['frames'].index(frame)]
                if (world(planned) - p).length > 0.001:
                    errors.append(dict(kind='camera_mismatch', camera=i, frame=frame))
            clearance = min(t[0].find_nearest(p)[3] for objects in parts.values() for t in objects)
            sample['cameras'][str(i)] = dict(position=list(logical(p)), clearance_m=clearance)
            if clearance < 0.35 or any(inside(t[0], p) for objects in parts.values() for t in objects):
                errors.append(dict(kind='camera_collision', camera=i, frame=frame))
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
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    em = nt.nodes.new('ShaderNodeEmission')
    em.inputs['Color'].default_value = (rgb01[0], rgb01[1], rgb01[2], 1.0)
    em.inputs['Strength'].default_value = 1.0
    out = nt.nodes.new('ShaderNodeOutputMaterial')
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
    out_dir.mkdir(parents=True, exist_ok=True)

    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = samples
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGB'

    cam_data = bpy.data.cameras.new('V5CaptureCam')
    cam_obj = bpy.data.objects.new('V5CaptureCam', cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    temporal = {}
    tracks = {obj['track']: obj for obj in scene.objects if 'track' in obj}

    def select(cam):
        scene.frame_set(cam['frame'])
        if cam.get('track') is None:
            scene.camera = cam_obj
            _point_camera(cam_obj, cam['position'], cam['target'], cam['fov'])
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

    # Instance mask pass: flat emission ID colors with zero bounces & Raw color management.
    id_palette, owners = {}, {}
    for nid, objects in sorted(groups().items()):
        for obj in objects:
            idx = len(id_palette) + 1
            rgb = _id_to_rgb255(idx)
            id_palette[obj.name] = list(rgb)
            owners[obj.name] = nid
            mat = _make_id_material('Mask', [c / 255.0 for c in rgb])
            if obj.data.users > 1:
                obj.data = obj.data.copy()
            obj.data.materials.clear()
            obj.data.materials.append(mat)
            for face in obj.data.polygons:
                face.material_index = 0

    if scene.world and scene.world.use_nodes:
        bg = scene.world.node_tree.nodes.get('Background')
        if bg:
            bg.inputs[0].default_value = (0.0, 0.0, 0.0, 1.0)
            bg.inputs[1].default_value = 0.0
    if hasattr(scene.cycles, 'use_denoising'):
        scene.cycles.use_denoising = False
    scene.cycles.samples = 1
    scene.cycles.max_bounces = 0
    scene.cycles.diffuse_bounces = 0
    scene.cycles.glossy_bounces = 0
    if hasattr(scene.cycles, 'use_adaptive_sampling'):
        scene.cycles.use_adaptive_sampling = False
    scene.view_settings.view_transform = 'Raw'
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
    else:
        print('[V5] reopening scene.blend', flush=True)
        bpy.ops.wm.open_mainfile(filepath=str(ROOT / 'scene.blend'), use_scripts=False)
        if action == 'validate':
            report = validate(json.loads((ROOT / 'world-ir-meta.json').read_text()))
        else:
            report = capture(json.loads((ROOT / 'request.json').read_text()))
    print('[V5] writing report', flush=True)
    (OUT / 'report.json').write_text(json.dumps(report, allow_nan=False))
    print('[V5] worker finished', flush=True)


if __name__ == '__main__':
    main()
    # PulseAudio teardown can deadlock when seccomp blocks its wakeup socket.
    # Only skip native teardown after synchronous saves and report close succeed.
    if os.environ.get('COWORLD_LANDLOCK_WORKER') == '1':
        print('[V5] exiting Landlock worker', flush=True)
        os._exit(0)
