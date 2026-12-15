"""Portable headless Blender (2.8+ through 5.x) worker for CoWorld V5 build, Level-4 BVH validate, capture & reopen."""
import importlib.util
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

AXIS = Matrix.Rotation(math.pi / 2, 4, 'X')


def _to_blender_vec(pt):
    return AXIS @ Vector((float(pt[0]), float(pt[1]), float(pt[2])))


def _mesh_bvh(obj, depsgraph):
    """Build world-space triangle BVH for an object, compatible with Blender 2.82 through 5.x."""
    obj_eval = obj.evaluated_get(depsgraph)
    mesh = obj_eval.to_mesh()
    try:
        if not mesh or len(mesh.polygons) == 0:
            return None
        mesh.calc_loop_triangles()
        mat = obj_eval.matrix_world
        verts = [mat @ v.co for v in mesh.vertices]
        tris = [tuple(lt.vertices) for lt in mesh.loop_triangles]
        if not tris:
            return None
        return BVHTree.FromPolygons(verts, tris, epsilon=0.002)
    finally:
        obj_eval.to_mesh_clear()


def _world_aabb(obj):
    pts = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return lo, hi


def _aabb_overlap(a, b, tol=0.003):
    (alo, ahi), (blo, bhi) = a, b
    return (
        min(ahi.x, bhi.x) > max(alo.x, blo.x) + tol
        and min(ahi.y, bhi.y) > max(alo.y, blo.y) + tol
        and min(ahi.z, bhi.z) > max(alo.z, blo.z) + tol
    )


def _node_mesh_groups():
    """Group mesh objects by their CoWorld logical node id (stored in obj['coworld_id'])."""
    groups = {}
    for obj in bpy.data.objects:
        if obj.type != 'MESH' or obj.hide_render:
            continue
        cid = obj.get('coworld_id')
        if cid:
            groups.setdefault(str(cid), []).append(obj)
    return groups


def cmd_build(ws: Path, report_path: Path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    main_script = ws / 'scene_main.py'
    sys.path.insert(0, str(ws))
    spec = importlib.util.spec_from_file_location('coworld_v5_scene_main', str(main_script))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    info = mod.build_scene(bpy.context.scene)
    blend_path = ws / 'scene.blend'
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    report_path.write_text(json.dumps({
        'status': 'pass',
        'blend': str(blend_path),
        'objects': len(bpy.data.objects),
        'meshes': sum(1 for o in bpy.data.objects if o.type == 'MESH'),
        'collections': [c.name for c in bpy.context.scene.collection.children],
        'info': info,
    }, indent=2), encoding='utf-8')


def cmd_validate(ws: Path, spec_path: Path, report_path: Path):
    blend_path = ws / 'scene.blend'
    bpy.ops.wm.open_mainfile(filepath=str(blend_path))
    depsgraph = bpy.context.evaluated_depsgraph_get()
    req = json.loads(spec_path.read_text(encoding='utf-8')) if spec_path.is_file() else {}
    exempt_pairs = {frozenset(pair) for pair in req.get('exempt_pairs', [])}
    expected_nodes = set(req.get('expected_nodes', []))

    groups = _node_mesh_groups()
    missing = sorted(expected_nodes - set(groups))
    node_ids = sorted(groups)
    aabbs = {}
    bvhs = {}
    for nid, objs in groups.items():
        box_list = [_world_aabb(o) for o in objs]
        aabbs[nid] = (
            Vector((min(b[0].x for b in box_list), min(b[0].y for b in box_list), min(b[0].z for b in box_list))),
            Vector((max(b[1].x for b in box_list), max(b[1].y for b in box_list), max(b[1].z for b in box_list))),
        )

    conflicts = []
    for i in range(len(node_ids)):
        for j in range(i + 1, len(node_ids)):
            a, b = node_ids[i], node_ids[j]
            if frozenset((a, b)) in exempt_pairs:
                continue
            if not _aabb_overlap(aabbs[a], aabbs[b]):
                continue
            if a not in bvhs:
                bvhs[a] = [t for t in (_mesh_bvh(o, depsgraph) for o in groups[a]) if t is not None]
            if b not in bvhs:
                bvhs[b] = [t for t in (_mesh_bvh(o, depsgraph) for o in groups[b]) if t is not None]
            hit_pairs = 0
            for ba in bvhs[a]:
                for bb in bvhs[b]:
                    hit_pairs += len(ba.overlap(bb))
                    if hit_pairs > 0:
                        break
                if hit_pairs > 0:
                    break
            if hit_pairs > 0:
                conflicts.append({'kind': 'l4_mesh_overlap', 'ids': [a, b], 'triangle_hits': hit_pairs})

    passed = (len(missing) == 0 and len(conflicts) == 0)
    report_path.write_text(json.dumps({
        'status': 'pass' if passed else 'fail',
        'objects': len(bpy.data.objects),
        'verified_nodes': len(node_ids),
        'missing_nodes': missing,
        'l4_mesh_check': {
            'status': 'verified' if len(conflicts) == 0 else 'failed',
            'source': 'blender_bvhtree',
            'conflicts': conflicts,
        },
    }, indent=2), encoding='utf-8')


def _point_camera(cam_obj, pos, target, fov_deg):
    p = _to_blender_vec(pos)
    t = _to_blender_vec(target)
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
    # Deterministic non-zero RGB code in [16..240] spaced cleanly across channels.
    r = ((idx * 67) % 200) + 32
    g = ((idx * 131) % 200) + 32
    b = ((idx * 197) % 200) + 32
    return (r, g, b)


def cmd_capture(ws: Path, spec_path: Path, out_dir: Path, report_path: Path):
    blend_path = ws / 'scene.blend'
    bpy.ops.wm.open_mainfile(filepath=str(blend_path))
    req = json.loads(spec_path.read_text(encoding='utf-8'))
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

    rgb_paths = {}
    for cam in cameras:
        _point_camera(cam_obj, cam['position'], cam['target'], cam.get('fov', 50.0))
        rgb_file = out_dir / f"{cam['name']}_rgb.png"
        scene.render.filepath = str(rgb_file)
        bpy.ops.render.render(write_still=True)
        rgb_paths[cam['name']] = str(rgb_file)

    # Instance mask pass: flat emission ID colors with zero bounces & Raw color management.
    groups = _node_mesh_groups()
    id_palette = {}
    for idx, nid in enumerate(sorted(groups), start=1):
        rgb255 = _id_to_rgb255(idx)
        id_palette[nid] = list(rgb255)
        id_mat = _make_id_material(f'__coworld_id_{idx}', [c / 255.0 for c in rgb255])
        for obj in groups[nid]:
            obj.data.materials.clear()
            obj.data.materials.append(id_mat)

    if scene.world and scene.world.use_nodes:
        bg = scene.world.node_tree.nodes.get('Background')
        if bg:
            bg.inputs[0].default_value = (0.0, 0.0, 0.0, 1.0)
            bg.inputs[1].default_value = 0.0
    scene.cycles.samples = 1
    scene.cycles.max_bounces = 0
    scene.cycles.diffuse_bounces = 0
    scene.cycles.glossy_bounces = 0
    scene.cycles.use_adaptive_sampling = False if hasattr(scene.cycles, 'use_adaptive_sampling') else False
    try:
        scene.view_settings.view_transform = 'Raw'
    except Exception:
        pass
    scene.render.dither_intensity = 0.0

    mask_paths = {}
    for cam in cameras:
        _point_camera(cam_obj, cam['position'], cam['target'], cam.get('fov', 50.0))
        mask_file = out_dir / f"{cam['name']}_mask.png"
        scene.render.filepath = str(mask_file)
        bpy.ops.render.render(write_still=True)
        mask_paths[cam['name']] = str(mask_file)

    report_path.write_text(json.dumps({
        'status': 'pass',
        'rgb_paths': rgb_paths,
        'mask_paths': mask_paths,
        'id_palette': id_palette,
        'resolution': [width, height],
    }, indent=2), encoding='utf-8')


def cmd_reopen(blend_path: Path, report_path: Path):
    bpy.ops.wm.open_mainfile(filepath=str(blend_path))
    groups = _node_mesh_groups()
    report_path.write_text(json.dumps({
        'status': 'pass',
        'objects': len(bpy.data.objects),
        'meshes': sum(1 for o in bpy.data.objects if o.type == 'MESH'),
        'coworld_nodes': sorted(groups),
    }, indent=2), encoding='utf-8')


def main():
    argv = sys.argv[sys.argv.index('--') + 1:]
    cmd = argv[0]
    if cmd == 'build':
        cmd_build(Path(argv[1]), Path(argv[2]))
    elif cmd == 'validate':
        cmd_validate(Path(argv[1]), Path(argv[2]), Path(argv[3]))
    elif cmd == 'capture':
        cmd_capture(Path(argv[1]), Path(argv[2]), Path(argv[3]), Path(argv[4]))
    elif cmd == 'reopen':
        cmd_reopen(Path(argv[1]), Path(argv[2]))
    else:
        raise SystemExit(f'Unknown command: {cmd}')


if __name__ == '__main__':
    main()
