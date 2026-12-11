"""Blender 4.5 LTS headless multi-condition pass renderer for XM-World.

Executed inside Blender (`blender --background scene.blend --python harness/blender_render_passes.py -- ...`):
  1. Validates scene structure (mesh/triangle count, ADE20K semantic coverage, camera motion).
  2. Renders pixel-aligned passes:
       - shaded_rgb      (native scene lighting & materials via BLENDER_EEVEE_NEXT)
       - clay_greybox    (neutral matte clay material override with scene lighting)
       - normal          (OpenGL view-space normal map, +Z=[128,128,255])
       - depth           (smooth perceptual inverse-linear depth, closer=bright, sky=black)
       - semantic_ade20k (unlit zero-AA exact ADE20K Color150 segmentation map)
  3. Exports `camera_poses.json` and `stats.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

import bpy


ADE20K_PALETTE: dict[str, tuple[int, int, int]] = {
    "wall": (120, 120, 120),
    "building": (180, 120, 120),
    "sky": (6, 230, 230),
    "floor": (80, 50, 50),
    "tree": (4, 200, 3),
    "ceiling": (120, 120, 80),
    "road": (140, 140, 140),
    "runway": (140, 140, 140),
    "grass": (4, 250, 7),
    "sidewalk": (235, 255, 7),
    "person": (150, 5, 61),
    "earth": (120, 120, 70),
    "terrain": (120, 120, 70),
    "mountain": (143, 255, 140),
    "plant": (204, 255, 4),
    "water": (61, 230, 250),
    "sea": (9, 7, 230),
    "car": (0, 102, 200),
    "van": (0, 102, 200),
    "rock": (255, 5, 153),
    "fence": (255, 184, 6),
    "railing": (255, 184, 6),
    "sand": (204, 70, 3),
    "bridge": (194, 255, 0),
    "truck": (255, 0, 20),
    "bus": (0, 255, 245),
    "streetlight": (224, 255, 8),
    "signboard": (0, 235, 255),
    "traffic_light": (255, 61, 0),
    "boat": (71, 0, 255),
    "bicycle": (0, 255, 112),
    "motorcycle": (0, 255, 112),
    "scooter": (0, 255, 112),
    "airplane": (0, 173, 255),
    "animal": (255, 122, 8),
    "bench": (255, 9, 224),
    "chair": (204, 5, 255),
    "table": (255, 160, 5),
    "sculpture": (0, 112, 255),
    "column": (250, 10, 15),
    "pier": (0, 255, 194),
    "tent": (255, 245, 0),
    "stairs": (255, 194, 7),
    "slope": (255, 194, 7),
    "box": (0, 255, 20),
    "default_prop": (160, 150, 20),
}

NAME_HEURISTICS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"road|street|lane|asphalt|highway|path", re.I), "road"),
    (re.compile(r"sidewalk|curb|walkway|promenade|pavement", re.I), "sidewalk"),
    (re.compile(r"bldg|building|tower|skyscraper|house|chalet|cabin|barn|dome|shop|castle|roof|chimney|porch", re.I), "building"),
    (re.compile(r"wall|tunnel", re.I), "wall"),
    (re.compile(r"floor|ground_indoor", re.I), "floor"),
    (re.compile(r"ceil|roof_indoor", re.I), "ceiling"),
    (re.compile(r"tree|trunk|crown|leaf|pine|spruce|fir|oak|palm|willow|shrub|conifer|foliage", re.I), "tree"),
    (re.compile(r"grass|lawn|meadow", re.I), "grass"),
    (re.compile(r"terrain|ground|hill|valley|slope|regolith", re.I), "terrain"),
    (re.compile(r"mountain|peak|ridge|alps", re.I), "mountain"),
    (re.compile(r"water|pond|river|stream|creek|moat", re.I), "water"),
    (re.compile(r"sea|ocean|bay", re.I), "sea"),
    (re.compile(r"sand|beach", re.I), "sand"),
    (re.compile(r"bridge|overpass|ramp", re.I), "bridge"),
    (re.compile(r"pier|dock|boardwalk", re.I), "pier"),
    (re.compile(r"fence|rail|barrier|guardrail", re.I), "fence"),
    (re.compile(r"truck|pickup|tanker|tipper", re.I), "truck"),
    (re.compile(r"bus|minibus", re.I), "bus"),
    (re.compile(r"bike|bicycle|scooter|motorcycle", re.I), "bicycle"),
    (re.compile(r"boat|ship|vessel|sail", re.I), "boat"),
    (re.compile(r"plane|aircraft|drone|heli|spinner", re.I), "airplane"),
    (re.compile(r"car|sedan|suv|taxi|coupe|vehicle|rover|wheel|chassis", re.I), "car"),
    (re.compile(r"person|ped|human|hiker|villager|visitor|walker|guard|runner|worker|actor|torso|limb|head|ego", re.I), "person"),
    (re.compile(r"animal|horse|bird|dog|fish|cow|sheep", re.I), "animal"),
    (re.compile(r"rock|boulder|cliff|crater|stone", re.I), "rock"),
    (re.compile(r"lamp|light|pole", re.I), "streetlight"),
    (re.compile(r"traffic", re.I), "traffic_light"),
    (re.compile(r"sign|billboard|gantry", re.I), "signboard"),
    (re.compile(r"bench", re.I), "bench"),
    (re.compile(r"chair", re.I), "chair"),
    (re.compile(r"table", re.I), "table"),
    (re.compile(r"statue|sculpture|monument", re.I), "sculpture"),
    (re.compile(r"col|pillar|column", re.I), "column"),
    (re.compile(r"tent|stall|awning|canopy", re.I), "tent"),
    (re.compile(r"stair|step", re.I), "stairs"),
    (re.compile(r"sky|cloud", re.I), "sky"),
]


def srgb_to_linear(c: float) -> float:
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def rgb255_to_linear(rgb: tuple[int, int, int]) -> tuple[float, float, float, float]:
    return (
        srgb_to_linear(rgb[0] / 255.0),
        srgb_to_linear(rgb[1] / 255.0),
        srgb_to_linear(rgb[2] / 255.0),
        1.0,
    )


def resolve_semantic(obj: bpy.types.Object) -> tuple[str, bool]:
    """Return `(label, explicit_tag)` by walking up parent hierarchy then name heuristics."""
    cur = obj
    while cur is not None:
        raw = cur.get("semantic")
        if isinstance(raw, str) and raw.strip():
            key = raw.strip().lower().replace(" ", "_")
            return (key if key in ADE20K_PALETTE else "default_prop"), True
        cur = cur.parent
    # Also check collections containing obj
    for col in obj.users_collection:
        raw = col.get("semantic")
        if isinstance(raw, str) and raw.strip():
            key = raw.strip().lower().replace(" ", "_")
            return (key if key in ADE20K_PALETTE else "default_prop"), True
    for pat, label in NAME_HEURISTICS:
        if pat.search(obj.name):
            return label, False
    return "default_prop", False


def _eval_color_socket(sock, depth: int = 0) -> tuple[float, float, float, float] | None:
    """Recursively estimate a representative linear RGBA color from a Blender procedural shader node graph."""
    if sock is None or depth > 12:
        return None
    if not sock.is_linked:
        dv = getattr(sock, "default_value", None)
        if dv is not None and len(dv) >= 3:
            return (float(dv[0]), float(dv[1]), float(dv[2]), float(dv[3]) if len(dv) > 3 else 1.0)
        return None
    src = sock.links[0].from_node
    ntype = src.type
    if ntype == "TEX_IMAGE":
        return None  # Native image textures export directly in glTF
    if ntype == "RGB":
        dv = src.outputs[0].default_value
        return (float(dv[0]), float(dv[1]), float(dv[2]), 1.0)
    if ntype == "VALTORGB":
        elems = src.color_ramp.elements
        if elems:
            r = sum(e.color[0] for e in elems) / len(elems)
            g = sum(e.color[1] for e in elems) / len(elems)
            b = sum(e.color[2] for e in elems) / len(elems)
            return (float(r), float(g), float(b), 1.0)
    if ntype == "MIX" and getattr(src, "data_type", "") == "RGBA":
        fac = 0.5 if src.inputs[0].is_linked else float(src.inputs[0].default_value)
        fac = max(0.0, min(1.0, fac))
        ca = _eval_color_socket(src.inputs[6], depth + 1)
        cb = _eval_color_socket(src.inputs[7], depth + 1)
        if ca and cb:
            return (
                ca[0] * (1.0 - fac) + cb[0] * fac,
                ca[1] * (1.0 - fac) + cb[1] * fac,
                ca[2] * (1.0 - fac) + cb[2] * fac,
                1.0,
            )
        return ca or cb
    if ntype == "MIX_RGB":
        fac = 0.5 if src.inputs[0].is_linked else float(src.inputs[0].default_value)
        fac = max(0.0, min(1.0, fac))
        ca = _eval_color_socket(src.inputs[1], depth + 1)
        cb = _eval_color_socket(src.inputs[2], depth + 1)
        if ca and cb:
            return (
                ca[0] * (1.0 - fac) + cb[0] * fac,
                ca[1] * (1.0 - fac) + cb[1] * fac,
                ca[2] * (1.0 - fac) + cb[2] * fac,
                1.0,
            )
        return ca or cb
    if ntype in ("HUE_SAT", "BRIGHTCONTRAST", "GAMMA", "INVERT"):
        col_in = src.inputs.get("Color")
        return _eval_color_socket(col_in, depth + 1)
    return None


def _export_glb_with_flattened_procedural_colors(glb_path: Path) -> None:
    """Temporarily bake representative flat Base Colors for procedural nodes so glTF does not fall back to white."""
    saved_links: list[tuple[bpy.types.NodeTree, bpy.types.NodeSocket, bpy.types.NodeSocket, tuple]] = []
    for mat in bpy.data.materials:
        if not mat.use_nodes or mat.node_tree is None:
            continue
        nt = mat.node_tree
        for node in nt.nodes:
            if node.type != "BSDF_PRINCIPLED":
                continue
            base_in = node.inputs.get("Base Color")
            if base_in is not None and base_in.is_linked:
                src_node = base_in.links[0].from_node
                if src_node.type == "TEX_IMAGE":
                    continue
                approx = _eval_color_socket(base_in)
                if approx is not None:
                    old_dv = tuple(base_in.default_value)
                    for lk in list(base_in.links):
                        saved_links.append((nt, lk.from_socket, lk.to_socket, old_dv))
                        nt.links.remove(lk)
                    base_in.default_value = approx
    try:
        bpy.ops.export_scene.gltf(
            filepath=str(glb_path),
            export_format="GLB",
            export_yup=True,
            export_animations=True,
            export_frame_range=True,
            export_lights=True,
            export_cameras=True,
            export_materials="EXPORT",
        )
    finally:
        for nt, from_s, to_s, old_dv in saved_links:
            to_s.default_value = old_dv
            nt.links.new(from_s, to_s)


def make_clay_material() -> bpy.types.Material:
    mat = bpy.data.materials.new(name="__XM_CLAY__")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.52, 0.52, 0.52, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.85
    bsdf.inputs["Metallic"].default_value = 0.0
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_normal_material() -> bpy.types.Material:
    mat = bpy.data.materials.new(name="__XM_NORMAL__")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emis = nt.nodes.new("ShaderNodeEmission")
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    vtrans = nt.nodes.new("ShaderNodeVectorTransform")
    vtrans.vector_type = "NORMAL"
    vtrans.convert_from = "WORLD"
    vtrans.convert_to = "CAMERA"
    vnorm = nt.nodes.new("ShaderNodeVectorMath")
    vnorm.operation = "NORMALIZE"
    vmul = nt.nodes.new("ShaderNodeVectorMath")
    vmul.operation = "MULTIPLY"
    # Blender ShaderNodeVectorTransform(WORLD->CAMERA) uses -Z toward viewer; negate Z for OpenGL +Z=[128,128,255]
    vmul.inputs[1].default_value = (0.5, 0.5, -0.5)
    vadd = nt.nodes.new("ShaderNodeVectorMath")
    vadd.operation = "ADD"
    vadd.inputs[1].default_value = (0.5, 0.5, 0.5)
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    comb = nt.nodes.new("ShaderNodeCombineColor")
    # Convert encoded [0..1] normal RGB to linear so Standard sRGB output matches [128,128,255] for +Z
    gamma = nt.nodes.new("ShaderNodeGamma")
    gamma.inputs["Gamma"].default_value = 2.2

    nt.links.new(geom.outputs["Normal"], vtrans.inputs["Vector"])
    nt.links.new(vtrans.outputs["Vector"], vnorm.inputs[0])
    nt.links.new(vnorm.outputs["Vector"], vmul.inputs[0])
    nt.links.new(vmul.outputs["Vector"], vadd.inputs[0])
    nt.links.new(vadd.outputs["Vector"], sep.inputs["Vector"])
    nt.links.new(sep.outputs["X"], comb.inputs["Red"])
    nt.links.new(sep.outputs["Y"], comb.inputs["Green"])
    nt.links.new(sep.outputs["Z"], comb.inputs["Blue"])
    nt.links.new(comb.outputs["Color"], gamma.inputs["Color"])
    nt.links.new(gamma.outputs["Color"], emis.inputs["Color"])
    nt.links.new(emis.outputs["Emission"], out.inputs["Surface"])
    return mat


def make_depth_material(scale: float = 18.0) -> bpy.types.Material:
    """Smooth perceptual inverse-linear depth: 1 / (1 + view_distance / scale), closer=bright, sky=black."""
    mat = bpy.data.materials.new(name="__XM_DEPTH__")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emis = nt.nodes.new("ShaderNodeEmission")
    cam = nt.nodes.new("ShaderNodeCameraData")
    div = nt.nodes.new("ShaderNodeMath")
    div.operation = "DIVIDE"
    div.inputs[1].default_value = scale
    add = nt.nodes.new("ShaderNodeMath")
    add.operation = "ADD"
    add.inputs[1].default_value = 1.0
    inv = nt.nodes.new("ShaderNodeMath")
    inv.operation = "DIVIDE"
    inv.inputs[0].default_value = 1.0
    inv.use_clamp = True
    comb = nt.nodes.new("ShaderNodeCombineColor")
    gamma = nt.nodes.new("ShaderNodeGamma")
    gamma.inputs["Gamma"].default_value = 2.2

    nt.links.new(cam.outputs["View Distance"], div.inputs[0])
    nt.links.new(div.outputs["Value"], add.inputs[0])
    nt.links.new(add.outputs["Value"], inv.inputs[1])
    nt.links.new(inv.outputs["Value"], comb.inputs["Red"])
    nt.links.new(inv.outputs["Value"], comb.inputs["Green"])
    nt.links.new(inv.outputs["Value"], comb.inputs["Blue"])
    nt.links.new(comb.outputs["Color"], gamma.inputs["Color"])
    nt.links.new(gamma.outputs["Color"], emis.inputs["Color"])
    nt.links.new(emis.outputs["Emission"], out.inputs["Surface"])
    return mat


def make_solid_world(name: str, rgb255: tuple[int, int, int]) -> bpy.types.World:
    w = bpy.data.worlds.new(name=name)
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = rgb255_to_linear(rgb255)
    bg.inputs["Strength"].default_value = 1.0
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    return w


def make_semantic_materials() -> dict[str, bpy.types.Material]:
    mats: dict[str, bpy.types.Material] = {}
    for label, rgb in ADE20K_PALETTE.items():
        m = bpy.data.materials.new(name=f"__XM_SEM_{label}__")
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        emis = nt.nodes.new("ShaderNodeEmission")
        emis.inputs["Color"].default_value = rgb255_to_linear(rgb)
        emis.inputs["Strength"].default_value = 1.0
        nt.links.new(emis.outputs["Emission"], out.inputs["Surface"])
        mats[label] = m
    return mats


def configure_eevee(scene: bpy.types.Scene, width: int, height: int, samples: int = 16) -> None:
    scene.render.engine = "BLENDER_EEVEE_NEXT"
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    if hasattr(scene, "eevee"):
        if hasattr(scene.eevee, "taa_render_samples"):
            scene.eevee.taa_render_samples = samples
        if hasattr(scene.eevee, "use_shadows"):
            scene.eevee.use_shadows = True


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    args = argv[argv.index("--") + 1 :] if "--" in argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", required=True)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--frames", required=True, help="Comma-separated frame indices, e.g. 24 or 1..120")
    p.add_argument("--passes", default="shaded_rgb,clay_greybox,normal,depth,semantic_ade20k")
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--export-glb", default="", help="Optional output path for interactive WebGL scene.glb")
    return p.parse_args(args)


def expand_frames(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if ".." in part:
            a, b = part.split("..", 1)
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = expand_frames(args.frames)
    pass_list = [p.strip() for p in args.passes.split(",") if p.strip()]

    scene = bpy.context.scene
    if scene.camera is None:
        cams = [o for o in scene.objects if o.type == "CAMERA"]
        if cams:
            scene.camera = cams[0]
        else:
            raise RuntimeError("No active camera found in scene.blend")

    # 1. Inspect geometry, semantic coverage, and camera motion across timeline
    mesh_objs = [o for o in scene.objects if o.type == "MESH" and not o.hide_render]
    tri_count = 0
    explicit_tagged = 0
    sem_classes: set[str] = set()
    obj_sem_map: dict[str, str] = {}
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for o in mesh_objs:
        label, is_explicit = resolve_semantic(o)
        obj_sem_map[o.name] = label
        sem_classes.add(label)
        if is_explicit:
            explicit_tagged += 1
        eval_o = o.evaluated_get(depsgraph)
        try:
            me = eval_o.to_mesh()
            if me is not None:
                me.calc_loop_triangles()
                tri_count += len(me.loop_triangles)
                eval_o.to_mesh_clear()
        except Exception:
            pass

    # Sample camera trajectory over [frame_start..frame_end]
    f_start = max(1, int(scene.frame_start))
    f_end = max(f_start + 1, int(scene.frame_end))
    fps = float(scene.render.fps or 24)
    sample_fs = sorted({int(round(f_start + (f_end - f_start) * i / 10.0)) for i in range(11)})
    cam_positions: list[list[float]] = []
    for f in sample_fs:
        scene.frame_set(f)
        pos = scene.camera.matrix_world.translation
        cam_positions.append([float(pos.x), float(pos.y), float(pos.z)])
    total_dist = 0.0
    for i in range(1, len(cam_positions)):
        dx = cam_positions[i][0] - cam_positions[i - 1][0]
        dy = cam_positions[i][1] - cam_positions[i - 1][1]
        dz = cam_positions[i][2] - cam_positions[i - 1][2]
        total_dist += math.sqrt(dx * dx + dy * dy + dz * dz)
    duration_sec = max(1e-3, (f_end - f_start) / fps)
    avg_speed = total_dist / duration_sec

    # Record per-requested-frame camera poses
    poses: list[dict] = []
    for f in frames:
        scene.frame_set(f)
        cam = scene.camera
        mw = cam.matrix_world
        poses.append(
            {
                "frame": f,
                "time_sec": round((f - f_start) / fps, 4),
                "position": [round(float(mw.translation.x), 4), round(float(mw.translation.y), 4), round(float(mw.translation.z), 4)],
                "matrix_world": [[round(float(v), 6) for v in row] for row in mw],
                "lens_mm": float(cam.data.lens),
                "sensor_width_mm": float(cam.data.sensor_width),
                "clip_start": float(cam.data.clip_start),
                "clip_end": float(cam.data.clip_end),
            }
        )
    (out_dir / "camera_poses.json").write_text(json.dumps(poses, indent=2), encoding="utf-8")

    stats = {
        "mesh_count": len(mesh_objs),
        "triangle_count": tri_count,
        "explicit_semantic_tagged": explicit_tagged,
        "semantic_coverage_ratio": round(explicit_tagged / max(1, len(mesh_objs)), 4),
        "semantic_classes": sorted(sem_classes),
        "camera_name": scene.camera.name,
        "frame_start": f_start,
        "frame_end": f_end,
        "fps": fps,
        "camera_travel_m": round(total_dist, 3),
        "camera_avg_speed_mps": round(avg_speed, 3),
        "rendered_frames": len(frames),
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    # Optional: export interactive GLB (preserving original materials, animations, cameras & lights)
    if args.export_glb:
        glb_path = Path(args.export_glb).resolve()
        glb_path.parent.mkdir(parents=True, exist_ok=True)
        scene.frame_set(f_start)
        try:
            _export_glb_with_flattened_procedural_colors(glb_path)
            stats["exported_glb"] = str(glb_path)
            (out_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        except Exception as exc:
            print(f"WARN: GLB export failed: {exc}")

    # Backup original scene settings and per-mesh materials (EEVEE Next ignores view_layer.material_override)
    orig_world = scene.world
    orig_view_transform = scene.view_settings.view_transform
    orig_look = scene.view_settings.look
    orig_exposure = scene.view_settings.exposure
    orig_filter_size = scene.render.filter_size
    saved_materials: dict[str, list[bpy.types.Material | None]] = {}
    for o in mesh_objs:
        if o.data is not None and o.data.name not in saved_materials:
            saved_materials[o.data.name] = list(o.data.materials)

    def _set_uniform_material(mat: bpy.types.Material) -> None:
        seen: set[str] = set()
        for o in mesh_objs:
            if o.data is None or o.data.name in seen:
                continue
            seen.add(o.data.name)
            o.data.materials.clear()
            o.data.materials.append(mat)

    def _restore_materials() -> None:
        seen: set[str] = set()
        for o in mesh_objs:
            if o.data is None or o.data.name in seen:
                continue
            seen.add(o.data.name)
            o.data.materials.clear()
            for m in saved_materials.get(o.data.name, []):
                o.data.materials.append(m)

    # 2. Pass: shaded_rgb
    if "shaded_rgb" in pass_list:
        pdir = out_dir / "shaded_rgb"
        pdir.mkdir(exist_ok=True)
        configure_eevee(scene, args.width, args.height, samples=args.samples)
        _restore_materials()
        scene.world = orig_world
        scene.view_settings.view_transform = orig_view_transform
        scene.view_settings.look = orig_look
        scene.view_settings.exposure = orig_exposure
        scene.render.filter_size = orig_filter_size
        for idx, f in enumerate(frames):
            scene.frame_set(f)
            scene.render.filepath = str(pdir / f"{idx:05d}.png")
            bpy.ops.render.render(write_still=True)

    # 3. Pass: clay_greybox
    if "clay_greybox" in pass_list:
        pdir = out_dir / "clay_greybox"
        pdir.mkdir(exist_ok=True)
        clay_mat = make_clay_material()
        configure_eevee(scene, args.width, args.height, samples=max(8, args.samples // 2))
        _set_uniform_material(clay_mat)
        scene.world = orig_world
        scene.view_settings.view_transform = orig_view_transform
        scene.view_settings.look = orig_look
        scene.view_settings.exposure = orig_exposure
        scene.render.filter_size = orig_filter_size
        for idx, f in enumerate(frames):
            scene.frame_set(f)
            scene.render.filepath = str(pdir / f"{idx:05d}.png")
            bpy.ops.render.render(write_still=True)

    # 4. Pass: normal (OpenGL view-space normal)
    if "normal" in pass_list:
        pdir = out_dir / "normal"
        pdir.mkdir(exist_ok=True)
        norm_mat = make_normal_material()
        norm_world = make_solid_world("__XM_WORLD_NORMAL__", (128, 128, 255))
        configure_eevee(scene, args.width, args.height, samples=1)
        scene.eevee.use_shadows = False
        scene.world = norm_world
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.look = "None"
        scene.view_settings.exposure = 0.0
        scene.render.filter_size = 0.5
        _set_uniform_material(norm_mat)
        for idx, f in enumerate(frames):
            scene.frame_set(f)
            scene.render.filepath = str(pdir / f"{idx:05d}.png")
            bpy.ops.render.render(write_still=True)

    # 5. Pass: depth (perceptual inverse-linear depth)
    if "depth" in pass_list:
        pdir = out_dir / "depth"
        pdir.mkdir(exist_ok=True)
        depth_mat = make_depth_material(scale=18.0)
        depth_world = make_solid_world("__XM_WORLD_DEPTH__", (0, 0, 0))
        configure_eevee(scene, args.width, args.height, samples=1)
        scene.eevee.use_shadows = False
        scene.world = depth_world
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.look = "None"
        scene.view_settings.exposure = 0.0
        scene.render.filter_size = 0.5
        _set_uniform_material(depth_mat)
        for idx, f in enumerate(frames):
            scene.frame_set(f)
            scene.render.filepath = str(pdir / f"{idx:05d}.png")
            bpy.ops.render.render(write_still=True)

    # 6. Pass: semantic_ade20k (unlit, zero-AA exact ADE20K Color150)
    if "semantic_ade20k" in pass_list:
        pdir = out_dir / "semantic_ade20k"
        pdir.mkdir(exist_ok=True)
        sem_mats = make_semantic_materials()
        sem_world = make_solid_world("__XM_WORLD_SEMANTIC__", ADE20K_PALETTE["sky"])
        configure_eevee(scene, args.width, args.height, samples=1)
        scene.eevee.use_shadows = False
        scene.world = sem_world
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.look = "None"
        scene.view_settings.exposure = 0.0
        scene.render.filter_size = 0.01

        # Make shared meshes single-user if objects with different semantics share a mesh datablock
        mesh_sem_owner: dict[str, str] = {}
        for o in mesh_objs:
            if o.data is None:
                continue
            label = obj_sem_map.get(o.name, "default_prop")
            prev = mesh_sem_owner.get(o.data.name)
            if prev is not None and prev != label:
                o.data = o.data.copy()
            mesh_sem_owner[o.data.name] = label
            mat = sem_mats.get(label, sem_mats["default_prop"])
            o.data.materials.clear()
            o.data.materials.append(mat)

        for idx, f in enumerate(frames):
            scene.frame_set(f)
            scene.render.filepath = str(pdir / f"{idx:05d}.png")
            bpy.ops.render.render(write_still=True)

    print("XM_BLENDER_PASSES_OK", json.dumps(stats))


if __name__ == "__main__":
    main()
