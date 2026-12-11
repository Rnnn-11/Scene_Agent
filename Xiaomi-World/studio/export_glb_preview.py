"""Headless Blender script: export any .blend (mid-poly or SceneVerse-SA high-poly) to web-ready .glb.

Usage:
    blender --background <scene.blend> --python studio/export_glb_preview.py -- \
        --out <preview_scene.glb> --max-tris 350000
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import bpy


def _parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, help="Output .glb path")
    p.add_argument("--max-tris", type=int, default=350000, help="Target triangle budget for smooth WebGL WASD")
    return p.parse_args(argv)


def _count_tris() -> int:
    depsgraph = bpy.context.evaluated_depsgraph_get()
    total = 0
    for inst in depsgraph.object_instances:
        obj = inst.object
        if obj.type != "MESH":
            continue
        mesh = obj.data
        if mesh:
            mesh.calc_loop_triangles()
            total += len(mesh.loop_triangles)
    return total


def main() -> None:
    args = _parse_args()
    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Remove huge infinite fog/world volumes that don't export cleanly to glTF
    for obj in list(bpy.data.objects):
        if obj.type in ("VOLUME",):
            bpy.data.objects.remove(obj, do_unlink=True)

    # Optionally lightly decimate only very dense unique meshes when scene exceeds WebGL budget
    raw_tris = _count_tris()
    decimated = False
    if raw_tris > args.max_tris and args.max_tris > 0:
        ratio = max(0.18, min(0.85, float(args.max_tris) / float(raw_tris)))
        seen_data: set[str] = set()
        for obj in bpy.data.objects:
            if obj.type != "MESH" or not obj.data or obj.data.name in seen_data:
                continue
            seen_data.add(obj.data.name)
            if len(obj.data.polygons) < 4000:
                continue
            try:
                mod = obj.modifiers.new(name="__StudioPreviewDecimate", type="DECIMATE")
                mod.ratio = ratio
                mod.use_collapse_triangulate = True
                decimated = True
            except Exception:
                pass

    # Export clean GLB (Blender 4.5 & 5.2 compatible kwargs)
    export_kwargs = {
        "filepath": str(out_path),
        "export_format": "GLB",
        "use_selection": False,
        "export_apply": True,
        "export_texcoords": True,
        "export_normals": True,
        "export_materials": "EXPORT",
        "export_cameras": True,
        "export_lights": True,
        "export_animations": True,
        "export_yup": True,
    }
    try:
        bpy.ops.export_scene.gltf(**export_kwargs)
    except TypeError:
        # Fallback for version differences
        export_kwargs.pop("export_lights", None)
        export_kwargs.pop("export_cameras", None)
        bpy.ops.export_scene.gltf(**export_kwargs)

    size_mb = out_path.stat().st_size / (1024 * 1024) if out_path.is_file() else 0.0
    print(
        json.dumps(
            {
                "ok": out_path.is_file(),
                "out": str(out_path),
                "raw_tris": raw_tris,
                "decimated": decimated,
                "size_mb": round(size_mb, 2),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
