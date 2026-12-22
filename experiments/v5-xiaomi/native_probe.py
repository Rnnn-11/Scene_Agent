"""Isolated native Blender smoke test with a disposable unrelated scene, no model access."""

from pathlib import Path
from tempfile import TemporaryDirectory

from coworld.workspace import write


def smoke(rt, instrument):
    with TemporaryDirectory() as folder:
        ws = Path(folder) / "smoke"
        instrument(
            rt,
            ws,
            "init",
            "--track",
            "scene",
            "--language",
            "scene_blender",
            "--prompt",
            "One sculpture on a test plinth",
        )
        bounds = {"center": [0, 1, 0], "extents": [10, 5, 10]}
        write(
            ws / "plan.json",
            {
                "title": "Smoke",
                "summary": "One sculpture",
                "setting": "outdoors",
                "bounds": bounds,
                "environment": "sun",
                "zones": [{"name": "Plaza", "description": "test", "bbox": bounds}],
                "cameras": [{"name": "View", "position": [3, 2, 4], "look_at": [0, 1, 0]}],
            },
        )
        plan = instrument(rt, ws, "validate-plan")
        if not plan["ok"]:
            raise RuntimeError(plan["text"])
        (ws / "src/zones").mkdir(exist_ok=True)
        (ws / "src/env.py").write_text("""
import bpy, bmesh
def height_at(x, y):
    return 0.0
def build_env(ctx):
    ctx.scene.world = bpy.data.worlds.new('Sky')
    sun = bpy.data.objects.new('Sun', bpy.data.lights.new('Sun', 'SUN'))
    sun.data.energy = 3
    ctx.collection.objects.link(sun)
    return {}
""")
        (ws / "src/zones/plaza.py").write_text("""
import bpy, bmesh
def build(ctx):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=2)
    me = bpy.data.meshes.new('Sculpture')
    bm.to_mesh(me)
    bm.free()
    me.materials.append(bpy.data.materials.new('Clay'))
    obj = bpy.data.objects.new('Sculpture', me)
    obj.location.z = 1
    ctx.collection.objects.link(obj)
    return ctx.collection
""")
        build = instrument(rt, ws, "build")
        if not (ws / "artifacts/scene.blend").is_file() or not build["ok"]:
            raise RuntimeError(build["text"])
        views = instrument(rt, ws, "scene-views")
        if not views["ok"] or not views["images"] or views["numbers"]["n_views"] < 2:
            raise RuntimeError(views["text"])
        print("Native build, probe and Cycles OK. No Mify calls.", flush=True)
