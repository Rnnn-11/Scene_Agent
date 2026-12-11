"""Single-process batch checker for scene_blender src/assets/<snake>.py modules."""
from __future__ import annotations

import importlib
import json
import math
import os
import random
import sys
import traceback
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import bpy  # noqa: E402
from mathutils import Vector  # noqa: E402
from run_bpy import clear_scene  # noqa: E402
from _wrapper_common import _write_json_atomic, seed_everything, wrapper_argv  # noqa: E402


class _Ctx:
    def __init__(self, scene: Any, col: Any) -> None:
        self.scene = scene
        self.collection = col
        self.env: dict[str, Any] = {}
        self.assets: dict[str, Any] = {}
        self.fps = 30
        self.times = (0.0, 1.5)

    @staticmethod
    def height_at(x: float, y: float) -> float:
        return 0.0

    @staticmethod
    def rng(seed: int = 0) -> random.Random:
        return random.Random(seed)

    def frame(self, t: float) -> int:
        return 1 + round(t * self.fps)


def _activate_collection(col: Any) -> None:
    def _walk(lc: Any) -> Any:
        if lc.collection == col:
            return lc
        for c in lc.children:
            found = _walk(c)
            if found is not None:
                return found
        return None
    lc = _walk(bpy.context.view_layer.layer_collection)
    if lc is not None:
        bpy.context.view_layer.active_layer_collection = lc


def _check_one(src_dir: str, snake: str, rel: str) -> dict[str, Any]:
    clear_scene(bpy)
    seed_everything(0)
    for k in list(sys.modules):
        if k == "assets" or k.startswith("assets."):
            del sys.modules[k]
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    col = bpy.data.collections.new(snake)
    bpy.context.scene.collection.children.link(col)
    _activate_collection(col)
    ctx = _Ctx(bpy.context.scene, col)
    try:
        mod = importlib.import_module(f"assets.{snake}")
        fn = getattr(mod, f"build_{snake}", None)
        if not callable(fn):
            return {"ok": False, "ran": True, "fatal": True, "errors": [f"{rel}: missing callable build_{snake}(ctx)"]}
        ret = fn(ctx)
        if not isinstance(ret, bpy.types.Collection):
            return {"ok": False, "ran": True, "fatal": True, "errors": [f"build_{snake}(ctx) returned no Collection"]}
    except Exception as e:
        tb = traceback.extract_tb(e.__traceback__)
        loc = f"{rel}:{tb[-1].lineno}" if tb else rel
        return {"ok": False, "ran": True, "fatal": True, "errors": [f"{loc}: {type(e).__name__}: {str(e)[:300]}"]}

    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    objs = list(ret.all_objects)
    tris = 0
    meshes = 0
    mats: set[str] = set()
    mn = [math.inf, math.inf, math.inf]
    mx = [-math.inf, -math.inf, -math.inf]
    for ob in objs:
        if ob.type not in ("MESH", "CURVE", "SURFACE", "FONT", "META"):
            continue
        ev = ob.evaluated_get(deps)
        me = ev.to_mesh()
        if me is None:
            continue
        try:
            me.calc_loop_triangles()
            if len(me.vertices) == 0:
                continue
            meshes += 1
            tris += len(me.loop_triangles)
            for m in me.materials:
                if m is not None:
                    mats.add(m.name)
            mw = ev.matrix_world
            for v in me.vertices:
                w = mw @ v.co
                for i in range(3):
                    val = float(w[i])
                    if not math.isfinite(val):
                        return {"ok": False, "ran": True, "fatal": True, "errors": [f"{rel}: NonFiniteError: non-finite vertex in {ob.name}"]}
                    if val < mn[i]:
                        mn[i] = val
                    if val > mx[i]:
                        mx[i] = val
        finally:
            ev.to_mesh_clear()

    if meshes == 0 or not all(math.isfinite(x) for x in mn + mx):
        return {"ok": False, "ran": True, "fatal": True, "errors": [f"{rel}: asset built no mesh geometry"]}

    # Blender Z-up -> GLB Y-up: extents (x, z, y), min_y = min_z
    size_m = [round(mx[0] - mn[0], 3), round(mx[2] - mn[2], 3), round(mx[1] - mn[1], 3)]
    return {
        "ok": True,
        "ran": True,
        "fatal": False,
        "errors": [],
        "tris": int(tris),
        "size_m": size_m,
        "min_y": round(mn[2], 3),
        "meshes": int(meshes),
        "materials": len(mats),
    }


def main() -> int:
    argv = wrapper_argv()
    job = json.loads(open(argv[0], encoding="utf-8").read())
    src_dir = job["src_dir"]
    out_path = job["out_path"]
    results = {}
    for item in job["assets"]:
        results[item["snake"]] = _check_one(src_dir, item["snake"], item["rel"])
    _write_json_atomic(out_path, results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
