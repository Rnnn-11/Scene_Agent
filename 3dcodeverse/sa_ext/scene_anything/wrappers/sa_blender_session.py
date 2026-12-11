"""Unified Single-Process Blender 5.2 Session for SceneVerse-SA:
    Build (`run_bpy_scene` stages) -> Save `scene.blend` -> Native `BVHTree` Audit -> Cycles CUDA Render.

Eliminates 2 redundant Blender cold starts (~260s on JuiceFS) AND completely removes Chrome `census.glb`
probing (~180s) per round!

Usage:
    blender -b --factory-startup --python sa_blender_session.py -- <session_job.json>
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
import time
import types
from pathlib import Path
from typing import Any


def _wrapper_argv() -> list[str]:
    if "--" in sys.argv:
        return sys.argv[sys.argv.index("--") + 1 :]
    return []


def _check_monotonic(parent_audit: dict[str, Any], cand_audit: dict[str, Any]) -> dict[str, Any]:
    p_cnt = parent_audit.get("defect_counts") or {}
    c_cnt = cand_audit.get("defect_counts") or {}
    regressions: list[str] = []
    for k in ("floating", "interpenetration", "missing_material", "non_light_emission"):
        pv = int(p_cnt.get(k, 0))
        cv = int(c_cnt.get(k, 0))
        if cv > pv:
            regressions.append(f"{k}: {pv} -> {cv}")
    p_meshes = int((parent_audit.get("inventory") or {}).get("mesh_instances", 0))
    c_meshes = int((cand_audit.get("inventory") or {}).get("mesh_instances", 0))
    if c_meshes == 0 or (p_meshes > 0 and c_meshes < max(1, int(0.4 * p_meshes))):
        regressions.append(f"mesh_instances collapsed: {p_meshes} -> {c_meshes}")
    return {"passed": len(regressions) == 0, "regressions": regressions, "parent_defects": p_cnt, "candidate_defects": c_cnt}


def main() -> None:
    import bpy

    argv = _wrapper_argv()
    if not argv:
        raise SystemExit("Usage: sa_blender_session.py -- <session_job.json>")
    with open(argv[0], "r", encoding="utf-8") as f:
        job = json.load(f)

    t_all = time.monotonic()
    this_dir = os.path.dirname(os.path.realpath(__file__))
    c3d_wrappers = os.path.join(job["c3d_root"], "harness", "codeverse3d", "languages", "wrappers")
    for p in (this_dir, c3d_wrappers):
        if p not in sys.path:
            sys.path.insert(0, p)

    import audit_bpy_scene_bvh as bvh_mod
    import render_sa_scene as ren_mod
    import run_bpy_scene as rbs

    ws = os.path.abspath(job["workspace"])
    script = os.path.join(ws, "src", "scene.py")
    src_dir = os.path.dirname(script)
    out_dir = os.path.abspath(job["artifacts_dir"])
    os.makedirs(out_dir, exist_ok=True)
    fps = int(job.get("fps", 24))
    duration_s = float(job.get("duration_s", 4.0))
    times = (0.0, duration_s)

    # 1. Isolated multi-module build (exact 3DCodeVerse run_bpy_scene protocol, minus slow GLB export)
    t_build = time.monotonic()
    report = rbs.new_report(24.0, errors=[], zones_ok=[], zones_failed={}, cameras=[])
    ctx = rbs.SceneContext(bpy.context.scene, fps, times)
    rbs.prepare_scene(bpy, fps, (ctx.frame(times[0]), ctx.frame(times[-1])))
    rbs.seed_everything(0)
    rbs.purge_workspace_modules()
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    exc, g = rbs.run_script(script)
    if exc is not None:
        report.update(rbs.map_exception(exc, script, memory=rbs.MEMORY_HINT))
    else:
        g = g or {}
        stages = rbs.Stages(bpy, script, report)
        stages.claim("src/scene.py", set())
        rbs.build_env(bpy, ctx, stages, src_dir)
        assets_root = rbs.build_assets(
            bpy, ctx, stages, ws, dict(g.get("HEROES") or {}), dict(g.get("ASSETS") or {}), report
        )
        if callable(g.get("create_scene")):
            rbs.activate(bpy, bpy.context.scene.collection)
            ctx.collection = bpy.context.scene.collection
            stages.run("scene", "create_scene", "src/scene.py", lambda: g["create_scene"](ctx))
        built = rbs.build_zones(bpy, ctx, stages, dict(g.get("ZONES") or {}), report)
        report["zones_ok"] = sorted(built)
        with contextlib.suppress(RuntimeError):
            if bpy.context.object and bpy.context.object.mode != "OBJECT":
                bpy.ops.object.mode_set(mode="OBJECT")
        lc = rbs.layer_collection(bpy.context.view_layer, assets_root)
        if lc is not None:
            lc.exclude = True
        rbs.add_cameras(bpy, list(g.get("CAMERAS") or []), report)
        bpy.context.scene.frame_set(ctx.frame(times[0]))

    blend_path = os.path.join(out_dir, "scene.blend")
    try:
        report["warnings"].extend(rbs.save_blend(bpy, blend_path, compress=True))
        report["exported"]["blend"] = blend_path
    except Exception as e:
        report["warnings"].append(f".blend save failed: {e}")

    build_ok = (not report.get("error_type")) and (not report.get("errors")) and os.path.isfile(blend_path)
    report["ok"] = build_ok
    report["build_elapsed_s"] = round(time.monotonic() - t_build, 2)
    with open(os.path.join(out_dir, "bpy_build.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[SA-SESSION:BUILD] ok={build_ok} errors={len(report.get('errors') or [])} elapsed={report['build_elapsed_s']}s")

    # 2. Native BVH Audit in the SAME Blender process (<3s!)
    audit_report: dict[str, Any] = {}
    audit_out = job.get("audit_out")
    if audit_out:
        a_ns = types.SimpleNamespace(
            out=audit_out,
            max_float_m=float(job.get("max_float_m", 0.15)),
            max_burial_m=float(job.get("max_burial_m", 0.80)),
            max_overlap_pairs=60,
        )
        audit_report = bvh_mod.run_audit(a_ns)

    # 3. Optional Monotonic Gate check (skip rendering on regression!)
    mono_result: dict[str, Any] | None = None
    should_render = bool(job.get("render_job")) and (build_ok or bool(job.get("render_even_on_partial_build")))
    parent_audit_p = job.get("parent_audit_path")
    if parent_audit_p and os.path.isfile(parent_audit_p) and audit_report:
        with open(parent_audit_p, "r", encoding="utf-8") as f:
            p_audit = json.load(f)
        mono_result = _check_monotonic(p_audit, audit_report)
        if job.get("monotonic_out"):
            with open(job["monotonic_out"], "w", encoding="utf-8") as f:
                json.dump(mono_result, f, indent=2)
        if not mono_result["passed"]:
            print(f"[SA-SESSION:MONO] REGRESSED {mono_result['regressions']} -> skipping render")
            should_render = False

    # 4. Cycles CUDA GPU Render in the SAME Blender process!
    render_result: dict[str, Any] | None = None
    if should_render and job.get("render_job"):
        rjob = dict(job["render_job"])
        rjob_path = os.path.join(out_dir, "_session_render_job.json")
        with open(rjob_path, "w", encoding="utf-8") as f:
            json.dump(rjob, f, indent=2)
        old_argv = sys.argv
        try:
            sys.argv = ["render_sa_scene.py", "--", rjob_path]
            ren_mod.main()
        finally:
            sys.argv = old_argv
        if rjob.get("result_path") and os.path.isfile(rjob["result_path"]):
            with open(rjob["result_path"], "r", encoding="utf-8") as f:
                render_result = json.load(f)

    summary = {
        "build_ok": build_ok,
        "build_errors": report.get("errors") or [],
        "build_elapsed_s": report["build_elapsed_s"],
        "blend_path": blend_path,
        "audit_ok": bool(audit_report.get("ok")) if audit_report else False,
        "monotonic": mono_result,
        "rendered": render_result is not None,
        "total_session_s": round(time.monotonic() - t_all, 2),
    }
    with open(job["session_result_path"], "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[SA-SESSION] DONE total={summary['total_session_s']}s build_ok={build_ok} rendered={summary['rendered']}")


if __name__ == "__main__":
    main()
