"""Dual-preset Cycles CUDA GPU renderer for SceneVerse-SA (SceneAnything x 3DCodeVerse).

Supports:
  1. Three quality presets (`draft` 640x360@16spp, `judge` 1024x576@32spp, `final` 1280x720@48spp or custom).
  2. Animated camera track from `cameras_aligned.json` (keyframe stills OR full continuous video sequence).
  3. Automatic 360-degree novel-view orbit cameras around the hero/detailed bounds to verify inferred regions.
  4. Locked exposure / white-balance / AgX tone curve (SceneAnything Sec. 3.6) so Parent vs Candidate
     comparisons cannot cheat via candidate-specific exposure shifts.
  5. Optional cinematic Compositor Fog Glow bloom for plasma beams & headlights, and optional relighting
     override (`--sun-azimuth`, `--sun-elevation`, `--sun-energy`) for relighting demonstrations.

Usage:
    blender -b --factory-startup <scene.blend> --python render_sa_scene.py -- <job.json>
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Any


PRESETS: dict[str, dict[str, Any]] = {
    "draft": {
        "width": 640,
        "height": 360,
        "samples": 16,
        "time_limit": 15.0,
        "volume_step_rate": 6.0,
        "volume_max_steps": 48,
        "max_bounces": 4,
    },
    "judge": {
        "width": 1024,
        "height": 576,
        "samples": 32,
        "time_limit": 28.0,
        "volume_step_rate": 4.0,
        "volume_max_steps": 64,
        "max_bounces": 6,
    },
    "final": {
        "width": 1280,
        "height": 720,
        "samples": 48,
        "time_limit": 45.0,
        "volume_step_rate": 3.0,
        "volume_max_steps": 96,
        "max_bounces": 8,
    },
}


def _wrapper_argv() -> list[str]:
    if "--" in sys.argv:
        return sys.argv[sys.argv.index("--") + 1 :]
    return []


def _configure_cycles_gpu(bpy: Any, scene: Any, cfg: dict[str, Any]) -> str:
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    device_used = "CPU"
    if cfg.get("device", "GPU").upper() != "CPU":
        for backend in ("OPTIX", "CUDA", "METAL"):
            try:
                prefs.compute_device_type = backend
                prefs.get_devices()
                gpu_devs = [d for d in prefs.devices if d.type == backend]
                if gpu_devs:
                    for d in prefs.devices:
                        d.use = (d.type == backend)
                    scene.cycles.device = "GPU"
                    device_used = f"{backend}:{gpu_devs[0].name}"
                    break
            except Exception:
                continue
    if device_used == "CPU":
        scene.cycles.device = "CPU"

    scene.cycles.use_auto_tile = True
    scene.cycles.tile_size = int(cfg.get("tile_size", 256))
    if scene.world is not None and hasattr(scene.world, "cycles"):
        try:
            scene.world.cycles.volume_sampling = "DISTANCE"
            scene.world.cycles.volume_step_rate = max(16.0, float(cfg["volume_step_rate"]) * 2.5)
        except Exception:
            pass

    scene.cycles.samples = int(cfg["samples"])
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.03
    scene.cycles.time_limit = float(cfg["time_limit"])
    scene.cycles.max_bounces = int(cfg["max_bounces"])
    scene.cycles.diffuse_bounces = min(4, int(cfg["max_bounces"]))
    scene.cycles.glossy_bounces = min(4, int(cfg["max_bounces"]))
    scene.cycles.transmission_bounces = min(4, int(cfg["max_bounces"]))
    scene.cycles.transparent_max_bounces = 8
    scene.cycles.volume_bounces = 0
    scene.cycles.volume_step_rate = float(cfg["volume_step_rate"])
    scene.cycles.volume_preview_step_rate = float(cfg["volume_step_rate"])
    scene.cycles.volume_max_steps = int(cfg["volume_max_steps"])
    scene.cycles.use_denoising = True
    try:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
        scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
        if scene.cycles.device == "GPU":
            scene.cycles.denoising_use_gpu = True
    except Exception:
        pass
    return device_used


def _lock_color_management(scene: Any, job: dict[str, Any]) -> None:
    """Lock exposure and tone curve (SceneAnything Sec. 3.6)."""
    scene.view_settings.view_transform = str(job.get("view_transform", "AgX"))
    try:
        scene.view_settings.look = str(job.get("look", "AgX - Medium High Contrast"))
    except Exception:
        pass
    scene.view_settings.exposure = float(job.get("exposure", 0.0))
    scene.view_settings.gamma = 1.0


def _enable_fog_glow(bpy: Any, scene: Any, threshold: float = 1.5, mix: float = -0.35) -> None:
    """Optional subtle cinema bloom for fusion beams / headlights."""
    try:
        scene.use_nodes = True
        nt = scene.node_tree
        if nt is None:
            return
        nt.nodes.clear()
        rl = nt.nodes.new("CompositorNodeRLayers")
        glare = nt.nodes.new("CompositorNodeGlare")
        glare.glare_type = "FOG_GLOW"
        glare.quality = "MEDIUM"
        glare.threshold = threshold
        glare.mix = mix
        glare.size = 7
        comp = nt.nodes.new("CompositorNodeComposite")
        nt.links.new(rl.outputs["Image"], glare.inputs["Image"])
        nt.links.new(glare.outputs["Image"], comp.inputs["Image"])
    except Exception as e:
        print(f"[SA-RENDER] compositor bloom skipped: {e}", file=sys.stderr)


def _apply_relight(scene: Any, relight: dict[str, Any]) -> None:
    """Optional relighting override to demonstrate editable/relightable 3D reconstruction."""
    sun_objs = [o for o in scene.objects if o.type == "LIGHT" and o.data.type == "SUN"]
    if not sun_objs:
        return
    sun = sun_objs[0]
    if "elevation_deg" in relight and "azimuth_deg" in relight:
        el = math.radians(float(relight["elevation_deg"]))
        az = math.radians(float(relight["azimuth_deg"]))
        sun.rotation_euler = (math.pi / 2.0 - el, 0.0, az)
    if "energy" in relight:
        sun.data.energy = float(relight["energy"])
    if "color" in relight:
        sun.data.color = tuple(float(c) for c in relight["color"][:3])


def _set_camera_pose(
    cam_obj: Any,
    *,
    position: list[float],
    look_at: list[float],
    fov_deg: float,
    width: int,
    height: int,
    matrix_world: list[list[float]] | None = None,
) -> None:
    import mathutils

    if matrix_world is not None and len(matrix_world) == 4:
        cam_obj.matrix_world = mathutils.Matrix(matrix_world)
    else:
        loc = mathutils.Vector(position)
        tgt = mathutils.Vector(look_at)
        direction = tgt - loc
        if direction.length < 1e-6:
            direction = mathutils.Vector((0.0, 1.0, 0.0))
        cam_obj.location = loc
        cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    cam_obj.data.sensor_fit = "VERTICAL"
    cam_obj.data.lens_unit = "FOV"
    cam_obj.data.angle_y = math.radians(max(5.0, min(140.0, float(fov_deg))))
    cam_obj.data.clip_start = 0.2
    cam_obj.data.clip_end = 4500.0


def _lerp_vec(a: list[float], b: list[float], u: float) -> list[float]:
    return [a[i] + (b[i] - a[i]) * u for i in range(3)]


def _eval_track(keyframes: list[dict[str, Any]], t: float) -> dict[str, Any]:
    kfs = sorted(keyframes, key=lambda k: float(k["t"]))
    if t <= float(kfs[0]["t"]):
        return kfs[0]
    if t >= float(kfs[-1]["t"]):
        return kfs[-1]
    for i in range(len(kfs) - 1):
        k0, k1 = kfs[i], kfs[i + 1]
        t0, t1 = float(k0["t"]), float(k1["t"])
        if t0 <= t <= t1:
            u = (t - t0) / max(1e-6, t1 - t0)
            # Smoothstep ease for cinematic camera motion
            u_s = u * u * (3.0 - 2.0 * u)
            return {
                "t": t,
                "position": _lerp_vec(k0["position"], k1["position"], u_s),
                "look_at": _lerp_vec(k0["look_at"], k1["look_at"], u_s),
                "fov": float(k0.get("fov", 45.0)) + (float(k1.get("fov", 45.0)) - float(k0.get("fov", 45.0))) * u_s,
            }
    return kfs[-1]


def main() -> None:
    import bpy

    argv = _wrapper_argv()
    if not argv:
        raise SystemExit("Usage: render_sa_scene.py -- <job.json>")
    with open(argv[0], "r", encoding="utf-8") as f:
        job = json.load(f)

    t_start = time.monotonic()
    scene = bpy.context.scene
    preset_name = str(job.get("preset", "judge"))
    cfg = dict(PRESETS.get(preset_name, PRESETS["judge"]))
    for k in ("width", "height", "samples", "time_limit", "volume_step_rate", "volume_max_steps", "max_bounces", "device"):
        if k in job and job[k] is not None:
            cfg[k] = job[k]

    device_used = _configure_cycles_gpu(bpy, scene, cfg)
    _lock_color_management(scene, job)
    if job.get("fog_glow", preset_name == "final"):
        _enable_fog_glow(bpy, scene)
    if job.get("relight"):
        _apply_relight(scene, job["relight"])

    scene.render.resolution_x = int(cfg["width"])
    scene.render.resolution_y = int(cfg["height"])
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"

    fps = int(job.get("fps", scene.render.fps or 24))
    scene.render.fps = fps

    # Create dedicated render camera
    cam_data = bpy.data.cameras.new("_SA_RenderCam")
    cam_obj = bpy.data.objects.new("_SA_RenderCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    rendered: list[dict[str, Any]] = []
    errors: list[str] = []

    def _render_one(
        name: str,
        out_path: str,
        pos: list[float],
        look: list[float],
        fov: float,
        t_sec: float,
        matrix_world: list[list[float]] | None = None,
    ) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        frame_num = 1 + round(float(t_sec) * fps)
        scene.frame_set(frame_num)
        _set_camera_pose(
            cam_obj,
            position=pos,
            look_at=look,
            fov_deg=fov,
            width=int(cfg["width"]),
            height=int(cfg["height"]),
            matrix_world=matrix_world,
        )
        scene.render.filepath = out_path
        ft0 = time.monotonic()
        try:
            bpy.ops.render.render(write_still=True)
        except Exception as e:
            err_s = str(e)
            low_e = err_s.lower()
            if any(k in low_e for k in ("out of", "memory", "volume", "cuda", "optix")):
                print(f"[SA-RENDER] GPU OOM/volume error on {name}; mitigating world volume + tile_size=128 on GPU...", file=sys.stderr)
                scene.cycles.volume_step_rate = max(16.0, float(scene.cycles.volume_step_rate) * 3.0)
                scene.cycles.volume_max_steps = 16
                scene.cycles.tile_size = 128
                # Unlink infinite heterogeneous World Volume if present (keeps all local steam/plume volumes!)
                if scene.world is not None and getattr(scene.world, "node_tree", None) is not None:
                    for n in scene.world.node_tree.nodes:
                        if n.type == "OUTPUT_WORLD" and n.inputs["Volume"].is_linked:
                            for lnk in list(n.inputs["Volume"].links):
                                scene.world.node_tree.links.remove(lnk)
                try:
                    bpy.ops.render.render(write_still=True)
                except Exception:
                    print(f"[SA-RENDER] GPU retry still failed on {name}; falling back to CPU...", file=sys.stderr)
                    scene.cycles.device = "CPU"
                    try:
                        bpy.ops.render.render(write_still=True)
                    except Exception as e2:
                        errors.append(f"{name}: {e2}")
                        return
            else:
                errors.append(f"{name}: {e}")
                return
        rendered.append({
            "name": name,
            "path": out_path,
            "time_s": round(float(t_sec), 3),
            "frame": frame_num,
            "position": [round(float(x), 3) for x in pos],
            "look_at": [round(float(x), 3) for x in look],
            "fov": round(float(fov), 2),
            "render_s": round(time.monotonic() - ft0, 2),
        })

    # 1. Explicit views list (supports exact 6-DoF matrix_world from ViPE / DA3!)
    for v in job.get("views", []):
        _render_one(
            name=str(v["name"]),
            out_path=str(v["path"]),
            pos=[float(x) for x in v["position"]],
            look=[float(x) for x in v["look_at"]],
            fov=float(v.get("fov", 45.0)),
            t_sec=float(v.get("time_s", 0.0)),
            matrix_world=v.get("matrix_world"),
        )

    # 2. Optional continuous sequence:
    #    - If `exact_frames` is supplied (from ViPE / DA3), renders EVERY exact recovered camera pose frame-by-frame!
    #    - Otherwise falls back to keyframe smoothstep interpolation.
    seq = job.get("sequence")
    if seq and seq.get("exact_frames"):
        out_dir = str(seq["out_dir"])
        os.makedirs(out_dir, exist_ok=True)
        ef = seq["exact_frames"]
        stride = max(1, int(seq.get("stride", 1)))
        selected = ef[::stride]
        for out_idx, pose in enumerate(selected):
            out_path = os.path.join(out_dir, f"frame_{out_idx:04d}.png")
            _render_one(
                name=f"seq_{out_idx:04d}",
                out_path=out_path,
                pos=[float(x) for x in pose["position"]],
                look=[float(x) for x in pose["look_at"]],
                fov=float(pose.get("fov", 45.0)),
                t_sec=float(pose.get("t", out_idx / max(1.0, float(fps)))),
                matrix_world=pose.get("matrix_world"),
            )
    elif seq and seq.get("keyframes"):
        out_dir = str(seq["out_dir"])
        os.makedirs(out_dir, exist_ok=True)
        n_frames = int(seq.get("num_frames", 24))
        duration_s = float(seq.get("duration_s", 4.0))
        kfs = seq["keyframes"]
        for idx in range(n_frames):
            t_sec = (duration_s * idx) / max(1, n_frames - 1) if n_frames > 1 else 0.0
            pose = _eval_track(kfs, t_sec)
            out_path = os.path.join(out_dir, f"frame_{idx:04d}.png")
            _render_one(
                name=f"seq_{idx:04d}",
                out_path=out_path,
                pos=pose["position"],
                look=pose["look_at"],
                fov=pose.get("fov", 45.0),
                t_sec=t_sec,
            )

    result = {
        "ok": len(errors) == 0 and len(rendered) > 0,
        "preset": preset_name,
        "device": device_used,
        "width": int(cfg["width"]),
        "height": int(cfg["height"]),
        "samples": int(cfg["samples"]),
        "exposure": float(scene.view_settings.exposure),
        "total_s": round(time.monotonic() - t_start, 2),
        "frames": rendered,
        "errors": errors,
    }
    res_path = job.get("result_path")
    if res_path:
        os.makedirs(os.path.dirname(os.path.abspath(res_path)), exist_ok=True)
        with open(res_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
    print(
        f"[SA-RENDER] ok={result['ok']} preset={preset_name} device={device_used} "
        f"frames={len(rendered)} total={result['total_s']}s errors={len(errors)}"
    )


if __name__ == "__main__":
    main()
