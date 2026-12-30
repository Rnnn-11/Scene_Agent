"""P8 runtime and recovery checks. No GPU or model service required."""

import json
import time

import pytest
from PIL import Image

from coworld.backends.precheck_batches import precheck_batches
from coworld.guidance.idle_gpu import idle_gpu_job
from coworld.guidance.single_gpu_media import shared_gpu_device_lock
from coworld.performance import _v1_pressure
from coworld.v5 import V5Config, p4_compare
from coworld.v5.pipeline import _make_daemon_ctx
from coworld.workspace import Failure


def test_precheck_checkpoint_and_budget(tmp_path):
    req = {"cameras": [{"name": str(i)} for i in range(70)]}
    calls = []

    def execute(out, chunk):
        cams = chunk["cameras"]
        calls.append((int(cams[0]["name"]), len(cams)))
        if len(cams) > 16:
            raise Failure("blender_timeout", "slow")
        if len(calls) == 5:
            raise Failure("blender_failed", "interrupt")
        return {
            "results": cams,
            "timings_ms": {
                "eval_ms": 1,
                "total_ms": 4,
                "per_camera_avg_ms": 3,
                "bvh_build_ms": 1,
            },
        }

    with pytest.raises(Failure, match="interrupt"):
        precheck_batches(tmp_path, req, "v1", execute)
    result = precheck_batches(tmp_path, req, "v1", execute)
    assert result["results"] == req["cameras"]
    assert calls[:5] == [(0, 32), (0, 16), (16, 16), (32, 32), (32, 16)]
    assert calls[5:] == [(32, 16), (48, 16), (64, 6)]
    assert result["timings_ms"]["total_ms"] == 20
    precheck_batches(tmp_path, req, "v2", execute)
    assert calls.count((0, 32)) == 2
    receipt = next(tmp_path.rglob("receipt.json"))
    # Check corrupt data separately in a fresh namespace.
    assert receipt.is_file()
    for f in tmp_path.rglob("receipt.json"):
        f.write_text("{}")
    with pytest.raises(Failure, match="changed"):
        precheck_batches(tmp_path, req, "v1", execute)


def test_precheck_timeout_stops_after_three_splits(tmp_path):
    sizes = []

    def slow(_, req):
        sizes.append(len(req["cameras"]))
        raise Failure("blender_timeout", "slow")

    with pytest.raises(Failure, match="slow"):
        precheck_batches(
            tmp_path,
            {"cameras": [{"name": str(i)} for i in range(32)]},
            "v",
            slow,
            initial_timeout=True,
        )
    assert sizes == [16, 8, 4]


def test_v1_excludes_dirty_and_tmpfs_and_respects_rss(tmp_path):
    s = tmp_path / "memory.stat"
    counters = {
        "rss": 25,
        "cache": 150,
        "shmem": 40,
        "dirty": 6,
        "writeback": 4,
        "active_file": 100,
        "inactive_file": 32,
    }
    for prefix in ("total_", ""):
        s.write_text("".join(f"{prefix}{k} {v}\n" for k, v in counters.items()))
        assert _v1_pressure(tmp_path, 175) == 75
        assert _v1_pressure(tmp_path, 118) == 25
    s.write_text("total_cache 120\n")
    assert _v1_pressure(tmp_path, 175) == 175


def test_late_qwen_start(tmp_path):
    with _make_daemon_ctx(
        V5Config(arm="Q3", p8=True, qwen_mock=True),
        tmp_path,
        allow_image=True,
        gpu_lock_path=tmp_path / "device",
    ) as client:
        assert client._proc is None and client._gpu_lock_cm is None
        source = tmp_path / "src.png"
        Image.new("RGB", (64, 64), (90, 120, 180)).save(source)
        client.edit(image=source, prompt="Wood grain", out=tmp_path / "dst.png")
        assert (
            client._proc and client._gpu_lock_cm and client.telemetry["requests"] == 1
        )
    assert client._proc is None and client._gpu_lock_cm is None


def test_background_yields_and_releases(tmp_path, monkeypatch):
    job = tmp_path / "job"
    job.write_text("#!/bin/sh\necho started >> runs\nexec sleep 60\n")
    job.chmod(0o700)
    monkeypatch.setenv("COWORLD_IDLE_GPU_JOB", str(job))
    lock = tmp_path / "gpu.lock"
    log = tmp_path / "performance/idle-gpu.jsonl"

    def wait(n):
        for _ in range(100):
            if (tmp_path / "runs").exists() and (tmp_path / "runs").read_text().count(
                "started"
            ) >= n:
                return
            time.sleep(0.05)
        pytest.fail("worker did not start")

    with idle_gpu_job(tmp_path, lock, delay=0):
        wait(1)
        with shared_gpu_device_lock(lock):
            assert "released" in log.read_text()
            time.sleep(0.5)
            assert (tmp_path / "runs").read_text().count("started") == 1
        wait(2)
    assert [json.loads(row)["event"] for row in log.read_text().splitlines()] == [
        "started",
        "yield",
        "released",
        "started",
        "released",
    ]


def test_compare_separates_budget_from_configuration(monkeypatch):
    def report(profile):
        return (
            ("hash", {}, "live", "aligned"),
            {
                "profile": profile,
                "overall": 0.6,
                "fixed_camera_overall": 0.5,
                "elapsed_s": 30,
                "budget": {"repairs": 12 if profile == "p8" else 18},
            },
        )

    monkeypatch.setattr(p4_compare, "summarize", report)
    assert p4_compare.compare(["p7", "p8"])["comparison"] == "cross_budget_diagnostic"
    with pytest.raises(Failure, match="budget"):
        p4_compare.compare(["p6", "p8"], require_equal_budget=True)
    assert p4_compare.compare(["p6", "p7"], require_equal_budget=True)["equal_budget"]


def test_frozen_signature_excludes_profile_only():
    signature = p4_compare._comparison_config
    p8 = V5Config(arm="E3", p8=True)
    assert signature(p8) == signature(V5Config(arm="E3", p6=True))
    assert signature(p8) != signature(V5Config(arm="Q3", p8=True))
    assert signature(p8) != signature(V5Config(arm="E3", p8=True, enable_wm0=True))


def test_idle_job_requires_explicit_executable(tmp_path, monkeypatch):
    monkeypatch.delenv("COWORLD_IDLE_GPU_JOB", raising=False)
    with idle_gpu_job(tmp_path, tmp_path / "gpu.lock"):
        assert not list(tmp_path.iterdir())
    monkeypatch.setenv("COWORLD_IDLE_GPU_JOB", "./some-job")
    with pytest.raises(Failure, match="absolute executable"), idle_gpu_job(
        tmp_path, tmp_path / "gpu.lock"
    ):
        pytest.fail("invalid job launched")


def test_qwen_idle_release_then_restart(tmp_path):
    from coworld.guidance.qwen_daemon import QwenDaemonClient

    source = tmp_path / "src.png"
    Image.new("RGB", (64, 64), (90, 120, 180)).save(source)
    with QwenDaemonClient(
        lazy=True, mock=True, idle_release_s=0.05, gpu_lock_path=tmp_path / "gpu.lock"
    ) as client:
        client.edit(image=source, prompt="Wood grain", out=tmp_path / "dst.png")
        for _ in range(100):
            if client._gpu_lock_cm is None:
                break
            time.sleep(0.05)
        assert client._gpu_lock_cm is None and client._proc is None
        client.edit(image=source, prompt="Brass", out=tmp_path / "new.png")
        assert client.telemetry["restarts"] == 1


def test_qwen_idle_release_still_arms_after_failed_edit(tmp_path, monkeypatch):
    from coworld.guidance.qwen_daemon import QwenDaemonClient

    source = tmp_path / "src.png"
    Image.new("RGB", (64, 64), (90, 120, 180)).save(source)
    with QwenDaemonClient(
        lazy=True, mock=True, idle_release_s=0.05, gpu_lock_path=tmp_path / "gpu.lock"
    ) as client:
        orig_read = client._read_json_line

        def fake_read(timeout_s):
            res = orig_read(timeout_s)
            if res.get("id"):
                return {"id": res["id"], "status": "error", "error": "boom"}
            return res

        monkeypatch.setattr(client, "_read_json_line", fake_read)
        with pytest.raises(Failure, match="boom"):
            client.edit(image=source, prompt="Wood grain", out=tmp_path / "dst.png")
        for _ in range(100):
            if client._gpu_lock_cm is None:
                break
            time.sleep(0.05)
        assert client._gpu_lock_cm is None and client._proc is None


def test_idle_gpu_job_kills_unresponsive_supervisor_on_teardown(tmp_path, monkeypatch):
    import subprocess
    from unittest.mock import Mock
    from coworld.guidance import idle_gpu

    job = tmp_path / "job.sh"
    job.write_text("#!/bin/sh\nexit 0\n")
    job.chmod(0o755)
    monkeypatch.setenv("COWORLD_IDLE_GPU_JOB", str(job))

    killed = []
    fake_proc = Mock()
    fake_proc.pid = 424242
    fake_proc.stdin = Mock()
    fake_proc.wait.side_effect = [subprocess.TimeoutExpired(cmd="sup", timeout=12), 0]
    monkeypatch.setattr(idle_gpu.subprocess, "Popen", lambda *a, **kw: fake_proc)
    monkeypatch.setattr(idle_gpu.os, "killpg", lambda pid, sig: killed.append((pid, sig)))

    with idle_gpu_job(tmp_path, tmp_path / "gpu.lock"):
        pass
    assert killed == [(424242, idle_gpu.signal.SIGKILL)]
    assert fake_proc.wait.call_count == 2


def test_final_inspect_views_passes_denoise_and_samples(tmp_path):
    from types import SimpleNamespace
    from coworld.backends import CameraSpec, CaptureBundle
    from coworld.v5.evidence import inspect_views
    from coworld.world.ir import ParametricStyle, Prototype, RecursiveNode, WorldIR

    img = tmp_path / "v.png"
    Image.new("RGB", (64, 48), (120, 120, 120)).save(img)
    ir = WorldIR(
        style="test",
        prototypes=[
            Prototype(
                id="p1",
                authoring_mode="parametric",
                category="prop",
                brief="crate",
                checks=["solid"],
                parametric=ParametricStyle(archetype="prop_solid"),
            )
        ],
        nodes=[
            RecursiveNode(
                id="n1",
                parent="zone",
                region="zone",
                depth=1,
                layer="core",
                accessible=False,
                authoring_mode="parametric",
                prototype_id="p1",
                base=[0, 0, 0],
                size=[1, 1, 1],
                brief="crate",
                checks=["solid"],
            )
        ],
    )
    recorded = []

    class FakeBackend:
        def capture_views_and_masks(
            self,
            ws,
            out,
            *,
            ir=None,
            cameras=None,
            interior=False,
            width=None,
            height=None,
            samples=None,
            denoise=False,
            parallel=True,
            overview_cameras=None,
        ):
            recorded.append(dict(is_focus=cameras is not None, samples=samples, denoise=denoise))
            cam = (cameras or [CameraSpec(name="ov", position=[0, 2, 4], target=[0, 0, 0], fov=50)])[0]
            px = 600 if cameras is not None else 0
            return CaptureBundle(
                backend="blender",
                capture_mode="exterior",
                out_dir=str(out),
                cameras=[cam],
                rgb_paths={cam.name: str(img)},
                mask_paths={cam.name: str(img)},
                coverage={
                    "n1": {
                        "per_view": {cam.name: px},
                        "pixels": px,
                        "views": 1 if px else 0,
                        "coverage_ratio": 0.1 if px else 0.0,
                        "verified_views": 2 if px else 0,
                        "status": "verified" if px else "unverified",
                        "components": {},
                    }
                },
            )

    cfg = SimpleNamespace(max_capture_attempts=1, blender_capture_size=[64, 48])
    inspect_views(FakeBackend(), tmp_path, tmp_path / "default", ir, cfg)
    assert recorded == [
        dict(is_focus=False, samples=None, denoise=False),
        dict(is_focus=True, samples=None, denoise=False),
    ]
    recorded.clear()
    inspect_views(
        FakeBackend(),
        tmp_path,
        tmp_path / "final",
        ir,
        cfg,
        denoise=True,
        samples=16,
        focus_samples=10,
    )
    assert recorded == [
        dict(is_focus=False, samples=16, denoise=True),
        dict(is_focus=True, samples=10, denoise=True),
    ]


def test_real_blender_horizon_atmosphere_denoise_and_varied_trees(tmp_path):
    import os
    import shutil
    import subprocess
    from coworld.backends import BlenderNativeBackend, CameraSpec
    from coworld.scene_records import ScenePlan
    from coworld.world.ir import ParametricStyle, Prototype, RecursiveNode, WorldIR
    from coworld.world.lookdev import AtmosphereSpec, LightSpec, LookdevSnapshot, SkySpec

    blender_bin = shutil.which("blender")
    if not blender_bin:
        pytest.skip("Blender not available")

    plan = ScenePlan(
        intent_sha256="p8-env-test",
        capabilities=[],
        assumptions=[],
        spatial_relations=[],
        edit_granularity="object",
        regions=[
            dict(
                id="park",
                zone="park",
                center=[0, 2, 0],
                extents=[24, 12, 24],
                editable_paths=[],
                neighbors=[],
                shared_resources=[],
            )
        ],
        acceptance=[dict(id="open", text="reopen", intent_ids=[], method="native_reopen", hard=True)],
    )
    lookdev = LookdevSnapshot(
        interior=False,
        lighting_intent="golden_hour",
        lights=[LightSpec(name="PrimarySun", light_type="SUN", color_rgb=[1.0, 0.9, 0.72], energy=4.0, rotation_euler=[1.15, 0.1, 0.4])],
        sky=SkySpec(mode="gradient", color_rgba=[0.28, 0.45, 0.72, 1.0], horizon_rgba=[0.96, 0.72, 0.46, 1.0], strength=1.1),
        atmosphere=AtmosphereSpec(enabled=True, density=0.0024, color_rgb=[0.92, 0.80, 0.64], horizon_haze=0.45),
    )
    ir = WorldIR(
        style="golden_hour",
        interior=False,
        environment={"lookdev": lookdev.model_dump()},
        prototypes=[
            Prototype(
                id="canal_tree",
                authoring_mode="parametric",
                category="vegetation",
                brief="canal bank deciduous tree",
                checks=["grounded"],
                parametric=ParametricStyle(archetype="tree_foliage", primary_color="#4a6b38", trim_color="#5c4734"),
            )
        ],
        nodes=[
            RecursiveNode(
                id="tree_a",
                parent="park",
                region="park",
                depth=1,
                layer="core",
                accessible=False,
                authoring_mode="parametric",
                prototype_id="canal_tree",
                base=[-4, 0, 0],
                size=[3.6, 5.2, 3.6],
                brief="left bank tree",
                checks=["grounded"],
            ),
            RecursiveNode(
                id="tree_b",
                parent="park",
                region="park",
                depth=1,
                layer="core",
                accessible=False,
                authoring_mode="parametric",
                prototype_id="canal_tree",
                base=[4, 0, 0],
                size=[3.6, 5.2, 3.6],
                brief="right bank tree",
                checks=["grounded"],
            ),
        ],
    )
    backend = BlenderNativeBackend(
        dict(
            sandbox="landlock",
            samples=4,
            p6=True,
            asset_designs={
                "canal_tree": {
                    "detail": "standard",
                    "controls": {
                        "projection": 0.9,
                        "detail_density": 1.0,
                        "roughness": 0.78,
                        "shape_variation": 0.5,
                    },
                }
            },
        )
    )
    ws = tmp_path / "scene"
    backend.assemble(ir, plan, ws)
    gate = backend.validate_gates(ws, tmp_path / "gate", ir=ir)
    assert gate.passed, gate.errors

    # Inspect built .blend directly for layered horizon, mist pass, and distinct sibling tree silhouettes.
    probe = subprocess.run(
        [
            blender_bin,
            "-b",
            "-noaudio",
            "--factory-startup",
            str(ws / "scene.blend"),
            "--python-expr",
            (
                "import bpy, json\n"
                "s = bpy.context.scene\n"
                "backdrops = {o.name: (bool(o.get('coworld_backdrop')), bool(o.visible_shadow)) "
                "for o in s.objects if o.name.startswith('CoWorld_Horizon')}\n"
                "def tree_stats(tid):\n"
                "    ms = [o for o in s.objects if o.type=='MESH' and o.get('coworld_id')==tid]\n"
                "    verts = sum(len(o.data.vertices) for o in ms)\n"
                "    ys = [v.co.y for o in ms for v in o.data.vertices]\n"
                "    return {'meshes': len(ms), 'verts': verts, 'max_y': round(max(ys), 4)}\n"
                "out = {\n"
                "  'backdrops': backdrops,\n"
                "  'mist_error': s.get('coworld_mist_error'),\n"
                "  'use_compositing': bool(s.render.use_compositing),\n"
                "  'mist_falloff': s.world.mist_settings.falloff,\n"
                "  'tree_a': tree_stats('tree_a'),\n"
                "  'tree_b': tree_stats('tree_b'),\n"
                "}\n"
                "print('PROBE_JSON:' + json.dumps(out))\n"
            ),
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    line = next(l for l in probe.stdout.splitlines() if l.startswith("PROBE_JSON:"))
    info = json.loads(line.split("PROBE_JSON:", 1)[1])
    assert info["mist_error"] is None
    assert info["use_compositing"] is True
    assert info["mist_falloff"] == "INVERSE_QUADRATIC"
    for name in ("CoWorld_HorizonGround", "CoWorld_HorizonMidBand", "CoWorld_HorizonRidge"):
        assert info["backdrops"][name] == [True, False]
    assert info["tree_a"]["max_y"] != info["tree_b"]["max_y"] or info["tree_a"]["verts"] != info["tree_b"]["verts"]

    cap = backend.capture_views_and_masks(
        ws,
        tmp_path / "denoised",
        ir=ir,
        cameras=[CameraSpec(name="main", position=[0, 2.5, 11], target=[0, 2.2, 0], fov=50)],
        width=160,
        height=120,
        samples=10,
        denoise=True,
    )
    assert "main" in cap.rgb_paths and "main" in cap.mask_paths
    assert cap.coverage["tree_a"]["status"] == "verified"
    assert cap.coverage["tree_b"]["status"] == "verified"
