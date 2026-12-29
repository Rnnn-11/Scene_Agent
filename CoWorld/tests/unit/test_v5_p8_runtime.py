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
