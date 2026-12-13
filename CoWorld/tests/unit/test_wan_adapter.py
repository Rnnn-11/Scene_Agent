import os
import subprocess
import sys

import pytest

from coworld.adapters.wan import WanText2Video, WanVace
from coworld.workspace import Failure


def test_wan_uses_visible_card_with_measured_headroom(monkeypatch):
    adapter = WanVace(
        {
            "wan": {
                "weights": "weights",
                "lock": "lock",
                "repo": "repo",
                "python": "python",
                "dependencies": "deps",
                "min_free_mib": 12000,
            }
        }
    )
    monkeypatch.setattr(
        subprocess,
        "check_output",
        lambda *args, **kwargs: "0,GPU-first,16000\n1,GPU-second,10660\n",
    )
    monkeypatch.setitem(os.environ, "CUDA_VISIBLE_DEVICES", "1")
    with pytest.raises(Failure, match="10660"):
        adapter.gpu()
    monkeypatch.setitem(os.environ, "CUDA_VISIBLE_DEVICES", "GPU-first")
    assert adapter.gpu() == "GPU-first"


def test_wan_guide_keeps_capture_endpoints(tmp_path):
    from coworld.capture import video_probe

    adapter = WanVace(
        {
            "wan": {
                "weights": "weights",
                "lock": "lock",
                "repo": "repo",
                "python": "python",
                "dependencies": "deps",
                "width": 48,
                "height": 32,
                "frames": 9,
            }
        }
    )
    original, guide = tmp_path / "source.mp4", tmp_path / "guide.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=24",
            "-frames:v",
            "25",
            "-c:v",
            "libx264",
            "-threads",
            "1",
            str(original),
        ],
        check=True,
    )
    assert adapter.prepare_guide(original, guide, 25) == list(range(0, 25, 3))
    video_probe(guide, {"frames": 9, "fps": 16, "width": 48, "height": 32})


def test_wan_verifies_shared_weight_symlink(tmp_path):
    from coworld.workspace import filehash, write

    weights = tmp_path / "weights"
    weights.mkdir()
    shared = tmp_path / "shared.safetensors"
    shared.write_bytes(b"expected weight")
    (weights / "component.safetensors").symlink_to(shared)
    lock = tmp_path / "lock.json"
    write(
        lock,
        {
            "files": {"component.safetensors": filehash(shared)},
            "revision": "rev",
            "repo": "repo",
        },
    )
    repo = tmp_path / "repo"
    (repo / "wan").mkdir(parents=True)
    (repo / "wan/vace.py").write_text("# pinned example")
    adapter = WanVace(
        {
            "wan": {
                "weights": str(weights),
                "lock": str(lock),
                "repo": str(repo),
                "python": sys.executable,
                "dependencies": str(tmp_path),
            }
        }
    )
    assert adapter.preflight()["revision"] == "rev"
    shared.write_bytes(b"changed")
    with pytest.raises(Failure) as failure:
        WanVace({"wan": adapter.p}).preflight()
    assert failure.value.code == "weight_hash"


def test_wan_t2v_preflight_requires_text2video_and_verifies_hash(tmp_path):
    from coworld.workspace import filehash, write

    weights = tmp_path / "weights"
    weights.mkdir()
    model = weights / "diffusion_pytorch_model.safetensors"
    model.write_bytes(b"wan-t2v-weights")
    lock = tmp_path / "lock.json"
    write(
        lock,
        {
            "files": {"diffusion_pytorch_model.safetensors": filehash(model)},
            "revision": "t2v-rev",
            "repo": "Wan-AI/Wan2.1-T2V-1.3B",
        },
    )
    repo = tmp_path / "repo"
    (repo / "wan").mkdir(parents=True)
    (repo / "wan/text2video.py").write_text("# pinned t2v")
    adapter = WanText2Video(
        {
            "wan": {
                "weights": str(weights),
                "lock": str(lock),
                "repo": str(repo),
                "python": sys.executable,
                "dependencies": str(tmp_path),
            }
        }
    )
    assert adapter.profile_name == "wan21-t2v-1.3b"
    assert adapter.worker.name == "t2v_worker.py"
    assert adapter.preflight()["revision"] == "t2v-rev"
