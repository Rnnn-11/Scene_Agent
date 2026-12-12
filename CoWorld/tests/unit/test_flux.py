import hashlib
import json
import sys
from types import SimpleNamespace

import pytest

from coworld.adapters.flux import LocalFlux
from coworld.workspace import Failure


def test_flux_preflight_verifies_locked_content(tmp_path):
    contents = b"tiny test checkpoint"
    weight = tmp_path / "test.safetensors"
    weight.write_bytes(contents)
    lock = tmp_path / "lock.json"
    lock.write_text(
        json.dumps(
            {
                "repo": "local-test",
                "revision": "known",
                "license": "Apache-2.0",
                "files": [
                    {
                        "rfilename": weight.name,
                        "size": len(contents),
                        "lfs": {"sha256": hashlib.sha256(contents).hexdigest()},
                    }
                ],
            }
        )
    )
    profile = {"weights": str(tmp_path), "lock": str(lock), "python": sys.executable}
    assert LocalFlux(profile).preflight()["revision"] == "known"
    weight.write_bytes(b"x" * len(contents))
    with pytest.raises(Failure, match="test.safetensors"):
        LocalFlux(profile).preflight()


def test_flux_worker_records_seed_and_no_provider_charge(tmp_path, monkeypatch):
    lock = tmp_path / "lock.json"
    lock.write_text(
        json.dumps(
            {"repo": "test", "revision": "locked", "license": "test", "files": []}
        )
    )
    p = LocalFlux(
        dict(
            weights=tmp_path,
            lock=lock,
            python=sys.executable,
            seed=8,
            timeout_s=3,
            device="cuda:2",
        )
    )
    p.worker = tmp_path / "worker.py"
    p.worker.write_text("""import argparse, json, os
from pathlib import Path
p = argparse.ArgumentParser()
for key in ("weights", "image", "prompt", "out", "metrics", "seed", "device"):
    p.add_argument(f"--{key}")
a = p.parse_args()
assert os.environ["HF_HUB_OFFLINE"] == "1"
Path(a.out).write_text(Path(a.prompt).read_text())
Path(a.metrics).write_text(json.dumps({"seed_used": int(a.seed), "device": a.device}))
""")
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "reference.png"
    result = p.generate(
        SimpleNamespace(seed=None, prompt="trim"), tmp_path / "in.png", out
    )
    assert out.read_text() == "trim"
    assert result == {
        "seed_used": 8,
        "device": "cuda:2",
        "model_revision": "locked",
        "charged_usd": 0,
        "geometry_eligible": False,
    }


def test_qwen_image_edit_preflight_verifies_components(tmp_path):
    from coworld.adapters.qwen_image import LocalQwenImageEdit
    from coworld.workspace import write

    weights = tmp_path / "Qwen-Image-Edit"
    weights.mkdir()
    write(weights / "model_index.json", {"_class_name": "QwenImageEditPipeline"})
    for comp in ("processor", "scheduler", "text_encoder", "tokenizer", "transformer", "vae"):
        cdir = weights / comp
        cdir.mkdir()
        write(cdir / "config.json", {"component": comp})
    adapter = LocalQwenImageEdit(
        {
            "python": sys.executable,
            "weights": str(weights),
            "timeout_s": 900,
        }
    )
    prov = adapter.preflight()
    assert prov["class_name"] == "QwenImageEditPipeline"
    assert prov["repo"] == "Qwen/Qwen-Image-Edit"
    assert len(prov["manifest_sha256"]) == 64
