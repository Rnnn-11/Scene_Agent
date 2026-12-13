"""Local Qwen-Image-Edit adapter for schematic-conditioned concept image generation."""

import json
import os
import subprocess
from pathlib import Path

from ..workspace import Failure, canonical, digest, filehash, lock, read


class LocalQwenImageEdit:
    """Generate a concept image reference using a local Qwen-Image-Edit checkpoint."""

    profile_name = "qwen-image-edit-local"

    def __init__(self, profile):
        self.profile = profile
        self.weights = Path(profile["weights"]).resolve()
        self.worker = Path("runtime/image/qwen_image_edit.py").resolve()
        self.python = Path(profile["python"]).absolute()
        self._verified = None

    def preflight(self):
        if self._verified:
            return self._verified
        if not self.python.is_file() or not self.worker.is_file():
            raise Failure("blocked_live", "Missing CUDA Python or Qwen-Image-Edit worker")
        index_path = self.weights / "model_index.json"
        if not index_path.is_file():
            raise Failure("blocked_live", f"Missing Qwen-Image-Edit model_index.json in {self.weights}")
        meta = json.loads(index_path.read_text(encoding="utf-8"))
        if meta.get("_class_name") != "QwenImageEditPipeline":
            raise Failure(
                "blocked_live",
                f"Expected QwenImageEditPipeline checkpoint, found {meta.get('_class_name')}",
            )
        manifest = {"model_index.json": filehash(index_path)}
        for component in ("processor", "scheduler", "text_encoder", "tokenizer", "transformer", "vae"):
            comp_dir = self.weights / component
            if not comp_dir.is_dir():
                raise Failure("blocked_live", f"Missing Qwen-Image-Edit component {component}")
            for path in sorted(comp_dir.rglob("*")):
                if not path.is_file():
                    continue
                rel = str(path.relative_to(self.weights))
                if path.suffix == ".json" and path.stat().st_size <= 2 * 1024 * 1024:
                    manifest[rel] = filehash(path)
                else:
                    manifest[rel] = {"size": path.stat().st_size}
        self._verified = {
            "repo": "Qwen/Qwen-Image-Edit",
            "class_name": meta["_class_name"],
            "weights": str(self.weights),
            "manifest_sha256": digest(canonical(manifest)),
            "worker_sha256": filehash(self.worker),
        }
        return self._verified

    def generate(self, query, frame, output, request_key=None):
        verified = self.preflight()
        seed = query.seed if query.seed is not None else self.profile.get("seed", 0)
        prompt = output.with_name("prompt.txt")
        prompt.write_text(query.prompt, encoding="utf-8")
        metrics = output.with_name("metrics.json")
        args = [
            self.python,
            self.worker,
            "--weights",
            self.weights,
            "--image",
            frame,
            "--prompt",
            prompt,
            "--out",
            output,
            "--metrics",
            metrics,
            "--steps",
            str(self.profile.get("steps", 28)),
            "--seed",
            str(seed),
            "--device",
            self.profile.get("device", "auto"),
        ]
        env = {
            **os.environ,
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "OMP_NUM_THREADS": "4",
        }
        with lock(Path("runs/.flux.lock")), output.with_suffix(".log").open("w") as log:
            try:
                subprocess.run(
                    args,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=self.profile.get("timeout_s", 900),
                    check=True,
                )
            except subprocess.CalledProcessError as exc:
                raise Failure(
                    "qwen_image_process_failed", f"Exit {exc.returncode}. See {log.name}"
                ) from exc
        return {
            **read(metrics),
            "model_revision": verified["manifest_sha256"][:16],
            "charged_usd": 0,
            "geometry_eligible": False,
        }
