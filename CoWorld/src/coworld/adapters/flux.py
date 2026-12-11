import hashlib
import os
import subprocess
from pathlib import Path

from ..workspace import Failure, filehash, lock, read


class LocalFlux:
    """Generate a same-frame image reference with the locked open checkpoint."""

    def __init__(self, profile):
        self.profile = profile
        self.weights = Path(profile["weights"]).resolve()
        self.worker = Path("runtime/image/flux_klein.py").resolve()
        self.pin_path = Path(profile["lock"]).resolve()
        self.pin = read(self.pin_path)
        self.python = Path(profile["python"]).absolute()
        self._verified = False

    def preflight(self):
        if not self.python.is_file() or not self.worker.is_file():
            raise Failure("blocked_live", "Missing CUDA Python or FLUX worker")
        if not self._verified:
            for item in self.pin["files"]:
                name = item["rfilename"]
                path = self.weights / name
                if not path.is_file() or path.stat().st_size != item["size"]:
                    raise Failure(
                        "blocked_live", f"Missing or incomplete FLUX weight file {name}"
                    )
                if "lfs" in item:
                    match = filehash(path) == item["lfs"]["sha256"]
                else:
                    data = path.read_bytes()
                    header = f"blob {len(data)}\0".encode()
                    match = hashlib.sha1(header + data).hexdigest() == item["blobId"]
                if not match:
                    raise Failure("weight_hash", name)
            self._verified = True
        return {
            "revision": self.pin["revision"],
            "repo": self.pin["repo"],
            "license": self.pin["license"],
            "lock_sha256": filehash(self.pin_path),
            "worker_sha256": filehash(self.worker),
        }

    def generate(self, query, frame, output, request_key=None):
        self.preflight()
        seed = query.seed if query.seed is not None else self.profile["seed"]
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
            "--seed",
            str(seed),
            "--device",
            self.profile.get("device", "auto"),
        ]
        env = {**os.environ, "HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "4"}
        with lock(Path("runs/.flux.lock")), output.with_suffix(".log").open("w") as log:
            try:
                subprocess.run(
                    args,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=self.profile["timeout_s"],
                    check=True,
                )
            except subprocess.CalledProcessError as exc:
                raise Failure(
                    "flux_process_failed", f"Exit {exc.returncode}. See {log.name}"
                ) from exc
        return {
            **read(metrics),
            "model_revision": self.pin["revision"],
            "charged_usd": 0,
            "geometry_eligible": False,
        }
