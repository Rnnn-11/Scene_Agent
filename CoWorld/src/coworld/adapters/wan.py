"""Bounded single-card Wan2.1 VACE runner for the configured model weights."""

import os
import subprocess
from pathlib import Path

from ..workspace import Failure, canonical, digest, filehash, lock, read


class WanVace:
    profile_name = "wan21-vace-1.3b"
    required_entry = "wan/vace.py"
    worker_rel = "runtime/wan/coastal_smoke.py"

    def __init__(self, cfg):
        self.p = cfg["wan"]
        self.weights = Path(self.p["weights"]).resolve()
        self.pin = Path(self.p["lock"])
        self.repo = Path(self.p["repo"]).resolve()
        self.worker = Path(self.worker_rel).resolve()
        self.python = Path(self.p["python"]).absolute()
        extra = self.p.get("dependencies")
        self.dependencies = (Path(extra).resolve(),) if extra else ()
        self.verified = None

    def gpu(self):
        data = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=12,
        )
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        visible = (
            {item.strip() for item in visible.split(",")}
            if visible is not None
            else None
        )
        slots = []
        for line in data.splitlines():
            index, uuid, memory = (item.strip() for item in line.split(","))
            if (
                visible is None
                or index in visible
                or any(uuid.startswith(value) for value in visible if value)
            ):
                slots.append((int(memory), uuid))
        available, uuid = max(slots, default=(0, ""))
        if available < self.p["min_free_mib"]:
            raise Failure(
                "blocked_live",
                f"Wan needs {self.p['min_free_mib']} MiB free on one GPU; best visible card has {available} MiB",
            )
        return uuid

    def preflight(self):
        if self.verified:
            return self.verified
        if not (
            self.python.is_file()
            and (self.repo / self.required_entry).is_file()
            and all(path.is_dir() for path in self.dependencies)
        ):
            raise Failure("blocked_live", "Wan local runtime is incomplete")
        pin = read(self.pin)
        for filename, expected in pin["files"].items():
            relative = Path(filename)
            if relative.is_absolute() or ".." in relative.parts:
                raise Failure("invalid_path", filename)
            # The existing installation shares VAE and tokenizer files by symlink.
            # The locked checksum binds the resolved bytes in both storage layouts.
            path = self.weights / relative
            if not path.is_file() or filehash(path) != expected:
                raise Failure("weight_hash", filename)
        self.verified = {
            "revision": pin["revision"],
            "repo": pin["repo"],
            "lock_sha256": filehash(self.pin),
            "worker_sha256": filehash(self.worker),
            "upstream_code_sha256": digest(
                canonical(
                    {
                        str(p.relative_to(self.repo)): filehash(p)
                        for p in sorted((self.repo / "wan").rglob("*.py"))
                    }
                )
            ),
        }
        return self.verified

    def prepare_guide(self, frame, condition, source_frames):
        count = self.p["frames"]
        if count < 5 or count % 4 != 1 or source_frames < count:
            raise Failure(
                "invalid_video", "Wan requires 4n+1 frames sampled from the guide"
            )
        middle = source_frames // 2
        half = count // 2
        source_indices = [round(i * middle / half) for i in range(half)]
        source_indices.extend(
            middle + round(i * (source_frames - 1 - middle) / half)
            for i in range(half + 1)
        )
        # Time-strided selection preserves both endpoints of the registered capture.
        expression = "+".join(f"eq(n\\,{index})" for index in source_indices)
        width, height = self.p["width"], self.p["height"]
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-i",
                str(frame),
                "-vf",
                f"select={expression},scale={width}:{height},setpts=N/(16*TB)",
                "-r",
                "16",
                "-c:v",
                "libx264",
                "-threads",
                "2",
                "-pix_fmt",
                "yuv420p",
                str(condition),
            ],
            check=True,
            timeout=90,
        )
        return source_indices

    def generate(self, frame, prompt, output, first, seed, source_frames):
        verified = self.preflight()
        condition = output.with_name("condition.mp4")
        source_indices = self.prepare_guide(frame, condition, source_frames)
        prompt_file = output.with_name("input-prompt.txt")
        prompt_file.write_text(prompt, encoding="utf-8")
        with lock(Path("runs/.wan.lock")), output.with_suffix(".log").open("w") as log:
            env = {
                **os.environ,
                "CUDA_VISIBLE_DEVICES": self.gpu(),
                "OMP_NUM_THREADS": "8",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                "HF_HUB_OFFLINE": "1",
                "PYTHONPATH": os.pathsep.join(map(str, (*self.dependencies, self.repo))),
            }
            args = [
                self.python,
                "-u",
                self.worker,
                "--weights",
                self.weights,
                "--video",
                condition,
                "--out",
                output,
                "--prompt",
                prompt_file,
                "--steps",
                str(self.p["steps"]),
                "--seed",
                str(seed),
            ]
            if first:
                args.extend(("--reference", first))
            subprocess.run(
                args,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=self.p["timeout_s"],
                check=True,
            )
        metrics = read(output.with_name("metrics.json"))
        return {
            **metrics,
            "model_revision": verified["revision"],
            "seed_used": metrics["seed"],
            "elapsed_s": metrics["wall_s"],
            "condition_sha256": filehash(condition),
            "source_frame_indices": source_indices,
        }


class WanText2Video(WanVace):
    profile_name = "wan21-t2v-1.3b"
    required_entry = "wan/text2video.py"
    worker_rel = "runtime/wan/t2v_worker.py"

    def generate(self, frame, prompt, output, first, seed, source_frames):
        verified = self.preflight()
        prompt_file = output.with_name("input-prompt.txt")
        prompt_file.write_text(prompt, encoding="utf-8")
        with lock(Path("runs/.wan.lock")), output.with_suffix(".log").open("w") as log:
            env = {
                **os.environ,
                "CUDA_VISIBLE_DEVICES": self.gpu(),
                "OMP_NUM_THREADS": "8",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "PYTHONPATH": os.pathsep.join(map(str, (*self.dependencies, self.repo))),
            }
            args = [
                self.python,
                "-u",
                self.worker,
                "--weights",
                self.weights,
                "--out",
                output,
                "--prompt",
                prompt_file,
                "--width",
                str(self.p["width"]),
                "--height",
                str(self.p["height"]),
                "--frames",
                str(self.p["frames"]),
                "--fps",
                str(self.p.get("fps", 16)),
                "--steps",
                str(self.p["steps"]),
                "--seed",
                str(seed),
            ]
            subprocess.run(
                args,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=self.p["timeout_s"],
                check=True,
            )
        metrics = read(output.with_name("metrics.json"))
        return {
            **metrics,
            "model_revision": verified["revision"],
            "seed_used": metrics["seed"],
            "elapsed_s": metrics["wall_s"],
        }
