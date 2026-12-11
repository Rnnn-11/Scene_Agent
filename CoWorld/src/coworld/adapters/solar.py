import os
import subprocess
import time
from pathlib import Path

from ..capture import video_probe
from ..workspace import Failure, config, filehash, lock, read


class Solar:
    def __init__(self, cfg):
        self.repo = Path(cfg["solar"]).resolve()
        self.p = cfg["solar_profile"]
        self.runner = self.p.get("runner", "upstream")
        self.worker = Path("runtime/solar/sharded.py").resolve()
        self._verified = None

    @property
    def profile_name(self):
        return "solar-eight-gpu-bf16" if self.runner == "sharded" else "solar-four-step"

    def preflight(self):
        if self._verified:
            return self._verified
        required = (
            "COWORLD_SOLAR_PYTHON",
            "COWORLD_H3",
            "COWORLD_SOLAR_WEIGHTS",
            "COWORLD_WEIGHT_MANIFEST",
        )
        absent = [k for k in required if not os.environ.get(k)]
        if absent:
            raise Failure(
                "blocked_live",
                "missing verified deployment settings: " + ", ".join(absent),
            )
        manifest = read(Path(os.environ["COWORLD_WEIGHT_MANIFEST"]))
        if not all(
            manifest.get(k)
            for k in (
                "h3_revision",
                "solar_revision",
                "deployment_license_verified",
                "files",
            )
        ):
            raise Failure(
                "blocked_live", "incomplete weight provenance or deployment licence"
            )
        pins = config("configs/upstreams.lock.yaml")["weights"]
        if (
            manifest["h3_revision"] != pins["h3"]["revision"]
            or manifest["solar_revision"] != pins["solar"]["revision"]
        ):
            raise Failure("blocked_live", "weight revisions differ from the lock")
        weights = Path(os.environ["COWORLD_SOLAR_WEIGHTS"]).resolve()
        h3 = Path(os.environ["COWORLD_H3"])
        files = {Path(name).resolve(): sha for name, sha in manifest["files"].items()}
        required = {
            k.resolve(): v
            for k, v in (
                (weights / name, sha) for name, sha in pins["solar"]["files"].items()
            )
        }
        if any(files.get(k) != sha for k, sha in required.items()):
            raise Failure(
                "blocked_live",
                "manifest must bind both runner LoRAs to their locked hashes",
            )
        for component in (
            "text_encoder",
            "transformer_ref",
            "vae",
            "processor",
            "tokenizer",
            "scheduler",
        ):
            paths = [p for p in (h3 / component).rglob("*") if p.is_file()]
            if not paths or any(p.resolve() not in files for p in paths):
                raise Failure("blocked_live", "unverified H3 component " + component)
        for name, sha in files.items():
            if filehash(name) != sha:
                raise Failure("weight_hash", name)
        self._verified = manifest
        if self.runner == "sharded":
            self._verified = {**manifest, "worker_sha256": filehash(self.worker)}
        return self._verified

    def generate(self, structure, prompt, out, first=None, seed=0):
        m = self.preflight()
        video_probe(structure, self.p)
        py = os.environ["COWORLD_SOLAR_PYTHON"]
        weights = Path(os.environ["COWORLD_SOLAR_WEIGHTS"]).resolve()
        subprocess.run(
            [py, self.repo / "skills/solarrenderer-caption/check.py", prompt],
            check=True,
        )
        argv = [
            py,
            self.repo / "scripts/render.py",
            "--h3",
            Path(os.environ["COWORLD_H3"]).resolve(),
            "--control",
            weights / "solarrenderer_control_lora.safetensors",
            "--fewstep",
            weights / "solarrenderer_4step_lora.safetensors",
            "--structure",
            structure.resolve(),
            "--prompt",
            prompt.resolve(),
            "--out",
            out.resolve(),
            "--seed",
            str(seed),
            "--forwards",
            "4",
        ]
        if first:
            argv += ["--first", first.resolve()]
        metrics = out.with_suffix(".metrics.json")
        if self.runner == "sharded":
            argv[1] = self.worker
            del argv[argv.index("--forwards") : argv.index("--forwards") + 2]
            argv += [
                "--repo",
                self.repo,
                "--member",
                out.with_suffix(".member.safetensors").resolve(),
                "--metrics",
                metrics.resolve(),
                "--expect-gpus",
                str(self.p.get("gpus", 8)),
            ]
        env = {**os.environ, "HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "6"}
        with lock(Path("runs/.solar.lock")), out.with_suffix(".log").open("w") as f:
            start = time.monotonic()
            try:
                subprocess.run(
                    argv,
                    cwd=self.repo,
                    env=env,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    check=True,
                    timeout=self.p["timeout_s"],
                )
            except subprocess.TimeoutExpired as e:
                raise Failure("uncertain_charge", "Solar process timed out") from e
            except subprocess.CalledProcessError as e:
                raise Failure(
                    "solar_process_failed",
                    f"exit {e.returncode}, log {out.with_suffix('.log')}",
                ) from e
        return dict(
            model_revision=m["solar_revision"],
            h3_revision=m["h3_revision"],
            seed_used=seed,
            elapsed_s=time.monotonic() - start,
            ffprobe=video_probe(out, self.p),
            used_first_frame=bool(first),
            geometry_eligible=False,
            **({"gpu_profile": read(metrics)} if self.runner == "sharded" else {}),
        )
