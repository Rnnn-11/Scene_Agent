"""Local FLUX.1-dev text-to-image adapter for Tier-2 Q3+WM0 extension (CoWorld V5.3.1 Section 11.5).

Distinct from runtime/image/flux_klein.py (Flux2KleinPipeline): targets the local
FLUX.1-dev diffusers FluxPipeline checkpoint under the shared single-GPU device lock,
with zero external API calls and zero automatic weight downloads.
"""

import os
import subprocess
import time
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image
from pydantic import Field

from ..contracts import Strict
from ..workspace import Failure, filehash, write
from .single_gpu_media import shared_gpu_device_lock


class FluxDevConfig(Strict):
    weights_dir: str = '/mnt/images-ks3-hd/models/vae/FLUX_1-dev'
    python_bin: str = '/tmp/coworld-media/bin/python'
    steps: int = Field(default=24, ge=1, le=100)
    width: int = Field(default=1024, ge=64, le=2048)
    height: int = Field(default=768, ge=64, le=2048)
    guidance_scale: float = Field(default=3.5, ge=0.0, le=20.0)
    timeout_s: int = Field(default=600, ge=30, le=3600)
    gpu_lock_path: str = 'runs/.v531-gpu0.lock'
    mock: bool = False


class FluxDevReceipt(Strict):
    backend_name: Literal['flux_1_dev', 'flux_1_dev_mock']
    mode: Literal['local_single_gpu', 'offline_mock']
    prompt: str
    seed: int
    image_path: str
    image_sha256: str
    elapsed_s: float = 0.0
    external_api_used: bool = False
    external_media_api_cost: float = 0.0


class FluxDevT2IAdapter:
    """Pure text-to-image WM0 ideation adapter using local FLUX.1-dev FluxPipeline."""

    def __init__(self, cfg: FluxDevConfig):
        self.cfg = cfg

    def preflight(self) -> tuple[bool, str]:
        if self.cfg.mock:
            return True, 'offline_mock'
        wdir = Path(self.cfg.weights_dir)
        if not Path(self.cfg.python_bin).is_file():
            return False, f'missing_python:{self.cfg.python_bin}'
        if not (wdir / 'model_index.json').is_file():
            return False, f'missing_flux1_dev_model_index:{wdir}'
        return True, 'ready'

    def generate(self, *, prompt: str, out_dir: Path, seed: int = 0) -> FluxDevReceipt:
        out = Path(out_dir).resolve()
        out.mkdir(parents=True, exist_ok=True)
        dest = out / 'wm0_ideation.png'
        ok, reason = self.preflight()
        if not ok:
            raise Failure('capability_missing', f'WM0 FLUX.1-dev unavailable: {reason}')

        with shared_gpu_device_lock(self.cfg.gpu_lock_path):
            t0 = time.monotonic()
            if self.cfg.mock:
                rng = np.random.default_rng(seed)
                grad = np.linspace(80, 200, 128, dtype=np.uint8)[None, :, None]
                img = np.broadcast_to(grad, (96, 128, 3)).copy()
                img[..., 2] = np.clip(img[..., 2].astype(np.int16) - int(rng.integers(0, 20)), 0, 255).astype(np.uint8)
                Image.fromarray(img).save(dest)
                rcpt = FluxDevReceipt(
                    backend_name='flux_1_dev_mock',
                    mode='offline_mock',
                    prompt=prompt,
                    seed=seed,
                    image_path=str(dest),
                    image_sha256=filehash(dest),
                    elapsed_s=round(time.monotonic() - t0, 4),
                )
                write(out / 'wm0-receipt.json', rcpt.model_dump())
                return rcpt

            script = (
                'import sys, torch; from diffusers import FluxPipeline; '
                'w, p, out, steps, width, height, gs, seed = sys.argv[1:]; '
                'pipe = FluxPipeline.from_pretrained(w, torch_dtype=torch.bfloat16, local_files_only=True).to("cuda"); '
                'g = torch.Generator("cuda").manual_seed(int(seed)); '
                'img = pipe(p, num_inference_steps=int(steps), width=int(width), height=int(height), '
                'guidance_scale=float(gs), generator=g).images[0]; img.save(out)'
            )
            env = {**os.environ, 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'}
            proc = subprocess.run(
                [
                    self.cfg.python_bin,
                    '-c',
                    script,
                    self.cfg.weights_dir,
                    prompt,
                    str(dest),
                    str(self.cfg.steps),
                    str(self.cfg.width),
                    str(self.cfg.height),
                    str(self.cfg.guidance_scale),
                    str(seed),
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
                timeout=self.cfg.timeout_s,
            )
            if proc.returncode != 0 or not dest.is_file():
                raise Failure('wm0_generation_failed', (proc.stderr or proc.stdout)[-800:])
            rcpt = FluxDevReceipt(
                backend_name='flux_1_dev',
                mode='local_single_gpu',
                prompt=prompt,
                seed=seed,
                image_path=str(dest),
                image_sha256=filehash(dest),
                elapsed_s=round(time.monotonic() - t0, 3),
            )
            write(out / 'wm0-receipt.json', rcpt.model_dump())
            return rcpt
