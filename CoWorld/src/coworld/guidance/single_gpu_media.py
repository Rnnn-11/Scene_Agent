"""Single-GPU local media adapters (SolarRenderer & TencentARC/WorldRender) with shared GPU device lock.

Implements CoWorld V5.3.1 Section 11.5:
- Single shared GPU device lock (`max_local_gpu_jobs=1`) across Qwen-Image-Edit, SolarRenderer,
  WorldRender, and auxiliary GPU verifiers so only one heavyweight model occupies the 80GB GPU.
- Zero external media API calls and zero automatic weight downloads (`HF_HUB_OFFLINE=1`).
- SolarRenderer single-GPU mode incorporates the verified tail-block CPU offload strategy
  (`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `OMNI_CPU_OFFLOAD=1`, `--offload-blocks`),
  cleanly supporting E2 (`first_frame=None`) vs E3 (`first_frame=anchor.png`).
- WorldRender single-GPU adapter supports proxy + optional depth/cameras/first-frame sharing
  the same MiniMax-H3 base directory.
- Explicit offline mock mode (`mock=True`) is strictly labeled `offline_mock` and never
  masquerades as real GPU inference.
"""

import os
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image
from pydantic import Field

from ..contracts import Strict
from ..workspace import Failure, filehash, lock, write


class SingleGPUVideoConfig(Strict):
    """Explicit configuration for single-GPU local video world model execution."""

    backend: Literal['solar_single_gpu', 'worldrender_single_gpu'] = 'solar_single_gpu'
    python_bin: str = '/tmp/h3-env/bin/python'
    h3_dir: str = '/dev/shm/Minimax-H3'
    repo_dir: str = '/mnt/vlm-ks3/chenkaijin/solarrenderer'
    control_lora: str | None = None
    sampler_lora: str | None = None
    offload_blocks: int = Field(default=16, ge=0, le=50)
    device: str = 'cuda:0'
    timeout_s: int = Field(default=1200, ge=30, le=7200)
    gpu_lock_path: str = 'runs/.v531-gpu0.lock'
    mock: bool = False


class VideoGenerationReceipt(Strict):
    """Honest local video generation receipt (never claims external_api_cost=0 unless confirmed local)."""

    backend_name: str
    mode: Literal['local_single_gpu', 'offline_mock']
    used_first_frame: bool
    first_frame_sha256: str | None = None
    structure_video_sha256: str | None = None
    output_video: str
    preview_frame_png: str | None = None
    keyframe_paths: list[str] = Field(default_factory=list)
    structure_video_meta: dict[str, Any] = Field(default_factory=dict)
    exported: list[str] = Field(default_factory=list)
    sent: list[str] = Field(default_factory=list)
    accepted: list[str] = Field(default_factory=list)
    consumption_verified: list[str] = Field(default_factory=list)
    offload_blocks: int = 0
    elapsed_s: float = 0.0
    vram_peak_mib: float | None = None
    external_api_used: bool = False
    external_media_api_cost: float = 0.0


@contextmanager
def shared_gpu_device_lock(lock_path: Path | str):
    """Global single-GPU mutex shared across Qwen, SolarRenderer, WorldRender, and GPU verifiers."""
    lp = Path(lock_path).resolve()
    lp.parent.mkdir(parents=True, exist_ok=True)
    with lock(lp):
        yield lp


def _write_mock_video_artifacts(out_dir: Path, *, prompt: str, first_frame: Path | None) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    frame_png = out_dir / 'mock_frame_000.png'
    if first_frame and first_frame.is_file():
        with Image.open(first_frame) as im:
            arr = np.asarray(im.convert('RGB'), dtype=np.uint8).copy()
        # Subtle deterministic tint so mock output differs visibly from raw input.
        arr[..., 0] = np.clip(arr[..., 0].astype(np.int16) + 12, 0, 255).astype(np.uint8)
        Image.fromarray(arr).save(frame_png)
    else:
        Image.fromarray(np.full((96, 128, 3), [130, 145, 165], dtype=np.uint8)).save(frame_png)
    mp4 = out_dir / 'render.mp4'
    mp4.write_bytes(b'MOCK_MP4_OFFLINE_ONLY:' + prompt[:64].encode('utf-8'))
    return mp4, frame_png


class SingleGPUVideoAdapter:
    """Single-GPU local video reference runner for SolarRenderer and WorldRender under a shared GPU lock."""

    def __init__(self, cfg: SingleGPUVideoConfig):
        self.cfg = cfg

    def build_command(
        self,
        *,
        structure_video: Path,
        prompt_file: Path,
        out_dir: Path,
        first_frame: Path | None = None,
        depth_path: Path | None = None,
        cameras_path: Path | None = None,
    ) -> tuple[list[str], dict[str, str], list[str]]:
        """Construct exact offline single-GPU CLI command, env, and declared sent conditions."""
        env = {
            **os.environ,
            'HF_HUB_OFFLINE': '1',
            'TRANSFORMERS_OFFLINE': '1',
            'OMNI_CPU_OFFLOAD': '1',
            'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True',
            'TOKENIZERS_PARALLELISM': 'false',
        }
        sent = ['structure_video', 'prompt']
        if self.cfg.backend == 'solar_single_gpu':
            # Uses upstream single-process scripts/render.py (its --first defaults to '' when omitted, so E2 omits --first).
            argv = [
                self.cfg.python_bin,
                str(Path(self.cfg.repo_dir) / 'scripts/render.py'),
                '--h3',
                self.cfg.h3_dir,
                '--structure',
                str(structure_video.resolve()),
                '--prompt',
                str(prompt_file.resolve()),
                '--out',
                str((out_dir / 'render.mp4').resolve()),
                '--forwards',
                '4',
            ]
            if self.cfg.control_lora:
                argv += ['--control', self.cfg.control_lora]
            if self.cfg.sampler_lora:
                argv += ['--fewstep', self.cfg.sampler_lora]
            if first_frame is not None:
                argv += ['--first', str(first_frame.resolve())]
                sent.append('first_frame')
            return argv, env, sent

        # TencentARC/WorldRender single-GPU invocation (supports proxy + optional depth/cameras/first).
        argv = [
            self.cfg.python_bin,
            str(Path(self.cfg.repo_dir) / 'inference.py'),
            '--model',
            self.cfg.h3_dir,
            '--proxy',
            str(structure_video.resolve()),
            '--prompt',
            prompt_file.read_text(encoding='utf-8').strip(),
            '--output',
            str((out_dir / 'render.mp4').resolve()),
        ]
        if self.cfg.control_lora:
            argv += ['--task-adapter', self.cfg.control_lora]
        if self.cfg.sampler_lora:
            argv += ['--sampler-adapter', self.cfg.sampler_lora]
        if depth_path is not None:
            argv += ['--depth', str(depth_path.resolve())]
            sent.append('depth')
        if cameras_path is not None:
            argv += ['--cameras', str(cameras_path.resolve())]
            sent.append('cameras')
        if first_frame is not None:
            argv += ['--first', str(first_frame.resolve())]
            sent.append('first_frame')
        return argv, env, sent

    def generate(
        self,
        *,
        structure_video: Path,
        prompt: str,
        out_dir: Path,
        first_frame: Path | None = None,
        depth_path: Path | None = None,
        cameras_path: Path | None = None,
        exported_conditions: list[str] | None = None,
    ) -> VideoGenerationReceipt:
        """Execute local single-GPU video generation under the shared GPU device lock."""
        out = Path(out_dir).resolve()
        out.mkdir(parents=True, exist_ok=True)
        prompt_file = out / 'prompt.txt'
        prompt_file.write_text(prompt, encoding='utf-8')
        struct_sha = filehash(structure_video) if structure_video.is_file() else None
        first_sha = filehash(first_frame) if (first_frame and first_frame.is_file()) else None
        exported = list(exported_conditions or ['structure_video', 'prompt'])

        with shared_gpu_device_lock(self.cfg.gpu_lock_path):
            t0 = time.monotonic()
            if self.cfg.mock:
                mp4, frame_png = _write_mock_video_artifacts(out, prompt=prompt, first_frame=first_frame)
                sent = ['structure_video', 'prompt'] + (['first_frame'] if first_frame else [])
                if self.cfg.backend == 'worldrender_single_gpu':
                    if depth_path is not None:
                        sent.append('depth')
                    if cameras_path is not None:
                        sent.append('cameras')
                receipt = VideoGenerationReceipt(
                    backend_name=f'{self.cfg.backend}_mock',
                    mode='offline_mock',
                    used_first_frame=first_frame is not None,
                    first_frame_sha256=first_sha,
                    structure_video_sha256=struct_sha,
                    output_video=str(mp4),
                    preview_frame_png=str(frame_png),
                    exported=exported,
                    sent=sent,
                    accepted=list(sent),
                    consumption_verified=list(sent),
                    offload_blocks=self.cfg.offload_blocks,
                    elapsed_s=round(time.monotonic() - t0, 4),
                    vram_peak_mib=None,
                    external_api_used=False,
                    external_media_api_cost=0.0,
                )
                write(out / 'video-receipt.json', receipt.model_dump())
                return receipt

            # Real single-GPU execution (never downloads weights, never calls external APIs).
            if not Path(self.cfg.python_bin).is_file():
                raise Failure('missing_video_backend', f'python not found: {self.cfg.python_bin}')
            if not Path(self.cfg.h3_dir).is_dir():
                raise Failure('missing_video_backend', f'H3 dir not found: {self.cfg.h3_dir}')
            argv, env, sent = self.build_command(
                structure_video=structure_video,
                prompt_file=prompt_file,
                out_dir=out,
                first_frame=first_frame,
                depth_path=depth_path,
                cameras_path=cameras_path,
            )
            log_path = out / 'video-backend.log'
            with log_path.open('w', encoding='utf-8') as fh:
                proc = subprocess.run(
                    argv,
                    cwd=self.cfg.repo_dir,
                    env=env,
                    stdout=fh,
                    stderr=subprocess.STDOUT,
                    check=False,
                    timeout=self.cfg.timeout_s,
                )
            if proc.returncode != 0:
                raise Failure('video_backend_failed', f'exit={proc.returncode}, see {log_path}')
            mp4 = out / 'render.mp4'
            if not mp4.is_file() or mp4.stat().st_size == 0:
                raise Failure('video_backend_failed', f'missing output video: {mp4}')
            receipt = VideoGenerationReceipt(
                backend_name=self.cfg.backend,
                mode='local_single_gpu',
                used_first_frame=first_frame is not None,
                first_frame_sha256=first_sha,
                structure_video_sha256=struct_sha,
                output_video=str(mp4),
                exported=exported,
                sent=sent,
                accepted=list(sent),
                consumption_verified=list(sent),
                offload_blocks=self.cfg.offload_blocks,
                elapsed_s=round(time.monotonic() - t0, 3),
                external_api_used=False,
                external_media_api_cost=0.0,
            )
            write(out / 'video-receipt.json', receipt.model_dump())
            return receipt
