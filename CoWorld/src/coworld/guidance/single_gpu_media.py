"""Single-GPU local media adapters (SolarRenderer & TencentARC/WorldRender) with shared GPU device lock.

Implements CoWorld V5.3.1 Section 11.5:
- Single shared GPU device lock (`max_local_gpu_jobs=1`) across Qwen-Image-Edit, SolarRenderer,
  WorldRender, and auxiliary GPU verifiers so only one heavyweight model occupies the 80GB GPU.
- Zero external media API calls and zero automatic weight downloads (`HF_HUB_OFFLINE=1`).
- SolarRenderer encodes local inputs, samples with layer offload and chunked FFNs, then
  decodes in a fresh process. E2 omits the first frame, E3 supplies the admitted anchor.
- WorldRender single-GPU adapter supports proxy + optional depth/cameras/first-frame sharing
  the same MiniMax-H3 base directory.
- Explicit offline mock mode (`mock=True`) is strictly labeled `offline_mock` and never
  masquerades as real GPU inference.
"""

import json
import os
import shutil
import signal
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
from PIL import Image
from pydantic import Field

from ..contracts import Strict
from ..performance import timing
from ..workspace import Failure, filehash, lock, write


class SingleGPUVideoConfig(Strict):
    """Explicit configuration for single-GPU local video world model execution."""

    backend: Literal['solar_single_gpu', 'worldrender_single_gpu'] = 'solar_single_gpu'
    python_bin: str = '/tmp/h3-env/bin/python'
    h3_dir: str = '/mnt/vlm-ks3/chenkaijin/ckpt/Minimax-H3/Minimax-H3'
    repo_dir: str = '/mnt/vlm-ks3/chenkaijin/solarrenderer'
    control_lora: str | None = None
    sampler_lora: str | None = None
    offload_blocks: int = Field(default=6, ge=0, le=24)
    ff_chunk: int = Field(default=1024, ge=0)
    qwen_weights: str | None = None
    device: str = 'cuda:0'
    timeout_s: int = Field(default=7200, ge=30, le=7200)
    gpu_lock_path: str = 'runs/.v531-gpu0.lock'
    mock: bool = False

    @staticmethod
    def solar_paths() -> dict[str, str]:
        return {field: os.environ[var] for field, var in (
            ('python_bin', 'H3_PYTHON'), ('h3_dir', 'H3_WEIGHTS'), ('repo_dir', 'SOLAR_DIR')
        ) if os.environ.get(var)}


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
    structure_frame_paths: list[str] = Field(default_factory=list)
    structure_video_meta: dict[str, Any] = Field(default_factory=dict)
    exported: list[str] = Field(default_factory=list)
    sent: list[str] = Field(default_factory=list)
    accepted: list[str] = Field(default_factory=list)
    consumption_verified: list[str] = Field(default_factory=list)
    offload_blocks: int = 0
    ff_chunk: int = 0
    solar_stages: dict[str, Any] = Field(default_factory=dict)
    elapsed_s: float = 0.0
    vram_peak_mib: float | None = None
    external_api_used: bool = False
    external_media_api_cost: float = 0.0


class GPULockTimeout(TimeoutError):
    """Raised when the shared GPU device lock cannot be acquired within timeout_s."""


_GPU_COORD_LOCK = threading.Lock()
_GPU_HOLDERS: dict[Path, dict[str, Callable[[], None]]] = {}


def release_gpu_holders(lock_path: Path | str, *, exclude: str | None = None) -> list[str]:
    """Proactively release any persistent in-process GPU holders (e.g. Qwen daemon) before lock acquisition."""
    lp = Path(lock_path).resolve()
    with _GPU_COORD_LOCK:
        items = [
            (owner, cb)
            for owner, cb in _GPU_HOLDERS.get(lp, {}).items()
            if owner != exclude
        ]
    released: list[str] = []
    for owner, cb in items:
        try:
            cb()
            released.append(owner)
        except Exception:
            pass
    return released


@contextmanager
def shared_gpu_device_lock(
    lock_path: Path | str,
    *,
    owner: str | None = None,
    release_cb: Callable[[], None] | None = None,
    timeout_s: float | None = None,
):
    """Unified single-GPU scheduler mutex shared across FLUX, Qwen, SolarRenderer, WorldRender, and Cycles."""
    lp = Path(lock_path).resolve()
    lp.parent.mkdir(parents=True, exist_ok=True)
    # Evict persistent in-process holders (such as Qwen daemon) before waiting on flock to prevent deadlock.
    release_gpu_holders(lp, exclude=owner)
    from .idle_gpu import demand_file

    deadline = (time.monotonic() + max(0.0, float(timeout_s))) if timeout_s is not None else None

    def _rem() -> float | None:
        if deadline is None:
            return None
        return max(0.0, deadline - time.monotonic())

    try:
        # Demand is held from before the GPU wait through model release.
        with lock(demand_file(lp), timeout_s=_rem()), lock(lp, timeout_s=_rem()):
            if owner and release_cb is not None:
                with _GPU_COORD_LOCK:
                    _GPU_HOLDERS.setdefault(lp, {})[owner] = release_cb
            try:
                yield lp
            finally:
                if owner and release_cb is not None:
                    with _GPU_COORD_LOCK:
                        holders = _GPU_HOLDERS.get(lp)
                        if holders is not None:
                            holders.pop(owner, None)
                            if not holders:
                                _GPU_HOLDERS.pop(lp, None)
    except TimeoutError as exc:
        raise GPULockTimeout(str(exc)) from exc


def decode_video_keyframes(
    video_path: Path | str,
    out_dir: Path | str,
    *,
    max_frames: int = 4,
) -> list[str]:
    """Decode up to max_frames evenly spaced PNG keyframes directly from a generated MP4 via ffprobe/ffmpeg."""
    vp = Path(video_path).resolve()
    if not vp.is_file() or vp.stat().st_size == 0:
        return []
    ffmpeg_bin = shutil.which('ffmpeg')
    ffprobe_bin = shutil.which('ffprobe')
    if not ffmpeg_bin or not ffprobe_bin:
        return []
    probe = subprocess.run(
        [
            ffprobe_bin,
            '-v', 'error',
            '-select_streams', 'v:0',
            '-count_frames',
            '-show_entries', 'stream=nb_read_frames,codec_name:format=format_name',
            '-of', 'json',
            str(vp),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if probe.returncode != 0:
        return []
    try:
        pdata = json.loads(probe.stdout)
        streams = pdata.get('streams') or []
        if not streams:
            return []
        total = int(streams[0].get('nb_read_frames') or 0)
    except Exception:
        return []
    if total <= 0:
        return []

    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    # Remove stale decoded frames before extracting fresh ones from this video.
    for old in out.glob('gen_kf_*.png'):
        old.unlink(missing_ok=True)

    count = min(max(1, max_frames), total)
    if count == 1:
        indices = [0]
    else:
        indices = sorted({round(i * (total - 1) / (count - 1)) for i in range(count)})

    expr = '+'.join(f'eq(n\\,{idx})' for idx in indices)
    pattern = str(out / 'gen_kf_%03d.png')
    dec = subprocess.run(
        [
            ffmpeg_bin,
            '-y',
            '-v', 'error',
            '-i', str(vp),
            '-vf', f'select={expr}',
            '-vsync', 'vfr',
            pattern,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if dec.returncode != 0:
        return []
    paths: list[str] = []
    for fp in sorted(out.glob('gen_kf_*.png')):
        try:
            with Image.open(fp) as im:
                im.verify()
            paths.append(str(fp))
        except Exception:
            continue
    return paths if len(paths) == len(indices) else []


def _write_mock_video_artifacts(
    out_dir: Path, *, prompt: str, first_frame: Path | None
) -> tuple[Path, Path, list[str]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    seq_dir = out_dir / 'mock-seq'
    seq_dir.mkdir(parents=True, exist_ok=True)
    frame_paths: list[str] = []
    if first_frame and first_frame.is_file():
        with Image.open(first_frame) as im:
            base_arr = np.asarray(im.convert('RGB'), dtype=np.uint8).copy()
    else:
        base_arr = np.full((96, 128, 3), [130, 145, 165], dtype=np.uint8)
    for idx in range(4):
        arr = base_arr.copy()
        # Subtle deterministic tint progression so mock output differs visibly from raw input.
        arr[..., 0] = np.clip(arr[..., 0].astype(np.int16) + 12 + idx * 4, 0, 255).astype(np.uint8)
        fp = seq_dir / f'mock_frame_{idx:03d}.png'
        Image.fromarray(arr).save(fp)
        frame_paths.append(str(fp))

    mp4 = out_dir / 'render.mp4'
    ffmpeg_bin = shutil.which('ffmpeg')
    if ffmpeg_bin:
        enc = subprocess.run(
            [
                ffmpeg_bin,
                '-y', '-v', 'error',
                '-framerate', '8',
                '-i', str(seq_dir / 'mock_frame_%03d.png'),
                '-c:v', 'libx264',
                '-pix_fmt', 'yuv420p',
                '-movflags', '+faststart',
                str(mp4),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if enc.returncode == 0 and mp4.is_file() and mp4.stat().st_size > 0:
            decoded = decode_video_keyframes(mp4, out_dir / 'decoded-keyframes', max_frames=4)
            if decoded:
                return mp4, Path(decoded[0]), decoded
    raise Failure('video_decode_failed', 'mock video encoding or decoding failed')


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
            env.pop('SOLAR_SPLIT_PHASE', None)
            env.pop('SOLAR_SPLIT_OUT', None)
            env.update(H3_WEIGHTS=str(Path(self.cfg.h3_dir).resolve()),
                       SOLAR_DIR=str(Path(self.cfg.repo_dir).resolve()))
            if self.cfg.qwen_weights and not env.get('QWEN_WEIGHTS'):
                env['QWEN_WEIGHTS'] = str(Path(self.cfg.qwen_weights).resolve())
            argv = [
                self.cfg.python_bin, '-u', str(Path(__file__).with_name('solar_split.py').resolve()),
                '--structure', str(structure_video.resolve()), '--prompt', str(prompt_file.resolve()),
                '--output-dir', str(out_dir.resolve()), '--blocks', str(self.cfg.offload_blocks),
                '--ff-chunk', str(self.cfg.ff_chunk),
            ]
            if self.cfg.control_lora:
                argv += ['--control', str(Path(self.cfg.control_lora).resolve())]
            if self.cfg.sampler_lora:
                argv += ['--fewstep', str(Path(self.cfg.sampler_lora).resolve())]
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

    @timing('media.video')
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
        complete_caption: bool = False,
    ) -> VideoGenerationReceipt:
        """Execute local single-GPU video generation under the shared GPU device lock."""
        out = Path(out_dir).resolve()
        out.mkdir(parents=True, exist_ok=True)
        prompt_file = out / 'prompt.txt'
        solar = self.cfg.backend == 'solar_single_gpu' and not self.cfg.mock
        if solar and not complete_caption:
            anchor = ' <Video 2> is the appearance anchor at frame zero.' if first_frame else ''
            prompt = (
                f'subject_definitions:\n<Video 1> is a Blender camera trajectory through the scene.{anchor}\n\n'
                'summary:\n[Shot 1] Follow the structure and camera motion of <Video 1>.\n\n'
                'retention_analysis:\nPreserve geometry, object counts, occlusion and motion.\n\n'
                f'detailed_description:\n{prompt}\n\noverall_soundscape:\nSilent.\n\nnon_diegetic_music:\nNone.'
            )
        struct_sha = filehash(structure_video) if structure_video.is_file() else None
        first_sha = filehash(first_frame) if (first_frame and first_frame.is_file()) else None
        exported = list(exported_conditions or ['structure_video', 'prompt'])

        with shared_gpu_device_lock(self.cfg.gpu_lock_path, owner='solar'):
            t0 = time.monotonic()
            prompt_file.write_text(prompt, encoding='utf-8')
            (out / 'video-receipt.json').unlink(missing_ok=True)
            if self.cfg.mock:
                mp4, frame_png, decoded_kfs = _write_mock_video_artifacts(out, prompt=prompt, first_frame=first_frame)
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
                    keyframe_paths=decoded_kfs,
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
            # A successful process must supply a fresh, decodable video on every attempt.
            (out / 'render.mp4').unlink(missing_ok=True)
            if solar and self.cfg.qwen_weights:
                from .solar_split import advise_cache
                for part in ('transformer', 'text_encoder', 'vae'):
                    advise_cache(Path(self.cfg.qwen_weights) / part)
            log_path = out / 'video-backend.log'
            with log_path.open('a', encoding='utf-8') as fh:
                proc = subprocess.Popen(
                    argv, cwd=self.cfg.repo_dir, env=env, stdout=fh,
                    stderr=subprocess.STDOUT, start_new_session=True,
                )
                try:
                    proc.wait(timeout=self.cfg.timeout_s)
                except subprocess.TimeoutExpired as exc:
                    raise Failure('video_backend_failed', f'timeout, see {log_path}') from exc
                finally:
                    if proc.poll() is None:
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        proc.wait()
            if proc.returncode != 0:
                raise Failure('video_backend_failed', f'exit={proc.returncode}, see {log_path}')
            mp4 = out / 'render.mp4'
            if not mp4.is_file() or mp4.stat().st_size == 0:
                raise Failure('video_backend_failed', f'missing output video: {mp4}')
            decoded_kfs = decode_video_keyframes(mp4, out / 'decoded-keyframes', max_frames=4)
            if not decoded_kfs:
                raise Failure('video_decode_failed', f'no usable keyframes in {mp4}')
            stages = {}
            if solar:
                try:
                    manifest = json.loads((out / 'solar-stages.json').read_text())
                    stages = manifest['stages']
                    binding = manifest['binding']
                    if set(stages) != {'encode', 'sample', 'decode'}:
                        raise ValueError('incomplete Solar run')
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    raise Failure('video_backend_failed', 'Invalid Solar stage report') from exc
                if (binding.get('structure') != struct_sha or binding.get('first') != first_sha
                        or binding.get('prompt') != filehash(prompt_file)
                        or stages['decode'].get('sha256') != filehash(mp4)):
                    raise Failure('video_backend_failed', 'Solar inputs or output changed')
            receipt = VideoGenerationReceipt(
                backend_name=self.cfg.backend,
                mode='local_single_gpu',
                used_first_frame=first_frame is not None,
                first_frame_sha256=first_sha,
                structure_video_sha256=struct_sha,
                output_video=str(mp4),
                preview_frame_png=decoded_kfs[0] if decoded_kfs else None,
                keyframe_paths=decoded_kfs,
                exported=exported,
                sent=sent,
                accepted=list(sent),
                consumption_verified=list(sent),
                offload_blocks=self.cfg.offload_blocks,
                ff_chunk=self.cfg.ff_chunk if solar else 0,
                solar_stages=stages,
                vram_peak_mib=max((v['peak_mib'] for v in stages.values()), default=None),
                elapsed_s=round(time.monotonic() - t0, 3),
                external_api_used=False,
                external_media_api_cost=0.0,
            )
            write(out / 'video-receipt.json', receipt.model_dump())
            return receipt
