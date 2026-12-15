"""Run a single-card Wan2.1 T2V-1.3B concept clip with the upstream model and sampler."""

import argparse
import json
import logging
import sys
import time
from copy import copy
from functools import partial
from pathlib import Path
from unittest.mock import patch

# Keep remote/FUSE mount paths behind local site-packages so heavy imports avoid FUSE stat storms.
sys.path[:] = [p for p in sys.path if not p.startswith("/mnt/")] + [
    p for p in sys.path if p.startswith("/mnt/")
]
# Pure bf16 inference does not use bitsandbytes; skip its import-time hardware probes (e.g. Gaudi check stalls).
sys.modules.setdefault("bitsandbytes", None)

import torch

from wan.configs import WAN_CONFIGS
from wan.modules.model import WanLayerNorm, WanModel
from wan.text2video import WanT2V
from wan.utils.utils import cache_video


def load_mixed_precision(load, path):
    model = load(path, torch_dtype=torch.bfloat16, local_files_only=True)
    # These upstream operations deliberately cast their inputs to FP32.
    model.time_embedding.float()
    model.time_projection.float()
    model.head.float()
    for module in model.modules():
        if isinstance(module, WanLayerNorm) and module.elementwise_affine:
            module.float()
    return model


def main():
    parser = argparse.ArgumentParser()
    for key in ("weights", "out", "prompt"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--frames", type=int, default=49)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.frames < 5 or args.frames % 4 != 1:
        raise ValueError(f"Wan T2V requires 4n+1 frames >= 5, got {args.frames}")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.cuda.set_device(0)
    # Some container cuDNN builds fail conv3d initialization (CUDNN_STATUS_NOT_INITIALIZED).
    torch.backends.cudnn.enabled = False
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    free_mib = torch.cuda.mem_get_info()[0] / 2**20
    logging.info(
        "GPU %s with %.0f MiB free before loading",
        torch.cuda.get_device_name(),
        free_mib,
    )
    t5_cpu = free_mib < 30000
    cfg = copy(WAN_CONFIGS["t2v-1.3B"])
    if t5_cpu:
        cfg.t5_dtype = torch.float32
    load = WanModel.from_pretrained
    with patch.object(
        WanModel,
        "from_pretrained",
        side_effect=lambda path: load_mixed_precision(load, path),
    ):
        generator = WanT2V(
            config=cfg,
            checkpoint_dir=str(args.weights),
            device_id=0,
            t5_cpu=t5_cpu,
        )
    generator.text_encoder.tokenizer = partial(
        generator.text_encoder.tokenizer, padding=True
    )
    generator.model.cpu()
    torch.cuda.empty_cache()
    loaded = time.monotonic()
    prompt = args.prompt.read_text(encoding="utf-8").strip()
    (args.out.parent / "prompt.txt").write_text(prompt + "\n", encoding="utf-8")
    logging.info(
        "Generating %d frames at %dx%d (t5_cpu=%s)",
        args.frames,
        args.width,
        args.height,
        t5_cpu,
    )
    with torch.no_grad():
        video = generator.generate(
            prompt,
            size=(args.width, args.height),
            frame_num=args.frames,
            shift=5.0,
            sample_solver="unipc",
            sampling_steps=args.steps,
            guide_scale=5.0,
            seed=args.seed,
            offload_model=True,
        )
    if tuple(video.shape) != (3, args.frames, args.height, args.width):
        raise ValueError(f"Unexpected decoded shape: {tuple(video.shape)}")
    temp = args.out.with_suffix(".part.mp4")
    saved = cache_video(
        video[None].cpu(),
        save_file=str(temp),
        fps=args.fps,
        nrow=1,
        normalize=True,
        value_range=(-1, 1),
    )
    if saved is None:
        raise RuntimeError("Could not encode the Wan T2V output as MP4")
    temp.replace(args.out)
    (args.out.parent / "metrics.json").write_text(
        json.dumps(
            {
                "checkpoint": str(args.weights),
                "seed": args.seed,
                "steps": args.steps,
                "fps": args.fps,
                "frames": args.frames,
                "size": [args.width, args.height],
                "precision": "mixed BF16/FP32 denoiser",
                "t5_cpu": t5_cpu,
                "gpu": torch.cuda.get_device_name(),
                "free_before_mib": free_mib,
                "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
                "load_s": loaded - started,
                "wall_s": time.monotonic() - started,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
