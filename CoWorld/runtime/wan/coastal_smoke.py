"""Run a single-card Wan2.1 VACE clip with the upstream model and sampler."""

import argparse
import json
import logging
import time
from copy import copy
from functools import partial
from pathlib import Path
from unittest.mock import patch

import av
import numpy as np
import torch
from PIL import Image

from wan.configs import WAN_CONFIGS
from wan.modules.model import WanLayerNorm
from wan.modules.vace_model import VaceWanModel
from wan.utils.utils import cache_video
from wan.vace import WanVace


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
    for key in ("weights", "video", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--prompt", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=24)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.cuda.set_device(0)
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    free_mib = torch.cuda.mem_get_info()[0] / 2**20
    logging.info(
        "GPU %s with %.0f MiB free before loading",
        torch.cuda.get_device_name(),
        free_mib,
    )
    # The upstream runner moves the entire denoiser to CUDA on construction.
    # Load the checkpoint in BF16 so it fits on a busy 24 GiB card.
    cfg = copy(WAN_CONFIGS["vace-1.3B"])
    # This host's CPU has FP32 vector instructions and lacks BF16 acceleration.
    cfg.t5_dtype = torch.float32
    load = VaceWanModel.from_pretrained
    with patch.object(
        VaceWanModel,
        "from_pretrained",
        side_effect=lambda path: load_mixed_precision(load, path),
    ):
        generator = WanVace(
            config=cfg, checkpoint_dir=str(args.weights), device_id=0, t5_cpu=True
        )
    # The denoiser pads embeddings to its context length after T5 encoding.
    generator.text_encoder.tokenizer = partial(
        generator.text_encoder.tokenizer, padding=True
    )
    # The upstream sampler moves it back to CUDA for denoising, after VAE encoding.
    generator.model.cpu()
    torch.cuda.empty_cache()
    loaded = time.monotonic()
    device = generator.device
    # Input is pre-resized and retimed. Read its frames directly to retain the
    # exact endpoints and avoid the upstream loader's source FPS heuristics.
    with av.open(str(args.video)) as source:
        rgb = [
            torch.from_numpy(frame.to_ndarray(format="rgb24"))
            for frame in source.decode(video=0)
        ]
    frames = torch.stack(rgb).permute(3, 0, 1, 2).to(device, torch.float32)
    frames = frames.div_(127.5).sub_(1)
    frame_count, height, width = frames.shape[1:]
    if frame_count % 4 != 1:
        raise ValueError(f"VACE requires 4n+1 frames, got {frame_count}")
    references = None
    if args.reference:
        with Image.open(args.reference) as ref:
            rgb_ref = np.array(
                ref.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
            )
        ref_tensor = torch.from_numpy(rgb_ref).permute(2, 0, 1).unsqueeze(1)
        references = [ref_tensor.to(device, torch.float32).div_(127.5).sub_(1)]
    material_prompt = "Use the reference image for" if references else "Use"
    prompt = (
        "A continuous smooth camera shot through a quiet coastal fishing village at blue hour. "
        "Follow the gray guide clip closely. Match its camera motion, cottage silhouettes, "
        f"window and door positions, and quay edges. {material_prompt} dark blue-gray "
        "wood siding, subtle grain, aged window trim and softly illuminated warm windows. "
        "Muted dusk sky, calm blue water, restrained reflections. Keep the layout consistent."
    )
    if args.prompt:
        prompt = args.prompt.read_text(encoding="utf-8")
    (args.out.parent / "prompt.txt").write_text(prompt + "\n", encoding="utf-8")
    logging.info("Generating %d frames at %dx%d", frame_count, width, height)
    with torch.no_grad():
        video = generator.generate(
            prompt,
            [frames],
            [torch.ones_like(frames)],
            [references],
            size=(width, height),
            frame_num=frame_count,
            sampling_steps=args.steps,
            seed=args.seed,
            offload_model=True,
        )
    if tuple(video.shape) != (3, frame_count, height, width):
        raise ValueError(f"Unexpected decoded shape: {tuple(video.shape)}")
    temp = args.out.with_suffix(".part.mp4")
    saved = cache_video(
        video[None].cpu(),
        save_file=str(temp),
        fps=16,
        nrow=1,
        normalize=True,
        value_range=(-1, 1),
    )
    if saved is None:
        raise RuntimeError("Could not encode the VACE output as MP4")
    temp.replace(args.out)
    (args.out.parent / "metrics.json").write_text(
        json.dumps(
            {
                "checkpoint": str(args.weights),
                "seed": args.seed,
                "steps": args.steps,
                "fps": 16,
                "frames": frame_count,
                "size": [width, height],
                "precision": "mixed BF16/FP32 denoiser",
                "gpu": torch.cuda.get_device_name(),
                "free_before_mib": free_mib,
                "reference_image": str(args.reference) if args.reference else None,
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
