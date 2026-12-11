"""Isolated CUDA worker for the locked FLUX.2 [klein] 4B diffusion checkpoint."""

import argparse
import json
import time
from pathlib import Path

import diffusers
import torch
import transformers
from diffusers import Flux2KleinPipeline
from PIL import Image


def main():
    p = argparse.ArgumentParser()
    for name in ("weights", "image", "prompt", "out", "metrics"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    began = time.monotonic()
    if args.device == "auto":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        best = max(
            range(torch.cuda.device_count()),
            key=lambda i: torch.cuda.mem_get_info(i)[0],
        )
        device = torch.device(f"cuda:{best}")
    else:
        device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
    with Image.open(args.image) as source:
        image = source.convert("RGB")
    pipe = Flux2KleinPipeline.from_pretrained(
        args.weights,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    pipe.enable_group_offload(
        onload_device=device,
        offload_device=torch.device("cpu"),
        offload_type="leaf_level",
        use_stream=False,
    )
    pipe.vae.enable_tiling()
    loaded = time.monotonic()
    result = pipe(
        image=image,
        prompt=args.prompt.read_text(encoding="utf-8"),
        height=image.height,
        width=image.width,
        guidance_scale=1.0,
        num_inference_steps=4,
        generator=torch.Generator("cpu").manual_seed(args.seed),
    ).images[0]
    if result.size != image.size:
        raise ValueError(
            f"Expected frame dimensions {image.size}, received {result.size}"
        )
    result.save(args.out)
    args.metrics.write_text(
        json.dumps(
            {
                "torch": torch.__version__,
                "diffusers": diffusers.__version__,
                "transformers": transformers.__version__,
                "seed_used": args.seed,
                "size": list(result.size),
                "steps": 4,
                "gpu": torch.cuda.get_device_name(device),
                "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
                "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20,
                "load_s": loaded - began,
                "inference_s": time.monotonic() - loaded,
                "elapsed_s": time.monotonic() - began,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
