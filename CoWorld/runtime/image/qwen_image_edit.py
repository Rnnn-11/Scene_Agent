"""Isolated CUDA worker for local Qwen-Image-Edit concept generation."""

import argparse
import inspect
import json
import sys
import time
from pathlib import Path

# Keep remote/FUSE mount paths behind local site-packages so heavy imports avoid FUSE stat storms.
sys.path[:] = [p for p in sys.path if not p.startswith("/mnt/")] + [
    p for p in sys.path if p.startswith("/mnt/")
]
# Pure bf16 inference does not use bitsandbytes; skip its import-time hardware probes (e.g. Gaudi check stalls).
sys.modules.setdefault("bitsandbytes", None)

import diffusers
import torch
import transformers
from diffusers import QwenImageEditPipeline
from PIL import Image


def main():
    p = argparse.ArgumentParser()
    for name in ("weights", "image", "prompt", "out", "metrics"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--steps", type=int, default=28)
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
    # Some container cuDNN builds fail conv initialization (CUDNN_STATUS_NOT_INITIALIZED).
    torch.backends.cudnn.enabled = False
    torch.cuda.reset_peak_memory_stats(device)
    free_mib = torch.cuda.mem_get_info(device)[0] / 2**20
    print(f"[qwen-image-edit] device={device} free_mib={free_mib:.0f}", flush=True)
    with Image.open(args.image) as source:
        image = source.convert("RGB")
    load_kwargs = {
        "torch_dtype": torch.bfloat16,
        "local_files_only": True,
    }
    if free_mib >= 65000 and device.index in (None, 0):
        pipe = QwenImageEditPipeline.from_pretrained(
            args.weights,
            device_map="cuda",
            **load_kwargs,
        )
        offload_mode = "gpu_direct"
    else:
        pipe = QwenImageEditPipeline.from_pretrained(
            args.weights,
            **load_kwargs,
        )
        if free_mib >= 62000 or not hasattr(pipe, "enable_model_cpu_offload"):
            pipe.to(device)
            offload_mode = "gpu"
        else:
            pipe.enable_model_cpu_offload(gpu_id=device.index or 0)
            offload_mode = "cpu_offload"
    loaded = time.monotonic()
    print(
        f"[qwen-image-edit] loaded in {loaded - began:.1f}s ({offload_mode}), starting {args.steps} steps",
        flush=True,
    )

    call_params = inspect.signature(pipe.__call__).parameters
    kwargs = {
        "image": image,
        "prompt": args.prompt.read_text(encoding="utf-8").strip(),
        "num_inference_steps": args.steps,
        "generator": torch.Generator("cpu").manual_seed(args.seed),
    }
    if "negative_prompt" in call_params:
        kwargs["negative_prompt"] = " "
    if "true_cfg_scale" in call_params:
        kwargs["true_cfg_scale"] = 4.0
    elif "guidance_scale" in call_params:
        kwargs["guidance_scale"] = 4.0
    if "height" in call_params and "width" in call_params:
        kwargs["height"] = image.height
        kwargs["width"] = image.width

    with torch.inference_mode():
        result = pipe(**kwargs).images[0].convert("RGB")
    if result.size != image.size:
        result = result.resize(image.size, Image.Resampling.LANCZOS)
    result.save(args.out)
    args.metrics.write_text(
        json.dumps(
            {
                "torch": torch.__version__,
                "diffusers": diffusers.__version__,
                "transformers": transformers.__version__,
                "seed_used": args.seed,
                "size": list(result.size),
                "steps": args.steps,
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
