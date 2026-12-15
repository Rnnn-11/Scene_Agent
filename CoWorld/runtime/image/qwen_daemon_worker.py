"""Persistent newline-JSON GPU worker for local Qwen-Image-Edit (single load, multi-edit reuse).

Stdout carries strictly newline-delimited JSON responses; all diagnostic logs go to stderr.
Supports `--mock` for deterministic zero-GPU subprocess integration tests.
"""

import argparse
import inspect
import json
import sys
import time
import traceback
from pathlib import Path

# Keep remote/FUSE mount paths behind local site-packages to avoid FUSE stat storms.
sys.path[:] = [p for p in sys.path if not p.startswith("/mnt/")] + [
    p for p in sys.path if p.startswith("/mnt/")
]
# Pure bf16 inference does not use bitsandbytes or xformers; skip import-time hardware probes.
sys.modules.setdefault("bitsandbytes", None)
sys.modules.setdefault("xformers", None)

from PIL import Image, ImageEnhance  # noqa: E402


def _emit(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _log(msg: str) -> None:
    sys.stderr.write(f"[qwen-daemon] {msg}\n")
    sys.stderr.flush()


def _load_real_pipeline(weights: Path, requested_device: str):
    import diffusers
    import torch
    import transformers
    from diffusers import QwenImageEditPipeline

    began = time.monotonic()
    if requested_device == "auto":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        best = max(range(torch.cuda.device_count()), key=lambda i: torch.cuda.mem_get_info(i)[0])
        device = torch.device(f"cuda:{best}")
    else:
        device = torch.device(requested_device)
    torch.cuda.set_device(device)
    # Some container cuDNN builds fail conv initialization (CUDNN_STATUS_NOT_INITIALIZED).
    torch.backends.cudnn.enabled = False
    torch.cuda.reset_peak_memory_stats(device)
    free_mib = torch.cuda.mem_get_info(device)[0] / 2**20
    _log(f"device={device} free_mib={free_mib:.0f} weights={weights}")

    load_kwargs = {"torch_dtype": torch.bfloat16, "local_files_only": True}
    if free_mib >= 65000 and device.index in (None, 0):
        pipe = QwenImageEditPipeline.from_pretrained(weights, device_map="cuda", **load_kwargs)
        offload_mode = "gpu_direct"
    else:
        pipe = QwenImageEditPipeline.from_pretrained(weights, **load_kwargs)
        if free_mib >= 62000 or not hasattr(pipe, "enable_model_cpu_offload"):
            pipe.to(device)
            offload_mode = "gpu"
        else:
            pipe.enable_model_cpu_offload(gpu_id=device.index or 0)
            offload_mode = "cpu_offload"

    load_s = round(time.monotonic() - began, 3)
    meta = {
        "torch": torch.__version__,
        "diffusers": diffusers.__version__,
        "transformers": transformers.__version__,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device),
        "offload_mode": offload_mode,
        "class_name": type(pipe).__name__,
        "load_s": load_s,
    }
    _log(f"loaded {meta['class_name']} in {load_s}s ({offload_mode})")
    return pipe, device, meta


def _run_real_edit(pipe, device, req: dict) -> dict:
    import torch

    started = time.monotonic()
    src_path = Path(req["image"])
    out_path = Path(req["out"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    steps = int(req.get("steps", 28))
    seed = int(req.get("seed", 0))
    prompt = str(req["prompt"]).strip()
    negative_prompt = str(req.get("negative_prompt", " "))
    cfg_scale = float(req.get("true_cfg_scale", 4.0))

    with Image.open(src_path) as src:
        image = src.convert("RGB")
    extra_images = []
    for extra in req.get("extra_images") or []:
        with Image.open(extra) as ex:
            extra_images.append(ex.convert("RGB"))

    call_params = inspect.signature(pipe.__call__).parameters
    image_arg = [image, *extra_images] if extra_images else image
    kwargs = {
        "image": image_arg,
        "prompt": prompt,
        "num_inference_steps": steps,
        "generator": torch.Generator("cpu").manual_seed(seed),
    }
    if "negative_prompt" in call_params:
        kwargs["negative_prompt"] = negative_prompt
    if "true_cfg_scale" in call_params:
        kwargs["true_cfg_scale"] = cfg_scale
    elif "guidance_scale" in call_params:
        kwargs["guidance_scale"] = cfg_scale
    if "height" in call_params and "width" in call_params:
        kwargs["height"] = image.height
        kwargs["width"] = image.width

    torch.cuda.reset_peak_memory_stats(device)
    with torch.inference_mode():
        result = pipe(**kwargs).images[0].convert("RGB")
    if result.size != image.size:
        result = result.resize(image.size, Image.Resampling.LANCZOS)
    result.save(out_path)
    return {
        "status": "ok",
        "out": str(out_path),
        "size": list(result.size),
        "steps": steps,
        "seed_used": seed,
        "inference_s": round(time.monotonic() - started, 3),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated(device) / 2**20, 2),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved(device) / 2**20, 2),
    }


def _run_mock_edit(req: dict) -> dict:
    """Deterministic RGB appearance edit (preserves geometry/edges) for offline subprocess tests."""
    started = time.monotonic()
    src_path = Path(req["image"])
    out_path = Path(req["out"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    steps = int(req.get("steps", 4))
    seed = int(req.get("seed", 0))
    with Image.open(src_path) as src:
        img = src.convert("RGB")
    # Mild deterministic contrast + color enhancement that preserves exact composition/edges.
    edited = ImageEnhance.Contrast(img).enhance(1.08)
    edited = ImageEnhance.Color(edited).enhance(1.12)
    edited.save(out_path)
    return {
        "status": "ok",
        "out": str(out_path),
        "size": list(edited.size),
        "steps": steps,
        "seed_used": seed,
        "inference_s": round(time.monotonic() - started, 4),
        "peak_allocated_mib": 0.0,
        "peak_reserved_mib": 0.0,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--mock", action="store_true")
    args = p.parse_args()

    if args.mock:
        pipe, device = None, None
        meta = {
            "device": "mock-cpu",
            "gpu": "mock",
            "offload_mode": "mock",
            "class_name": "MockQwenImageEditPipeline",
            "load_s": 0.0,
        }
    else:
        if args.weights is None:
            raise SystemExit("--weights is required unless --mock is set")
        pipe, device, meta = _load_real_pipeline(args.weights, args.device)

    _emit({"event": "ready", **meta})

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except ValueError as exc:
            _emit({"id": None, "status": "error", "error": f"invalid_json: {exc}"})
            continue
        if req.get("cmd") == "shutdown":
            _emit({"id": req.get("id"), "status": "shutdown"})
            break
        req_id = req.get("id")
        try:
            res = _run_mock_edit(req) if args.mock else _run_real_edit(pipe, device, req)
            _emit({"id": req_id, **res})
        except Exception as exc:
            _log(traceback.format_exc())
            _emit({"id": req_id, "status": "error", "error": f"{type(exc).__name__}: {exc}"})


if __name__ == "__main__":
    main()
