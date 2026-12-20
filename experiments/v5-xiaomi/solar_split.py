"""Offline single-GPU SolarRenderer probe. Use a trusted, already encoded member."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess as sp
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

GIB = 1024**3


def chunk_feed_forward(model, rows):
    """Bound temporary SwiGLU/LoRA projections without splitting attention."""
    import torch

    def wrap(forward):
        def chunked(hidden_states, *args, **kwargs):
            if torch.is_grad_enabled() or hidden_states.shape[-2] <= rows:
                return forward(hidden_states, *args, **kwargs)
            # H3 uses packed token rows. Write into a single output allocation.
            output = None
            for start in range(0, hidden_states.shape[-2], rows):
                part = forward(hidden_states[..., start:start + rows, :], *args, **kwargs)
                if output is None:
                    output = part.new_empty((*hidden_states.shape[:-1], part.shape[-1]))
                output[..., start:start + rows, :].copy_(part)
                del part
            return output
        return chunked

    if not rows:
        return
    stacks = [m for n, m in model.named_modules()
              if n.split(".")[-1] == "transformer_blocks" and isinstance(m, torch.nn.ModuleList)]
    if len(stacks) != 1 or not len(stacks[0]):
        raise RuntimeError("Expected one H3 transformer_blocks stack")
    for block in stacks[0]:
        block.ff.forward = wrap(block.ff.forward)
    print(f"Chunked {len(stacks[0])} H3 feed-forward layers at {rows} token rows")


def offload_blocks(model, count, device):
    import torch
    from accelerate import cpu_offload

    if not count:
        return
    lists = [(n, m) for n, m in model.named_modules()
             if isinstance(m, torch.nn.ModuleList) and len(m) == 50]
    if len(lists) != 1:
        raise RuntimeError(f"Expected one H3 50-block stack, found {[n for n, _ in lists]}")
    name, blocks = lists[0]
    if not 0 < count < len(blocks):
        raise ValueError("Invalid block count")
    size = 0
    # Leave the first and last blocks resident for device/dtype discovery.
    for i in range(1, count + 1):
        block = blocks[i]
        size += sum(p.numel() * p.element_size() for p in block.parameters())
        cpu_offload(block, execution_device=device,
                    preload_module_classes=[type(block).__name__])
    print(f"Offloaded {name}[1:{count+1}] parameters {size/GIB:.2f} GiB")


def sample(args, device):
    import torch
    import render
    from safetensors.torch import save_file
    from solarwm.backends.minimax_h3 import optional, lora, inference

    weights = args.root / "weights"
    prefix = "solarrenderer_" + ("causal_" if args.causal else "")
    paths = [weights / (prefix + part + "_lora.safetensors") for part in ("control", "4step")]
    for f in [args.member, *paths]:
        if not f.is_file() or not f.stat().st_size:
            raise FileNotFoundError(f)
    # render.py imports these functions inside load_renderer / render_member.
    inject = lora.inject_h3_lora
    models = []

    def remember(*a, **kw):
        wrapped, adapter = inject(*a, **kw)
        models.append(wrapped)
        return wrapped, adapter

    def defer(*a, **kw):
        if kw.get("qwen", True) or kw.get("audio_vae", True) or kw.get("schedulers", True):
            raise RuntimeError("Unexpected conditioner request")
        return SimpleNamespace(video_vae=None)

    with patch.object(optional, "load_conditioners", defer), patch.object(lora, "inject_h3_lora", remember):
        renderer = render.load_renderer(str(args.h3), str(paths[0]), str(paths[1]),
                                        str(device), causal=args.causal)
    if len(models) != 1 or renderer[1].video_vae is not None:
        raise RuntimeError("Unsupported renderer loader")
    chunk_feed_forward(models[0], args.ff_chunk)
    offload_blocks(models[0], args.blocks, device)
    torch.cuda.empty_cache()
    print("Sampling, allocated GiB", torch.cuda.memory_allocated()/GIB)

    class Captured(Exception):
        pass

    def capture(vae, latents, *, device):
        if vae is not None:
            raise RuntimeError("VAE unexpectedly resident")
        data = latents.detach().cpu().contiguous()
        if data.ndim != 5 or not torch.isfinite(data).all():
            raise ValueError("Invalid sampled latents")
        tmp = args.out / "latent.partial"
        save_file({"latents": data}, str(tmp), metadata={"h3": str(args.h3)})
        tmp.replace(args.out / "latent.safetensors")
        print("Saved latents", tuple(data.shape))
        raise Captured

    with patch.object(inference, "decode_h3_latents", capture):
        try:
            render.render_member(renderer, str(args.member), str(args.out/"unused.mp4"),
                                 seed=0, forwards=4)
        except Captured:
            return
    raise RuntimeError("Expected latent capture before VAE decode")


def decode(args, device):
    from safetensors import safe_open
    from solarwm.backends.minimax_h3.optional import load_conditioners
    from solarwm.backends.minimax_h3.inference import decode_h3_latents, _mp4_bytes

    with safe_open(str(args.out/"latent.safetensors"), framework="pt", device="cpu") as f:
        if f.metadata()["h3"] != str(args.h3):
            raise ValueError("Checkpoint mismatch")
        latents = f.get_tensor("latents")
    cond = load_conditioners({"checkpoint_path": str(args.h3), "torch_dtype": "bfloat16"},
                             device=device, qwen=False, video_vae=True,
                             audio_vae=False, schedulers=False)
    frames = decode_h3_latents(cond.video_vae, latents, device=device)
    tmp = args.out / "pending.mp4"
    tmp.write_bytes(_mp4_bytes(frames, fps=24))
    stream = json.loads(sp.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=width,height,nb_read_frames,avg_frame_rate", "-of", "json", str(tmp)
    ]))["streams"][0]
    print(stream)
    from fractions import Fraction
    if (int(stream["nb_read_frames"]), stream["height"], stream["width"]) != tuple(frames.shape[-3:]) or Fraction(stream["avg_frame_rate"]) != 24:
        raise RuntimeError("Unexpected decoded video dimensions, duration or fps")
    tmp.replace(args.out/"render.mp4")


def memory():
    base = Path("/sys/fs/cgroup/memory")
    stats = dict(line.split() for line in (base/"memory.stat").read_text().splitlines())
    total = int((base/"memory.usage_in_bytes").read_text())/GIB
    return total, total-int(stats["total_inactive_file"])/GIB, int(stats["total_rss"])/GIB


def supervise(args, stage):
    free = int(sp.check_output(["nvidia-smi", "-i", "0", "--query-gpu=memory.free",
                                "--format=csv,noheader,nounits"], text=True).strip())
    total, working, rss = memory()
    print(stage, "free MiB", free, "total/working/rss GiB", total, working, rss, flush=True)
    if free < 80000 or total >= 170 or working >= 120 or rss >= 48:
        raise SystemExit("Start refused, check GPU and cgroup memory")
    cmd = [sys.executable, "-u", str(Path(__file__).resolve()), *sys.argv[1:]]
    env = dict(os.environ, SOLAR_SPLIT_PHASE=stage, SOLAR_SPLIT_OUT=str(args.out),
               CUDA_VISIBLE_DEVICES="0", H3_REF_ROOT=str(args.h3),
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="4")
    start = time.monotonic()
    report = 0
    p = sp.Popen(cmd, start_new_session=True, env=env)
    try:
        while p.poll() is None:
            t = time.monotonic()-start
            total, working, rss = memory()
            if t >= report:
                print(f"{stage} {t:.0f}s RAM={total:.2f} Working={working:.2f} RSS={rss:.2f}", flush=True)
                report = t+15
            if total >= 175 or working >= 125 or rss >= 55 or t >= 7200:
                raise SystemExit(f"Guard stopped {stage}: {total=}, {working=}, {rss=}, {t=}")
            time.sleep(0.25)
    finally:
        if p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()
    if p.returncode:
        raise SystemExit(f"{stage} worker exit {p.returncode}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blocks", type=int, choices=range(0, 25), default=6)
    parser.add_argument("--ff-chunk", type=int, default=0, metavar="ROWS",
                        help="Limit packed token rows per feed-forward call (0 disables)")
    parser.add_argument("--causal", action="store_true")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--member", type=Path)
    group.add_argument("--decode", type=Path, help="Directory with saved latent.safetensors")
    args = parser.parse_args()
    if args.ff_chunk < 0:
        parser.error("--ff-chunk must be nonnegative")
    args.root = Path(os.environ["SOLAR_DIR"]).resolve()
    args.h3 = Path(os.environ["H3_WEIGHTS"]).resolve()
    if args.member:
        args.member = args.member.resolve()
    phase = os.environ.get("SOLAR_SPLIT_PHASE")
    if phase:
        args.out = Path(os.environ["SOLAR_SPLIT_OUT"])
        os.chdir(args.root)
        sys.path[:0] = [str(args.root / part) for part in ("scripts", "src", "tools", ".")]
        import torch
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)
        try:
            {"sample": sample, "decode": decode}[phase](args, device)
        finally:
            print(phase, "peak allocated GiB", torch.cuda.max_memory_allocated()/GIB)
        return
    if args.decode:
        args.out = args.decode.resolve()
        if not (args.out/"latent.safetensors").is_file() or (args.out/"render.mp4").exists():
            raise SystemExit("Need a latent directory without a finished video")
    else:
        runs = args.root/"runs"
        args.out = Path(tempfile.mkdtemp(dir=runs, prefix="solar-split-"))
        (args.out/"settings.json").write_text(json.dumps(vars(args), default=str, indent=2))
    print("Output directory", args.out, flush=True)
    if not args.decode:
        supervise(args, "sample")
    supervise(args, "decode")
    print("PASS", args.out/"render.mp4")


if __name__ == "__main__":
    main()
