"""Offline single-GPU SolarRenderer encoder, sampler and decoder for trusted local inputs."""
import argparse
from contextlib import contextmanager
import hashlib
from fractions import Fraction
import json
import os
from pathlib import Path
import signal
import subprocess as sp
import sys
import tempfile
import time
from types import SimpleNamespace
from typing import NamedTuple
from unittest.mock import patch

GIB = 1024**3
TOTAL_LIMIT_GIB = 190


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


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def local_index(h3, folder):
    """Override Hub references in a private index, without modifying shared weights."""
    name = "modular_model_index.json"
    spec = json.loads((h3 / name).read_text())
    for value in spec.values():
        if isinstance(value, list) and len(value) == 3 and isinstance(value[2], dict):
            value[2]["pretrained_model_name_or_path"] = str(h3)
    (folder / name).write_text(json.dumps(spec))
    for child in h3.iterdir():
        if child.name != name:
            (folder / child.name).symlink_to(child)


@contextmanager
def one_shot_text_encoder(encoders):
    """The isolated encode worker consumes exactly one Ref2VA presentation."""
    original = encoders.get_qwen3vl_prompt_embeds
    finished = False

    def once(text_encoder, *args, **kwargs):
        nonlocal finished
        if finished:
            raise RuntimeError("Unexpected second text encoding in one Solar worker")
        print("Solar text forward started", flush=True)
        result = original(text_encoder, *args, **kwargs)
        # Only the result is needed by later blocks. Discard storage before
        # ComponentsManager can move the whole model back to CPU for VAE.
        text_encoder.to_empty(device="meta")
        finished = True
        print("Solar text embeddings ready; released encoder weights", flush=True)
        return result

    with patch.object(encoders, "get_qwen3vl_prompt_embeds", once):
        yield
    if not finished:
        raise RuntimeError("Solar did not run the expected Ref2VA text encoder")


def encode(args, device):
    import render
    from diffusers.modular_pipelines.minimax_h3 import encoders
    from safetensors import safe_open

    text = args.prompt.read_text().strip()
    if not text:
        raise ValueError("Empty prompt")
    first = str(args.first) if args.first else None
    item = render.sample_of("structure", text, str(args.structure), first)
    if len(item["observations"]) != 1 + int(first is not None):
        raise ValueError("Missing video or first-frame observation")
    tmp = args.out / "member.partial"
    with tempfile.TemporaryDirectory(prefix="solar-index-") as folder:
        local_index(args.h3, Path(folder))
        encoder = render.load_encoder(folder, str(device))
        print("Solar encoder pipelines loaded; encoding structure", flush=True)
        with one_shot_text_encoder(encoders):
            render.encode_sample(encoder, item, str(tmp))
    with safe_open(str(tmp), framework="pt", device="cpu") as f:
        required = ["prompt_embeds", "target_latents", "observation_0_latents"]
        if first:
            required.append("observation_1_latents")
        if not json.loads(f.metadata()["omni"]):
            raise ValueError("Empty encoded member")
        for name in required:
            if name not in f.keys() or not all(f.get_slice(name).get_shape()):
                raise ValueError(f"Missing or empty encoder output: {name}")
        print("Verified encoded tensors", required, flush=True)
    tmp.replace(args.member)
    print("Solar encoded member saved", flush=True)


def advise_cache(folder, *, recursive: bool = False):
    """Best effort only. Never evict system-wide caches or prewarm tmpfs."""
    if not hasattr(os, "posix_fadvise") or not folder.is_dir():
        return
    it = folder.rglob("*.safetensors") if recursive else folder.glob("*.safetensors")
    for path in it:
        if path.is_symlink() or not path.is_file():
            continue
        try:
            with path.open("rb") as f:
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError as exc:
            print("Cache advice unavailable:", exc)
            break


def idle_weight_dirs() -> list[Path]:
    """Read-only non-Solar weight directories (Qwen/FLUX) idle during Solar execution."""
    dirs: list[Path] = []
    seen: set[Path] = set()
    for var in ("QWEN_WEIGHTS", "FLUX_WEIGHTS"):
        raw = os.environ.get(var, "").strip()
        if not raw:
            continue
        p = Path(raw).resolve()
        if p.is_dir() and p not in seen:
            seen.add(p)
            dirs.append(p)
    return dirs


def loras(args):
    prefix = "solarrenderer_" + ("causal_" if args.causal else "")
    return [custom or args.root / "weights" / (prefix + part + "_lora.safetensors")
            for custom, part in ((args.control, "control"), (args.fewstep, "4step"))]


def atomic_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, sort_keys=True))
    tmp.replace(path)


def run_structure(args):
    """Reuse verified intermediate files only for the same inputs and model configuration."""
    probe = json.loads(sp.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=nb_read_frames,avg_frame_rate", "-of", "json", str(args.structure)
    ]))["streams"][0]
    if int(probe["nb_read_frames"]) != 158 or Fraction(probe["avg_frame_rate"]) != 24:
        raise ValueError("Solar requires a 158-frame, 24 fps structure video")
    # Detect replacement of the large shared weights without reading 130 GiB on every retry.
    h3_files = [(str(p.relative_to(args.h3)), p.stat().st_size, p.stat().st_mtime_ns)
                for name in ("text_encoder", "processor", "tokenizer", "vae", "transformer_ref")
                for p in sorted((args.h3 / name).glob("*")) if p.is_file()]
    binding = dict(h3_inventory=hashlib.sha256(json.dumps(h3_files).encode()).hexdigest(),
                   structure=digest(args.structure), prompt=digest(args.prompt),
                   first=digest(args.first) if args.first else None, h3=str(args.h3),
                   index=digest(args.h3/"modular_model_index.json"),
                   worker=digest(Path(__file__)), renderer=digest(args.root/"scripts/render.py"),
                   blocks=args.blocks, ff_chunk=args.ff_chunk, causal=args.causal,
                   weights=[(str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in loras(args)])
    key = hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()
    report = dict(binding=binding, stages={})
    manifest = args.out/"solar-stages.json"
    atomic_json(manifest, report)
    for stage, path in (("encode", args.member), ("sample", args.out/"latent.safetensors"),
                        ("decode", args.out/"render.mp4")):
        marker = args.out / (stage + "-checkpoint.json")
        prior = json.loads(marker.read_text()) if marker.exists() else {}
        reused = (stage != "decode" and prior.get("key") == key and path.is_file()
                  and prior.get("sha256") == digest(path))
        if reused:
            print("Verified checkpoint", stage, flush=True)
            record = prior
        else:
            marker.unlink(missing_ok=True)
            path.unlink(missing_ok=True)
            start = time.monotonic()
            supervise(args, stage)
            record = dict(key=key, sha256=digest(path), elapsed_s=time.monotonic()-start,
                          peak_mib=json.loads((args.out/(stage+"-peak.json")).read_text()))
            atomic_json(marker, record)
        report["stages"][stage] = dict(record, reused=reused)
        atomic_json(manifest, report)
        key = hashlib.sha256((key + record["sha256"]).encode()).hexdigest()
        if stage == "encode":
            advise_cache(args.h3/"text_encoder")
        elif stage == "sample":
            advise_cache(args.h3/"transformer_ref")


def sample(args, device):
    import torch
    import render
    from safetensors.torch import save_file
    from solarwm.backends.minimax_h3 import optional, inference

    paths = loras(args)
    for f in [args.member, *paths]:
        if not f.is_file() or not f.stat().st_size:
            raise FileNotFoundError(f)
    # render.py imports these functions inside load_renderer / render_member.
    def defer(*a, **kw):
        if kw.get("qwen", True) or kw.get("audio_vae", True) or kw.get("schedulers", True):
            raise RuntimeError("Unexpected conditioner request")
        return SimpleNamespace(video_vae=None)

    with patch.object(optional, "load_conditioners", defer):
        renderer = render.load_renderer(str(args.h3), str(paths[0]), str(paths[1]),
                                        str(device), causal=args.causal)
    if renderer[1].video_vae is not None:
        raise RuntimeError("Unsupported renderer loader")
    chunk_feed_forward(renderer[0].model, args.ff_chunk)
    offload_blocks(renderer[0].model, args.blocks, device)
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
    if (int(stream["nb_read_frames"]), stream["height"], stream["width"]) != tuple(frames.shape[-3:]) or Fraction(stream["avg_frame_rate"]) != 24:
        raise RuntimeError("Unexpected decoded video dimensions, duration or fps")
    if args.structure and (frames.shape[-3] != 158 or sorted(frames.shape[-2:]) != [768, 1344]):
        raise RuntimeError("Solar output must have 158 frames at 1344x768 or 768x1344")
    tmp.replace(args.out/"render.mp4")


class Memory(NamedTuple):
    total: float
    working: float
    rss: float
    pressure: float

    def limit(self):
        if self.total >= TOTAL_LIMIT_GIB:
            return f"total >= {TOTAL_LIMIT_GIB} GiB"
        return None


def memory(base=Path("/sys/fs/cgroup/memory")):
    stats = dict(line.split() for line in (base/"memory.stat").read_text().splitlines())
    total = int((base/"memory.usage_in_bytes").read_text()) / GIB
    rss = int(stats["total_rss"]) / GIB
    inactive = int(stats["total_inactive_file"]) / GIB
    active = int(stats.get("total_active_file", 0)) / GIB
    # The traditional working set includes hot checkpoint mappings. Estimate
    # pressure separately, never discounting tmpfs, dirty or writeback pages.
    cache = int(stats.get("total_cache", 0)) / GIB
    shmem = int(stats.get("total_shmem", 0)) / GIB
    pending = sum(int(stats.get(k, 0)) for k in ("total_dirty", "total_writeback")) / GIB
    file_estimate = max(0.0, min(active + inactive, cache - shmem) - pending)
    return Memory(total, max(0.0, total-inactive), rss, max(rss, total-file_estimate))


def supervise(args, stage):
    free = int(sp.check_output(["nvidia-smi", "-i", "0", "--query-gpu=memory.free",
                                "--format=csv,noheader,nounits"], text=True).strip())
    if free < 80000:
        raise SystemExit(f"Start refused: GPU free {free} MiB < 80000")
    mem = memory()
    if stage in ("encode", "sample") and mem.total >= 95:
        # A cold encoder/sampler reads ~60 GiB of shards. Release clean page cache
        # for idle weight trees (other Solar stage + Qwen/FLUX) while keeping the
        # raw cgroup ceiling intact.
        idle_h3 = args.h3 / ("transformer_ref" if stage == "encode" else "text_encoder")
        extra_dirs = idle_weight_dirs()
        print(
            f"Before {stage}: advising release of idle weight pages ({idle_h3.name}"
            + (f", +{len(extra_dirs)} external" if extra_dirs else "")
            + ")",
            mem,
            flush=True,
        )
        advise_cache(idle_h3)
        for d in extra_dirs:
            advise_cache(d, recursive=True)
        mem = memory()
    print(stage, "free MiB", free, "GiB", mem, flush=True)
    reason = mem.limit()
    if reason:
        raise SystemExit(f"Start refused: {reason} limit, {mem}")
    cmd = [sys.executable, "-u", str(Path(__file__).resolve()), *sys.argv[1:]]
    env = dict(os.environ, SOLAR_SPLIT_PHASE=stage, SOLAR_SPLIT_OUT=str(args.out),
               CUDA_VISIBLE_DEVICES="0", H3_REF_ROOT=str(args.h3),
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMNI_CPU_OFFLOAD="1", OMP_NUM_THREADS="4")
    start = time.monotonic()
    report = 0
    p = sp.Popen(cmd, start_new_session=not args.structure, env=env)
    try:
        while p.poll() is None:
            t = time.monotonic()-start
            mem = memory()
            if t >= report:
                print(f"{stage} {t:.0f}s RAM={mem.total:.2f} Working={mem.working:.2f} "
                      f"RSS={mem.rss:.2f} Pressure={mem.pressure:.2f}", flush=True)
                report = t+15
            reason = mem.limit() or ("timeout" if t >= 7200 else None)
            if reason:
                raise SystemExit(f"Guard stopped {stage}: {reason}, {mem}, {t=}")
            time.sleep(0.25)
    finally:
        if p.poll() is None:
            try:
                if args.structure:
                    p.kill()
                else:
                    os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()
    if p.returncode:
        raise SystemExit(f"{stage} worker exit {p.returncode}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blocks", type=int, choices=range(0, 25), default=6)
    parser.add_argument("--ff-chunk", type=int, default=1024, metavar="ROWS",
                        help="Limit packed token rows per feed-forward call (0 disables)")
    parser.add_argument("--causal", action="store_true")
    group = parser.add_mutually_exclusive_group(required=True)
    for option in ("prompt", "first", "control", "fewstep", "output-dir"):
        parser.add_argument("--" + option, type=lambda path: Path(path).resolve())
    group.add_argument("--structure", type=lambda path: Path(path).resolve())
    group.add_argument("--member", type=Path)
    group.add_argument("--decode", type=Path, help="Directory with saved latent.safetensors")
    args = parser.parse_args()
    if args.structure and not (args.prompt and args.output_dir):
        parser.error("--structure requires --prompt and --output-dir")
    if args.structure:
        args.out = args.output_dir
        args.out.mkdir(parents=True, exist_ok=True)
        args.member = args.out/"member.safetensors"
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
            {"encode": encode, "sample": sample, "decode": decode}[phase](args, device)
        finally:
            atomic_json(args.out/(phase+"-peak.json"), torch.cuda.max_memory_allocated()/2**20)
            print(phase, "peak allocated GiB", torch.cuda.max_memory_allocated()/GIB)
        return
    if args.structure:
        run_structure(args)
        print("PASS", args.out/"render.mp4")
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
