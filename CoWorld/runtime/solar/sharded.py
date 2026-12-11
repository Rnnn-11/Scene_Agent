"""Run the locked Solar algorithms with device placement controlled by Co-World."""

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from accelerate import dispatch_model, infer_auto_device_map
from safetensors import safe_open

GIB = 2**30


def memory():
    return {i: torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count())}


def import_runner(repo):
    sys.path[:0] = [str(repo / "src"), str(repo / "tools")]
    spec = importlib.util.spec_from_file_location(
        "solar_reference", repo / "scripts/render.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def configure_vae_tiles(vae):
    vae.enable_tiling(
        tile_sample_min_height=192,
        tile_sample_min_width=224,
        tile_sample_min_overlap_height=64,
        tile_sample_min_overlap_width=64,
    )


def encoder_pipelines(pre, device):
    from diffusers import ComponentsManager, ModularPipeline
    from diffusers.modular_pipelines import SequentialPipelineBlocks

    blocks = ModularPipeline.from_pretrained(pre.ROOT, local_files_only=True).blocks
    manager = ComponentsManager()

    def chain(workflow, names):
        sub = blocks.get_workflow(workflow).sub_blocks
        return SequentialPipelineBlocks.from_blocks_dict(
            {name: sub[name] for name in names},
        ).init_pipeline(pre.ROOT, components_manager=manager)

    conditioned = chain("ref2va", ("before_encode", "text_encoder", "vae_encoder"))
    conditioned.load_components(dtype=torch.bfloat16)
    loaded = {
        name: getattr(conditioned, name)
        for name in conditioned.pretrained_component_names
    }
    text = loaded["text_encoder"]
    free = memory()
    max_memory = {
        i: max(0, v - (9 if i == device.index else 4) * GIB) for i, v in free.items()
    }
    max_memory = {
        device.index: int(max_memory.pop(device.index)),
        **{i: int(v) for i, v in max_memory.items()},
    }
    max_memory["cpu"] = 88 * GIB
    placement = infer_auto_device_map(
        text, max_memory=max_memory, no_split_module_classes=text._no_split_modules
    )
    dispatch_model(text, device_map=placement, main_device=device, force_hooks=True)
    print(
        "Text encoder placement:",
        dict(Counter(map(str, placement.values()))),
        flush=True,
    )
    vae = loaded["vae"]
    configure_vae_tiles(vae)
    vae.encoder.to(device)
    vae.quant_conv.to(device)
    # Preserve normalization and the upstream 17-frame VAE operation. Save the
    # whole-video float32 normalization buffer on GPUs with other users.
    pre._encode_conditions_clipwise(max_whole_frames=17)
    from diffusers.modular_pipelines.minimax_h3 import encoders

    encode_condition = encoders.encode_vae_condition
    video_conditions = {}

    def traced_encode(vae, pixels, *args, **kwargs):
        key = None
        if pixels.shape[2] > 17 and pixels.dtype == torch.uint8:
            # The runner often uses the same structure video for both its grid
            # and the aligned control. Reuse the exact seeded VAE result.
            data = pixels.cpu().contiguous().numpy()
            key = (
                tuple(data.shape),
                hashlib.sha256(data).digest(),
                repr((args, kwargs)),
            )
            if key in video_conditions:
                print("Reused byte-identical VAE video condition", flush=True)
                return video_conditions[key]
        began = time.monotonic()
        print(f"Encoding VAE condition {list(pixels.shape)}", flush=True)
        output = encode_condition(vae, pixels, *args, **kwargs)
        if key is not None and not video_conditions:
            video_conditions[key] = output
        print(f"Encoded VAE condition in {time.monotonic() - began:.1f}s", flush=True)
        return output

    encoders.encode_vae_condition = traced_encode
    latents_only = chain("ref2va", ("before_encode", "vae_encoder"))
    text_only = chain("t2va", ("text_encoder",))
    for pipe in (latents_only, text_only):
        pipe.update_components(
            **{k: v for k, v in loaded.items() if k in pipe.pretrained_component_names}
        )
    return conditioned, latents_only, text_only


def merge_weights(model, paths, device):
    """Merge each pair in fp32 once, following the locked runner's LoRA convention."""
    modules = dict(model.named_modules())
    with (
        safe_open(paths[0], framework="pt") as fewstep,
        safe_open(paths[1], framework="pt") as control,
    ):
        adapters = [fewstep, control]
        alphas = [float((f.metadata() or {}).get("alpha", 384)) for f in adapters]
        names = sorted(
            {
                k.removesuffix(".lora_A.weight")
                for f in adapters
                for k in f.keys()
                if k.endswith(".lora_A.weight")
            }
        )
        expected = {
            name + suffix
            for name in names
            for suffix in (".lora_A.weight", ".lora_B.weight")
        }
        keys = [set(adapter.keys()) for adapter in adapters]
        if any(loaded - expected for loaded in keys):
            raise ValueError("Unexpected LoRA checkpoint format")
        with torch.no_grad():
            for name in names:
                weight = modules[name].weight
                down, up = [], []
                for f, alpha, loaded in zip(adapters, alphas, keys, strict=True):
                    key_a, key_b = name + ".lora_A.weight", name + ".lora_B.weight"
                    if key_a not in loaded and key_b not in loaded:
                        continue
                    a, b = (
                        f.get_tensor(k).to(device, torch.float32)
                        for k in (key_a, key_b)
                    )
                    down.append(a)
                    up.append(b * (alpha / a.shape[0]))
                delta = torch.cat(up, dim=1) @ torch.cat(down, dim=0)
                weight.copy_(
                    (weight.to(device, torch.float32) + delta).to(weight.dtype)
                )
    torch.cuda.empty_cache()
    return len(names)


def weight_bytes(mod):
    return sum(p.numel() * p.element_size() for p in mod.parameters())


def transformer_placement(model, device, reserve_gib):
    free = memory()
    available = {i: int(n - reserve_gib * GIB) for i, n in free.items()}
    assignment = {
        name: device.index for name, _ in model.named_parameters(recurse=False)
    }
    # Root-side embeddings, timestep and output projection share the sampler's GPU
    # for execution. Accelerate loads one of their parts on demand if needed.
    for name, group in model.named_children():
        if name == "transformer_blocks":
            continue
        size = weight_bytes(group)
        assignment[name] = (
            device.index if available[device.index] >= size or size == 0 else "cpu"
        )
        if assignment[name] != "cpu":
            available[device.index] -= size
    # Keep adjacent blocks together to avoid a PCIe transfer at every block.
    index = 0
    ordered = [device.index, *(i for i in sorted(free) if i != device.index)]
    for i, block in enumerate(model.transformer_blocks):
        size = weight_bytes(block)
        while index < len(ordered) and available[ordered[index]] < size:
            index += 1
        dest = ordered[index] if index < len(ordered) else "cpu"
        assignment[f"transformer_blocks.{i}"] = dest
        if dest != "cpu":
            available[dest] -= size
    return assignment


def model_config(h3):
    return {
        "checkpoint_path": str(h3),
        "transformer_subfolder": "transformer_ref",
        "torch_dtype": "bfloat16",
        "attention_backend": "flash",
        "local_files_only": True,
    }


def limit_feedforward_workspace(model, tokens=8192):
    # Feed-forward rows are independent. Bound the temporary SwiGLU tensors
    # without splitting or approximating the joint video/text attention.
    def chunked(forward):
        def run(hidden_states):
            if hidden_states.shape[1] <= tokens:
                return forward(hidden_states)
            result = torch.empty_like(hidden_states)
            for start in range(0, hidden_states.shape[1], tokens):
                stop = min(start + tokens, hidden_states.shape[1])
                result[:, start:stop] = forward(hidden_states[:, start:stop])
            return result

        return run

    for block in model.transformer_blocks:
        block.ff.forward = chunked(block.ff.forward)


def limit_attention_workspace(model, heads_per_group=8):
    from diffusers.models.attention_dispatch import dispatch_attention_fn
    from diffusers.models.transformers.transformer_minimax_h3 import _apply_rotary_emb
    from solarwm.backends.minimax_h3.model import H3AttentionControl

    class HeadGroups:
        def __init__(self, processor):
            self.original = processor
            self._attention_backend = processor._attention_backend
            self._parallel_config = processor._parallel_config

        def __call__(self, attn, hidden_states, rotary_emb=None, attention_mask=None):
            control = (
                attention_mask
                if isinstance(attention_mask, H3AttentionControl)
                else None
            )
            if control is not None and not (
                control.fused_prope
                or control.sequence_lengths
                or control.sgf_attention is not None
                or control.cam_viewmats is not None
            ):
                attention_mask = control.attention_mask
            if (
                attention_mask is not None
                or attn.fused_projections
                or attn.heads <= heads_per_group
            ):
                return self.original(
                    attn, hidden_states, rotary_emb, control or attention_mask
                )

            width = attn.to_q.out_features
            head_dim = width // attn.heads
            projected = None
            for start in range(0, attn.heads, heads_per_group):
                stop = min(start + heads_per_group, attn.heads)
                columns = slice(start * head_dim, stop * head_dim)

                def project(layer):
                    bias = None if layer.bias is None else layer.bias[columns]
                    values = torch.nn.functional.linear(
                        hidden_states, layer.weight[columns], bias
                    )
                    return values.unflatten(-1, (stop - start, head_dim))

                query = attn.norm_q(project(attn.to_q))
                key = attn.norm_k(project(attn.to_k))
                value = project(attn.to_v)
                if rotary_emb is not None:
                    query = _apply_rotary_emb(query, *rotary_emb)
                    key = _apply_rotary_emb(key, *rotary_emb)
                values = dispatch_attention_fn(
                    query,
                    key,
                    value,
                    attn_mask=None,
                    dropout_p=0.0,
                    is_causal=False,
                    backend=self.original._attention_backend,
                )
                if projected is None:
                    projected = query.new_empty((*hidden_states.shape[:-1], width))
                projected[..., columns] = values.flatten(2, 3).type_as(query)
            return attn.to_out[1](attn.to_out[0](projected))

    for block in model.transformer_blocks:
        block.attn.set_processor(HeadGroups(block.attn.processor))


def build_renderer(upstream, args, device):
    from solarwm.backends.minimax_h3.artifacts import load_silence_latents
    from solarwm.backends.minimax_h3.observations import (
        observation_profile_from_train_config,
    )
    from solarwm.backends.minimax_h3.optional import load_transformer
    from solarwm.backends.minimax_h3.stage0p5 import H3Stage0p5Core

    cfg = model_config(args.h3)
    loaded = load_transformer(cfg, device=torch.device("cpu"))
    model = loaded.transformer
    limit_feedforward_workspace(model)
    limit_attention_workspace(model)
    print("Transformer strict-loaded on host", flush=True)
    merged = merge_weights(model, (args.fewstep, args.control), device)
    print(f"Merged {merged} parameters", flush=True)
    if args.device == "auto":
        available = memory()
        device = torch.device(f"cuda:{max(available, key=available.get)}")
        torch.cuda.set_device(device)
    assignment = transformer_placement(model, device, args.reserve_gib)
    print(
        "Transformer placement:",
        dict(Counter(map(str, assignment.values()))),
        flush=True,
    )
    dispatch_model(
        model,
        device_map=assignment,
        main_device=device,
        force_hooks=True,
        preload_module_classes=["MiniMaxH3Attention"],
    )
    silence, _ = load_silence_latents(str(upstream.SILENCE), pixel_frames=158)
    core = H3Stage0p5Core(
        model,
        silence,
        device,
        geometry=None,
        observations=observation_profile_from_train_config({}),
        flow_map=False,
    )
    completed = 0

    def report_forward(_model, _args, _output):
        nonlocal completed
        completed += 1
        print(f"Transformer evaluation {completed}/4", flush=True)

    model.register_forward_hook(report_forward)
    return core, assignment, device


def sample_latents(core, member, name, seed):
    from solarwm.backends.minimax_h3.omni_data import H3OmniStream

    index = object.__new__(H3OmniStream)
    index.root, index.current_plan_fingerprint, index.aligned_control = (
        "/",
        "render",
        False,
    )
    batch = index.read({"id": name, "member": str(member)})
    with torch.no_grad():
        return core.generate(
            batch, noise_seed=seed, num_inference_steps=5, renoise=True
        ).cpu()


def decode_video(args, latents, device):
    from solarwm.backends.minimax_h3.inference import _mp4_bytes, decode_h3_latents
    from solarwm.backends.minimax_h3.optional import load_conditioners

    vae = load_conditioners(
        model_config(args.h3),
        device=torch.device("cpu"),
        qwen=False,
        video_vae=True,
        audio_vae=False,
        schedulers=False,
    ).video_vae
    configure_vae_tiles(vae)
    vae.post_quant_conv.to(device)
    # The large ViT decoder occupies different devices from the freed sampler.
    assignment = transformer_placement(vae.decoder, device, 3.5)
    dispatch_model(
        vae.decoder, device_map=assignment, main_device=device, force_hooks=True
    )
    print(
        "VAE decoder placement:",
        dict(Counter(map(str, assignment.values()))),
        flush=True,
    )
    decoded = decode_h3_latents(vae, latents, device=device)
    temporary = args.out.with_suffix(".tmp")
    temporary.write_bytes(_mp4_bytes(decoded[:, :, :158]))
    temporary.replace(args.out)
    return assignment


def parse():
    p = argparse.ArgumentParser()
    for key in ("repo", "h3", "structure", "prompt", "member"):
        p.add_argument(f"--{key}", type=Path, required=True)
    for key in ("out", "first", "control", "fewstep", "metrics"):
        p.add_argument(f"--{key}", type=Path)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", default=0, type=int)
    p.add_argument("--reserve-gib", default=15.0, type=float)
    p.add_argument("--expect-gpus", default=8, type=int)
    p.add_argument("--encode-only", action="store_true")
    p.add_argument("--reuse-encoding", action="store_true")
    p.add_argument("--reuse-latents", action="store_true")
    return p.parse_args()


def main():
    args = parse()
    began = time.monotonic()
    free = memory()
    if len(free) != args.expect_gpus:
        raise ValueError(
            f"Expected {args.expect_gpus} visible CUDA GPUs, found {len(free)}"
        )
    device = torch.device(
        f"cuda:{max(free, key=free.get)}" if args.device == "auto" else args.device
    )
    torch.cuda.set_device(device)
    for i in free:
        torch.cuda.reset_peak_memory_stats(i)
    print(
        "Available GPU memory (MiB):",
        {i: n // 2**20 for i, n in free.items()},
        "sampler:",
        device,
        flush=True,
    )
    upstream = import_runner(args.repo)
    if not args.reuse_encoding and not args.reuse_latents:
        os.environ["H3_REF_ROOT"] = str(args.h3)
        import omni_preencode as pre

        pre.ROOT = str(args.h3)
        encoder = pre, encoder_pipelines(pre, device)
        sample = upstream.sample_of(
            args.member.stem,
            args.prompt.read_text(),
            str(args.structure),
            str(args.first) if args.first else None,
        )
        temporary = args.member.with_suffix(".tmp")
        upstream.encode_sample(encoder, sample, str(temporary), 158)
        temporary.replace(args.member)
        del encoder
        upstream.free_cuda()
        print(f"Encoded 158 frames in {time.monotonic() - began:.1f}s", flush=True)
    if args.encode_only:
        return
    from safetensors.torch import load_file, save_file

    current = memory()
    sampler_device = (
        device
        if args.device != "auto"
        else torch.device(f"cuda:{max(current, key=current.get)}")
    )
    torch.cuda.set_device(sampler_device)
    latent_path = args.out.with_suffix(".latents.safetensors")
    if args.reuse_latents:
        latent = load_file(latent_path)["video_latents"]
        elapsed, assignment = None, {}
    else:
        core, assignment, sampler_device = build_renderer(
            upstream, args, sampler_device
        )
        started_sampling = time.monotonic()
        latent = sample_latents(core, args.member, args.out.stem, args.seed)
        elapsed = time.monotonic() - started_sampling
        save_file({"video_latents": latent.contiguous()}, latent_path)
        del core
        upstream.free_cuda()
        print(f"Sampled four steps in {elapsed:.1f}s", flush=True)
    current = memory()
    decode_device = (
        device
        if args.device != "auto"
        else torch.device(f"cuda:{max(current, key=current.get)}")
    )
    torch.cuda.set_device(decode_device)
    started_decoding = time.monotonic()
    decode_assignment = decode_video(args, latent, decode_device)
    args.metrics.write_text(
        json.dumps(
            {
                "profile": "solar-bf16-layer-dispatch",
                "vae_tile_size": [224, 192],
                "vae_tile_overlap": 64,
                "attention_heads_per_group": 8,
                "seed": args.seed,
                "steps": 4,
                "transformer_device_map": assignment,
                "visible_gpus": len(free),
                "encoder_device": str(device),
                "sampler_device": str(sampler_device),
                "decode_device": str(decode_device),
                "decoder_device_map": decode_assignment,
                "decoding_s": time.monotonic() - started_decoding,
                "peak_cuda_allocated_mib": {
                    i: torch.cuda.max_memory_allocated(i) / 2**20 for i in free
                },
                "sampling_s": elapsed,
                "wall_s": time.monotonic() - began,
            },
            indent=2,
        )
    )
    print(f"Wrote {args.out} in {time.monotonic() - began:.1f}s", flush=True)


if __name__ == "__main__":
    main()
