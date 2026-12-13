import runpy
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from PIL import Image, ImageEnhance

from .adapters.codex import CodexAgent
from .adapters.flux import LocalFlux
from .adapters.image_api import ImageAPI
from .adapters.qwen_image import LocalQwenImageEdit
from .adapters.solar import Solar
from .adapters.wan import WanText2Video, WanVace
from .capture import media_ref, video_probe
from .contracts import ReferenceResult
from .evidence import anchor_alignment, contact_sheet
from .ledger import Ledger
from .query import request_key, validate_decision
from .workspace import Failure, contained, filehash, read, write


def verify_media(root, ref):
    file = contained(root, ref["path"])
    if file.stat().st_size != ref["bytes"] or filehash(file) != ref["sha256"]:
        raise Failure("corrupt_artifact", ref["path"])
    return file


def sample_video(clip, folder, frames):
    samples = []
    for i in (0, frames // 2, frames - 1):
        frame = folder / f"sample-{i:03}.png"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-i",
                str(clip),
                "-vf",
                f"select=eq(n\\,{i})",
                "-frames:v",
                "1",
                "-threads",
                "1",
                str(frame),
            ],
            check=True,
            timeout=70,
        )
        samples.append(frame)
    contact_sheet(samples, folder / "contact.png")
    return samples


def video_adapter(cfg, backend="live-stack"):
    if backend == "live-stack" and cfg.get("video", {}).get("backend") == "wan_t2v":
        return WanText2Video(cfg), "wan"
    if backend == "live-stack" and cfg.get("video", {}).get("backend") == "wan":
        return WanVace(cfg), "wan"
    return Solar(cfg), "solar_profile"


def generate(run, decision, arm, capdir, out, cfg, backend, live=False):
    cap = read(capdir / "manifest.json")
    if cap["revision"] != read(run / "head.json")["revision"]:
        raise Failure("stale_revision", cap["revision"])
    validate_decision(decision, arm, cap)
    out.mkdir(parents=True, exist_ok=True)
    write(out / "decision.json", decision.model_dump())
    ledger = Ledger(run / "ledger.sqlite")
    results = []
    if backend != "fixture" and not live:
        raise Failure("live_required", backend)
    for q in decision.requests:
        for mode in sorted(q.outputs):
            is_image = mode == "image"
            local_flux = is_image and (
                backend == "flux"
                or (backend == "live-stack" and cfg["image"].get("backend") == "flux")
            )
            local_qwen_image = is_image and (
                backend == "live-stack"
                and cfg["image"].get("backend") == "qwen_image_edit"
            )
            no_provider_charge = (
                backend == "fixture" or local_flux or local_qwen_image or not is_image
            )
            video, video_config = video_adapter(cfg, backend)
            adapter = (
                LocalQwenImageEdit(cfg["qwen_image"])
                if local_qwen_image
                else (
                    LocalFlux(cfg["flux"])
                    if local_flux
                    else (ImageAPI(cfg["image"]) if is_image else video)
                )
            )
            profile = (
                "fixture-" + mode
                if backend == "fixture"
                else (
                    "qwen-image-edit-local"
                    if local_qwen_image
                    else (
                        "flux-klein-local"
                        if local_flux
                        else cfg["image"]["profile"]
                        if is_image
                        else adapter.profile_name
                    )
                )
            )
            ref = cap["passes"][q.views[0] if is_image else "structure.mp4"]
            frame = verify_media(capdir, ref)
            hashes = [ref["sha256"]]
            stamp = time.monotonic()
            base = dict(
                query_id=q.query_id,
                mode=mode,
                status="failed",
                requested_profile=profile,
                actual_profile=None,
                model_revision=None,
                seed_used=None,
                input_sha256=hashes,
                artifacts=[],
                timings={},
                usage={},
                error=None,
            )
            reserved = False
            first = None
            image_child = next(
                (
                    r
                    for r in reversed(results)
                    if r["query_id"] == q.query_id and r["mode"] == "image"
                ),
                None,
            )
            policy = cfg.get("joint_first_frame", "if_aligned")
            if not is_image and image_child and policy != "omit":
                candidates = [
                    a
                    for a in image_child["artifacts"]
                    if a.get("metadata", {}).get("first_frame_eligible")
                ]
                if candidates:
                    first = verify_media(run, candidates[0])
                    hashes.append(candidates[0]["sha256"])
            try:
                if (
                    not is_image
                    and image_child
                    and first is None
                    and policy == "required"
                ):
                    raise Failure(
                        "dependency_failed",
                        "joint image did not pass frame-0 alignment",
                    )

                versions = {
                    "profile": profile,
                    "config": cfg[
                        "flux" if local_flux else "image" if is_image else video_config
                    ],
                }
                if backend != "fixture":
                    dep = adapter.preflight()
                    if dep is not None:
                        versions["weights"] = dep
                    required_gpu = (
                        cfg["flux"]["timeout_s"]
                        if local_flux
                        else 0
                        if is_image
                        else cfg[video_config]["timeout_s"]
                    )
                    if cfg["budgets"]["gpu_seconds"] < required_gpu:
                        raise Failure("budget_exceeded", "insufficient GPU reservation")
                key = request_key(q, mode, versions, hashes)
                dest = run / "references" / key
                receipt = dest / "result.json"
                cost = 0 if no_provider_charge else cfg["image"]["reserve_usd"]
                ledger.recover(key, receipt, run)
                cached = ledger.reserve(key, mode, cost, cfg["budgets"])
                if cached:
                    for a in cached["artifacts"]:
                        verify_media(run, a)
                    results.append(cached)
                    continue
                reserved = True
                dest.mkdir(parents=True, exist_ok=True)
                file = dest / ("reference.png" if is_image else "reference.mp4")
                if backend == "fixture":
                    if is_image:
                        with Image.open(frame) as im:
                            ImageEnhance.Color(im.convert("RGB")).enhance(1.18).save(
                                file
                            )
                    else:
                        shutil.copy2(frame, file)
                    meta = dict(
                        seed_used=None,
                        model_revision="fixture-v1",
                        elapsed_s=time.monotonic() - stamp,
                        first_frame_eligible=False,
                    )
                elif is_image:
                    meta = adapter.generate(q, frame, file, key)
                elif video_config == "wan":
                    meta = adapter.generate(
                        frame,
                        q.prompt,
                        file,
                        first,
                        q.seed or 0,
                        read(capdir / "plan.json")["frames"],
                    )
                else:
                    with tempfile.TemporaryDirectory() as tmp:
                        caption = CodexAgent(cfg, live).invoke(
                            "caption",
                            Path(tmp),
                            dest / "caption",
                            q.model_dump(),
                            images=[capdir / "first.png"],
                            schema={
                                "type": "object",
                                "additionalProperties": False,
                                "properties": {
                                    k: {"type": "string"}
                                    for k in (
                                        "summary",
                                        "detailed_description",
                                        "overall_soundscape",
                                        "non_diegetic_music",
                                    )
                                },
                                "required": [
                                    "summary",
                                    "detailed_description",
                                    "overall_soundscape",
                                    "non_diegetic_music",
                                ],
                            },
                        )
                    assembler = runpy.run_path(
                        str(adapter.repo / "skills/solarrenderer-caption/conditions.py")
                    )["assemble"]
                    prompt = dest / "prompt.txt"
                    prompt.write_text(
                        assembler(caption, inputs="full" if first else "structure")
                    )
                    meta = adapter.generate(
                        frame, prompt, file, first=first, seed=q.seed or 0
                    )
                registry = read(capdir / "registry.json")
                obj = next(
                    o for o in registry["registry"] if o["object_id"] == q.object_ids[0]
                )
                alignment = (
                    anchor_alignment(
                        file, capdir / "instance-000.png", obj["instance_id"]
                    )
                    if is_image
                    else None
                )
                permitted_first = bool(
                    is_image
                    and alignment["eligible"]
                    and frame.name in ("rgb-000.png", "first.png")
                )
                artifacts = [
                    media_ref(
                        run,
                        file,
                        geometry_eligible=False,
                        source_scene_revision=q.scene_revision,
                        first_frame_eligible=permitted_first,
                        alignment=alignment,
                    )
                ]
                if is_image:
                    meta["first_frame_eligible"] = permitted_first
                if not is_image:
                    vp = cfg[video_config].copy()
                    spec = read(capdir / "plan.json")
                    if backend == "fixture":
                        vp.update(spec)
                    meta["ffprobe"] = video_probe(file, vp)
                    samples = sample_video(file, dest, vp["frames"])
                    output_indices = (0, vp["frames"] // 2, vp["frames"] - 1)
                    scene_indices = meta.get(
                        "source_frame_indices", list(range(vp["frames"]))
                    )
                    checks = []
                    for sample, frame_index in zip(
                        samples, output_indices, strict=True
                    ):
                        labels = (
                            capdir / f"instance-{scene_indices[frame_index]:03d}.png"
                        )
                        if video_config == "wan":
                            resized = dest / f"anchor-{frame_index:03d}.png"
                            with Image.open(labels) as image:
                                image.resize(
                                    (vp["width"], vp["height"]),
                                    Image.Resampling.NEAREST,
                                ).save(resized)
                            labels = resized
                        checks.append(
                            anchor_alignment(sample, labels, obj["instance_id"])
                        )
                    valid = all(c["eligible"] for c in checks)
                    artifacts.append(
                        media_ref(
                            run,
                            dest / "contact.png",
                            invalid_as_evidence=not valid,
                            source_scene_revision=q.scene_revision,
                        )
                    )
                    artifacts.extend(
                        media_ref(
                            run,
                            sample,
                            reference_frame=frame_index,
                            source_frame=scene_indices[frame_index],
                            source_scene_revision=q.scene_revision,
                            geometry_eligible=False,
                            invalid_as_evidence=not valid,
                        )
                        for sample, frame_index in zip(
                            samples,
                            (0, vp["frames"] // 2, vp["frames"] - 1),
                            strict=True,
                        )
                    )
                    meta["used_first_frame"] = bool(first) and backend != "fixture"
                    meta["first_frame_input_sha256"] = (
                        filehash(first) if first else None
                    )
                    meta["alignment_review"] = {
                        "anchors": checks,
                        "invalid_as_evidence": not valid,
                    }
                base.update(
                    status="succeeded",
                    actual_profile=profile,
                    model_revision=meta["model_revision"],
                    seed_used=meta["seed_used"],
                    artifacts=artifacts,
                    usage={
                        **meta,
                        "reserved_usd": cost,
                        "charged_usd": 0 if no_provider_charge else None,
                    },
                )
                base["timings"] = {"wall_s": time.monotonic() - stamp}
                base = ReferenceResult(**base).model_dump()
                write(receipt, base)
                ledger.settle(key, "succeeded", base, base["usage"]["charged_usd"])
            except (Failure, subprocess.SubprocessError, OSError, ValueError) as e:
                code = e.code if isinstance(e, Failure) else "tool_error"
                base.update(
                    status="unavailable"
                    if code in ("blocked_live", "budget_exceeded", "reconcile_required")
                    else "failed",
                    error=f"{code}: {e}",
                    timings={"wall_s": time.monotonic() - stamp},
                )
                if reserved:
                    ledger.settle(
                        key,
                        "uncertain"
                        if code in ("uncertain_charge", "bad_media", "tool_error")
                        else "failed",
                        base,
                        0
                        if code in ("provider_rejected", "rate_limited")
                        or no_provider_charge
                        else None,
                    )
            results.append(base)
    good = sum(r["status"] == "succeeded" for r in results)
    aggregate = (
        "succeeded"
        if good == len(results)
        else "partial"
        if good
        else "unavailable"
        if all(r["status"] == "unavailable" for r in results)
        else "failed"
    )
    result = dict(
        mode=decision.decision,
        status=aggregate,
        children=results,
        backend=backend,
        first_frame_policy=cfg.get("joint_first_frame", "if_aligned"),
    )
    write(out / "result.json", result)
    return result
