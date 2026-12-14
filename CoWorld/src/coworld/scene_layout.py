"""Pre-build layout guides and optional concept media without a scene snapshot."""

import subprocess
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

from PIL import Image, ImageDraw
from pydantic import Field

from .adapters.flux import LocalFlux
from .adapters.codex import CodexAgent
from .adapters.qwen_image import LocalQwenImageEdit
from .adapters.wan import WanText2Video, WanVace
from .capture import video_probe
from .contracts import Strict
from .ledger import Ledger
from .reference import sample_video
from .scene_records import LayoutProposal, artifact, handoff, verify_artifact
from .workspace import Failure, canonical, digest, filehash, read, write


def _draw(plan, width, height):
    """Map the three-axis regional extents into a scaled plan view."""
    regions = plan.regions
    left = min(r.center[0] - r.extents[0] / 2 for r in regions)
    right = max(r.center[0] + r.extents[0] / 2 for r in regions)
    near = min(r.center[2] - r.extents[2] / 2 for r in regions)
    far = max(r.center[2] + r.extents[2] / 2 for r in regions)
    scale = 0.84 * min(width / (right - left), height / (far - near))
    xoff = (width - scale * (right - left)) / 2
    zoff = (height - scale * (far - near)) / 2
    image = Image.new("RGB", (width, height), "#293440")
    draw = ImageDraw.Draw(image)
    colour = ("#688078", "#928567", "#7c839b", "#a68577", "#708897")
    for i, r in enumerate(sorted(regions, key=lambda r: (r.center[1], r.id))):
        x, y, z = r.center
        w, _, d = r.extents
        a = xoff + (x - w / 2 - left) * scale
        b = zoff + (z - d / 2 - near) * scale
        draw.rectangle(
            (a, b, a + w * scale, b + d * scale),
            fill=colour[i % len(colour)],
            outline="#e6e4d8",
            width=2,
        )
        draw.text((a + 6, b + 6), f"{r.zone}  {y:g} m", fill="#101922")
    return image


def _guide_video(still, video, profile):
    width, height, fps, frames = (
        profile[k] for k in ("width", "height", "fps", "frames")
    )
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-loop",
            "1",
            "-framerate",
            str(fps),
            "-i",
            str(still),
            "-vf",
            f"scale={width}:{height},format=yuv420p",
            "-frames:v",
            str(frames),
            "-c:v",
            "libx264",
            "-threads",
            "2",
            str(video),
        ],
        check=True,
        timeout=90,
    )
    video_probe(video, profile)


def _proposal(root, path, source, status, plan, outputs=(), uses=(), **metadata):
    result = LayoutProposal(
        source=source,
        status=status,
        artifacts=[artifact(root, p) for p in outputs],
        intended_uses=list(uses),
        unverified_relations=plan.spatial_relations,
        source_snapshot=None,
        metadata=metadata,
    )
    write(path, result.model_dump())
    return result


def propose_layouts(root, plan, prompt, cfg):
    """Keep schematic and model concept outputs distinct from measured geometry."""
    base = root / "layout-proposals"
    base.mkdir(parents=True, exist_ok=True)
    still = base / "plan-view.png"
    program = base / "program.json"
    if not program.exists():
        _draw(plan, 832, 480).save(still)
        _proposal(
            root,
            program,
            "program",
            "succeeded",
            plan,
            [still],
            ["inspect proposed adjacency and height labels"],
            representation="2D plan from planner assumptions; overlaps and routes unmeasured",
        )
    image_sources = [still]
    records = [program]
    budget = cfg["budgets"]
    selected = cfg.get("layout_proposals", [])
    if set(selected) - {"image", "video"} or len(selected) != len(set(selected)):
        raise Failure("invalid_proposal_config", str(selected))
    gpu_reserved = sum(
        cfg[
            "qwen_image"
            if (m == "image" and cfg.get("image", {}).get("backend") == "qwen_image_edit")
            else ("flux" if m == "image" else "wan")
        ]["timeout_s"]
        for m in selected
    )
    for mode in selected:
        folder = base / mode
        path = folder / "proposal.json"
        source = "image" if mode == "image" else "world_model"
        if not path.exists():
            folder.mkdir(exist_ok=True)
            if gpu_reserved > budget["gpu_seconds"]:
                _proposal(
                    root,
                    path,
                    source,
                    "unavailable",
                    plan,
                    error="GPU time reservation exceeds configured budget",
                )
            else:
                _call(root, folder, path, mode, source, cfg, plan, prompt, still)
        result = LayoutProposal.model_validate(read(path))
        media = [verify_artifact(root, ref) for ref in result.artifacts]
        if result.status == "succeeded":
            image_sources.extend(p for p in media if p.suffix == ".png")
        records.append(path)
    plan_ref = artifact(root, root / "scene-plan.json")
    for path in records:
        result = LayoutProposal.model_validate(read(path))
        for ref in result.artifacts:
            verify_artifact(root, ref)
        handoff(
            root,
            f"layout-before-build-{path.stem if path == program else path.parent.name}",
            result,
            [plan_ref],
        )
    if cfg.get("review_layout_media") and len(image_sources) > 1:
        review_path, admitted = _admit_media(root, plan, prompt, image_sources[1:], cfg)
        return [*records, review_path], [still, *admitted]
    return records, image_sources


class MediaDecision(Strict):
    index: int = Field(ge=1)
    admit: bool
    cue: str = Field(min_length=1)


class MediaReview(Strict):
    decisions: list[MediaDecision]


def _admit_media(root, plan, prompt, paths, cfg):
    from .world.media import Admission
    schema = Admission if cfg.get('world3') else MediaReview
    with tempfile.TemporaryDirectory() as temp:
        reply = CodexAgent({**cfg, "codex": cfg.get("independent_judge", cfg["codex"])}, True).invoke(
            "world_media" if cfg.get("world3") else "layout_admission", Path(temp), root / "calls/layout-admission",
            {"prompt": prompt, "regions": [r.model_dump() for r in plan.regions],
             "image_roles": [p.parent.name for p in paths]},
            images=paths, schema=schema.model_json_schema(),
        )
    decisions = schema.model_validate(reply).decisions
    if cfg.get('world3'):
        for item in decisions:
            if (not set(item.targets) <= {r.id for r in plan.regions}
                    or item.admit != bool(item.roles)):
                raise Failure('invalid_media_review', 'contradictory admission or unknown target')
    if sorted(item.index for item in decisions) != list(range(1, len(paths) + 1)):
        raise Failure("invalid_media_review", "Expected exactly one decision per numbered image")
    path = root / "layout-proposals/admission.json"
    write(path, {"decisions": [{**item.model_dump(), "image": artifact(root, paths[item.index - 1]).model_dump()}
                               for item in decisions]})
    return path, [paths[item.index - 1] for item in decisions if item.admit]


def _call(root, folder, path, mode, source, cfg, plan, prompt, still):
    is_qwen_img = mode == "image" and cfg.get("image", {}).get("backend") == "qwen_image_edit"
    is_t2v = mode == "video" and cfg.get("video", {}).get("backend") == "wan_t2v"
    if is_t2v:
        instruction = (
            "Cinematic continuous establishing shot visualizing the scene brief below with "
            "coherent architecture, lighting, materials, and atmosphere. Brief: " + prompt
        )
    else:
        instruction = (
            "Develop a coherent concept for the scene brief below. Use the supplied schematic to guide "
            "the relationships between zones. Visualize appearance and composition while keeping their "
            "purpose legible. Brief: " + prompt
        )
    start = time.monotonic()
    ledger = Ledger(root / "ledger.sqlite")
    profile = cfg["qwen_image" if is_qwen_img else ("flux" if mode == "image" else "wan")]
    key = None
    reserved = False
    try:
        adapter = (
            LocalQwenImageEdit(profile)
            if is_qwen_img
            else (
                LocalFlux(profile)
                if mode == "image"
                else (WanText2Video(cfg) if is_t2v else WanVace(cfg))
            )
        )
        provenance = adapter.preflight()
        key = digest(
            canonical(
                ["prelayout", mode, instruction, filehash(still), profile, provenance]
            )
        )
        prior = ledger.reserve(key, mode, 0, cfg["budgets"])
        if prior:
            result = LayoutProposal.model_validate(prior)
            for ref in result.artifacts:
                verify_artifact(root, ref)
            write(path, prior)
            return
        reserved = True
        output = folder / ("concept.png" if mode == "image" else "concept.mp4")
        if mode == "image":
            receipt = adapter.generate(
                SimpleNamespace(prompt=instruction, seed=0), still, output, key
            )
            with Image.open(output) as frame:
                frame.verify()
            media = [output]
        elif is_t2v:
            receipt = adapter.generate(
                None, instruction, output, None, 0, profile["frames"]
            )
            video_probe(output, profile)
            media = [output, *sample_video(output, folder, profile["frames"])]
        else:
            guide = folder / "schematic.mp4"
            _guide_video(still, guide, profile)
            receipt = adapter.generate(
                guide, instruction, output, None, 0, profile["frames"]
            )
            video_probe(output, profile)
            media = [output, *sample_video(output, folder, profile["frames"])]
        result = _proposal(
            root,
            path,
            source,
            "succeeded",
            plan,
            media,
            ["appearance and composition reference for the builder"],
            provider=provenance,
            provider_receipt=receipt,
            elapsed_s=time.monotonic() - start,
            input_sha256=filehash(still),
            geometry_verified=False,
        )
        ledger.settle(key, "succeeded", result.model_dump(), 0)
    except (Failure, OSError, ValueError, subprocess.SubprocessError) as error:
        code = getattr(error, "code", None)
        if code in {"reconcile_required", "corrupt_artifact", "ledger_conflict"}:
            raise
        result = _proposal(
            root,
            path,
            source,
            "failed" if reserved else "unavailable",
            plan,
            elapsed_s=time.monotonic() - start,
            error=str(error),
        )
        if reserved:
            ledger.settle(key, "failed", result.model_dump(), 0)
