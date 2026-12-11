"""Verified image attachments shared by planning, editing and replay."""

from pathlib import Path
from typing import Literal

from PIL import Image
from pydantic import Field

from .capture import media_ref
from .contracts import ArtifactRef, Strict
from .reference import verify_media
from .workspace import Failure, canonical, digest, read


class ReferenceAsset(Strict):
    asset_id: str
    role: Literal[
        "scene_view",
        "object_crop",
        "target_reference",
        "video_keyframe",
        "video_contact",
    ]
    source: str
    scene_revision: str
    source_revision: str | None
    object_ids: list[str]
    purposes: list[Literal["geometry", "appearance", "layout", "lighting", "animation"]]
    evidence_ids: list[str]
    frame_index: int | None
    bbox_px: list[int] | None
    size: tuple[int, int] = Field(min_length=2, max_length=2)
    storage: Literal["run", "attempt"] = "run"
    artifact: ArtifactRef


def collect_assets(run, capture, refs, evidence, derived):
    cap = read(capture / "manifest.json")
    assets = []

    def add(root, ref, role, source, frame, purposes, matches):
        path = verify_media(root, ref)
        with Image.open(path) as image:
            size = image.size
            image.verify()
        ids = sorted({e.object_id for e in matches}) or cap["object_ids"]
        box = next((e.bbox_px for e in matches if e.bbox_px), None)
        storage = "run" if path.is_relative_to(run.resolve()) else "attempt"
        base = run if storage == "run" else derived.parent
        artifact = {**ref, "path": str(path.relative_to(base.resolve()))}
        assets.append(
            ReferenceAsset(
                asset_id=f"{role}:{artifact['path']}",
                storage=storage,
                role=role,
                source=source,
                scene_revision=cap["revision"],
                object_ids=ids,
                purposes=purposes,
                source_revision=ref["metadata"].get(
                    "source_scene_revision",
                    cap["revision"] if source == "local-render" else None,
                ),
                evidence_ids=[e.evidence_id for e in matches],
                frame_index=frame,
                bbox_px=box,
                size=size,
                artifact=ArtifactRef.model_validate(artifact),
            )
        )

    for name, ref in sorted(cap["passes"].items()):
        if name.startswith("rgb-") and name.endswith(".png"):
            add(
                capture,
                ref,
                "scene_view",
                "local-render",
                int(Path(name).stem.split("-")[1]),
                ["geometry", "appearance", "layout", "lighting"],
                [
                    e
                    for e in evidence
                    if e.capture_frame_id == name and e.evidence_id.startswith("local-")
                ],
            )
    local_views = list(assets)
    cropped = set()
    for view in local_views:
        if (
            not view.bbox_px
            or len(view.object_ids) != 1
            or view.object_ids[0] in cropped
        ):
            continue
        path = verify_media(run, view.artifact.model_dump())
        x0, y0, x1, y1 = view.bbox_px
        margin = max(4, round(max(x1 - x0, y1 - y0) * 0.12))
        box = (
            max(0, x0 - margin),
            max(0, y0 - margin),
            min(view.size[0], x1 + margin + 1),
            min(view.size[1], y1 + margin + 1),
        )
        derived.mkdir(parents=True, exist_ok=True)
        crop_id = digest(canonical([view.artifact.sha256, box]))
        out = derived / f"object-{crop_id}.png"
        if not out.exists():
            temp = out.with_suffix(".partial.png")
            with Image.open(path) as image:
                image.crop(box).save(temp)
            temp.replace(out)
        ref = media_ref(
            derived, out, source_sha256=view.artifact.sha256, crop_px=list(box)
        )
        add(
            derived,
            ref,
            "object_crop",
            "local-render",
            view.frame_index,
            ["appearance"],
            [
                e
                for e in evidence
                if e.evidence_id in view.evidence_ids and e.intent == "appearance"
            ],
        )
        cropped.add(view.object_ids[0])
    for result in refs:
        if result["status"] != "succeeded":
            continue
        frames = any(
            a["mime"] == "image/png"
            and a["metadata"].get("reference_frame") is not None
            and not a["metadata"].get("invalid_as_evidence")
            for a in result["artifacts"]
        )
        for ref in result["artifacts"]:
            meta = ref["metadata"]
            if ref["mime"] != "image/png" or meta.get("invalid_as_evidence"):
                continue
            frame = meta.get("reference_frame")
            video = result.get("mode") == "video"
            if video and frames and frame is None:
                continue
            role = (
                ("video_contact" if frame is None else "video_keyframe")
                if video
                else "target_reference"
            )
            add(
                run,
                ref,
                role,
                result.get("actual_profile") or result.get("mode", "reference"),
                frame,
                ["appearance", "animation"] if video else ["appearance"],
                [e for e in evidence if e.evidence_id == "ref-" + ref["sha256"][:16]],
            )
    return assets


def attachments(run, assets, plan=None, *, attempt=None):
    if plan is not None:
        targets = {edit.object_id for edit in plan.edits}
        refs = {key for edit in plan.edits for key in edit.evidence_ids}
        assets = [
            asset
            for asset in assets
            if targets.intersection(asset.object_ids)
            and (
                asset.role in ("scene_view", "object_crop")
                or refs.intersection(asset.evidence_ids)
            )
        ]
    return [
        verify_media(
            run if asset.storage == "run" else attempt, asset.artifact.model_dump()
        )
        for asset in assets
    ], [
        asset.model_dump(
            mode="json", exclude={"storage"} if asset.storage == "run" else None
        )
        for asset in assets
    ]


def check_inputs(path, inputs):
    if path.exists() and read(path) != inputs:
        raise Failure(
            "stale_revision", "reference attachments changed for this attempt"
        )
