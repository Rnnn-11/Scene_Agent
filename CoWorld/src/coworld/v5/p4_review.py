"""Per-transaction observation, reference provenance and surgical retries."""

from pathlib import Path

from pydantic import Field

from ..contracts import Strict
from ..workspace import Failure, filehash, read, write
from .p4_judge import weights
from .p4_views import observe
from .wm0_ideation import wm0_shot_entries


class Gap(Strict):
    real_view: str
    reference: int = Field(ge=0)
    path: str
    difference: str
    change: str
    preserve: str


class Gaps(Strict):
    gaps: list[Gap] = Field(default_factory=list, max_length=6)


class Recovery(Strict):
    retain: list[str]
    reason: str


def independent(ir, changed, retain):
    paths = set(changed)
    keep = set(retain)
    if not keep or not keep < paths:
        return False
    files = {n.id: f"assets/{n.prototype_id}.py" for n in ir.nodes}
    links = [(r.subject, r.target) for r in ir.spatial_relations]
    links += [(n.id, x) for n in ir.nodes for x in (n.parent, n.support)]
    return not any(
        {files.get(a), files.get(b)} & keep
        and {files.get(a), files.get(b)} & (paths - keep)
        for a, b in links
    )


def references(packet, wm0, anchor, zones, extras, *, p5: bool = False, call=None, target: str = '', wd: Path | None = None):
    refs = []
    seen = set()

    def add(role, path, uses, forbidden=()):
        if not path:
            return
        sha = filehash(Path(path))
        if sha in seen:
            return
        seen.add(sha)
        if p5:
            from .p5_refs import spatial_permission_guards

            uses, forbidden = spatial_permission_guards(
                allowed_uses=list(uses),
                forbidden_uses=list(forbidden),
                geometric_verified=False,
            )
        refs.append(
            {
                "role": role,
                "path": str(path),
                "sha256": sha,
                "allowed_uses": list(uses),
                "forbidden_uses": list(forbidden),
            }
        )

    ref = packet.get("qwen_reference")
    if ref:
        add(
            "qwen_reference",
            ref.get("target_image"),
            ref.get("allowed_uses", []),
            ref.get("forbidden_uses", []),
        )
    for extra in extras:
        add("scheduled", extra["path"], extra["allowed_uses"], extra["forbidden_uses"])
    video = packet.get("video_reference") or {}
    if p5 and video:
        from .p5_refine import select_video_frames

        chosen = select_video_frames(
            video,
            max_select=3,
            call=call,
            target_id=target,
            allowed_paths=packet.get("allowed_paths", ()),
            issues=packet.get("diagnostic_issues", ()),
            out_dir=wd,
        )
        for frame_path in chosen:
            add("video_reference", frame_path, ["continuity", "appearance"])
    else:
        frames = video.get("keyframe_paths") or [video.get("preview_frame_png")]
        for i in sorted({0, len(frames) // 2, len(frames) - 1}):
            add("video_reference", frames[i], ["continuity", "appearance"])
    if anchor and anchor.anchor_ref and anchor.anchor_sha256:
        path = Path(anchor.anchor_ref)
        if not path.is_file() or filehash(path) != anchor.anchor_sha256:
            raise Failure("stale_revision", "style anchor changed")
        add("wm1", path, ["style only"])
    entries = sorted(
        wm0_shot_entries(wm0), key=lambda s: not zones.intersection(s["focus_zones"])
    )
    for shot in entries[:2]:
        add("wm0", shot["path"], ["concept only"])
    return refs


class EditReview:
    def __init__(self, cfg, call, brief, wm0, trace):
        self.cfg, self.call, self.brief = cfg, call, brief
        self.wm0, self.trace = wm0, trace
        self.visual_retry = False
        self.ready = False
        self.importance = None
        self.sent = []
        self.selected = []
        self.split_sources = {}
        self.rejected_candidates = {}

    def prepare(self, packet, backend, ws, wd, ir, before, stage, target, qm):
        ids = {n["id"] for n in packet["instances"]}
        if self.cfg.p4 == "D":
            packet["constraints"] = [
                r for r in packet["constraints"] if {r["subject"], r["target"]} & ids
            ]
        if getattr(self.cfg, "p7", False) and ids and len(ids) < len(ir.nodes):
            from .p7 import neighbors
            packet["neighbors"] = neighbors(ir, packet["instances"])
        if self.ready:
            return before
        self.ready = True
        priority = "balanced"
        if getattr(self.cfg, 'p6', False) and packet.get('retain_only'):
            # Exact isolated modules have no author turn. Keep full regression and blind swap checks.
            self.importance = weights(priority)
            return before
        if getattr(self.cfg, 'p8', False) and packet.get('asset_design'):
            # A measured audit already supplied a concrete defect and exact camera.
            priority = 'geometry' if any(t['placeholder'] for t in packet['asset_design']) else 'balanced'
        elif self.cfg.active_views:
            before, report = observe(
                backend,
                ws,
                wd / "diagnostic",
                ir,
                self.call,
                self.brief,
                seed=before,
                focus=ids,
                local=stage == "hero_refine",
                persistent=self.cfg.p4 == "D",
            )
            priority = report["priority"]
            packet.update(
                real_views=before.rgb_paths,
                diagnostic_issues=report["issues"],
                cameras=[c.model_dump() for c in before.cameras],
                temporal=before.temporal,
            )
        if self.cfg.graded_ab:
            self.importance = weights(priority)
            write(wd / "objectives.json", self.importance)
            packet["priorities"] = self.importance
        if qm and target in qm.entries:
            packet["instance_defects"] = {
                k: v
                for k, v in qm.entries[target].instance_evidence.items()
                if v["assessment"].get("issues") or not v["verified_views"]
            }
        if self.cfg.p4 != "D":
            # The other profiles send the original P3 packet, including all video frames.
            video = packet.get("video_reference") or {}
            image = packet.get("qwen_reference") or {}
            paths = [
                image.get("target_image"),
                video.get("preview_frame_png"),
                *(video.get("keyframe_paths") or []),
            ]
            self.selected = [
                {"sha256": filehash(path)}
                for path in dict.fromkeys(paths)
                if path and Path(path).is_file()
            ]
        else:
            self.selected = references(
                packet,
                self.wm0,
                ir.style_bible,
                {n.region for n in ir.nodes if n.id in ids},
                self.trace.get("extra_images", []),
                p5=bool(getattr(self.cfg, "p5", False)),
                call=self.call,
                target=target,
                wd=wd,
            )
            write(wd / "reference-selection.json", self.selected)
            if self.selected:
                packet["reference_selection"] = self.selected
                if self.call:
                    names = list(before.rgb_paths)[:6]
                    meta = [
                        {k: v for k, v in ref.items() if k != "path"}
                        for ref in self.selected
                    ]
                    payload = {
                        "views": names,
                        "references": meta,
                        "allowed_paths": packet["allowed_paths"],
                        "issues": packet.get("diagnostic_issues", []),
                    }
                    images = [before.rgb_paths[k] for k in names] + [
                        r["path"] for r in self.selected
                    ]

                    def check(result):
                        if any(
                            g.real_view not in names
                            or g.path not in packet["allowed_paths"]
                            or g.reference >= len(meta)
                            for g in result.gaps
                        ):
                            raise Failure("invalid_response", "ungrounded gap")
                        return result.model_dump()

                    packet["visual_gap"] = self.call(
                        "p4_visual_gap", payload, Gaps, images, check=check
                    )
                    write(wd / "visual-gap.json", packet["visual_gap"])
        return before

    def recovery(self, wd, packet, candidate, changed, reasons, verdict, ir, *, parent_ws: Path | None = None):
        decision = read(wd / "ab-decision.json")
        feedback = {
            "candidate": decision["candidate"],
            "verdict": verdict.model_dump(),
            "reasons": reasons,
            "views": read(wd / "feedback-pair.json"),
            "instruction": "Edit the current candidate. Correct measured losses while preserving gains.",
        }
        write(wd / "visual-retry.json", feedback)
        retry = dict(packet, visual_retry=feedback)
        if self.call and len(changed) > 1:
            data = dict(
                feedback,
                views=["A", "B"],
                changed=changed,
                instances=[
                    [n.id, n.prototype_id, n.region]
                    for n in ir.nodes
                    if f"assets/{n.prototype_id}.py" in changed
                ],
            )
            recovery = self.call(
                "p4_recovery",
                data,
                Recovery,
                [feedback["views"][k]["path"] for k in ("A", "B")],
            )
            write(wd / "partition.json", recovery.model_dump())
            if independent(ir, changed, recovery.retain):
                changed = recovery.retain
                retry["retain_only"] = True
        elif getattr(self.cfg, "p5", False) and self.call and len(changed) == 1 and parent_ws is not None:
            from .p5_refine import PartialHelpers, changed_top_level_helpers, independent_helpers, splice_helpers

            path = changed[0]
            p_file, c_file = Path(parent_ws) / path, Path(candidate) / path
            if p_file.is_file() and c_file.is_file():
                parent_src, cand_src = p_file.read_text(encoding="utf-8"), c_file.read_text(encoding="utf-8")
                helpers = changed_top_level_helpers(parent_src, cand_src)
                if helpers:
                    pdata = dict(
                        feedback,
                        views=["A", "B"],
                        path=path,
                        changed_helpers=sorted(helpers),
                    )
                    part = PartialHelpers.model_validate(
                        self.call(
                            "p5_partial",
                            pdata,
                            PartialHelpers,
                            [feedback["views"][k]["path"] for k in ("A", "B")],
                            once=True,
                        )
                    )
                    write(wd / "partial-helpers.json", part.model_dump())
                    if independent_helpers(parent_src, cand_src, part.retain_functions):
                        spliced = splice_helpers(parent_src, cand_src, part.retain_functions)
                        retry["retain_only"] = True
                        return retry, {path: spliced}
        return retry, {path: (candidate / path).read_text() for path in changed}


def retention(outcomes, ws):
    rows = []
    for o in outcomes:
        usage = o.get("reference_usage") or {}
        unchanged = [
            p
            for p, h in usage.get("committed", {}).items()
            if (ws / p).is_file() and filehash(ws / p) == h
        ]
        rows.append(
            {
                "target": o["target_id"],
                "selected": usage.get("selected", []),
                "sent": usage.get("sent", []),
                "changed": o["changed_files"],
                "committed": list(usage.get("committed", {})),
                "unchanged": unchanged,
            }
        )
    return rows
