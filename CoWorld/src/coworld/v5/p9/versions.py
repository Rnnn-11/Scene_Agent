"""Immutable sand-boxed Blender revisions. Never publish a failed build."""

from pathlib import Path

from pydantic import Field

from ...backends import CaptureBundle
from ...contracts import Strict
from ...workspace import Failure, canonical, digest, filehash, write
from ...world.ir import WorldIR
from ...world.lookdev import LookdevSnapshot
from ..p4_views import checked
from .holons import Offset, translate, verify


class Edit(Strict):
    rationale: str = Field(min_length=1)
    sources: dict[str, str] = Field(default_factory=dict)
    translations: dict[str, Offset] = Field(default_factory=dict)
    lookdev: LookdevSnapshot | None = None
    materials: dict | None = None
    camera_graph: list[dict] | None = None
    motion_graph: list[dict] | None = None
    outdoor_horizon: bool | None = None


def apply(ir, sources, patch, plan):
    if set(patch.sources) - sources.keys():
        raise ValueError("unknown asset module")
    for pid, src in patch.sources.items():
        try:
            compile(src, pid, "exec")
        except (ValueError, SyntaxError) as exc:
            raise ValueError(f"{pid}: {exc}") from exc
    revised = ir.model_copy(deep=True)
    translate(revised, patch.translations)
    if patch.lookdev:
        revised.environment["lookdev"] = patch.lookdev.model_dump()
    if patch.outdoor_horizon is not None:
        revised.environment["p9_outdoor_horizon"] = patch.outdoor_horizon
    for name in ("materials", "camera_graph", "motion_graph"):
        value = getattr(patch, name)
        if value is not None:
            if name != "materials" and getattr(ir, name) and not value:
                raise ValueError("cannot remove all tracks")
            setattr(revised, name, value)
    if len(revised.camera_graph) < len(ir.camera_graph) or not {
        t["node_id"] for t in ir.motion_graph
    }.issubset(t.get("node_id") for t in revised.motion_graph):
        raise ValueError("preserve authored camera and motion tracks")
    revised = WorldIR.model_validate(revised.model_dump())
    verify(revised, plan)
    return revised, {**sources, **patch.sources}


def artifacts(paths):
    return {str(p): filehash(Path(p)) for p in paths}


def validate(data):
    for path, sha in data["hashes"].items():
        if not Path(path).is_file() or filehash(Path(path)) != sha:
            raise Failure("stale_revision", f"missing or changed P9 evidence {path}")
    return data


DRAFT_MAX_SIZE = (512, 288)
DRAFT_MAX_SAMPLES = 4


class Versions:
    def __init__(self, run, backend, plan, receipt, cfg):
        self.root = run / "p9"
        self.backend, self.plan, self.receipt, self.cfg = backend, plan, receipt, cfg
        self.revisions = {}
        self.measurements = {}

    def build(self, ir, sources):
        from ..pipeline import workspace_hash

        verify(ir, self.plan)
        if set(sources) != set(ir.prototype_map()):
            raise Failure("missing_source", "leaf source set inconsistent")
        key = digest(canonical([ir.model_dump(), sources]))
        path = self.root / "versions" / key
        ws = path / "scene"

        def generate():
            self.backend.assemble(ir, self.plan, ws, custom_sources=sources)
            gate = self.backend.validate_gates(ws, path / "gates", ir=ir)
            result = {
                "passed": gate.passed,
                "errors": gate.errors,
                "conflicts": gate.l4_mesh_check.get("conflicts", [])[:24],
            }
            if gate.passed:
                result["workspace"] = workspace_hash(ws)
                measured = gate.checks["blender_reopen_and_bvh"]
                result["measurements"] = {
                    "revision": key,
                    "verified_nodes": measured["verified_nodes"],
                    "frame_one": measured["samples"][0],
                    "frames": [s["frame"] for s in measured["samples"]],
                }
            write(path / "revision.json", dict(revision=key, **result))
            return result

        result = self.receipt(f"p9-build-{key}", generate)
        if not result["passed"]:
            raise Failure("geometry_failed", str(result)[:4000])
        if workspace_hash(ws) != result["workspace"]:
            raise Failure("stale_revision", f"P9 workspace changed {key}")
        self.measurements[key] = result["measurements"]
        self.revisions[key] = ir, sources, ws
        return key

    def capture(
        self,
        key,
        cameras,
        *,
        custom=False,
        tier="full",
        width=None,
        height=None,
        samples=None,
        denoise=True,
    ):
        ir, _, ws = self.revisions[key]
        cfg_w, cfg_h = int(self.cfg.blender_capture_size[0]), int(self.cfg.blender_capture_size[1])
        cfg_samples = int(self.cfg.blender_capture_samples)
        if tier == "draft":
            eff_width = int(width if width is not None else min(cfg_w, DRAFT_MAX_SIZE[0]))
            eff_height = int(height if height is not None else min(cfg_h, DRAFT_MAX_SIZE[1]))
            eff_samples = int(samples if samples is not None else min(cfg_samples, DRAFT_MAX_SAMPLES))
        else:
            eff_width = int(width if width is not None else cfg_w)
            eff_height = int(height if height is not None else cfg_h)
            eff_samples = int(samples if samples is not None else cfg_samples)
        cid = digest(
            canonical(
                [
                    key,
                    custom,
                    eff_width,
                    eff_height,
                    eff_samples,
                    bool(denoise),
                    [c.model_dump() for c in cameras],
                ]
            )
        )
        path = self.root / "views" / cid

        def generate():
            cams = [c.model_copy(deep=True) for c in cameras]
            if custom:
                cams = [
                    c
                    for c, _ in checked(
                        self.backend, ws, path / "check", ir, [(c, None) for c in cams]
                    )
                ]
            if not cams:
                return {"bundle": None, "hashes": {}}
            cap = self.backend.capture_views_and_masks(
                ws,
                path,
                ir=ir,
                cameras=cams,
                width=eff_width,
                height=eff_height,
                interior=ir.interior,
                samples=eff_samples,
                denoise=bool(denoise),
            )
            return {
                "bundle": cap.model_dump(),
                "hashes": artifacts(
                    [*cap.rgb_paths.values(), *cap.mask_paths.values()]
                ),
            }

        data = validate(self.receipt(f"p9-view-{cid}", generate))
        return CaptureBundle.model_validate(data["bundle"]) if data["bundle"] else None
