from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

Mode = Literal["image", "video"]
Goal = Literal["appearance", "geometry"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    schema_version: Literal[1] = 1


class Provenance(Strict):
    repo: str
    commit: str
    path: str
    blob_sha: str


class CaseSpec(Strict):
    case_id: str
    provenance: Provenance
    track: Literal["scene"]
    language: Literal["scene_threejs"]
    tier: str
    category: str
    prompt: str
    must_have: list[str]
    dimensions_m: dict[str, float]
    constraints: dict[str, Any]
    content_sha256: str


class SceneSnapshot(Strict):
    case_id: str
    revision: str
    parent_revision: str | None
    workspace_ref: str
    tree_sha256: str
    spec_sha256: str
    plan_sha256: str
    registry_ref: str


class CameraSpec(Strict):
    camera_id: str
    world_from_camera: list[float] = Field(min_length=16, max_length=16)
    projection_matrix: list[float] = Field(min_length=16, max_length=16)
    near: float = Field(gt=0)
    far: float
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    t_sec: float = Field(ge=0)


class ArtifactRef(Strict):
    path: str
    sha256: str = Field(pattern="^[a-f0-9]{64}$")
    bytes: int = Field(ge=0)
    mime: str
    metadata: dict[str, Any]


class CaptureManifest(Strict):
    revision: str
    region_id: str
    object_ids: list[str]
    capture_id: str
    passes: dict[str, ArtifactRef]
    frame_plan_sha256: str
    frames_ref: str
    registry_ref: str
    fps: int
    coverage: list[dict]
    depth: dict
    tool_versions: dict


class ReferenceQuery(Strict):
    query_id: str
    scene_revision: str
    region_id: str
    region_sha256: str
    object_ids: list[str] = Field(min_length=1)
    goals: list[Goal] = Field(min_length=1)
    outputs: list[Mode] = Field(min_length=1)
    capture_ref: str
    views: list[str] = Field(min_length=1)
    trajectory_id: str | None
    prompt: str
    seed: int | None
    budget: dict[str, float]
    constraints: dict


class QueryDecision(Strict):
    decision: Literal["skip", "image", "video", "both"]
    reason: str = Field(min_length=1)
    alternatives_considered: list[str]
    requests: list[ReferenceQuery]

    @model_validator(mode="after")
    def consistent(self):
        actual = [m for q in self.requests for m in q.outputs]
        expect = {
            "skip": [],
            "image": ["image"],
            "video": ["video"],
            "both": ["image", "video"],
        }[self.decision]
        if sorted(actual) != expect:
            raise ValueError("mode and child requests disagree")
        return self


class ReferenceResult(Strict):
    query_id: str
    mode: Literal["image", "video", "both", "skip"]
    status: Literal["succeeded", "partial", "unavailable", "failed"]
    requested_profile: str
    actual_profile: str | None
    model_revision: str | None
    seed_used: int | None
    input_sha256: list[str]
    artifacts: list[ArtifactRef]
    timings: dict[str, float]
    usage: dict
    error: str | None


class VisualEvidence(Strict):
    evidence_id: str
    ref_sha256: str | None
    capture_frame_id: str
    bbox_px: list[int] | None
    object_id: str
    observation: str
    confidence: float = Field(ge=0, le=1)
    intent: Goal


class PlacementSite(Strict):
    object_id: str
    path: str
    template: str
    max_distance_m: float = Field(gt=0)


class PatchPermission(Strict):
    region_id: str
    sites: list[PlacementSite] = Field(min_length=1)


class Edit(Strict):
    object_id: str
    intent: Literal["geometry", "appearance", "layout"]
    expected_change: str
    evidence_ids: list[str] = Field(min_length=1)
    allowed_paths: list[str] = Field(min_length=1)
    geometry_check: str | None
    translation_xz_m: list[float] | None = Field(
        default=None, min_length=2, max_length=2, exclude_if=lambda value: value is None
    )


class PatchPlan(Strict):
    base_revision: str
    edits: list[Edit]
    protected_ids: list[str]
    stop_reason: str | None
    permission: PatchPermission | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class ValidationReport(Strict):
    base_revision: str
    candidate_revision: str | None
    verdict: Literal["accept", "reject", "pending"]
    findings: list[str]
    diff_ref: str
    gate_ref: str | None
    render_refs: list[str]
    measurements: dict
    score_ref: str | None


class RunManifest(Strict):
    run_id: str
    case_id: str
    current_revision: str
    base_revision: str
    arm: str | None
    backend: str
    resources: dict
    locks: dict
    seed_block: int
    limits: dict
    expenses: dict
    status: str
    stop_reason: str | None
