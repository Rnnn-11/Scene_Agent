"""Map the upstream scene judge's observations to a measured scene revision."""

from typing import Literal

from .contracts import Strict
from .workspace import canonical, digest, filehash, read

Category = Literal[
    "geometry",
    "appearance",
    "layout",
    "lighting",
    "composition",
    "animation",
    "consistency",
    "unknown",
]
CATEGORIES = {
    "geometry": "geometry",
    "material": "appearance",
    "texture": "appearance",
    "layout": "layout",
    "placement": "layout",
    "scale": "layout",
    "lighting": "lighting",
    "shadow": "lighting",
    "composition": "composition",
    "camera": "composition",
    "animation": "animation",
    "motion": "animation",
    "consistency": "consistency",
    "style": "consistency",
}


class Defect(Strict):
    defect_id: str
    category: Category
    severity: Literal["critical", "major", "minor", "unknown"]
    scope: Literal["object", "region", "global", "unknown"]
    affected_objects: list[str]
    affected_region: str | None
    evidence_refs: list[str]
    confidence: float | None
    recommended_action: str | None
    expected_impact: float | None
    detail: str


class SceneDiagnosis(Strict):
    revision: str
    source_sha256: str
    registry_sha256: str
    judge_sha256: str | None
    views: dict[str, str]
    history_sha256: str | None
    score: float | None
    defects: list[Defect]


def locate(target, registry):
    key = target.strip().casefold()
    for field in ("object_id", "node_name"):
        matches = [row for row in registry if row[field].casefold() == key]
        if len(matches) == 1:
            row = matches[0]
            return "object", [row["object_id"]], row["zone_id"]
    members = [row for row in registry if row["zone_id"].casefold() == key]
    if members:
        return (
            "region",
            sorted(row["object_id"] for row in members),
            members[0]["zone_id"],
        )
    if key in {"overall", "scene", "global", "whole scene"}:
        return "global", [], None
    return "unknown", [], None


def diagnose(snapshot, registry_path, judge_path=None, views=(), history_path=None):
    registry = read(registry_path)["registry"]
    record = read(judge_path) if judge_path else {}
    judge_hash = filehash(judge_path) if judge_path else None
    defects = []
    for index, issue in enumerate(record.get("issues", [])):
        scope, objects, region = locate(issue["target"], registry)
        kind = issue["kind"].casefold()
        actions = [
            action
            for action in record.get("improvement_plan", [])
            if action["target"].casefold() == issue["target"].casefold()
            and action["kind"].casefold() == kind
        ]
        action = actions[0] if len(actions) == 1 else {}
        severity = issue.get("severity")
        evidence = [f"sha256:{judge_hash}#/issues/{index}"]
        if issue.get("evidence"):
            evidence.append(issue["evidence"])
        defects.append(
            Defect(
                defect_id=digest(canonical([judge_hash, index]))[:20],
                category=CATEGORIES.get(kind, "unknown"),
                severity=severity
                if severity in {"critical", "major", "minor"}
                else "unknown",
                scope=scope,
                affected_objects=objects,
                affected_region=region,
                evidence_refs=evidence,
                confidence=None,
                recommended_action=action.get("instruction"),
                expected_impact=action.get("expected_gain"),
                detail=issue["detail"],
            )
        )
    return SceneDiagnosis(
        revision=snapshot["revision"],
        source_sha256=snapshot["tree_sha256"],
        registry_sha256=filehash(registry_path),
        judge_sha256=judge_hash,
        views={path.name: filehash(path) for path in sorted(views)},
        history_sha256=filehash(history_path) if history_path else None,
        score=record.get("overall"),
        defects=defects,
    )
