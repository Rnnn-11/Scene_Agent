"""Choose the next actionable defect under an arm's fixed modality limits."""

from .query import ARMS
from .workspace import read

SEVERITY = {"critical": 3, "major": 2, "minor": 1, "unknown": 0}
PREFERENCES = {
    "appearance": ("image", "appearance"),
    "consistency": ("image", "appearance"),
    "geometry": ("code-only", "geometry"),
    "layout": ("code-only", "layout"),
    "animation": ("video", "appearance"),
}


def select(diagnosis, registry, arm, permissions, attempted):
    editable = {row["object_id"] for row in registry if row["editable"]}
    grounded = set(row["object_id"] for row in registry)
    choices = []
    for defect in diagnosis.defects:
        preferred = PREFERENCES.get(defect.category)
        if preferred is None:
            continue
        mode, intent = preferred
        eligible = set(defect.affected_objects)
        if intent == "layout":
            grants = [
                grant
                for grant in permissions
                if grant["region_id"] == defect.affected_region
                and any(site["object_id"] in eligible for site in grant["sites"])
            ]
            targets = sorted(
                {
                    site["object_id"]
                    for grant in grants
                    for site in grant["sites"]
                    if site["object_id"] in eligible & grounded
                }
            )
        else:
            targets = sorted(eligible & editable)
        if not targets:
            continue
        rank = SEVERITY[defect.severity] + max(0, min(1, defect.expected_impact or 0))
        fingerprint = [defect.category, defect.affected_region, targets]
        rank -= sum(fingerprint == prior for prior in attempted)
        selected_mode = mode if mode in ARMS[arm] else "code-only"
        choices.append(
            (
                rank,
                defect.defect_id,
                defect,
                targets,
                selected_mode,
                intent,
                fingerprint,
            )
        )
    if not choices:
        return dict(
            input_score=diagnosis.score,
            defect_id=None,
            mode="code-only",
            intent="appearance",
            object_ids=[],
            reason="No grounded actionable defect.",
            action="Inspect the visible editable object using local evidence.",
            fingerprint=None,
        )
    rank, _, defect, targets, mode, intent, fingerprint = sorted(
        choices, key=lambda item: (-item[0], item[1])
    )[0]
    return dict(
        input_score=diagnosis.score,
        defect_id=defect.defect_id,
        mode=mode,
        intent=intent,
        object_ids=targets,
        region_id=defect.affected_region,
        action=defect.recommended_action or defect.detail,
        fingerprint=fingerprint,
        reason=f"Severity and estimated impact, adjusted for prior attempts, ranked {rank:.3f}.",
    )


def costs(round_dir):
    refs = [
        child["usage"]
        for path in round_dir.glob("attempt-*/refs/result.json")
        for child in read(path)["children"]
    ]
    agent = [read(path) for path in round_dir.rglob("receipt.json")]
    tokens = [item["tokens"] for item in agent if "tokens" in item]
    usd = [item.get("charged_usd") for item in refs]
    return {
        "reference_usd": sum(usd) if all(value is not None for value in usd) else None,
        "reference_elapsed_s": sum(item.get("elapsed_s", 0) for item in refs),
        "codex_tokens": sum(tokens)
        if all(value is not None for value in tokens)
        else None,
    }
