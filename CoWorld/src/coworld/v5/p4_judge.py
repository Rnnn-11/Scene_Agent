"""Matched, direction-aware internal diagnostics. The independent rubric is separate."""

from typing import Literal

from pydantic import Field

from ..contracts import Strict
from ..optimization.hero_refine import BlindABVerdict, ViewScores
from ..workspace import Failure

DIMS = ("geometry", "material", "spatial", "motion")


def weights(priority):
    raw = {dim: (3 if dim == priority else 1) for dim in DIMS}
    return {k: v / sum(raw.values()) for k, v in raw.items()}


class Pair(Strict):
    view: str
    A: ViewScores
    B: ViewScores
    confidence: float = Field(ge=0, le=1)
    evidence: str = Field(min_length=1, max_length=400)
    serious_loss_in: Literal["A", "B"] | None = None


class Comparison(Strict):
    pairs: list[Pair] = Field(min_length=1, max_length=8)
    preserve: list[str] = Field(default_factory=list)
    avoid: list[str] = Field(default_factory=list)
    next_strategy: str = ""


def camera_sequences(cameras):
    # Preserve anonymity while distinguishing simultaneous viewpoints from time samples.
    tracks = {}
    result = []
    for camera in cameras:
        identity = (
            camera.track
            if camera.track is not None
            else (tuple(camera.position), tuple(camera.target), camera.fov)
        )
        result.append(tracks.setdefault(identity, len(tracks)))
    return result


def assessable_motion(frames, sequences):
    if len(frames) != len(sequences):
        return set()
    by_track = {}
    for frame, sequence in zip(frames, sequences):
        by_track.setdefault(sequence, set()).add(frame)
    return {i for i, sequence in enumerate(sequences) if len(by_track[sequence]) > 1}


def aggregate(rows, keys, importance):
    pairs = [p for row in rows for p in row.pairs]
    if [p.view for p in pairs] != keys:
        raise Failure("invalid_response", "missing or reordered matched pairs")
    scores = {"A": {}, "B": {}}
    deltas = {}
    serious = {"A": [], "B": []}
    for p in pairs:
        if p.confidence >= 0.65 and p.serious_loss_in:
            serious[p.serious_loss_in].append(f"{p.view} {p.evidence}")
    for dim in DIMS:
        visible = [
            p
            for p in pairs
            if p.confidence >= 0.5
            and all(getattr(getattr(p, label), dim) is not None for label in scores)
        ]
        if not visible:
            continue
        for label, values in scores.items():
            values[dim] = round(
                sum(getattr(getattr(p, label), dim) * p.confidence for p in visible)
                / sum(p.confidence for p in visible),
                5,
            )
        deltas[dim] = scores["A"][dim] - scores["B"][dim]
    margin = sum(importance[d] * v for d, v in deltas.items()) / (
        sum(importance[d] for d in deltas) or 1
    )
    margin = round(margin, 5)
    winner = "tie" if abs(margin) < 0.02 else ("A" if margin > 0 else "B")
    first, other = ("B", "A") if winner == "B" else ("A", "B")
    losses = serious[first] + [
        f"{d} substantial loss"
        for d in deltas
        if round(scores[other][d] - scores[first][d], 5) > 0.05
    ]
    priority = max(importance, key=importance.get)
    missing = len(set(importance.values())) > 1 and priority not in deltas
    if missing:
        losses.append("insufficient priority evidence")
    return BlindABVerdict(
        **scores[first],
        other_scores=ViewScores(**scores[other]),
        winner=winner,
        gain=round(abs(margin), 5),
        accepted=winner != "tie" and not losses,
        regression=bool(serious[first])
        or any("substantial loss" in item for item in losses),
        remaining_issues=losses,
        reason=" | ".join(f"{p.view} {p.evidence}" for p in pairs)[:1800],
        preserve=[v for row in rows for v in row.preserve][:8],
        avoid=[v for row in rows for v in row.avoid][:8],
        next_strategy=" ".join(r.next_strategy for r in rows)[:800],
    )


def reasons_for(verdict, candidate, importance):
    reasons = []
    if verdict.winner != candidate:
        reasons.append(
            "inconclusive" if verdict.winner == "tie" else "candidate_did_not_win"
        )
    if not verdict.accepted:
        reasons.append("judge_declined")
    if verdict.regression:
        reasons.append("explicit_regression")
    if verdict.gain < 0.02:
        reasons.append("insufficient_gain")
    other = verdict.other_scores
    deltas = {
        d: getattr(verdict, d) - getattr(other, d)
        for d in DIMS
        if other and getattr(other, d) is not None and getattr(verdict, d) is not None
    }
    priority = max(importance, key=importance.get)
    if not deltas or (len(set(importance.values())) > 1 and priority not in deltas):
        reasons.append("insufficient_evidence")
    else:
        value = sum(importance[d] * v for d, v in deltas.items()) / sum(
            importance[d] for d in deltas
        )
        if round(value, 5) < 0.02:
            reasons.append("insufficient_paired_gain")
        reasons.extend(
            f"{d}_regression" for d, v in deltas.items() if round(v, 5) < -0.05
        )
    return reasons
