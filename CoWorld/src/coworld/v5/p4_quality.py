"""Mask-grounded observations with explicit instance and dimension confidence."""

from pydantic import Field

from ..contracts import Strict
from ..optimization.hero_refine import ViewScores
from ..workspace import Failure
from .p4_judge import DIMS


class Rating(ViewScores):
    confidence: ViewScores
    views: list[str] = Field(min_length=1)
    issues: list[str] = Field(default_factory=list)


class Inspection(Strict):
    scores: dict[str, Rating]


def measured(ir, cap, group, rows):
    output = {}
    for key, rating in rows.items():
        ids = [
            n.id
            for n in ir.nodes
            if n.prototype_id and key in (n.id, n.prototype_id, "region/" + n.region)
        ]
        if not ids or set(rating["views"]) - set(group):
            raise Failure("invalid_inspection", "unknown subject or view")
        views = sorted(
            {
                v
                for v in rating["views"]
                if any(cap["coverage"][nid]["per_view"].get(v, 0) >= 64 for nid in ids)
            }
        )
        if not views:
            continue
        row = dict(rating, views=views)
        row["weights"] = {}
        tracks = {}
        for c in cap["cameras"]:
            if c["name"] in views:
                track_id = c.get("track")
                if track_id is None:
                    track_id = (
                        tuple(c.get("position", [])),
                        tuple(c.get("target", [])),
                        c.get("fov"),
                    )
                tracks.setdefault(track_id, set()).add(c["frame"])
        sequence = any(len(frames) >= 2 for frames in tracks.values())
        for dim in DIMS:
            confidence = rating["confidence"].get(dim) or 0
            if confidence < 0.5 or (dim == "motion" and not sequence):
                row[dim] = None
            close = any(
                v.startswith(("hero_", "focus_", "p4_geometry_", "p4_material_"))
                for v in views
            )
            relevant = any(v.startswith("p4_" + dim + "_") for v in views) or (
                close if dim in ("geometry", "material") else not close
            )
            row["weights"][dim] = (
                confidence * min(3, len(views)) * (1.5 if relevant else 1)
            )
        output[key] = row
    return output


def combine(rows):
    out = {
        "issues": sorted({i for row in rows for i in row.get("issues", [])}),
        "weights": {},
    }
    for d in DIMS:
        values = [
            (r[d], r.get("weights", {}).get(d, 1)) for r in rows if r.get(d) is not None
        ]
        if any(not 0 <= v <= 1 for v, _ in values):
            raise Failure("invalid_inspection", d)
        total = sum(w for _, w in values)
        out[d] = round(sum(v * w for v, w in values) / total, 5) if total else None
        out["weights"][d] = total
    out["views"] = sorted({v for row in rows for v in row.get("views", [])})
    return out


def populate(qm, key, nodes, cap, updates):
    counts = {n.id: cap.coverage[n.id]["verified_views"] for n in nodes}
    details = {}
    rows = []
    for nid, count in counts.items():
        item = updates.get(nid, {})
        if not count:
            # Keep local warnings supported by diagnostic pixels without borrowing a verified rating.
            item = {k: item[k] for k in ("issues", "views") if k in item}
        details[nid] = {"verified_views": count, "assessment": item}
        if item:
            rows.append(
                {
                    **{d: None for d in DIMS},
                    **item,
                    "issues": [f"{nid} {issue}" for issue in item.get("issues", [])],
                }
            )
    if key in updates and key not in counts and any(counts.values()):
        rows.append(updates[key])
    out = combine(rows)
    qm.record_evidence(
        key,
        view_count=max(counts.values()),
        evidence_coverage=sum(min(2, v) for v in counts.values()) / (2 * len(counts)),
        issues=out["issues"],
        **{d: out[d] for d in DIMS},
    )
    qm.entries[key].instance_evidence = details


def affected(ir, changes, visibility):
    """Invalidate linked geometry and every subject sharing an affected view."""
    ids = {n.id for n in ir.nodes if f"assets/{n.prototype_id}.py" in changes}
    linked = {
        v
        for r in ir.spatial_relations
        if {r.subject, r.target} & ids
        for v in (r.subject, r.target)
    }
    zones = {n.region for n in ir.nodes if n.id in ids}
    seeds = ids | linked | {n.id for n in ir.nodes if n.region in zones}
    views = {v for nid in seeds for v in visibility.get(nid, [])}
    dirty = seeds | {
        nid for nid, seen in visibility.items() if views.intersection(seen)
    }
    return dirty | {
        key
        for n in ir.nodes
        if n.id in dirty
        for key in (n.prototype_id, "region/" + n.region)
    }
