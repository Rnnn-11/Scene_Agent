"""Bounded, evidence-based asset finishing for the opt-in P8 profile."""

from collections import Counter

from ..workspace import write
from . import p4_views
from .evidence import _apply_post_render_gate
from .inspector import generate_focus_candidates

PAGE_SIZE = 5
AUDIT_IMAGES = 12
MAX_BATCHES = 4
NO_GAIN_LIMIT = 3
BUILDINGS = {"pitched_building", "hip_building", "flat_building", "pavilion"}
DESIGN = (
    "Finish the entire exterior, including distant families. Design exposed returns, reverse "
    "elevations and tops according to function and neighbours. Keep shared walls plausible. "
    "Specify layered silhouettes, joins, material scale, weathering and restrained variation. "
    "Give ground/paving surfaces micro-relief, curbs, stone joints or drainage transitions so they "
    "never read as flat slabs, and give vegetation families varied silhouettes, branching, foliage "
    "tone variation and understorey layering rather than uniform copies. "
    "Do not leave placeholder geometry or rely on the main camera hiding unfinished surfaces."
)
AUDIT = (
    "Use only visible, measured evidence. Inspect exposed backs, side returns, top surfaces, "
    "joints, scale, finish and repetition. Respect intentional simplicity and shared walls. "
    "If an important exposed surface is ambiguous, request a camera while attempts remain. "
    "Do not treat unseen surfaces as verified. On the last attempt report unresolved evidence."
)


def losses(outcomes):
    count = 0
    for row in reversed(outcomes):
        if row.get("accepted"):
            break
        if row.get("status") in ("reverted_ab", "reverted_gate", "reverted_diffusion"):
            count += 1
    return count


def stalled(outcomes):
    """Count only evaluated proposals, across checkpoint replay and stage boundaries."""
    return losses(outcomes) >= NO_GAIN_LIMIT


def attempts(outcomes):
    counts = Counter(pid for row in outcomes for pid in row.get("asset_batch", []))
    counts.update(
        row["target_id"] for row in outcomes if row.get("stage") == "hero_refine"
    )
    return counts


def repair_plan(batches, outcomes):
    """Freeze each phase's selection before edits so replay cannot renumber partial batches."""
    prior = [r["asset_batch"] for r in outcomes if r.get("asset_batch")]
    counts = attempts(outcomes)
    remaining = max(0, MAX_BATCHES - len(prior))
    plan = []
    for batch in batches:
        ids = [
            t.prototype
            for t in batch
            if counts[t.prototype] < (2 if t.grade == "S" else 1)
        ]
        if ids:
            plan.append(ids)
    return plan[:remaining]


def initial_views(ir, families, cap, backend, ws, folder, phase, designs):
    """Batch precheck oblique pairs and elevated views. Never hide neighbouring geometry."""
    requests = []
    roles = {}
    for i, (pid, family) in enumerate(families.items()):
        nid = family["best"]
        building = family["template"] in BUILDINGS
        hero = (
            designs.get(pid, {}).get("detail") == "hero"
            or family["mode"] == "hero_code"
        )
        n = (
            3
            if building or hero or family["grade"] == "S"
            else 2
            if family["grade"] == "A"
            else 1
        )
        # Reuse measured views for minor assets. Also try one view for unseen families.
        if n == 1 and any(
            v >= 64 and k in cap.rgb_paths
            for k, v in cap.coverage.get(nid, {}).get("per_view", {}).items()
        ):
            continue
        for j, (angle, height) in enumerate(((32, 0.38), (212, 0.48), (125, 1.65))[:n]):
            cams = generate_focus_candidates(
                ir,
                nid,
                azimuths_deg=(angle, angle - 32),
                elevation_scales=(height,),
                distance_scales=(1.65, 2.3),
            )
            for k, cam in enumerate(cams):
                name = f"p8_{phase}_{i}_{j}_{k}"
                roles[name] = (nid, j)
                requests.append((cam.model_copy(update={"name": name}), nid))
    chosen = {}
    for cam, nid in p4_views.checked(backend, ws, folder / "precheck", ir, requests):
        chosen.setdefault(roles[cam.name], cam)
    visible = {}
    if chosen:
        extra = backend.capture_views_and_masks(
            ws,
            folder / "views",
            ir=ir,
            cameras=list(chosen.values()),
            interior=ir.interior,
        )
        bad = _apply_post_render_gate(extra, post_checks=[])
        for (nid, _), cam in chosen.items():
            if (
                cam.name not in bad
                and cam.name in extra.rgb_paths
                and extra.coverage.get(nid, {}).get("per_view", {}).get(cam.name, 0)
                >= 64
            ):
                visible.setdefault(nid, []).append(cam.name)
        p4_views.append_views(
            cap, extra, [name for group in visible.values() for name in group]
        )
    write(
        folder / "coverage.json",
        {
            "views": visible,
            "requested": len(set(roles.values())),
            "captured": len(chosen),
        },
    )
    return visible


def guidance_gaps(arm, receipts):
    """Missing joint conditioning must remain visible even on a scored delivery."""
    ok = {"adopted", "partially_adopted", "reused"}
    gaps = []
    if arm == "E3":
        for key, modality in (
            ("rq-wm1-global", "image"),
            ("rq-wm1-global-video", "video"),
        ):
            if not any(
                r.request_id == key
                and r.allowed
                and r.requested_modality == modality
                and r.outcome in ok
                and (modality != "video" or r.used_first_frame)
                for r in receipts
            ):
                gaps.append("missing_wm1_" + modality)
    for r in receipts:
        if r.outcome == "backend_failed" or r.reason == "missing_admitted_first_frame":
            gaps.append(f"{r.request_id}:{r.outcome}")
    return list(dict.fromkeys(gaps))
