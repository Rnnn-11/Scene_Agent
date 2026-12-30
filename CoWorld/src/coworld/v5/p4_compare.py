"""Read-only diagnostic comparison of matched P3 through P8 runs. Never changes a verdict."""

import argparse
import json
from collections import Counter
from pathlib import Path

from ..workspace import Failure, filehash, read
from .evidence import paired_cameras, verify_final_evidence
from ..world.ir import WorldIR
from .paired_q import audit_holdout_isolation, load_and_verify_shared_s3_baseline
from .pipeline import _load, _resolve_paired_limits
from .state import V5Config


def _comparison_config(cfg):
    return cfg.model_dump(exclude={"perf", "fast", "p8", "p7", "p6", "p5", "p4", "shared_s3_baseline"})


def summarize(path, *, matched=True):
    path = Path(path)
    cfg = V5Config.model_validate(read(path / "v5-config.json"))
    report, state = read(path / "experiment-report.json"), read(path / "v5-state.json")
    paired = report["paired_q"]
    profile = "p9" if cfg.p9 else "p8" if cfg.p8 else "p7" if cfg.p7 else "p6" if cfg.p6 else "p5" if cfg.p5 else ("p4-" + cfg.p4 if cfg.p4 else "p3")
    if not cfg.p3 or profile != paired["profile"] or cfg.arm != report["ablation_arm"]:
        raise Failure("invalid_comparison", "profile or arm mismatch")
    if (
        state["current_stage"] != "done"
        or state["status"] != "scored"
        or state["ablation_arm"] != cfg.arm
    ):
        raise Failure("invalid_comparison", "requires completed scored runs")
    protocol = report["protocol_alignment_status"]
    mock = report["guidance"] == "offline_mock"
    if (
        not paired["holdout_audit_verified"]
        or paired["holdout_leaked"]
        or (matched and not mock and protocol != "aligned")
    ):
        raise Failure("invalid_comparison", "unverified holdout or protocol")
    limits = _resolve_paired_limits(cfg)
    if matched:
        if not cfg.shared_s3_baseline or cfg.enable_wm0:
            raise Failure("invalid_comparison", "require neutral S3 forks without WM0")
        s3, original, *_ = load_and_verify_shared_s3_baseline(Path(cfg.shared_s3_baseline))
        if (
            s3.s3_baseline_hash != paired["s3_baseline_hash"]
            or paired["limits_hash"] != limits.limits_hash()
            or paired["scheduled_manifest_hash"] != limits.scheduled_manifest_hash()
        ):
            raise Failure(
                "invalid_comparison", "different baseline, budgets or schedule"
            )
    score = read(path / "independent/verdict.json")
    if score != report["independent_score"] or score != state["independent_score"]:
        raise Failure("invalid_comparison", "verdict mismatch")
    manifest = read(path / "deliverable/manifest.json")
    blend = path / "deliverable/scene.blend"
    if filehash(blend) != manifest["hashes"]["scene.blend"]:
        raise Failure("invalid_comparison", "deliverable changed")
    if matched and not mock:
        case = read(path / "case.json")
        if case != cfg.case or score.get("deliverable_blend_sha256") != filehash(blend):
            raise Failure("invalid_comparison", "missing verdict binding")
        brief = {
            k: case.get(k, default)
            for k, default in (
                ("prompt", ""),
                ("must_have", []),
                ("dimensions_m", {}),
                ("constraints", {}),
            )
        }
        views, temporal, isolated = verify_final_evidence(
            path, state["checkpoints"], brief, score
        )
        audit = audit_holdout_isolation(path)
        if (
            not (views and temporal and isolated and audit["audit_verified"])
            or audit["holdout_leaked"]
        ):
            raise Failure(
                "invalid_comparison", "final evidence or holdout check failed"
            )
    fixed_score = None
    if matched and "fixed-verdict" in state["checkpoints"]:
        fixed = _load(path, state["checkpoints"]["fixed-atlas"])
        poses = [c.model_dump() for c in paired_cameras(WorldIR.model_validate(original))]
        fixed_score = _load(path, state["checkpoints"]["fixed-verdict"])
        if (fixed["capture"]["cameras"] != poses
                or list(fixed["capture"]["rgb_paths"]) != [c["name"] for c in poses]
                or fixed_score != read(path / "independent/fixed-verdict.json")
                or fixed_score["overall"] != paired["fixed_camera_overall"]
                or fixed_score.get("deliverable_blend_sha256") != filehash(blend)
                or any(filehash(p) != h for p,h in fixed["hashes"].items())
                or (not mock and not all(verify_final_evidence(
                    path, state["checkpoints"], brief, fixed_score, fixed=True)))):
            raise Failure("invalid_comparison", "invalid fixed-camera evidence")
    usage = read(path / "usage_summary.json")["overall"]
    edits = state["refinement_outcomes"]
    refs = report.get("reference_router") or {}
    retained = paired.get("reference_retention") or []
    sent = [row for row in retained if row["sent"]]
    kept = sum(bool(o.get("accepted")) for o in edits)
    rollback = sum(bool(o.get("reverted")) for o in edits)
    metrics = {
        "protocol": protocol,
        "guidance": report["guidance"],
        "wm0": cfg.enable_wm0,
        "budget": {"max_actions":cfg.p9_actions} if cfg.p9 else limits.model_dump(exclude={"scheduled_manifest", "profile_name"}),
        "acceptance_rate": kept / len(edits) if edits else None,
        "rollback_rate": rollback / len(edits) if edits else None,
        "raw": (score.get("scene_v2_score") or {}).get("weighted_raw"),
        "penalties": (score.get("scene_v2_score") or {}).get("penalties_total"),
        "failed_requirements": [
            f["index"] for f in score["findings"] if not f["passed"]
        ],
        "unchanged_reference_edits_at_delivery": refs.get(
            "unchanged_reference_edits_at_delivery"
        ),
        "run": path.name,
        "profile": profile,
        "fixed_camera_overall": fixed_score["overall"] if fixed_score else None,
        "overall": score["overall"],
        "passed": score["passed"],
        "scores": score.get("scores"),
        "motion": score.get("motion_pass_rate"),
        "defects": [k for k, v in (score.get("defects_present") or {}).items() if v],
        "counts_unverified": paired.get("unverified_counts"),
        "elapsed_s": state["elapsed_s"],
        "calls": usage["calls"],
        "known_tokens": usage["total_tokens"],
        "unknown_usage": usage["unknown_usage_calls"],
        "model_elapsed_s": usage.get("elapsed_s"),
        "edits": len(edits),
        "outcomes": dict(Counter(o["status"] for o in edits)),
        "inspections": paired["inspection_rounds_used"],
        "retries": paired.get("visual_retries", 0),
        "generated": refs.get("backend_succeeded"),
        "admitted": refs.get("adopted"),
        "reference_edits_sent": len(sent) if retained else None,
        "reference_edits_still_unchanged": sum(bool(r["unchanged"]) for r in sent)
        if sent
        else None,
        "reference_retention_rate": sum(bool(r["unchanged"]) for r in sent) / len(sent)
        if sent
        else None,
    }
    frozen = _comparison_config(cfg)
    return (paired.get("s3_baseline_hash") if cfg.p9 else paired["s3_baseline_hash"], frozen, report["guidance"], protocol), metrics


def compare(paths, *, require_equal_budget=False):
    rows = [summarize(p) for p in paths]
    if any(signature != rows[0][0] for signature, _ in rows):
        raise Failure(
            "invalid_comparison",
            "different baseline, model, budget or experiment settings",
        )
    budgets = [row.get("budget") for _, row in rows]
    equal_budget = bool(
        budgets and budgets[0]
        and all(v is not None or k == "max_video_requests" for k, v in budgets[0].items())
        and all(b == budgets[0] for b in budgets)
    )
    if require_equal_budget and not equal_budget:
        raise Failure("invalid_comparison", "different or unknown refinement budgets")
    profiles = [row["profile"] for _, row in rows]
    controls = [p for p in ("p3", "p4-D", "p5", "p6", "p7") if p in profiles]
    if not controls or len(profiles) != len(set(profiles)) or len(profiles) < 2:
        raise Failure("invalid_comparison", "need a P3, P4-D, P5, P6 or P7 control and distinct profiles")
    base = rows[profiles.index(controls[0])][1]
    if {"p5", "p6", "p7", "p8"}.intersection(profiles) and any(row.get("fixed_camera_overall") is None for _,row in rows):
        raise Failure("invalid_comparison", "P5 pairs require fixed-camera evidence on both runs")
    for _, row in rows:
        if base.get("fixed_camera_overall") is not None and row.get("fixed_camera_overall") is not None:
            row["delta_fixed_camera"] = round(row["fixed_camera_overall"] - base["fixed_camera_overall"], 5)
        row["delta_overall"] = round(row["overall"] - base["overall"], 5)
        row["elapsed_ratio"] = (
            row["elapsed_s"] / base["elapsed_s"] if base["elapsed_s"] else None
        )
    return {
        "diagnostic": True,
        "equal_budget": equal_budget,
        "comparison": "equal_budget" if equal_budget else "cross_budget_diagnostic",
        "baseline": rows[0][0][0],
        "guidance": rows[0][0][2],
        "runs": [row for _, row in rows],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Summarize each run independently, including WM0",
    )
    parser.add_argument("--require-equal-budget", action="store_true")
    args = parser.parse_args()
    try:
        result = (
            [summarize(p, matched=False)[1] for p in args.runs]
            if args.summary
            else compare(args.runs, require_equal_budget=args.require_equal_budget)
        )
        print(json.dumps(result, indent=2))
    except (Failure, OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
