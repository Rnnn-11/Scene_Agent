"""Continue the Xiaomi diagnostic only. Never register a frozen comparison result."""
import argparse
from contextlib import closing
from pathlib import Path
import sqlite3

from coworld.evaluate import native_unrounded_score
from coworld.scene_adapter import ThreeSceneAdapter
from coworld.scene_completion import complete_scene, score_revision
from coworld.scene_records import artifact, verify_artifact
from coworld.workspace import (Failure, canonical, describe, digest, filehash, lock,
                               read, runpath, verified, write)
from coworld.world.local_judge import prepare


def calls(run):
    with closing(sqlite3.connect((run / "ledger.sqlite").as_uri() + "?mode=ro", uri=True)) as db:
        return dict(db.execute("SELECT status, COUNT(*) FROM agent_calls GROUP BY status"))


def freeze(run, cfg, limit, revision, evidence, timing):
    path = run / "continuation.json"
    if not 20 <= limit <= 60 or limit < cfg["budgets"]["model_calls"]:
        raise Failure("invalid_budget", "Expected a total cap from the original limit through 60")
    record = dict(scope="diagnostic_only", initial_revision=revision,
                  configuration_sha256=digest(canonical(cfg)), pack=evidence["hashes"],
                  timing=timing, model_calls=limit, optimization_limit=limit - 1,
                  judge_timeout_s=1200)
    if path.exists():
        if read(path) != record:
            raise Failure("stale_revision", "Continuation settings or evidence changed")
    else:
        write(path, record)
    return dict(cfg, budgets=dict(cfg["budgets"], model_calls=limit - 1),
                diagnostic_local_judge=True,
                independent_judge=dict(cfg["independent_judge"], timeout_s=record["judge_timeout_s"]))


def resume(run, local, limit, live):
    run = run.resolve()
    cfg = read(run / "generation-config.json")
    case = read(run / "case.json")
    state = read(run / "generation-state.json")
    if (case["case_id"] != "scn_hard_canal_town" or len(case["must_have"]) != 12
            or read(run / "diagnostic-fork.json")["scope"] != "diagnostic_only"
            or not cfg.get("world3") or not (run / ".shared-model-budget").is_file()
            or state["status"] != "delivered" or state["config_sha256"] != digest(canonical(cfg))):
        raise Failure("invalid_stage", "Expected the delivered canal v3 diagnostic and shared ledger")
    print("Original ledger", calls(run), "total cap", limit, flush=True)
    base = run / "completion"
    review = base / "assess-blockout-0/review"
    revision, album = next(iter(read(run / "blockout-evidence.json").items()))
    snap = read(verify_artifact(run, album["snapshot"]))
    source = verified(run, snap)
    workspace = review / "workspace"
    if snap["revision"] != revision or describe(workspace) != describe(source):
        raise Failure("stale_revision", "The scoring workspace differs from the selected snapshot")
    if not (base / "blockout-0/review.json").exists():
        raise Failure("missing_review", "Expected a completed blockout review")
    timing = review / "timing"
    trace = read(timing / "trajectory.json")
    frames = [f"route-{i:04}.png" for i in (0, 30, 60, 90)]
    if trace.get("frames") != frames or len(trace.get("trajectory", [])) != 91:
        raise Failure("invalid_evidence", "The original 91-sample route is incomplete")
    hashes = {p: filehash(timing / p) for p in ["trajectory.json", "probe.json", *frames]}
    if not (local / "judge-retry.json").exists():
        local = None  # The temporary volume may have been recycled. Rebuild only if uncached.
    evidence = prepare(workspace, review / "rating", cfg, imported=local)
    print("Verified", len(evidence["hashes"]) - 2, "judge images and", len(frames), "timing frames", flush=True)
    opt = freeze(run, cfg, limit, revision, evidence, hashes)
    if not live:
        return
    print("Continuing selection and optimization. One call reserved for final assessment.", flush=True)
    selected = complete_scene(run, opt, blockout_cfg=cfg)
    snap = selected["snapshot"]
    source = verified(run, snap)
    final = run / "diagnostic-final"
    print("Reopening selected scene for fresh independent scoring:", snap["revision"], flush=True)
    reopened = final / "reopen"
    gate = reopened / "reopen.json"
    if not gate.is_file() or read(gate)["status"] != "pass":
        ThreeSceneAdapter(opt).reopen(source, reopened)
    if read(gate)["status"] != "pass" or describe(reopened / "workspace") != describe(source):
        raise Failure("invalid_delivery", "Final scene did not reopen faithfully")
    judge_cfg = dict(opt, budgets=dict(cfg["budgets"], model_calls=limit))
    verdict = score_revision(run, source, snap, final / "review", judge_cfg, case)
    score = native_unrounded_score(verdict)
    flags = verdict["acceptance_results"]
    if any(f"must{i}" not in flags for i in range(1, 13)):
        raise Failure("invalid_score", "Missing official acceptance results")
    initial_ref = review / "score-ref.json"
    initial = read(verify_artifact(run, read(initial_ref))) if initial_ref.exists() else None
    report = dict(scope="diagnostic_only", initial_selection_score=str(native_unrounded_score(initial)) if initial else None,
                  selected_score=selected["score"], revision=snap["revision"],
                  independent_score=str(score), passed=verdict["passed"],
                  must={f"must{i}": flags.get(f"must{i}") for i in range(1, 13)},
                  score_ref=read(final / "review/score-ref.json"),
                  delivery=artifact(run, base / "delivery.json").model_dump(),
                  calls=calls(run), billing_receipt="not_obtained")
    write(final / "report.json", report)
    print("Diagnostic result", report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="canal-v3-diag-20261214-175426")
    parser.add_argument("--local", type=Path, default=Path("/tmp/coworld-judge.LFfvJB6K"))
    parser.add_argument("--max-calls", type=int, required=True)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    run = runpath(args.run)
    with lock(run.parent / f".{run.name}.world-recover.lock"):
        resume(run, args.local, args.max_calls, args.live)
