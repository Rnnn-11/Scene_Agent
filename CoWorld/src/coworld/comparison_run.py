"""Run one side of a frozen official comparison and archive its independent verdict."""

import os
import subprocess
import sys
import time
from pathlib import Path

from .case_import import load_case
from .generation import generate_scene
from .ledger import Ledger, extract_codex_usage, is_track_only
from .prompt_comparison import comparison_report
from .scene_adapter import ThreeSceneAdapter
from .scene_completion import complete_scene, score_revision
from .scene_records import artifact, verify_artifact
from .workspace import Failure, canonical, copy_source, digest, filehash, lock, read, snapshot, verified, write


def native_environment(cell, protocol, cfg):
    settings = protocol["sides"]["native"]
    upstream = Path(settings["checkout"]).resolve()
    head = subprocess.check_output(["git", "-C", upstream, "rev-parse", "HEAD"], text=True).strip()
    modifications = subprocess.check_output(["git", "-C", upstream, "status", "--porcelain"], text=True)
    if head != settings["commit"] or modifications:
        raise Failure("unfrozen_native", "The native checkout does not match the clean frozen commit")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(map(str, (upstream / "harness", upstream / "eval"))),
           "COWORLD_NATIVE_CALLS": str(cell / "native-calls"),
           "COWORLD_NATIVE_REASONING": cfg["codex"]["effort"],
           "C3D_LIMITS__MAX_PARALLEL_AGENTS": "1", "C3D_LIMITS__MAX_PARALLEL_BUILDS": "1",
           "PYTHONUNBUFFERED": "1"}
    runtime = protocol.get("runtime", {})
    if runtime.get("serial"):
        env["COWORLD_NATIVE_SERIAL"] = "1"
    env.pop("COWORLD_MIFY_WRAPPER_SHA256", None)
    if runtime.get("model_transport") == "mify/responses":
        if env.get("MIFY_RESPONSES_BASE_URL", "http://model.mify.ai.srv/v1").rstrip("/") != runtime["gateway_base_url"]:
            raise Failure("unfrozen_native", "Mify endpoint differs from the frozen endpoint")
        env["COWORLD_MIFY_WRAPPER_SHA256"] = runtime["wrapper_sha256"]
    return env


def _native(cell, case, protocol, cfg):
    env = native_environment(cell, protocol, cfg)
    settings = protocol["sides"]["native"]
    benchmark = cell / "benchmark"
    launcher = Path("runtime/benchmark/native_runner.py").resolve()
    battle_path = cell / "battery.json"
    battery = {"name": "scenes_v2", "track": case["track"], "language": case["language"], "prompts": [
        {"id": case["case_id"], **{k: case[k] for k in (
            "prompt", "must_have", "tier", "category", "dimensions_m",
        )}},
    ]}
    write(battle_path, battery)
    result_path = benchmark / "results.json"
    if not result_path.exists():
        pending = cell / 'native-started.json'
        if cfg.get("world4"):
            if pending.exists():
                raise Failure("reconcile_required", "Incomplete native run. Inspect native.log before any retry")
            write(pending, dict(started=time.time(), case=case["case_id"]))
        with (cell / "native.log").open("a") as log:
            p = subprocess.run([settings.get("python", sys.executable), launcher, battle_path, "--out", benchmark,
                "--generator", f"codex:{cfg['codex']['model']}@{cfg['codex']['effort']}",
                "--planner", f"codex-cli:{cfg['codex']['model']}",
                "--judge", f"codex-cli:{cfg['independent_judge']['model']}",
                "--rounds", str(settings["rounds"]), "--max-minutes", str(settings["max_minutes"]),
                "--parallel", "1"], env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
        if p.returncode or not result_path.is_file():
            raise Failure("native_incomplete", str(cell / "native.log"))
    row = next(item for item in read(result_path) if item["id"] == case["case_id"])
    if row["status"] == "infra_failed":
        raise Failure("native_infrastructure", str(result_path))
    root = benchmark / "runs" / case["case_id"]
    selected = root / "deliverable"
    if not (selected / "src/scene.js").is_file():
        selected = root
    if not all((selected / f).exists() or (root / f).exists() for f in ("spec.json", "plan.json", "src/scene.js")):
        return None, result_path
    source = cell / "submitted-source"
    if not source.exists():
        copy_source(selected, source)
        for name in ("spec.json", "plan.json"):
            if not (source / name).is_file():
                (source / name).write_bytes((root / name).read_bytes())
    return source, result_path


def _coworld(cell, case, cfg):
    before = (cell / "generation-state.json").is_file()
    try:
        if cfg.get("world4"):
            from .world.pipeline import execute
            if not cfg.get("external_final"):
                raise Failure("invalid_protocol", "Comparison owns the independent review")
            execute(cell, None, cfg, case_id=case["case_id"], live=True, resume=before)
            delivery = cell / "completion/delivery.json"
            return verified(cell, read(delivery)["snapshot"]), delivery
        generate_scene(cell, None, cfg, case_id=case["case_id"], live=True, resume=before)
        completed = complete_scene(cell, cfg)
        return verified(cell, completed["snapshot"]), cell / "completion/delivery.json"
    except Failure as exc:
        if exc.code != "repair_exhausted":
            raise
    # A loadable low-quality output is still eligible for scoring. Native check
    # errors such as placement should reach the common judge as caps.
    for manifest in sorted((cell / "candidates").glob("*/snapshot.json"), reverse=True):
        guards = read(manifest.parent / "validation/gates.json")
        if guards.get("build", {}).get("status") == "pass":
            return verified(cell, read(manifest)), manifest
    fault = cell / "generation-state.json"
    return None, fault


def _model_log(run, cell):
    names = {"receipt.json", "invocation.json", "events.jsonl", "events.raw.jsonl", "ledger.jsonl"}
    files = sorted(p for p in cell.rglob("*") if p.is_file() and not p.is_symlink()
                   and (p.name in names or ("trajectories" in p.parts and p.suffix == ".jsonl")))
    path = cell / "model-log.json"
    invocations = sorted(set([p for p in files if p.name == "invocation.json"]
                             + list(cell.glob("benchmark/runs/*/trajectories/**/invocation.json"))))
    model_calls = len(invocations)
    ledger = Ledger(cell / "ledger.sqlite")
    for inv_path in invocations:
        try:
            inv = read(inv_path)
        except Exception:
            inv = {}
        rel = str(inv_path.relative_to(cell))
        role = (
            "independent_judge"
            if "independent" in inv_path.relative_to(cell).parts
            else ("native" if cell.name == "native" else "coworld")
        )
        events_file = inv_path.with_name("events.jsonl")
        if not events_file.is_file():
            events_file = inv_path.with_name("events.raw.jsonl")
        usage = extract_codex_usage(events_file.read_text().splitlines()) if events_file.is_file() else None
        rec_path = inv_path.with_name("receipt.json")
        key = read(rec_path).get("key") if rec_path.is_file() else None
        pending = inv_path.with_name("pending.json")
        key = key or inv.get("key") or (read(pending).get("key") if pending.is_file() else None)
        key = key or digest(canonical([rel, inv.get("prompt_sha256"), inv.get("started_at")]))
        if not usage or usage.get("total_tokens") is None:
            usage = inv.get("usage") or usage
        status = inv.get("status")
        if status not in ("failed", "succeeded", "uncertain"):
            status = "uncertain" if inv.get("exit") is None else ("succeeded" if inv["exit"] == 0 else "failed")
        if inv.get("exit") not in (None,0):
            status = "failed"
        ledger.record_usage(
            key,
            role=role,
            stage=str(inv.get("stage") or "native"),
            target_id=inv_path.parent.name,
            model=inv.get("model"),
            effort=inv.get("effort"),
            usage=usage,
            status=status,
            elapsed_s=inv.get("elapsed_s"),
            export=False,
        )
    jsonl_path, summary_path = ledger.export_usage(cell)
    write(path, {"invocations": [artifact(run, f).model_dump() for f in files],
                 "logged_model_calls": model_calls, "billing_status": "not_obtained",
                 "usage_ledger": artifact(run, jsonl_path).model_dump(),
                 "usage_summary": artifact(run, summary_path).model_dump()})
    return path, model_calls


def run_comparison_side(run, protocol, group, side):
    if protocol["status"] != "frozen" or not 1 <= group <= protocol["groups"] or side not in ("native", "coworld"):
        raise Failure("invalid_protocol", "Run requires a registered side and group of a frozen protocol")
    case = load_case(protocol["case"]["id"])
    if case["content_sha256"] != protocol["case"]["content_sha256"] or len(case["must_have"]) != 12:
        raise Failure("stale_revision", "Official prompt changed")
    cfg = protocol["configuration"]
    runtime = protocol.get("runtime", {})
    if runtime.get("serial"):
        import shutil
        wrapper = Path(shutil.which("codex") or ".").resolve()
        if (not wrapper.is_file() or filehash(wrapper)!=runtime["wrapper_sha256"]
                or filehash(wrapper.parents[1]/"bin/codex")!=runtime["transport_sha256"]
                or os.getenv("MIFY_RESPONSES_BASE_URL","http://model.mify.ai.srv/v1").rstrip("/")!=runtime["gateway_base_url"]):
            raise Failure("unfrozen_transport", "serial gateway differs from frozen protocol")
    if any(cfg["codex"][k] != protocol["modeling"][k] for k in ("model", "effort")):
        raise Failure("invalid_protocol", "The configured generator is different from the frozen model")
    for name, expected in protocol.get("implementation", {}).items():
        if filehash(Path(name)) != expected:
            raise Failure("stale_revision", f"Frozen implementation changed: {name}")
    run = run.resolve()
    with lock(run / ".comparison.lock"):
        info = run / "protocol.json"
        if info.exists() and read(info) != protocol:
            raise Failure("stale_revision", "Cannot combine different comparison protocols")
        write(info, protocol)
        submissions = run / "submissions.json"
        rows = read(submissions) if submissions.exists() else []
        if not submissions.exists():
            write(submissions, rows)
        if any(row["group"] == group and row["side"] == side for row in rows):
            return comparison_report(run, protocol)
        cell = run / f"group-{group:02}" / side
        cell.mkdir(parents=True, exist_ok=True)
        timing = cell / "start.json"
        started = read(timing)["timestamp"] if timing.exists() else time.time()
        write(timing, {"timestamp": started})
        engine = cell / "engine"
        engine.mkdir(exist_ok=True)
        (cell / ".shared-model-budget").touch()
        status = cell / "status.json"
        try:
            source, source_report = (_native(engine, case, protocol, cfg) if side == "native"
                                     else _coworld(engine, case, cfg))
            proof = cell / "independent"
            proof.mkdir(exist_ok=True)
            write(proof / "case.json", case)
            final = None
            if source is not None:
                final = snapshot(proof, source, case["case_id"])
                source = verified(proof, final)
                reopen_path = proof / "native-reopen/reopen.json"
                reopening = read(reopen_path) if reopen_path.exists() else ThreeSceneAdapter(cfg).reopen(
                    source, reopen_path.parent)
                if reopening["status"] == "tool_error":
                    raise Failure("reopen_inconclusive", str(reopen_path))
                if reopening["status"] != "pass":
                    final, source_report = None, reopen_path
            judgment = gate = scene = None
            evidence = {key: [] for key in protocol["required_temporal_evidence"]}
            if final is not None:
                manifest = proof / "scene.json"
                write(manifest, {**final, "reopen": artifact(run, reopen_path).model_dump(),
                                 "source_report": artifact(run, source_report).model_dump()})
                scene = artifact(run, manifest).model_dump()
                # Always run one blind final assessment independently of search and internal reviews.
                (proof / ".shared-model-budget").touch()
                if is_track_only(cfg.get("budgets", {})):
                    scoring_cfg = {**cfg, "budgets": {**cfg["budgets"], "mode": "track_only", "track_only": True}}
                else:
                    scoring_cfg = {**cfg, "budgets": {**cfg["budgets"], "model_calls": 1}}
                score_revision(proof, source, final, proof, scoring_cfg, case)
                judgment = artifact(run, proof / "workspace/judge/r00/score.json").model_dump()
                gate_path = proof / "workspace/artifacts/gates.json"
                gate = artifact(run, gate_path if gate_path.is_file() else reopen_path).model_dump()
                timing_path = proof / "timing/trajectory.json"
                refs = [artifact(run, timing_path).model_dump()]
                if cfg.get("canal_evidence") == "canal-v2":
                    refs.append(artifact(run, timing_path.parent / "evidence.json").model_dump())
                    pattern = "*.png"
                else:
                    pattern = "route-*.png"
                refs.extend(artifact(run, p).model_dump() for p in sorted(timing_path.parent.glob(pattern)))
                evidence = {key: refs for key in evidence}
            model_log, model_calls = _model_log(run, cell)
            media = sorted(engine.glob("layout-proposals/*/proposal.json"))
            uses = {p.parent.name: int(read(p)["status"] == "succeeded") for p in media}
            row = {"group": group, "side": side, "protocol_sha256": digest(canonical(protocol)),
                   "harness_commit": protocol["sides"][side]["commit"], "scene": scene, "judgment": judgment,
                   "gate_report": gate or artifact(run, source_report).model_dump(),
                   "model_log": artifact(run, model_log).model_dump(), "model_calls": model_calls,
                   "reference_model_uses": uses, "elapsed_s": time.time() - started,
                   "usd": None, "cost_receipt": None, "temporal_evidence": evidence,
                   "status": "delivered" if final is not None else "system_failed",
                   "fault_records": [] if final is not None else [artifact(run, source_report).model_dump()]}
            write(submissions, [*rows, row])
            write(status, {"status": row["status"]})
        except (Exception, KeyboardInterrupt) as exc:
            write(status, {"status": "incomplete", "code": getattr(exc, "code", type(exc).__name__),
                           "detail": str(exc)})
            raise
        return comparison_report(run, protocol)


def run_pairs(run):
    """Resume only pending cells. Never replace a submitted result or retry an ambiguous call."""
    with lock(run / ".pairs.lock"):
        protocol = read(run / "frozen.json")
        if (protocol.get("groups") not in (1, 3) or not protocol.get("runtime", {}).get("serial")
                or not protocol.get("configuration", {}).get("world4")):
            raise Failure("invalid_protocol", "run-pairs requires a serial V4 protocol")
        for group in range(1, protocol["groups"] + 1):
            for side in ("native", "coworld"):
                run_comparison_side(run, protocol, group, side)
        return comparison_report(run, protocol)
