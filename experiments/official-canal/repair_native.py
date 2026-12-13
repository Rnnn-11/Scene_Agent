"""Isolate the assembled Xiaomi 180-minute workspace. Never alter or resubmit the original."""
import argparse
import json
import subprocess
from pathlib import Path

from coworld.case_import import load_case
from coworld.comparison_run import native_environment
from coworld.evaluate import native_unrounded_score
from coworld.scene_adapter import ThreeSceneAdapter
from coworld.scene_completion import score_revision
from coworld.workspace import copy_source, describe, filehash, lock, read, runpath, snapshot, verified, write

ORIGIN = "canal-native180-20261213-001750"
TARGET = "canal-native180-repair-20261213-001750"
WORKER = Path("runtime/benchmark/repair_workspace.py")
ERROR = "Load XM_API_KEY from the server's private credential file."


def diagnose(live):
    original = runpath(ORIGIN)
    engine = original / "group-01/native/engine"
    protocol = read(original / "frozen.json")
    native = protocol["sides"]["native"]
    cfg = protocol["configuration"]
    case = load_case("scn_hard_canal_town")
    if (protocol != read(original / "protocol.json")
            or protocol["case"]["content_sha256"] != case["content_sha256"]
            or native["max_minutes"] != 180 or protocol["runtime"]["model_transport"] != "mify/responses"):
        raise RuntimeError("Unexpected diagnostic protocol")
    source = engine / "benchmark/runs" / case["case_id"]
    spec = read(source / "spec.json")
    if (spec["constraints"]["must_have"] != case["must_have"]
            or spec["prompt"].strip() != case["prompt"].strip()
            or spec["backends"]["generator"] != f"codex:{cfg['codex']['model']}@{cfg['codex']['effort']}"):
        raise RuntimeError("Unexpected source spec")
    target = runpath(TARGET)
    env = native_environment(target, protocol, cfg)
    command = [native["python"], WORKER.resolve()]
    subprocess.run([*command, source], env=env, check=True)
    errors = [line for line in (engine / "native.log").read_text().splitlines()
              if "repair attempt" in line and ERROR in line]
    print("Repair calls rejected before model execution:", len(errors))
    events = source / "events.jsonl"
    if events.is_file():
        with events.open() as stream:
            for line in stream:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if event.get("event") == "build.done":
                    print("Native build", {k: event.get(k) for k in ("ok", "lint_errors", "error")})
    if not live:
        print("Benchmark complete:", (engine / "benchmark/results.json").is_file())
        return
    if not errors or not (engine / "benchmark/results.json").is_file():
        raise RuntimeError("Require logged credential failure and completed native benchmark before repair")
    for name, expected in protocol["implementation"].items():
        if name not in ("runtime/benchmark/native_runner.py", "src/coworld/comparison_run.py"):
            if filehash(Path(name)) != expected:
                raise RuntimeError(f"Frozen implementation changed: {name}")
    with lock(target.parent / f".{target.name}.lock"):
        if target.exists():
            raise RuntimeError(f"Existing diagnostic retained, no duplicate calls: {target}")
        target.mkdir()
        base = snapshot(target, source, case["case_id"])
        work = target / "workspace"
        copy_source(verified(target, base), work)
        limit = min(len(errors), 3, spec["budget"]["max_repair_attempts"])
        if limit < 1:
            raise RuntimeError("No authorized repair attempts")
        write(target / "inputs.json", dict(scope="diagnostic_only", origin=ORIGIN,
              protocol_sha256=filehash(original / "frozen.json"), source=base,
              transport=filehash(WORKER.with_name("native_runner.py")), worker=filehash(WORKER),
              launcher=filehash(Path(__file__)), failed_calls=len(errors), max_attempts=limit))
        print("Diagnostic copy", target, "max repair attempts", limit)
        subprocess.run([*command, work, "--attempts", str(limit)], env=env, check=True)
        after = describe(work)
        if any(after[k] != base[k] for k in ("spec_sha256", "plan_sha256")):
            raise RuntimeError("Repair changed the spec or plan")
        proof = target / "independent"
        write(proof / "case.json", case)
        final = snapshot(proof, work, case["case_id"])
        checked = verified(proof, final)
        if ThreeSceneAdapter(cfg).reopen(checked, proof / "native-reopen")["status"] != "pass":
            raise RuntimeError("Isolated reopen failed")
        (proof / ".shared-model-budget").touch()
        scoring = {**cfg, "budgets": {**cfg["budgets"], "model_calls": 1}}
        judgment = score_revision(proof, checked, final, proof, scoring, case)
        result = dict(scope="diagnostic_only", source=base["revision"], snapshot=final,
                      score=str(native_unrounded_score(judgment)), passed=judgment["passed"],
                      acceptance=judgment["acceptance_results"])
        write(target / "diagnostic.json", result)
        print("Diagnostic repair score", result["score"], target / "diagnostic.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    diagnose(parser.parse_args().live)
