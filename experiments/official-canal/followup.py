"""Supplemental blind review followed by a separate 180-minute native pilot."""
import argparse
import copy
import time
from pathlib import Path

from coworld.case_import import load_case
from coworld.comparison_run import run_comparison_side
from coworld.evaluate import native_unrounded_score
from coworld.scene_adapter import ThreeSceneAdapter
from coworld.scene_completion import score_revision
from coworld.workspace import filehash, lock, read, runpath, snapshot, verified, write

PAIR = "official-canal-xiaomi-wan-t2v-20261213-001750"
REC = "canal-recovery-20261213-001750"
REV = "4a8daeb6e3c8418161597e7d1724426095ed7514b26e24ad89c35591d2ef7714"
SCORE = "workspace/judge/r00/score.json"


def pin(path, record):
    if path.exists():
        if read(path) != record:
            raise RuntimeError(f"Existing inputs differ: {path}")
    else:
        write(path, record)


def result(folder):
    judgment = read(folder / SCORE)
    flags = judgment["acceptance_results"]
    return dict(score=str(native_unrounded_score(judgment)), passed=judgment["passed"],
                must={f"must{i}": flags.get(f"must{i}") for i in range(1, 13)},
                path=str(folder / SCORE), sha256=filehash(folder / SCORE))


def followup():
    pair, rec = runpath(PAIR), runpath(REC)
    proof = runpath("canal-blind-20261213-001750")
    extended = runpath("canal-native180-20261213-001750")
    protocol = read(pair / "frozen.json")
    native = pair / "group-01/native"
    case = load_case("scn_hard_canal_town")
    if (protocol != read(pair / "protocol.json") or protocol["status"] != "frozen"
            or protocol["case"]["content_sha256"] != case["content_sha256"]
            or protocol["sides"]["native"]["max_minutes"] != 60
            or read(native / "status.json")["status"] != "delivered"
            or read(rec / "recovery.json")["protocol_sha256"] != filehash(pair / "frozen.json")):
        raise RuntimeError("Check frozen pilot, original submission and recovery provenance")
    for name, expected in protocol["implementation"].items():
        if filehash(Path(name)) != expected:
            raise RuntimeError(f"Frozen file mismatch: {name}")
    selected = read(rec / "completion/delivery.json")["snapshot"]
    if selected["revision"] != REV or selected["case_id"] != case["case_id"]:
        raise RuntimeError("Unexpected selected CoWorld revision")
    source = verified(rec, selected)
    cfg = protocol["configuration"]
    new = copy.deepcopy(protocol)
    new["sides"]["native"]["max_minutes"] = 180
    extended.mkdir(exist_ok=True)
    proof.mkdir(exist_ok=True)
    pin(extended / "frozen.json", new)
    pin(proof / "inputs.json", dict(scope="diagnostic", revision=REV,
        protocol=filehash(pair / "frozen.json"), native180=filehash(extended / "frozen.json")))
    pin(proof / "case.json", case)
    final = snapshot(proof, source, case["case_id"])
    source = verified(proof, final)
    print("Reopening selected CoWorld snapshot", REV)
    path = proof / "native-reopen/reopen.json"
    gate = read(path) if path.exists() else ThreeSceneAdapter(cfg).reopen(source, path.parent)
    if gate["status"] != "pass":
        raise RuntimeError(f"Reopen failed: {path}")
    (proof / ".shared-model-budget").touch()
    scoring = {**cfg, "budgets": {**cfg["budgets"], "model_calls": 1}}
    print("Independent CoWorld evaluation", proof)
    score_revision(proof, source, final, proof, scoring, case)
    report = dict(scope="diagnostic", coworld=result(proof), native60=result(native / "independent"))
    pin(proof / "comparison60.json", report)
    print("Independent scores", report)
    # Never silently rerun an interrupted native generation.
    cell = extended / "group-01/native"
    marker = extended / "launch.json"
    if not marker.exists() and not cell.exists():
        print("Starting fresh native 180-minute diagnostic", extended)
        write(marker, {"started": time.time(), "protocol": filehash(extended / "frozen.json")})
        run_comparison_side(extended, new, 1, "native")
    status = cell / "status.json"
    if not status.exists() or read(status)["status"] not in ("delivered", "system_failed"):
        raise RuntimeError(f"Native run already attempted. Inspect {cell} before any retry")
    report["native180"] = (result(cell / "independent") if read(status)["status"] == "delivered"
                           else dict(status="system_failed", score="0"))
    pin(extended / "diagnostic.json", report)
    print("Diagnostic results", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", required=True)
    parser.parse_args()
    with lock(Path("runs").resolve() / ".canal-followup-001750.lock"):
        followup()
