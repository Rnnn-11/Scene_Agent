"""Fresh native-only 180-minute diagnostic with the corrected Mify transport."""
import argparse
import copy
from contextlib import ExitStack
from decimal import Decimal
import os
import shutil
import subprocess
from pathlib import Path

from coworld.case_import import load_case
from coworld.comparison_run import native_environment, run_comparison_side
from coworld.scene_adapter import ThreeSceneAdapter
from coworld.scene_completion import score_revision
from coworld.temporal import PASSAGE
from coworld.workspace import filehash, lock, read, runpath, snapshot, verified, write
from followup import REC, REV, result

SOURCE = "canal-native180-20261213-001750"
TARGET = "canal-native180-clean-01"
ADAPTER = os.getenv("CANAL_ADAPTER_COMMIT")
HERE = Path(__file__).resolve().parent
CHANGED = {"runtime/benchmark/native_runner.py", "src/coworld/comparison_run.py",
           "src/coworld/temporal.py", "runtime/capture/trajectory.mjs"}
PROBE = """
from pathlib import Path
from types import SimpleNamespace
import os, sys
sys.path.insert(0, str(Path("runtime/benchmark").resolve()))
from native_runner import install_transport
from codeverse3d.agents import registry
install_transport()
agent = registry._build_agent(sys.argv[1])
session = SimpleNamespace(ws=SimpleNamespace(root=Path.cwd()), job=SimpleNamespace(env={}))
if not agent.build_env(session).get("XM_API_KEY"):
    raise SystemExit("Missing Mify credential for native Codex sessions")
print("Native agent credential check OK")
"""


def freeze(source):
    protocol = read(source / "frozen.json")
    native = protocol["sides"]["native"]
    cfg = protocol["configuration"]
    case = load_case("scn_hard_canal_town")
    if (protocol != read(source / "protocol.json") or protocol["status"] != "frozen"
            or protocol["scope"] != "preliminary" or protocol["groups"] != 1
            or protocol["case"]["id"] != case["case_id"]
            or protocol["case"]["content_sha256"] != case["content_sha256"]
            or len(case["must_have"]) != 12 or protocol["start"] != "empty_workspace"
            or native["commit"] != "42677226a856f645304439f7f28a0529cfa028f5"
            or native["max_minutes"] != 180 or native["rounds"] != 2
            or cfg["codex"]["model"] != "nxai/gpt-6.2-astra" or cfg["codex"]["effort"] != "high"
            or protocol["runtime"]["model_transport"] != "mify/responses"):
        raise RuntimeError("Unexpected native 180-minute source protocol")
    new = copy.deepcopy(protocol)
    files = new["implementation"]
    if not CHANGED.issubset(files):
        raise RuntimeError("Original protocol lacks transport hashes")
    for file, expected in files.items():
        actual = filehash(Path(file))
        if file in CHANGED:
            files[file] = actual
        elif actual != expected:
            raise RuntimeError(f"Unexpected change to frozen file: {file}")
    files["runtime/capture/browser.mjs"] = filehash(Path("runtime/capture/browser.mjs"))
    runtime = new["runtime"]
    wrapper = HERE / "serial/codex"
    judge = cfg["independent_judge"]
    if (judge["model"] != cfg["codex"]["model"] or judge["effort"] != "medium"
            or judge.get("shell_tool") is not False
            or protocol["scoring"]["sampling"]["timing_window_s"] != 1.5
            or protocol["scoring"]["sampling"]["timing_fps"] != 60):
        raise RuntimeError("Unexpected judge or original timing policy")
    if (not ADAPTER or os.getenv("COWORLD_NATIVE_SERIAL") != "1" or
            Path(shutil.which("codex") or "").resolve() != wrapper or
            filehash(HERE / "bin/codex") != runtime["wrapper_sha256"]):
        raise RuntimeError("Missing serial launcher or changed original Mify wrapper")
    runtime.update(base_wrapper_sha256=runtime["wrapper_sha256"], wrapper_sha256=filehash(wrapper),
                   cli_concurrency=1, min_launch_interval_s=5, native_chat_429_cooldown_s=60)
    new["configuration"]["canal_evidence"] = "canal-v2"
    new["scoring"]["sampling"].update(evidence="canal-v2", bank_tiles_per_side=4,
                                      boat_times_s=PASSAGE)
    new["conclusion_scope"] = "Standalone native diagnostic with corrected Mify credentials"
    new["diagnostic"] = dict(source_protocol_sha256=filehash(source / "frozen.json"),
                             transport_commit=ADAPTER, launcher_sha256=filehash(Path(__file__)),
                             side="native", reuse_workspace=False)
    if subprocess.check_output(["codex", "--version"], text=True).strip() != runtime["codex"]:
        raise RuntimeError("Codex version differs from the original pilot")
    return new


def launch(live):
    target = runpath(TARGET)
    with lock(target.parent / f".{TARGET}.lock"):
        if target.exists():
            raise SystemExit(f"Already started. Retaining {target}, no duplicate calls.")
        protocol = freeze(runpath(SOURCE))
        cfg = protocol["configuration"]
        native = protocol["sides"]["native"]
        env = native_environment(target / "group-01/native/engine", protocol, cfg)
        subprocess.run([native["python"], "-c", PROBE, "codex:nxai/gpt-6.2-astra@high"],
                       env=env, check=True)
        if not live:
            print("Preflight OK. No API calls or scene generation.")
            return
        target.mkdir()
        write(target / "frozen.json", protocol)
        print("Starting fresh native 180-minute diagnostic", target)
        report = run_comparison_side(target, protocol, 1, "native")
        row = report["groups"][0]["native"]
        write(target / "diagnostic.json", {"scope": "diagnostic_only", "native": row})
        print("Native diagnostic", row["status"], "score", row["score"], target / "diagnostic.json")


def check_evidence(folder):
    evidence = read(folder / "timing/evidence.json")
    invocation = read(folder / "rating/call/invocation.json")
    images = dict(zip(invocation["images"], invocation["image_sha256"], strict=True))
    if (evidence["version"] != "canal-v2" or not evidence["attachments"]
            or sum(name.startswith("timing_") for name in images) != len(evidence["attachments"])):
        raise RuntimeError("Missing canal-v2 evidence")
    for index, ref in enumerate(evidence["attachments"]):
        name = f"timing_{index:02}.png"
        if (images.get(name) != ref["sha256"] or
                filehash(folder / "rating/packet" / name) != ref["sha256"] or
                filehash(folder / "timing" / ref["file"]) != ref["sha256"]):
            raise RuntimeError(f"Evidence mismatch: {name}")
    return {**result(folder), "evidence": str(folder / "timing/evidence.json"),
            "evidence_sha256": filehash(folder / "timing/evidence.json")}


def paired_review(repair=False):
    """Review only preselected submissions, once per side and scoring version."""
    protocol = freeze(runpath(SOURCE))
    case = load_case(protocol["case"]["id"])
    cfg = protocol["configuration"]
    chosen = read(runpath(REC) / "completion/delivery.json")["snapshot"]
    if chosen["revision"] != REV:
        raise RuntimeError("CoWorld selected submission changed")
    sources = {"coworld": verified(runpath(REC), chosen)}
    reuse = None
    if repair:
        origin = runpath("canal-native180-repair-20261213-001750")
        sources["native"] = verified(origin / "independent", read(origin / "diagnostic.json")["snapshot"])
    else:
        origin = runpath(TARGET)
        native = origin / "group-01/native/independent"
        row = read(origin / "diagnostic.json")["native"]
        if row["status"] == "delivered":
            manifest = read(native / "scene.json")
            sources["native"] = verified(native, {k: manifest[k] for k in chosen})
            if read(origin / "frozen.json") == protocol:
                reuse = check_evidence(native)
        elif row["status"] == "system_failed":
            reuse = {"score": "0", "status": "system_failed", "path": str(origin / "diagnostic.json")}
        else:
            raise RuntimeError("Native submission incomplete")
    dest = runpath(origin.name + "-evidence-v2")
    with lock(dest.parent / f".{dest.name}.lock"):
        if dest.exists():
            raise SystemExit(f"Existing review retained: {dest}")
        dest.mkdir()
        write(dest / "protocol.json", protocol)
        report = dict(scope="diagnostic_only", native_source=origin.name, coworld_source=REV,
                      protocol_sha256=filehash(dest / "protocol.json"))
        if reuse:
            report["native"] = reuse
        for side, source in sources.items():
            if side in report:
                continue
            print("Independent canal-v2 review", side, dest)
            folder = dest / side
            write(folder / "case.json", case)
            snap = snapshot(folder, source, case["case_id"])
            write(folder / "snapshot.json", snap)
            work = verified(folder, snap)
            if ThreeSceneAdapter(cfg).reopen(work, folder / "native-reopen")["status"] != "pass":
                raise RuntimeError(f"Could not reopen {side}")
            (folder / ".shared-model-budget").touch()
            scoring = {**cfg, "budgets": {**cfg["budgets"], "model_calls": 1}}
            score_revision(folder, work, snap, folder, scoring, case)
            report[side] = check_evidence(folder)
        report["delta_coworld_minus_native"] = str(Decimal(report["coworld"]["score"]) -
                                                    Decimal(report["native"]["score"]))
        report["must_have"] = [
            {"id": f"must{i}", "requirement": text,
             **{side: report[side].get("must", {}).get(f"must{i}") for side in ("coworld", "native")}}
            for i, text in enumerate(case["must_have"], 1)]
        write(dest / "diagnostic.json", report)
        print("Diagnostic canal-v2 results", report, dest / "diagnostic.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--native-clean", action="store_true")
    mode.add_argument("--evidence-pair", action="store_true")
    mode.add_argument("--evidence-repair", action="store_true")
    parser.add_argument("--pair", action="store_true")
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    runs = Path("runs").resolve()
    with ExitStack() as stack:
        if args.live:
            print("Waiting for previous canal followup or repair to finish")
            for name in ("canal-serial-v2", "canal-followup-001750", "canal-native180-repair-20261213-001750"):
                stack.enter_context(lock(runs / f".{name}.lock"))
            print("Canal serial queue acquired")

        if args.native_clean:
            launch(args.live)
        if args.live and (args.pair or args.evidence_pair or args.evidence_repair):
            paired_review(args.evidence_repair)
