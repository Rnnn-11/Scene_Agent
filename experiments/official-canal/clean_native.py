"""Fresh native-only 180-minute diagnostic with the corrected Mify transport."""
import argparse
import copy
import subprocess
from pathlib import Path

from coworld.case_import import load_case
from coworld.comparison_run import native_environment, run_comparison_side
from coworld.workspace import filehash, lock, read, runpath, write

SOURCE = "canal-native180-20261213-001750"
TARGET = "canal-native180-clean-01"
ADAPTER = "5fbd670d4cc6f2478ce19b9e1dfc51f9df87fe9f"
CHANGED = {"runtime/benchmark/native_runner.py", "src/coworld/comparison_run.py"}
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
    new["conclusion_scope"] = "Standalone native diagnostic with corrected Mify credentials"
    new["diagnostic"] = dict(source_protocol_sha256=filehash(source / "frozen.json"),
                             transport_commit=ADAPTER, launcher_sha256=filehash(Path(__file__)),
                             side="native", reuse_workspace=False)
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
        version = subprocess.check_output(["codex", "--version"], text=True).strip()
        if version != protocol["runtime"]["codex"]:
            raise RuntimeError("Codex version differs from the original pilot")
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    launch(parser.parse_args().live)
