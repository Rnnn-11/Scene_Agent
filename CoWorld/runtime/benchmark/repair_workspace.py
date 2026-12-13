"""Native build and bounded repair of a diagnostic copy. Run with pinned native Python."""
import argparse
from pathlib import Path
from types import SimpleNamespace

from codeverse3d.agents import registry
from codeverse3d.contracts.plan import ScenePlan
from codeverse3d.contracts.spec import Spec
from codeverse3d.cost.instrument import run_ledger
from codeverse3d.orchestrator import RunState
from codeverse3d.proc import EventLog
from codeverse3d.tracks.repair import build_with_repair
from codeverse3d.tracks.scene import SceneTrack
from codeverse3d.workspace import Workspace
from native_runner import install_transport


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("--attempts", type=int, choices=range(4), default=0)
    args = parser.parse_args()
    install_transport()
    ws = Workspace(args.workspace.resolve())
    spec = Spec.model_validate_json(ws.spec_path.read_text())
    plan = ScenePlan.model_validate_json(ws.plan_path.read_text())
    agent = registry._build_agent(spec.backends.generator)
    probe = SimpleNamespace(ws=ws, job=SimpleNamespace(env={}))
    if not agent.build_env(probe).get("XM_API_KEY"):
        raise RuntimeError("Mify credential unavailable to the native repair agent")
    print("Native agent credential check OK")
    if not args.attempts:
        return
    ws.create()
    track = SceneTrack(agent=agent)
    with run_ledger(ws.root, run="diagnostic-native-repair"):
        ctx = track.build_context(spec, ws, EventLog(ws.events_path), RunState.load_or_new(ws, resume=False))
        ctx.plan = plan
        track.ensure_materialized(ctx)
        ws.commit("Unmodified diagnostic input")
        result = build_with_repair(ctx, round_index=0, label="diagnostic",
                                   max_attempts=min(args.attempts, spec.budget.max_repair_attempts))
        ws.write_json(ws.root.parent / "repair.json", result)
        print("Native build and lint", result.ok, "repair attempts", len(result.attempts))
        if not result.ok:
            raise SystemExit("Native build or lint failed. Inspect repair.json")


if __name__ == "__main__":
    main()
