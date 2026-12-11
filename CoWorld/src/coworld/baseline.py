import shutil
from pathlib import Path

from .adapters.codex import CodexAgent
from .capture import Capture
from .case_import import init_args, load_case
from .contracts import CaseSpec
from .harness import Harness
from .workspace import (
    Failure,
    canonical,
    describe,
    digest,
    read,
    snapshot,
    verified,
    write,
)


def baseline(run, case_id, cfg, live, judge):
    if (run / "base.json").exists():
        base = read(run / "base.json")
        if base["case_id"] != case_id:
            raise Failure("run_exists", str(run))
        verified(run, base)
        return read(run / "run.json")
    case = load_case(case_id, repo=Path(cfg["verse"]))
    CaseSpec.model_validate(case)
    write(run / "case.json", case)
    prior = list((run / "rounds/r00").glob("attempt-*"))
    dest = run / f"rounds/r00/attempt-{len(prior)}"
    ws = dest / "workspace"
    ws.mkdir(parents=True)
    h = Harness(cfg["verse"])
    h.run("init", ws, args=init_args(case), log=dest / "init.json")
    context = Path(cfg["verse"]) / "harness/skills"
    agent = CodexAgent(cfg, live)
    if live:
        agent.invoke(
            "plan",
            ws,
            dest / "agent-plan",
            {
                "case": case,
                "contract": (
                    context / "3dcodeverse/references/plan-scene.md"
                ).read_text(),
            },
            edit=True,
        )
    else:
        kinds = {
            "scn_easy_japanese_garden": "garden",
            "scn_med_coastal_village": "coast",
        }
        if case_id not in kinds:
            raise Failure("fixture_missing", case_id)
        fixes = Path("tests/fixtures/scenes")
        src = fixes / kinds[case_id]
        # init stamps its current time. A replay materializes the registered source
        # record only after the newly imported prompt, options and language match.
        fresh = read(ws / "spec.json")
        frozen = read(src / "spec.json")
        if {k: v for k, v in fresh.items() if k != "created_at"} != {
            k: v for k, v in frozen.items() if k != "created_at"
        }:
            raise Failure("fixture_mismatch", "imported spec differs from the original")
        shutil.copyfile(src / "spec.json", ws / "spec.json")
        shutil.copyfile(src / "plan.json", ws / "plan.json")
    h.run("validate-plan", ws, log=dest / "validate-plan.json")
    if live:
        agent.invoke(
            "build",
            ws,
            dest / "agent-build",
            {
                "scene_contract": (
                    context / "3d-lang-scene-threejs/SKILL.md"
                ).read_text()
            },
            edit=True,
        )
    else:
        shutil.copytree(src / "src", ws / "src", dirs_exist_ok=True)
        shutil.copytree(fixes / "common", ws / "src", dirs_exist_ok=True)
    for tool in ("build", "check", "scene-probe", "check-placement", "scene-views"):
        h.run(
            tool,
            ws,
            args=["--cameras", "authored"] if tool == "scene-views" else [],
            log=dest / (tool + ".json"),
        )
    rev = digest(canonical([case_id, describe(ws), None]))
    Capture(cfg).export(ws, dest / "capture", rev)
    s = snapshot(run, ws, case_id, registry=read(dest / "capture/registry.json"))
    state = dict(
        status="baseline",
        revision=rev,
        case_id=case_id,
        backend="live-stack" if live else "fixture",
        capture_ref=str((dest / "capture").relative_to(run)),
        judge_status="not_requested",
    )
    if judge == "loop":
        from .evaluate import score_workspace

        record = score_workspace(cfg, ws, dest / "independent-judge", 0, s, live)
        state.update(
            baseline_score=record["overall"],
            judge_status="pass" if record["passed"] else "negative",
            judge_ref=str((ws / "judge/r00/score.json").relative_to(run)),
        )
        if not all(
            v for k, v in record["acceptance_results"].items() if k.startswith("must")
        ):
            write(run / "run.json", {**state, "status": "negative"})
            raise Failure("missing_must", str(ws / "judge/r00/score.json"))
    write(run / "base.json", s)
    write(run / "head.json", s)
    write(run / "run.json", state)
    return state
