import argparse
import json
import subprocess
import sys
from pathlib import Path

from pydantic import ValidationError

from .baseline import baseline
from .capture import Capture
from .case_import import load_case
from .contracts import CaseSpec, PatchPlan, VisualEvidence
from .diagnosis import diagnose
from .doctor import doctor
from .evaluate import evaluate, report
from .loop import Loop, fork, stage
from .query import ARMS, template
from .reference import generate
from .validate import Validator
from .workspace import (
    Failure,
    config,
    contained,
    describe,
    read,
    runpath,
    verified,
    write,
)


def parser():
    p = argparse.ArgumentParser(prog="coworld")
    p.add_argument("--config", default="configs/mvp.yaml")
    sub = p.add_subparsers(dest="cmd", required=True)
    gen = sub.add_parser("generate")
    source = gen.add_mutually_exclusive_group()
    source.add_argument("--prompt")
    source.add_argument("--case", help="Use a hash-verified registered upstream case.")
    gen.add_argument("--run", required=True)
    gen.add_argument("--resume", action="store_true")
    gen.add_argument("--live", action="store_true")
    gen.add_argument("--prepare-only", action="store_true")
    gen.add_argument("--complete", action="store_true", help="Review, repair and publish the best reopened scene.")
    gen.add_argument("--backend", choices=("auto", "blender"), default=None)
    export = sub.add_parser("export-blender", help="Export a complete native scene without API calls.")
    source3 = export.add_mutually_exclusive_group(required=True)
    source3.add_argument("--workspace", type=Path)
    source3.add_argument("--from-run")
    export.add_argument("--run", required=True)
    gen.add_argument("--world-library", type=Path)
    learn = sub.add_parser("learn-recipes", help="Collect recurring SDK parameters from approved deliveries.")
    learn.add_argument("--from-run", action="append", required=True)
    learn.add_argument("--run", required=True)
    versions = gen.add_mutually_exclusive_group()
    gen.add_argument("--specialists", action="store_true", help="Enable V4 district, building, environment and motion specialists.")
    versions.add_argument("--v5", action="store_true", help="Run CoWorld V5 native Blender workflow (token-only accounting).")
    versions.add_argument("--v4", action="store_true", help="Run the complete layered workflow and independent judgment.")
    gen.add_argument("--ablation", choices=("C", "D", "E", "F", "G", "Q0", "Q1", "Q2", "Q3", "E0", "E1", "E2", "E3"), default=None, help="V5/V5.3.1 experiment arm (Q0-Q3 paired main table, E0-E3 modality, or legacy C-G).")
    gen.add_argument("--shared-s3-baseline", help="Path to frozen neutral S3 baseline directory shared across Q0-Q3.")
    gen.add_argument("--video-backend", choices=("solar_single_gpu", "worldrender_single_gpu"), default=None, help="Single-GPU local video world model backend.")
    gen.add_argument("--video-mock", action="store_true", help="Use explicit offline mock video adapter for unit tests.")
    gen.add_argument("--extension", choices=("Q3_WM0", "W0", "W1", "W2", "W3", "W4", "W5", "W6", "W7", "H1", "H2", "H3", "H4", "H5", "H6", "H7", "H8"), default=None, help="Tier-2 extension profile (strictly reported separately from Tier-1 main table).")
    gen.add_argument("--enable-diagnosis", action="store_true", help="Enable Wave 3 gated counterfactual diagnosis (Tier-2 extension).")
    gen.add_argument("--enable-joint-tx", action="store_true", help="Enable Wave 3 multi-object joint transactions (Tier-2 extension).")
    gen.add_argument('--perf', action='store_true', help='Record stage, render and model timings')
    gen.add_argument('--fast', action='store_true', help='Auto-size CPU workers and cache identical captures')
    gen.add_argument('--p7', action='store_true', help='P6 plus compressed contexts, focused inspection and retry scheduling')
    gen.add_argument('--p9', action='store_true', help='Autonomous holon workflow with WM0, Qwen and optional E3 Solar')
    gen.add_argument('--p9-actions', type=int, help='P9 discretionary action budget (default 32)')
    gen.add_argument('--p8', action='store_true', help='P7 acceleration plus bounded full-asset design and review for Q3/E3.')
    gen.add_argument('--p6', action='store_true', help='Enable P6 designed builds and mandatory asset audits on Q3/E3.')
    gen.add_argument('--p5', action='store_true', help='Enable P5 directed asset builds and scene review on Q3/E3.')
    gen.add_argument('--p4', choices=list('ABCD'), nargs='?', const='D',
                      help='P4 A active views, B graded review, C both, D both with incremental review')
    gen.add_argument("--p3", action="store_true", help="Use bounded P3 feedback, quantity evidence and blind swap audits.")
    gen.add_argument("--enable-wm0", "--wm0", action="store_true", help="Enable dynamic multi-shot FLUX.1-dev WM0 concept ideation before planning.")
    gen.add_argument("--flux-weights", help="Path to local FLUX.1-dev checkpoint for Q3_WM0 extension.")
    gen.add_argument("--flux-python", help="Path to CUDA Python for local FLUX.1-dev.")
    gen.add_argument("--flux-mock", action="store_true", help="Use explicit offline mock FLUX.1-dev for Q3_WM0 unit tests.")
    gen.add_argument("--qwen-weights", help="Path to local Qwen-Image-Edit weights (e.g. /dev/shm/Qwen-Image-Edit).")
    gen.add_argument("--qwen-python", help="Path to CUDA Python for Qwen daemon worker.")
    gen.add_argument("--qwen-mock", action="store_true", help="Use mock Qwen daemon for offline verification.")
    gen.add_argument("--max-calls", type=int, help="V4 total Codex call cap including the final judge.")
    status = sub.add_parser("status", help="Read lifecycle, generation, task and call progress.")
    status.add_argument("--run", required=True)
    versions.add_argument("--v3", action="store_true", help="Use hierarchical native generation and active review.")
    gen.add_argument("--coverage-repair", action="store_true", help="Inspect peripheral views and try a scoped repair during completion.")
    survey = sub.add_parser("inspect-coverage", help="Render independent internal views without model calls.")
    src = survey.add_mutually_exclusive_group(required=True)
    src.add_argument("--from-run", help="Inspect the selected completion snapshot of a previous run.")
    src.add_argument("--workspace", type=Path)
    survey.add_argument("--plan", type=Path)
    survey.add_argument("--run", required=True)
    blockout = sub.add_parser("review-blockout")
    blockout.add_argument("--run", required=True)
    blockout.add_argument("--from-run", required=True)
    blockout.add_argument("--revision")
    blockout.add_argument("--live", action="store_true")
    comparison = sub.add_parser("report-prompt-comparison")
    comparison.add_argument("--run", required=True)
    comparison.add_argument("--protocol", required=True)
    comparison_run = sub.add_parser("run-prompt-comparison")
    comparison_run.add_argument("--run", required=True)
    comparison_run.add_argument("--protocol", required=True)
    comparison_run.add_argument("--group", type=int, required=True)
    comparison_run.add_argument("--side", choices=("native", "coworld"), required=True)
    pairs = sub.add_parser("run-pairs", help="Run or resume a frozen serial pilot or comparison.")
    pairs.add_argument("--run", required=True)
    pairs.add_argument("--live", action="store_true", required=True)
    region = sub.add_parser("refine-region")
    region.add_argument("--run", required=True)
    region.add_argument("--from-run", required=True)
    region.add_argument("--review", type=Path, required=True)
    region.add_argument("--target", action="append", required=True)
    region.add_argument("--trial-criterion", help="Run an isolated trial on one unresolved blockout criterion.")
    region.add_argument("--resume", action="store_true")
    region.add_argument("--live", action="store_true")
    doc = sub.add_parser("doctor")
    doc.add_argument("--write", default="runs/preflight.json")
    cases = sub.add_parser("cases")
    cases.add_argument("action", choices=["verify"])
    cases.add_argument("--catalog", default="configs/cases.yaml")
    diagnosis = sub.add_parser("diagnose")
    diagnosis.add_argument("--run", required=True)
    diagnosis.add_argument("--score", required=True)
    for name in (
        "baseline",
        "capture",
        "reference",
        "patch",
        "validate",
        "loop",
        "eval",
    ):
        c = sub.add_parser(name)
        c.add_argument("--run", required=True)
        if name in ("baseline", "reference", "patch", "loop", "eval"):
            c.add_argument("--live", action="store_true")
        if name == "baseline":
            c.add_argument("--case", required=True)
            c.add_argument("--judge", choices=["loop", "skip"], default="loop")
        elif name == "capture":
            c.add_argument("--revision", default="head")
            c.add_argument(
                "--profile", choices=["solar-landscape"], default="solar-landscape"
            )
        elif name == "reference":
            c.add_argument("--from-run")
            c.add_argument(
                "--mode", choices=["skip", "image", "video", "both"], required=True
            )
            c.add_argument(
                "--backend",
                choices=["fixture", "image-api", "flux", "solar", "live-stack"],
                default="fixture",
            )
        elif name == "patch":
            c.add_argument(
                "--from",
                dest="source",
                choices=["latest-reference"],
                default="latest-reference",
            )
            c.add_argument("--stage-only", action="store_true")
            c.add_argument("--backend", choices=["fixture", "live-stack"])
        elif name == "validate":
            c.add_argument("--candidate", choices=["latest"], default="latest")
        elif name == "loop":
            c.add_argument("--from-run")
            c.add_argument("--arm", choices=list(ARMS), default="both")
            c.add_argument(
                "--backend", choices=["fixture", "live-stack"], default="fixture"
            )
            c.add_argument("--resume", action="store_true")
            c.add_argument("--adaptive", action="store_true", default=None)
        elif name == "eval":
            c.add_argument("action", choices=["run", "report"])
            c.add_argument("--experiment", default="configs/experiment.yaml")
            c.add_argument(
                "--stage", choices=["offline", "pilot", "extended"], default="offline"
            )
            c.add_argument("--from-records", action="store_true")
    return p


def execute(a):
    if a.cmd == "status":
        from .world.pipeline import status
        return status(runpath(a.run))
    if a.cmd == "run-pairs":
        from .comparison_run import run_pairs
        return run_pairs(runpath(a.run))
    cfg = config(a.config)
    if a.cmd == "learn-recipes":
        from .world.library import learn
        return learn([runpath(r) for r in a.from_run],runpath(a.run))
    if a.cmd == "export-blender":
        from .scene_adapter import BlenderSceneAdapter
        workspace = a.workspace
        if a.from_run:
            parent = runpath(a.from_run)
            delivery = parent / "completion/delivery.json"
            snap = read(delivery)["snapshot"] if delivery.exists() else read(parent / "head.json")
            workspace = verified(parent, snap)
        dest = runpath(a.run)
        return {"path": str(dest/"scene.blend"), **BlenderSceneAdapter().export(workspace, dest, cfg)}
    if a.cmd == "inspect-coverage":
        from .scene_coverage import inspect_scene, write_gallery
        from .scene_records import ScenePlan
        out = runpath(a.run)
        if out.exists():
            raise Failure("run_exists", str(out))
        if a.from_run:
            if a.plan:
                raise Failure("invalid_config", "a saved delivery already includes its plan")
            parent = runpath(a.from_run)
            scene = read(parent / "completion/delivery.json")["snapshot"]
            workspace, plan = verified(parent, scene), parent / "scene-plan.json"
        elif a.plan:
            workspace, plan = a.workspace, a.plan
        else:
            raise Failure("invalid_config", "provide --plan with --workspace")
        inspection = inspect_scene(workspace, out, ScenePlan.model_validate(read(plan)), cfg)
        return {"path": str(out / "coverage.json"), "gallery": str(write_gallery(out, inspection)),
                "regions": inspection["regions"]}
    if a.cmd == "generate":
        if not (a.v3 or a.v4):
            from .v5 import V5Config, run_v5
            if a.max_calls is not None:
                raise Failure("invalid_config", "V5 uses token-only accounting (track_only); --max-calls is not used")
            from .v5.live_drivers import make_live_drivers, model_settings
            if a.backend not in (None,"auto","blender"):
                raise Failure("incompatible_backend","V5 supports Blender only")
            run = runpath(a.run)
            frozen = read(run/"v5-config.json") if a.resume and (run/"v5-config.json").is_file() else {}
            case = load_case(a.case) if a.case else frozen.get("case")
            v5_cfg = V5Config(
                arm=a.ablation or frozen.get("arm","G"),case=case,
                model_config_frozen=model_settings(cfg),
                qwen_weights=a.qwen_weights or frozen.get("qwen_weights"),
                qwen_python=a.qwen_python or frozen.get("qwen_python"),
                qwen_mock=a.qwen_mock or frozen.get("qwen_mock",False),
                shared_s3_baseline=a.shared_s3_baseline or frozen.get("shared_s3_baseline"),
                video_backend=a.video_backend or frozen.get("video_backend"),
                video_mock=a.video_mock or frozen.get("video_mock", False),
                extension_profile=a.extension or frozen.get("extension_profile"),
                enable_counterfactual_diagnosis=a.enable_diagnosis or frozen.get("enable_counterfactual_diagnosis", False),
                enable_joint_transactions=a.enable_joint_tx or frozen.get("enable_joint_transactions", False),
                p3=a.p3 or frozen.get("p3", False),
                perf=a.perf or frozen.get("perf", False),
                fast=a.fast or frozen.get("fast", False),
                p7=a.p7 or frozen.get("p7", False),
                p9=a.p9 or frozen.get("p9", False),
                p9_actions=a.p9_actions if a.p9_actions is not None else frozen.get("p9_actions", 32),
                p8=a.p8 or frozen.get("p8", False),
                p6=a.p6 or frozen.get("p6", False),
                p5=a.p5 or frozen.get("p5", False),
                p4=a.p4 or frozen.get("p4"),
                enable_wm0=a.enable_wm0 or frozen.get("enable_wm0", False),
                flux_weights=a.flux_weights or frozen.get("flux_weights"),
                flux_python=a.flux_python or frozen.get("flux_python"),
                flux_mock=a.flux_mock or frozen.get("flux_mock", False),
            )
            prompt_text = a.prompt if a.prompt is not None else (case or {}).get("prompt")
            if not a.prepare_only and not a.live:
                raise Failure("live_required","V5 execution requires --live or --prepare-only")
            drivers = make_live_drivers(run, v5_cfg)
            if "blender_sandbox" in cfg:
                drivers.backend_cfg = {"sandbox": cfg["blender_sandbox"]}
            return run_v5(run, prompt_text, v5_cfg, drivers,
                          resume=a.resume, prepare_only=a.prepare_only)
        a.backend = a.backend or "threejs"
        if a.backend == "auto":
            raise Failure("invalid_config", "--backend auto requires --v5")
        if a.specialists and not a.v4:
            raise Failure("invalid_config", "--specialists requires --v4")
        if a.world_library:
            from .world.library import freeze
            if not (a.v3 or a.v4):
                raise Failure("invalid_config","--world-library requires --v3 or --v4")
            cfg["world_library"] = freeze(a.world_library)
        if a.v4:
            from .world.pipeline import execute as run_pipeline, settings
            cfg = settings(cfg, backend=a.backend, max_calls=a.max_calls, specialists=a.specialists)
            return run_pipeline(runpath(a.run), a.prompt, cfg, resume=a.resume, live=a.live,
                                prepare_only=a.prepare_only, case_id=a.case)
        if a.max_calls is not None:
            raise Failure("invalid_config", "--max-calls requires --v4")
        if a.v3:
            from .world.scheduler import configure
            configure(cfg)
        if a.coverage_repair:
            if not a.complete:
                raise Failure("invalid_config", "--coverage-repair requires --complete")
            cfg["coverage_repair"] = True
        from .generation import generate_scene

        run = runpath(a.run)
        if a.complete and not a.prepare_only and not a.live:
            raise Failure("live_required", "complete generation uses live scene review")
        state = generate_scene(run, a.prompt, cfg, live=a.live,
                               resume=a.resume, prepare_only=a.prepare_only, case_id=a.case)
        if a.complete and not a.prepare_only:
            from .scene_completion import complete_scene

            state = complete_scene(run, cfg)
        if a.backend in ("blender","both") and not a.prepare_only:
            from .scene_adapter import BlenderSceneAdapter
            snap = state["snapshot"] if a.complete else read(run/"head.json")
            dest = run/"blender"/snap["revision"]
            result = BlenderSceneAdapter().export(verified(run, snap), dest, cfg)
            return {"source": state, "blender": result, "path": str(dest/"scene.blend")}
        return state
    if a.cmd == "review-blockout":
        from .blockout_review import review_blockout

        return review_blockout(runpath(a.run), runpath(a.from_run), a.revision, cfg, live=a.live)
    if a.cmd == "report-prompt-comparison":
        from .prompt_comparison import comparison_report

        return comparison_report(runpath(a.run), config(a.protocol))
    if a.cmd == "run-prompt-comparison":
        from .comparison_run import run_comparison_side

        return run_comparison_side(runpath(a.run), config(a.protocol), a.group, a.side)
    if a.cmd == "refine-region":
        from .region_generation import refine_region

        return refine_region(runpath(a.run), runpath(a.from_run), a.review, a.target,
                             cfg, live=a.live, resume=a.resume, trial_criterion=a.trial_criterion)
    if a.cmd == "doctor":
        result = doctor(cfg, Path(a.write))
        if result["engineering"] != "ready":
            raise Failure("preflight_failed", a.write)
        return {k: v for k, v in result.items() if k != "checks"} | {"report": a.write}
    if a.cmd == "cases":
        return {
            cid: CaseSpec.model_validate(
                load_case(cid, a.catalog, repo=Path(cfg["verse"]))
            ).content_sha256
            for cid in config(a.catalog)
        }
    run = runpath(a.run)
    if a.cmd == "diagnose":
        head = read(run / "head.json")
        source = verified(run, head)
        score = Path(a.score).resolve()
        judge_workspace = next(
            (
                p
                for p in score.parents
                if (p / "spec.json").is_file() and (p / "plan.json").is_file()
            ),
            None,
        )
        if judge_workspace is None or describe(judge_workspace) != describe(source):
            raise Failure("stale_revision", "score workspace differs from head")
        state = read(run / "run.json")
        capture = contained(run, state["capture_ref"])
        manifest = read(capture / "manifest.json")
        views = (
            capture.glob("rgb-*.png")
            if manifest["revision"] == head["revision"]
            else ()
        )
        return diagnose(
            head,
            contained(run, head["registry_ref"]),
            score,
            views,
            run / "run.json",
        ).model_dump()
    if a.cmd == "baseline":
        return baseline(run, a.case, cfg, a.live, a.judge)
    if a.cmd == "eval":
        return (
            report(run)
            if a.action == "report"
            else evaluate(run, a.experiment, a.stage, cfg, a.live)
        )
    if getattr(a, "from_run", None):
        if getattr(a, "resume", False):
            raise Failure(
                "invalid_arguments", "--resume and --from-run are mutually exclusive"
            )
        fork(runpath(a.from_run), run)
    if not (run / "head.json").exists():
        raise Failure("missing_run", str(run))
    state = read(run / "run.json")
    head = read(run / "head.json")
    capdir = contained(run, state["capture_ref"])
    if a.cmd == "loop":
        if not a.resume and not a.from_run:
            raise Failure("invalid_arguments", "use --from-run or --resume")
        if a.adaptive is not None:
            cfg["adaptive"] = a.adaptive
        elif a.resume and state.get("adaptive"):
            cfg["adaptive"] = True
        return Loop(cfg).run(run, a.arm, a.backend, a.resume, a.live)
    if a.cmd == "capture":
        if a.revision not in ("head", head["revision"]):
            raise Failure("stale_revision", a.revision)
        dest = run / "captures" / head["revision"] / a.profile
        manifest = Capture(cfg).export(verified(run, head), dest, head["revision"])
        state["capture_ref"] = str(dest.relative_to(run))
        write(run / "run.json", state)
        return {
            "capture": str(dest / "manifest.json"),
            "capture_id": manifest["capture_id"],
            "coverage": manifest["coverage"],
        }
    if a.cmd == "reference":
        if (a.backend == "solar" and a.mode != "video") or (
            a.backend in ("image-api", "flux") and a.mode != "image"
        ):
            raise Failure("unsupported_condition", a.mode)
        cap = read(capdir / "manifest.json")
        q = template(
            a.mode,
            cap,
            read(run / "case.json")["prompt"]
            + " Preserve camera and layout; refine target timber surfaces and joins.",
        )
        dest = (
            run
            / "queries"
            / f"request-{len(list((run / 'queries').glob('request-*'))):04}"
        )
        result = generate(run, q, a.mode, capdir, dest, cfg, a.backend, a.live)
        state["latest_reference"] = str(dest.relative_to(run))
        write(run / "run.json", state)
        if result["status"] != "succeeded":
            raise Failure(
                "blocked_live"
                if result["status"] == "unavailable"
                else result["status"],
                str(dest / "result.json"),
            )
        return {"status": result["status"], "result": str(dest / "result.json")}
    if a.cmd == "patch":
        ref = contained(run, state["latest_reference"])
        res = read(ref / "result.json")
        if res["status"] != "succeeded":
            raise Failure("reference_failed", str(ref))
        decision = read(ref / "decision.json")
        if any(q["scene_revision"] != head["revision"] for q in decision["requests"]):
            raise Failure("stale_revision", str(ref))
        n = state.get("completed_round", 0) + 1
        dest = (
            run
            / f"rounds/r{n:02}/attempt-{len(list((run / f'rounds/r{n:02}').glob('attempt-*')))}"
        )
        dest.mkdir(parents=True)
        write(dest / "base.json", head)
        backend = a.backend or ("live-stack" if a.live else "fixture")
        stage(
            run,
            cfg,
            backend,
            a.live,
            head,
            capdir,
            res["children"],
            dest,
            ["appearance", "geometry"],
        )
        state["candidate_ref"] = str(dest.relative_to(run))
        write(run / "run.json", state)
        return {"status": "staged", "candidate": str(dest)}
    if a.cmd == "validate":
        dest = contained(run, state["candidate_ref"])
        plan = PatchPlan.model_validate(read(dest / "patch/plan.json"))
        ev = [VisualEvidence.model_validate(x) for x in read(dest / "evidence.json")]
        n = state.get("completed_round", 0) + 1
        v = Validator(cfg).check(
            run, head, dest / "workspace", plan, ev, dest / "validation", n
        )
        if v.verdict != "accept":
            raise Failure(v.verdict, str(dest / "validation/report.json"))
        return v.model_dump()


def main():
    args = parser().parse_args()
    try:
        result = execute(args)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (
        Failure,
        ValidationError,
        OSError,
        subprocess.SubprocessError,
        KeyError,
        ValueError,
    ) as exc:
        print(
            json.dumps(
                {"status": getattr(exc, "code", "tool_error"), "error": str(exc)},
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        sys.exit(1)
    finally:
        is_v5 = args.cmd=="generate" and not (args.v3 or args.v4)
        if not is_v5 and getattr(args, "run", None) and args.cmd not in ("status", "run-pairs", "eval", "diagnose", "refine-region", "inspect-coverage", "export-blender", "learn-recipes"):
            from .audit import summarize

            if args.run.isidentifier() or all(
                c.isalnum() or c in "_-" for c in args.run
            ):
                summarize(runpath(args.run), config(args.config))


if __name__ == "__main__":
    main()
