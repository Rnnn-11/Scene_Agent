import json
import random
import shutil
import statistics
import subprocess
import tempfile
import time
from decimal import Decimal, InvalidOperation
from pathlib import Path

from .adapters.codex import CodexAgent, invoke_with_transient_retry
from .adapters.flux import LocalFlux
from .adapters.image_api import ImageAPI
from .adapters.wan import WanVace
from .experiment_runner import experiment_summary
from .harness import Harness
from .loop import Loop, fork
from .reference import video_adapter
from .workspace import (
    Failure,
    config,
    copy_source,
    filehash,
    read,
    runpath,
    verified,
    write,
)


def native_unrounded_score(judgment):
    """Read the pinned native rubric's pre-display-rounding capped score."""
    try:
        scoring = json.loads(judgment['raw'], parse_float=Decimal)
        raw = scoring['caps']['overall']
        if type(raw) not in (int, Decimal):
            raise ValueError('score is not a JSON number')
        score = Decimal(raw)
        display = Decimal(str(judgment['overall']))
        if not score.is_finite() or not Decimal(0) <= score <= Decimal(1):
            raise ValueError('score is out of range')
        if not display.is_finite() or display != Decimal(str(round(float(score), 4))):
            raise ValueError('capped score and displayed score disagree')
    except (KeyError, TypeError, ValueError, InvalidOperation) as exc:
        raise Failure('invalid_score', 'missing or inconsistent unrounded native score') from exc
    return score


def anonymous(ws, out, round):
    src = ws / f"judge/r{round:02}"
    out.mkdir(parents=True, exist_ok=True)
    for p in src.glob("img_*.png"):
        shutil.copyfile(p, out / p.name)
    brief = (
        (src / "brief.md")
        .read_text()
        .replace(str(src.resolve()), ".")
        .replace(str(ws.resolve()), ".")
    )
    (out / "brief.md").write_text(brief)
    return out


def score_workspace(cfg, ws, out, round, snap, live, repeat=0, *, temporal=None):
    if not live:
        fixture = (
            Path("tests/fixtures/upstream/judgments")
            / snap["tree_sha256"]
            / f"{repeat}.json"
        )
        if not fixture.exists():
            raise Failure("missing_review", str(fixture))
        record = read(fixture)
        if (
            record["plan_sha256"] != snap["plan_sha256"]
            or record["spec_sha256"] != snap["spec_sha256"]
        ):
            raise Failure("fixture_mismatch", snap["revision"])
    harness = Harness(cfg["verse"])
    local = cfg.get("diagnostic_local_judge") and round == 0
    if local:
        from .world.local_judge import prepare
        evidence = prepare(ws, out, cfg)
    else:
        harness.run("judge", ws, round, log=out / "judge.json")
    packet = anonymous(ws, out / "packet", round)
    if local:
        brief_path = packet / "brief.md"
        original = evidence["workspace"]
        brief_path.write_text(brief_path.read_text().replace(original + "/judge/r00", ".").replace(original, "."))
        print("Scoring", out, "views:", evidence["observation"]["numbers"]["n_views"], flush=True)
    if temporal is not None:
        with (packet / "brief.md").open("a") as brief:
            brief.write("\n\n## Independent timing evidence\n")
            brief.write(json.dumps(temporal["report"], ensure_ascii=False))
            brief.write("\nCompare the numbered timing frames in order. A missing, ambiguous, or "
                        "inconclusive trace cannot establish a motion or clearance requirement.\n")
        for i, image in enumerate(temporal["frames"]):
            shutil.copyfile(image, packet / f"timing_{i:02}.png")
    dest = ws / f"judge/r{round:02}/judgment.json"
    if live:
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            shutil.copytree(packet, folder, dirs_exist_ok=True)
            answer = invoke_with_transient_retry(
                CodexAgent(cfg, True),
                "judge",
                folder,
                out / "call",
                {"brief": (packet / "brief.md").read_text()},
                images=sorted(folder.glob("*.png")),
            )
            write(
                dest,
                json.loads(
                    answer.strip().removeprefix("```json").removesuffix("```").strip()
                ),
            )
    else:
        write(dest, record["judgment"])
    obs = harness.run(
        "score", ws, round, log=out / "score-observation.json", require=False
    )
    if obs["status"] == "tool_error" or not dest.with_name("score.json").is_file():
        raise Failure("tool_error", str(out))
    return read(dest.with_name("score.json"))


def judge_candidate(run, cfg, folder, n, report, state):
    try:
        rec = score_workspace(cfg, folder / "workspace", folder / "judge", n, {}, True)
        report.score_ref = f"../workspace/judge/r{n:02}/score.json"
        report.measurements["score"] = rec["overall"]
        parent = state.get("current_score", state["baseline_score"])
        if parent is None:
            raise Failure("missing_review", "parent score")
        if rec["overall"] < parent - cfg["validation"]["score_tolerance"] or not all(
            v for k, v in rec["acceptance_results"].items() if k.startswith("must")
        ):
            report.verdict = "reject"
            report.findings.append("score_or_must_regression")
        else:
            state["current_score"] = rec["overall"]
    except (Failure, ValueError) as e:
        report.verdict = "pending"
        report.findings.append(str(e))
    write(folder / "validation/report.json", report.model_dump())
    return report


def cells(protocol, stage):
    rng = random.Random(protocol["order_seed"])
    for case in protocol["stages"][stage]["cases"]:
        for block in protocol["stages"][stage]["blocks"]:
            arms = list(protocol["arms"])
            if protocol.get("adaptive_comparator"):
                arms.append("adaptive")
            rng.shuffle(arms)
            for arm in arms:
                yield case, block, arm


def report(run):
    root = run / "evaluation"
    rows = [json.loads(s) for s in (root / "cells.jsonl").read_text().splitlines() if s]
    scored = [r["score"] for r in rows if r["score"] is not None]
    summary = experiment_summary(rows)
    write(root / "summary.json", summary)
    pairs = {(r["case_id"], r["block"], r["arm"]): r["score"] for r in rows}
    diffs = [
        s - pairs[c, b, "code-only"]
        for (c, b, a), s in pairs.items()
        if a == "both" and s is not None and pairs.get((c, b, "code-only")) is not None
    ]
    text = [
        "# 配对评测记录",
        "",
        f"阶段 `{rows[0]['stage']}`。预注册 {len(rows)} 个 cell，取得独立评分或评分重放 {len(scored)} 个。",
        "",
        "|题目|块|实验臂|状态|总分|耗时（秒）|费用（美元）|",
        "|---|---:|---|---|---:|---:|---:|",
    ]
    for r in rows:
        text.append(
            f"|{r['case_id']}|{r['block']}|{r['arm']}|{r['status']}|{r['score'] if r['score'] is not None else '缺失'}|{r['wall_s']:.2f}|{r['usd']}|"
        )
    if scored:
        text += [
            "",
            f"评分均值 {statistics.mean(scored):.4f}，中位数 {statistics.median(scored):.4f}。",
        ]
    text += [
        "",
        f"D − A 配对差值 {diffs}，配对数 {len(diffs)}。缺失评分按零计的敏感性均值为 {sum(scored) / len(rows):.4f}。",
        "",
        "离线行使用固定编辑响应和参考媒体，独立裁判结果按源码树、原题和计划哈希重放。真实试点需要实际模型参考及裁判。",
    ]
    text += [
        "",
        "|组别|已评分 / 注册|均值|样本标准差|工程失败率|有记录的平均费用|平均轮数|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, metrics in summary["arms"].items():
        text.append(
            f"|{arm}|{metrics['n']} / {metrics['cells']}|{metrics['mean']}|{metrics['stdev']}|"
            f"{metrics['engineering_failure_rate']:.1%}|{metrics['usd_mean_known']}|{metrics['rounds_mean']}|"
        )
    text += [
        "",
        "|配对对比|有效配对|平均差|95% 配对 Bootstrap 区间|双侧符号翻转 p|",
        "|---|---:|---:|---|---:|",
    ]
    for name, result in summary["contrasts"].items():
        text.append(
            f"|{name}|{result['n']}|{result['mean']}|{result['bootstrap_95']}|{result['p_two_sided']}|"
        )
    text += [
        "",
        f"每个配对块基线的 A/A 评分极差 {summary['aa_ranges']}。",
        "完整维度均值、资源用量和覆盖情况见 summary.json。",
    ]
    measured = [r for r in rows if r.get("attempts")]
    if measured:
        text += [
            "",
            "|实验臂|验证通过 / 尝试|几何与材质|有效参考 / 子请求|裁判重复分|已核实原题项|",
            "|---|---:|---|---:|---|---:|",
        ]
        for row in measured:
            attempts = row["attempts"]
            intents = sorted(
                {
                    k
                    for a in attempts
                    for k in a["measurements"]
                    if k in ("appearance", "geometry")
                }
            )
            children = [c for ref in row["references"] for c in ref["children"]]
            valid = sum(
                c["status"] == "succeeded"
                and not any(
                    x["metadata"].get("invalid_as_evidence") for x in c["artifacts"]
                )
                for c in children
            )
            judges = row.get("scores", [])
            checklist = [
                v
                for j in judges
                for k, v in j["acceptance_results"].items()
                if k.startswith("must")
            ]
            text.append(
                f"|{row['arm']}|{sum(a['verdict'] == 'accept' for a in attempts)} / {len(attempts)}|{', '.join(intents)}|{valid} / {len(children)}|{', '.join(str(j['overall']) for j in judges)}|{sum(checklist)} / {len(checklist)}|"
            )
        text += [
            "",
            f"源码可运行 {len(measured)} / {len(rows)}，获得提交 {sum(bool(r.get('accepted')) for r in rows)} / {len(rows)}。",
        ]
    aa = root / "frozen/aa.json"
    if aa.exists():
        repeat = read(aa)
        text += [
            "",
            f"共享 r00 的 A/A 重复分为 {repeat['scores']}，绝对差 {repeat['absolute_difference']:.4f}。",
        ]
    for error in dict.fromkeys(r.get("reason") for r in rows if r.get("reason")):
        text += ["", str(error)]
    (root / "report.md").write_text("\n".join(text) + "\n")
    return dict(
        cells=len(rows),
        scored=len(scored),
        paired_differences=diffs,
        report=str(root / "report.md"),
    )


def evaluate(run, experiment, stage, cfg, live):
    if stage != "offline" and not live:
        raise Failure("live_required", stage)
    protocol = config(experiment)
    checkpoint = protocol.get("checkpoint")
    if checkpoint is not None and protocol["judge_repeats"] < 2:
        raise Failure(
            "invalid_protocol", "checkpoint requires repeated endpoint scoring"
        )
    root = run / "evaluation"
    frozen = root / "frozen"
    frozen.mkdir(parents=True, exist_ok=True)
    rubric = Path(cfg["verse"]) / "harness/codeverse3d/judges/rubrics/scene.yaml"
    freeze = {
        "protocol": protocol,
        "config": cfg,
        "rubric_sha256": filehash(rubric),
        "stage": stage,
        "prompt_hashes": {
            p.name: filehash(p)
            for p in Path(__file__).with_name("prompts").glob("*.md")
        },
    }
    if (frozen / "protocol.json").exists() and read(frozen / "protocol.json") != freeze:
        raise Failure("protocol_drift", str(frozen))
    write(frozen / "protocol.json", freeze)
    blocked = {}
    if live:
        video, video_config = video_adapter(cfg)
        modes = {
            "image": LocalFlux(cfg["flux"])
            if cfg["image"].get("backend") == "flux"
            else ImageAPI(cfg["image"]),
            "video": video,
        }
        for mode, adapter in modes.items():
            try:
                adapter.preflight()
                if isinstance(adapter, WanVace):
                    adapter.gpu()
                if (
                    mode == "video"
                    and cfg["budgets"]["gpu_seconds"] < cfg[video_config]["timeout_s"]
                ):
                    raise Failure("budget_exceeded", "video GPU budget")
                if (
                    mode == "image"
                    and cfg["image"].get("backend") == "flux"
                    and cfg["budgets"]["gpu_seconds"] < cfg["flux"]["timeout_s"]
                ):
                    raise Failure("budget_exceeded", "FLUX GPU budget")
                if (
                    mode == "image"
                    and cfg["image"].get("backend") != "flux"
                    and cfg["budgets"]["usd"] < cfg["image"]["reserve_usd"]
                ):
                    raise Failure("budget_exceeded", "image API budget")
            except (Failure, OSError, subprocess.SubprocessError) as error:
                blocked[mode] = str(error)
    rows = []
    for case, block, arm in cells(protocol, stage):
        start = time.monotonic()
        row = dict(
            stage=stage,
            case_id=case,
            block=block,
            arm=arm,
            status="pending",
            score=None,
            wall_s=0,
            usd=0,
            score_source="independent_live" if live else "recorded_judgment",
            tokens=None,
            gpu_seconds=0,
            scores=[],
            baseline_revision=None,
        )
        cell = None
        try:
            source = {
                "scn_easy_japanese_garden": "smoke",
                "scn_med_coastal_village": "coastal-base",
            }.get(case)
            if source and block == 0 and (runpath(source) / "base.json").exists():
                parent = runpath(source)
                row["baseline_revision"] = read(parent / "base.json")["revision"]
                freeze_scene(
                    frozen, case, block, parent, read(parent / "base.json"), cfg
                )
            else:
                parent = run / f"base-{case}-{block}"
            from .query import ARMS

            allowed_arm = "both" if arm == "adaptive" else arm
            errors = [blocked[mode] for mode in ARMS[allowed_arm] if mode in blocked]
            if errors:
                raise Failure("blocked_live", " / ".join(errors))
            if not (parent / "base.json").exists():
                from .baseline import baseline

                baseline(parent, case, cfg, live, "loop")
            base = read(parent / "base.json")
            row["baseline_revision"] = base["revision"]
            freeze_file = frozen / f"{case}-{block}.json"
            if freeze_file.exists() and read(freeze_file) != base:
                raise Failure("baseline_drift", str(parent))
            write(freeze_file, base)
            freeze_scene(frozen, case, block, parent, base, cfg)
            cell = run / f"cells/{case}/{block}/{arm}"
            if not cell.exists():
                fork(parent, cell)
            backend = "live-stack" if live else "fixture"
            cell_cfg = {**cfg, "adaptive": arm == "adaptive"}
            if checkpoint:
                cell_cfg["checkpoint"] = checkpoint
            if "reference_rounds" in protocol:
                cell_cfg["reference_rounds"] = protocol["reference_rounds"]
            state = Loop(cell_cfg).run(
                cell,
                allowed_arm,
                backend,
                resume=read(cell / "run.json")["status"] != "ready",
                live=live,
            )
            head = read(cell / "head.json")
            selection = None
            if checkpoint:
                selection = read(cell / "checkpoints/best.json")
                head = selection["snapshot"]
                row["provisional"] = selection["provisional"]
                row["aa_scores"] = [
                    r["overall"]
                    for r in read(cell / "checkpoints/baseline.json")["scores"]
                ]
            row["rounds"] = state["completed_round"]
            row.update(
                head_revision=head["revision"],
                accepted=head["revision"] != base["revision"],
                cell_ref=str(cell.relative_to(run)),
            )
            attempts = [
                read(p)
                for p in sorted(cell.glob("rounds/r*/attempt-*/validation/report.json"))
            ]
            row["attempts"] = [
                {
                    "verdict": r["verdict"],
                    "findings": r["findings"],
                    "measurements": r["measurements"],
                }
                for r in attempts
            ]
            row["references"] = [
                read(p)
                for p in sorted(cell.glob("rounds/r*/attempt-*/refs/result.json"))
            ]
            row["runnable"] = True
            row["gate_pass_rate"] = sum(
                r["verdict"] == "accept" or "checkpoint" in r["measurements"]
                for r in attempts
            ) / max(1, len(attempts))
            children = [x for result in row["references"] for x in result["children"]]
            row["valid_references"] = sum(
                x["status"] == "succeeded"
                and not any(
                    a["metadata"].get("invalid_as_evidence") for a in x["artifacts"]
                )
                for x in children
            )
            row["requested_references"] = len(children)
            row["gpu_seconds"] = sum(
                x["usage"].get("elapsed_s", 0)
                for x in children
                if x["actual_profile"]
                in (
                    "solar-four-step",
                    "solar-eight-gpu-bf16",
                    "flux-klein-local",
                    "wan21-vace-1.3b",
                )
            )
            charges = [x["usage"].get("charged_usd") for x in children]
            row["usd"] = None if any(v is None for v in charges) else sum(charges)
            row["seed_block"] = block
            row["codex_seed"] = None
            if state["status"] != "complete":
                raise Failure("incomplete", state["status"])
            for rep in range(
                protocol["judge_repeats"] if selection is None or live else 0
            ):
                dest = cell / f"eval-judge-{rep}"
                ws = dest / "workspace"
                copy_source(verified(cell, head), ws)
                rec = score_workspace(cfg, ws, dest, 0, head, live, rep)
                row["scores"].append(
                    {
                        k: rec[k]
                        for k in ("overall", "scores", "acceptance_results", "passed")
                    }
                )
            if selection is not None and not live:
                row["scores"] = [
                    {
                        k: rec[k]
                        for k in ("overall", "scores", "acceptance_results", "passed")
                    }
                    for rec in selection["scores"]
                ]
            if selection is not None and selection["provisional"]:
                row.update(
                    status="provisional",
                    reason="Missing independent repeat at endpoint",
                )
            elif row["scores"]:
                row.update(
                    status="scored" if live else "fixture_replay",
                    score=statistics.mean(s["overall"] for s in row["scores"]),
                )
        except (Failure, OSError, ValueError) as exc:
            row.update(status=getattr(exc, "code", "tool_error"), reason=str(exc))
        if cell is not None and cell.exists():
            usage = [
                event["usage"]
                for path in cell.rglob("events.jsonl")
                for line in path.read_text().splitlines()
                if (event := json.loads(line)).get("type") == "turn.completed"
                and "usage" in event
            ]
            if usage:
                row["tokens"] = sum(
                    event.get("input_tokens", 0) + event.get("output_tokens", 0)
                    for event in usage
                )
        row["wall_s"] = time.monotonic() - start
        rows.append(row)
        (root / "cells.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        )
    summary = report(run)
    if blocked:
        raise Failure("blocked_live", str(root / "report.md"))
    if live and summary["scored"] != len(rows):
        raise Failure("incomplete", str(root / "report.md"))
    return summary


def freeze_scene(root, case, block, parent, base, cfg):
    folder = root / f"{case}-{block}"
    folder.mkdir(parents=True, exist_ok=True)
    ws = verified(parent, base)
    for file in ("spec.json", "plan.json"):
        dest = folder / file
        if dest.exists() and filehash(dest) != filehash(ws / file):
            raise Failure("baseline_drift", str(dest))
        shutil.copyfile(ws / file, dest)
    plan = read(ws / "plan.json")
    write(
        folder / "views.json",
        {
            "authored": plan["cameras"],
            "times_s": [0.0, 1.5],
            "overview": "upstream judge-pack",
            "detail": "upstream contact crop",
            "render_size": [1024, 576],
            "original_must_have": read(parent / "case.json")["must_have"],
            "acceptance": plan["acceptance"],
        },
    )
    shutil.copyfile(
        Path(cfg["verse"]) / "harness/codeverse3d/judges/rubrics/scene.yaml",
        folder / "scene.yaml",
    )
