"""Overnight 3-Model Phase 2 SceneVerse-SA Benchmark Runner (ELV-02 Full Scene, 0-8s).

Runs GPT-6.2-Astra, Qwen4-Max, and MiniMax-M4 sequentially on the exact same verified
locked 6-DoF geometric prior (ViPE + DA3NESTED-GIANT-LARGE), capturing per-model wall time,
token breakdown, BVH audit, visual alignment metrics (EdgeIoU/SSIM/RGB_MAE/LPIPS),
WebGL WASD preview_scene.glb, exact-pose final_film.mp4 + side_by_side_compare.mp4,
and incrementally writing a consolidated morning Markdown & JSON report.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


FULL_SCENE_PROMPT = (
    "Reconstruct the COMPLETE 360-degree industrial Space Elevator Ground Launch Complex (ELV-02) "
    "from The Wandering Earth II (0.0s-8.0s continuous camera sweep) at cinema-grade procedural detail, "
    "strictly aligned to the locked recovered 6-DoF camera trajectory and metric point-cloud prior. "
    "Build the FULL enclosed environment (not a front-only cutout) so free WASD 360-degree exploration "
    "looks convincing from every angle:\n"
    "1. Monumental twin steel lattice guide towers flanking the elevator shaft, rising high into the overcast "
    "arctic sky with multi-tier X-braced trusses, vertical guide rails, tensioned tether cables, service landings, "
    "stairwells, and red aviation warning beacons.\n"
    "2. Complete multi-deck heavy orbital elevator cabin 'ELV-02' docked inside the gantry: riveted armored "
    "white/grey hull panels, recessed observation windows, crisp 'ELV' / '02' stenciled markings, roof gantry "
    "clamps/antennas, interior bulkhead silhouettes behind glass, and underside multi-nozzle rocket booster bells.\n"
    "3. Elevated crew boarding catwalk bridges spanning from left/right service towers to the cabin doors, "
    "complete with safety handrails, grated decks, floodlight masts, umbilical power/cryo hoses, and armored "
    "boarding personnel figures.\n"
    "4. Ground concrete launch apron, recessed flame/blast deflector trench directly beneath the carriage, "
    "cryogenic exhaust vents with localized steam/vapor plumes (NO infinite world volume shader!), heavy mobile "
    "gantry cranes, propellant storage tanks, cargo containers, perimeter industrial buildings, and distant "
    "coastal/horizon backdrop structures under moody cold overcast daylight."
)


def _format_report(results: list[dict[str, Any]], prior_info: dict[str, Any]) -> str:
    lines = [
        "# SceneVerse-SA Phase 2 三模型整夜实测汇总报告（《流浪地球 2》ELV-02 完整场景 0–8s）",
        "",
        f"- **生成时间**: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **共享几何先验**: backend=`{prior_info.get('backend', 'unknown')}`, "
        f"frames=`{prior_info.get('num_frames', '?')}`, "
        f"path_length=`{prior_info.get('camera_path_length_m', '?')}m`, "
        f"healthy=`{prior_info.get('healthy', '?')}`",
        "- **评测设定**: 三模型共享完全一致的锁定 6-DoF 逐帧相机轨线与米制点云先验；统一由 `nxai/gpt-6.2-astra` 担任双序反偏置盲审裁判；每模型均自动导出 WebGL WASD `.glb`、原帧率 `final_film.mp4` 与 `side_by_side_compare.mp4`。",
        "",
        "## 1. 核心指标对比总表",
        "",
        "| 模型 | 状态 | 总耗时 (s / min) | 总 Token (新输入 / 缓存 / 输出 / 推理) | 调用/轮次 | 采纳轮次 | 网格数 | 三角面数 | BVH 缺陷 | EdgeIoU | SSIM | RGB_MAE | LPIPS | GLB 漫游 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        s = r.get("summary") or {}
        tok = s.get("tokens") or {}
        inv = s.get("final_inventory") or {}
        defs = s.get("final_defects") or {}
        al = s.get("final_alignment") or {}
        wall = r.get("wall_s", s.get("total_wall_s", 0.0))
        def_str = (
            f"O:{defs.get('overlap',0)} F:{defs.get('floating',0)} B:{defs.get('out_of_bounds',0)}"
            if defs else "-"
        )
        tok_str = (
            f"{tok.get('total',0):,} ({tok.get('uncached_input',0):,} / {tok.get('cache_read',0):,} / "
            f"{tok.get('output',0):,} / {tok.get('reasoning',0):,})"
            if tok.get("total") else "-"
        )
        glb_ok = "YES" if (s.get("final_outputs") or {}).get("preview_scene_glb") else "NO"
        lines.append(
            f"| **{r['label']}** (`{r['model_slug']}`) | {r['status']} | "
            f"{wall:.1f}s ({wall/60:.1f}m) | {tok_str} | {tok.get('calls',0)}/{tok.get('turns',0)} | "
            f"{s.get('accepted_round', '-')} | {inv.get('mesh_instances', 0):,} | "
            f"{inv.get('instanced_triangles', 0):,} | {def_str} | "
            f"{al.get('mean_edge_iou', '-') } | {al.get('mean_ssim', '-')} | "
            f"{al.get('mean_rgb_mae', '-')} | {al.get('mean_lpips', '-')} | {glb_ok} |"
        )

    lines.append("")
    lines.append("## 2. 分模型详细记录与产物路径")
    lines.append("")
    for r in results:
        s = r.get("summary") or {}
        fo = s.get("final_outputs") or {}
        lines.append(f"### {r['label']} (`{r['model_slug']}`)")
        lines.append(f"- **Workspace**: `{r['workspace']}`")
        lines.append(f"- **状态**: `{r['status']}` (exit={r.get('returncode')}, wall={r.get('wall_s', 0):.1f}s)")
        if r.get("error"):
            lines.append(f"- **错误信息**: `{r['error']}`")
        if fo:
            lines.append(f"- **成片 MP4**: `{fo.get('final_film_mp4', '-')}`")
            lines.append(f"- **原片 vs 重建对比 MP4**: `{fo.get('side_by_side_compare_mp4', '-')}`")
            lines.append(f"- **WASD 预览 GLB**: `{fo.get('preview_scene_glb', '-')}`")
        revs = s.get("revision_history") or []
        if revs:
            lines.append("- **多轮重检历史**:")
            for rv in revs:
                v = rv.get("verdict") or {}
                al = rv.get("alignment") or {}
                lines.append(
                    f"  - `{rv.get('round')}`: accepted=`{rv.get('accepted')}`, "
                    f"judge=`{v.get('candidate_wins',0)}:{v.get('parent_wins',0)}` (p={v.get('sign_test_p')}), "
                    f"EdgeIoU={al.get('mean_edge_iou')}, SSIM={al.get('mean_ssim')}, "
                    f"defects={rv.get('audit')}"
                )
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--c3d-root", required=True)
    p.add_argument("--prior-obs-dir", required=True, help="Verified Stage-0 observations/ directory to reuse")
    p.add_argument("--blender-bin", required=True)
    p.add_argument("--codex-bin", required=True)
    p.add_argument("--python-bin", default=sys.executable)
    p.add_argument("--refine-rounds", type=int, default=2)
    p.add_argument("--eval-preset", default="draft")
    p.add_argument("--final-preset", default="judge")
    p.add_argument("--seq-stride", type=int, default=1)
    p.add_argument("--max-workers", type=int, default=2)
    p.add_argument("--models", default="gpt62,qwen4max,minimaxm4")
    args = p.parse_args()

    c3d_root = Path(args.c3d_root).resolve()
    runs_root = c3d_root / "runs"
    prior_obs = Path(args.prior_obs_dir).resolve()
    diag_p = prior_obs / "diagnostics.json"
    prior_info = json.loads(diag_p.read_text(encoding="utf-8")) if diag_p.is_file() else {}

    all_specs = {
        "gpt62": {
            "label": "GPT-6.2-Astra",
            "slug": "nxai/gpt-6.2-astra",
            "owner_effort": "high",
            "author_effort": "medium",
            "ws_name": "elv02_p2_gpt62_astra",
        },
        "qwen4max": {
            "label": "Qwen4-Max",
            "slug": "tongyi/qwen4-max",
            "owner_effort": "default",
            "author_effort": "default",
            "ws_name": "elv02_p2_qwen4_max",
        },
        "minimaxm4": {
            "label": "MiniMax-M4",
            "slug": "minimax/MiniMax-M4",
            "owner_effort": "default",
            "author_effort": "default",
            "ws_name": "elv02_p2_minimax_m4",
        },
    }
    selected = [k.strip() for k in args.models.split(",") if k.strip() in all_specs]
    summary_json = runs_root / "elv02_p2_overnight_summary.json"
    report_md = runs_root / "elv02_p2_overnight_report.md"

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = f"{c3d_root / 'sa_ext'}:{env.get('PYTHONPATH', '')}".rstrip(":")
    env["PATH"] = f"{Path(args.codex_bin).parent}:{env.get('PATH', '')}"

    results_by_key: dict[str, dict[str, Any]] = {}
    if summary_json.is_file():
        try:
            prev = json.loads(summary_json.read_text(encoding="utf-8"))
            for item in prev.get("results") or []:
                if isinstance(item, dict) and item.get("key"):
                    results_by_key[item["key"]] = item
        except Exception:
            pass
    order = ["gpt62", "qwen4max", "minimaxm4"]
    for key in selected:
        spec = all_specs[key]
        ws = runs_root / spec["ws_name"]
        ws.mkdir(parents=True, exist_ok=True)
        run_log = ws / "overnight_driver.log"
        print(f"\n{'='*72}\n[OVERNIGHT] Starting {spec['label']} ({spec['slug']}) -> {ws}\n{'='*72}", flush=True)

        cmd = [
            args.python_bin, "-u", "-m", "scene_anything.sa_orchestrator",
            "--workspace", str(ws),
            "--prompt", FULL_SCENE_PROMPT,
            "--reuse-observations", str(prior_obs),
            "--c3d-root", str(c3d_root),
            "--blender-bin", args.blender_bin,
            "--codex-bin", args.codex_bin,
            "--owner-model", spec["slug"],
            "--owner-effort", spec["owner_effort"],
            "--author-model", spec["slug"],
            "--author-effort", spec["author_effort"],
            "--judge-model", "nxai/gpt-6.2-astra",
            "--max-workers", str(args.max_workers),
            "--refine-rounds", str(args.refine_rounds),
            "--eval-preset", args.eval_preset,
            "--final-preset", args.final_preset,
            "--seq-stride", str(args.seq_stride),
            "--relight-demo",
            "--resume-existing-authors",
        ]
        if (ws / "briefs" / "scene_graph.json").is_file():
            cmd.append("--resume-from-plan")
        if (ws / "revisions" / "r00" / "bvh_audit.json").is_file() and (ws / "revisions" / "r00" / "renders" / "render_result.json").is_file():
            cmd += ["--skip-r00-authors", "--resume-from-r00-review"]
        t0 = time.monotonic()
        rec: dict[str, Any] = {
            "key": key,
            "label": spec["label"],
            "model_slug": spec["slug"],
            "workspace": str(ws),
            "status": "running",
            "returncode": None,
            "wall_s": 0.0,
            "error": None,
            "summary": None,
        }
        try:
            with open(run_log, "w", encoding="utf-8") as lf:
                lf.write(f"$ {' '.join(cmd)}\n\n")
                lf.flush()
                proc = subprocess.run(cmd, cwd=str(c3d_root), env=env, stdout=lf, stderr=subprocess.STDOUT, text=True)
            rec["returncode"] = proc.returncode
            rec["wall_s"] = round(time.monotonic() - t0, 2)
            sum_p = ws / "sa_run_summary.json"
            if sum_p.is_file():
                rec["summary"] = json.loads(sum_p.read_text(encoding="utf-8"))
            if proc.returncode == 0:
                rec["status"] = "SUCCESS"
            else:
                rec["status"] = "FAILED"
                tail = run_log.read_text(encoding="utf-8", errors="replace")[-1000:]
                rec["error"] = tail.splitlines()[-1] if tail.splitlines() else f"exit {proc.returncode}"
        except Exception as exc:
            rec["wall_s"] = round(time.monotonic() - t0, 2)
            rec["status"] = "ERROR"
            rec["error"] = str(exc)

        results_by_key[key] = rec
        ordered_results = [results_by_key[k] for k in order if k in results_by_key]
        print(f"[OVERNIGHT] Finished {spec['label']}: status={rec['status']} wall={rec['wall_s']}s", flush=True)
        # Incremental save after every model so morning report is always up-to-date
        summary_json.write_text(json.dumps({"prior": prior_info, "results": ordered_results}, indent=2, ensure_ascii=False), encoding="utf-8")
        report_md.write_text(_format_report(ordered_results, prior_info), encoding="utf-8")

    print(f"\n[OVERNIGHT] ALL MODELS FINISHED -> {report_md}", flush=True)


if __name__ == "__main__":
    main()
