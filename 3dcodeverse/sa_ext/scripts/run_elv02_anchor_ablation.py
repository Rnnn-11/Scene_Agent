"""Controlled Prompt-Only Geometric-Anchor Ablation for Qwen4-Max & MiniMax-M4.

ZERO modifications to harness/ or scene_anything/.
Provides the exact objective 3D point-cloud scale & anchor measurements (recovered from
observations/pointcloud_prior.ply + cameras_aligned.json) inside the user --prompt,
then runs Qwen4-Max and MiniMax-M4 under identical SceneVerse-SA Phase 2 settings
(same locked DA3 prior, refine_rounds=2, eval=draft, final=judge, seq_stride=1,
judge=nxai/gpt-6.2-astra) to quantify how much geometric-prior anchoring boosts alignment.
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


PROMPT_WITH_ANCHORS = (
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
    "coastal/horizon backdrop structures under moody cold overcast daylight.\n\n"
    "=== OBJECTIVE 3D POINT-CLOUD & CAMERA-RAY GEOMETRIC ANCHORS (LOCKED DA3 WORLD FRAME) ===\n"
    "IMPORTANT: All asset sizes and placements MUST use the locked DA3 reconstruction scale below "
    "(do NOT use unscaled 1:1 meters or you will be ~7x too large and block the locked cameras!):\n"
    "- Recovered Scale Ratio: ~0.14 recovered world units per physical meter "
    "(e.g., a 1.80 m suited human marshal is ~0.252 units tall; a 1.10 m guardrail is ~0.154 units tall).\n"
    "- Primary Gantry Coordinate Frame: rotated by yaw a = +30.5 deg around +Z, anchored at F = (1.07, 11.37):\n"
    "    W(u, v, z) = (1.07 + cos(30.5 deg)*u - sin(30.5 deg)*v, 11.37 + sin(30.5 deg)*u + cos(30.5 deg)*v, z)\n"
    "  where +u runs along the cabin length (left-to-right), +v goes deeper away from the camera, "
    "  the cabin's public front facade faces local -v, and +Z is vertical up.\n"
    "- Ground Apron & Blast Pit Datum: flat concrete apron at z = -0.42; recessed blast/flame trench directly "
    "  under the cabin spanning |u| <= 2.64, |v - 0.98| <= 1.18, floor z = -1.30; harbor quay edge around y = 34.0 "
    "  with water surface at z = -0.75.\n"
    "- Hero 'ELV-02' Cabin Anchor: root centered at W(0.0, 1.02, 0.18), total bounding dimensions approx "
    "  6.32 (along u) x 2.18 (along v) x 2.68 (along z, from thruster bell lips at z=0.18 up to roof/antennas z=2.86).\n"
    "- Twin Lattice Guide Towers Anchors: base feet centered at W(-3.96, 1.02, -0.42) and W(+3.96, 1.02, -0.42), "
    "  footprint approx 1.30 x 1.94, rising to z ~ 16.4 (height ~16.8 units).\n"
    "- Boarding Bridges Anchors: spanning from W(+-4.68, 1.02, 1.07) inward to cabin thresholds W(+-3.16, 1.02, 1.07), "
    "  dimensions approx 1.52 x 0.35 x 0.54.\n"
    "- Foreground Circular Dispatch Balcony Anchor (visible in kf_01 & kf_02): centered at world (0.15, 5.90), "
    "  walking deck at z = 2.06, guardrail height 0.154, with a 0.252-tall suited marshal standing inside the railing.\n"
    "- Camera Clearance Rule: The locked camera sweeps from (0.0, 0.0, 3.19) through (0.64, 3.98, 2.36) and "
    "  (1.14, 5.29, 3.09) down to (4.24, 6.12, 0.03) and up to (4.38, 8.07, 2.36). Keep this camera corridor "
    "  completely unobstructed while matching all silhouettes across kf_00..kf_05.\n"
)


def _format_ablation_report(results: list[dict[str, Any]], baseline_by_key: dict[str, Any]) -> str:
    lines = [
        "# SceneVerse-SA Phase 2 几何锚点提示词消融实验报告（Qwen4-Max & MiniMax-M4，Harness 零改动）",
        "",
        f"- **生成时间**: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "- **实验目的**: 验证「在不修改任何 Harness 代码的前提下，仅在输入 Prompt 中补充由 DA3 点云反解出的客观 3D 尺度比例（`0.14 units/m`）、`30.5°` 偏航角与核心空间锚点」能给 `Qwen4-Max` 和 `MiniMax-M4` 带来多大的对齐与画质跃升。",
        "",
        "## 1. 消融前后核心指标对比表（Baseline vs +PointCloud Anchors）",
        "",
        "| 模型与设定 | 状态 | 耗时 (min) | 总 Token (输出 / 推理) | 采纳轮次 | 网格 / 三角面 | BVH 缺陷 (`浮/沉/穿`) | `EdgeIoU` ↑ | `SSIM` ↑ | `RGB_MAE` ↓ | `LumaDelta` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    def _row(label: str, rec: dict[str, Any]) -> str:
        s = rec.get("summary") or {}
        tok = s.get("tokens") or {}
        inv = s.get("final_inventory") or {}
        defs = s.get("final_defects") or {}
        al = s.get("final_alignment") or {}
        wall_m = float(rec.get("wall_s") or s.get("total_wall_s") or 0.0) / 60.0
        tok_s = f"{tok.get('total',0)/1e6:.2f}M ({tok.get('output',0)/1e3:.0f}k/{tok.get('reasoning',0)/1e3:.0f}k)" if tok.get("total") else "-"
        def_s = f"{defs.get('floating',0)}/{defs.get('sunken',0)}/{defs.get('interpenetration',0)}" if defs else "-"
        return (
            f"| {label} | {rec.get('status','-')} | {wall_m:.1f}m | {tok_s} | {s.get('accepted_round','-')} | "
            f"{inv.get('mesh_instances',0):,} / {inv.get('instanced_triangles',0):,} | {def_s} | "
            f"**{al.get('mean_edge_iou','-')}** | **{al.get('mean_ssim','-')}** | "
            f"{al.get('mean_rgb_mae','-')} | {al.get('mean_luma_delta','-')} |"
        )

    # Reference GPT-6.2-Astra
    if "gpt62" in baseline_by_key:
        lines.append(_row("🏆 **GPT-6.2-Astra (自解点云基准)**", baseline_by_key["gpt62"]))

    for r in results:
        k = r["key"]
        if k in baseline_by_key:
            lines.append(_row(f"{r['label']} (Baseline 无锚点)", baseline_by_key[k]))
        lines.append(_row(f"**{r['label']} (+DA3 锚点 Prompt)**", r))

    lines.append("")
    lines.append("## 2. 产物路径")
    lines.append("")
    for r in results:
        s = r.get("summary") or {}
        fo = s.get("final_outputs") or {}
        lines.append(f"### {r['label']} (+DA3 Anchors)")
        lines.append(f"- Workspace: `{r['workspace']}`")
        lines.append(f"- Status: `{r['status']}` (wall={r.get('wall_s', 0):.1f}s)")
        if r.get("error"):
            lines.append(f"- Error: `{r['error']}`")
        lines.append(f"- Side-by-Side MP4: `{fo.get('side_by_side_compare_mp4', '-')}`")
        lines.append(f"- Final Film MP4: `{fo.get('final_film_mp4', '-')}`")
        lines.append(f"- WASD GLB: `{fo.get('preview_scene_glb', '-')}`")
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--c3d-root", required=True)
    p.add_argument("--prior-obs-dir", required=True)
    p.add_argument("--blender-bin", required=True)
    p.add_argument("--codex-bin", required=True)
    p.add_argument("--python-bin", default=sys.executable)
    p.add_argument("--refine-rounds", type=int, default=2)
    p.add_argument("--eval-preset", default="draft")
    p.add_argument("--final-preset", default="judge")
    p.add_argument("--seq-stride", type=int, default=1)
    p.add_argument("--max-workers", type=int, default=2)
    p.add_argument("--models", default="qwen4max,minimaxm4")
    args = p.parse_args()

    c3d_root = Path(args.c3d_root).resolve()
    runs_root = c3d_root / "runs"
    prior_obs = Path(args.prior_obs_dir).resolve()

    baseline_by_key: dict[str, Any] = {}
    base_sum = runs_root / "elv02_p2_overnight_summary.json"
    if base_sum.is_file():
        try:
            for item in json.loads(base_sum.read_text(encoding="utf-8")).get("results") or []:
                if item.get("key"):
                    baseline_by_key[item["key"]] = item
        except Exception:
            pass

    all_specs = {
        "qwen4max": {
            "label": "Qwen4-Max",
            "slug": "tongyi/qwen4-max",
            "ws_name": "elv02_p2_qwen4_max_anchors",
        },
        "minimaxm4": {
            "label": "MiniMax-M4",
            "slug": "minimax/MiniMax-M4",
            "ws_name": "elv02_p2_minimax_m4_anchors",
        },
    }
    selected = [k.strip() for k in args.models.split(",") if k.strip() in all_specs]
    summary_json = runs_root / "elv02_p2_anchor_ablation_summary.json"
    report_md = runs_root / "elv02_p2_anchor_ablation_report.md"

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = f"{c3d_root / 'sa_ext'}:{env.get('PYTHONPATH', '')}".rstrip(":")
    env["PATH"] = f"{Path(args.codex_bin).parent}:{env.get('PATH', '')}"

    results: list[dict[str, Any]] = []
    for key in selected:
        spec = all_specs[key]
        ws = runs_root / spec["ws_name"]
        ws.mkdir(parents=True, exist_ok=True)
        run_log = ws / "ablation_driver.log"
        print(f"\n{'='*72}\n[ABLATION] Starting {spec['label']} (+DA3 Anchors) -> {ws}\n{'='*72}", flush=True)

        cmd = [
            args.python_bin, "-u", "-m", "scene_anything.sa_orchestrator",
            "--workspace", str(ws),
            "--prompt", PROMPT_WITH_ANCHORS,
            "--reuse-observations", str(prior_obs),
            "--c3d-root", str(c3d_root),
            "--blender-bin", args.blender_bin,
            "--codex-bin", args.codex_bin,
            "--owner-model", spec["slug"],
            "--owner-effort", "default",
            "--author-model", spec["slug"],
            "--author-effort", "default",
            "--judge-model", "nxai/gpt-6.2-astra",
            "--max-workers", str(args.max_workers),
            "--refine-rounds", str(args.refine_rounds),
            "--eval-preset", args.eval_preset,
            "--final-preset", args.final_preset,
            "--seq-stride", str(args.seq_stride),
            "--relight-demo",
            "--resume-existing-authors",
        ]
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

        results.append(rec)
        print(f"[ABLATION] Finished {spec['label']}: status={rec['status']} wall={rec['wall_s']}s", flush=True)
        summary_json.write_text(json.dumps({"results": results}, indent=2, ensure_ascii=False), encoding="utf-8")
        report_md.write_text(_format_ablation_report(results, baseline_by_key), encoding="utf-8")

    print(f"\n[ABLATION] ALL DONE -> {report_md}", flush=True)


if __name__ == "__main__":
    main()
