"""Summary report & interactive side-by-side HTML gallery builder for XM-World batch runs."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any

from harness.server import REPO_ROOT


def collect_metrics(outputs_root: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not outputs_root.exists():
        return records
    for metrics_file in sorted(outputs_root.glob("*/*/metrics.json")):
        if any(part.startswith("_") or part.startswith(".") for part in metrics_file.relative_to(outputs_root).parts):
            continue
        try:
            rec = json.loads(metrics_file.read_text(encoding="utf-8"))
            rec["_rel_dir"] = metrics_file.parent.relative_to(outputs_root).as_posix()
            records.append(rec)
        except Exception:
            continue
    return records


def _new_tokens(rec: dict[str, Any]) -> int:
    tok = rec.get("tokens", {})
    if "new_tokens" in tok:
        return int(tok["new_tokens"])
    return int(tok.get("uncached_input", tok.get("input", 0))) + int(tok.get("answer", 0)) + int(tok.get("reasoning", 0))


def generate_reports(outputs_root: Path) -> tuple[Path, Path]:
    records = collect_metrics(outputs_root)
    md_path = outputs_root / "leaderboard_report.md"
    html_path = outputs_root / "gallery.html"
    outputs_root.mkdir(parents=True, exist_ok=True)

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for rec in records:
        key = (rec.get("model_id", "unknown"), rec.get("mode", "unknown"))
        grouped.setdefault(key, []).append(rec)

    md_lines = [
        "# XM-World Batch Evaluation Report",
        "",
        "| Model | Mode | Valid / Total | Avg Gen Time (s) | Avg New Tokens | Avg Total Tokens | Avg Code Lines | Avg Meshes | Avg Triangles | Avg Semantic Classes | Avg Semantic Cov. | Avg Render FPS |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for (model_id, mode), items in sorted(grouped.items()):
        total = len(items)
        valid_items = [x for x in items if x.get("validation", {}).get("valid")]
        avg_time = sum(x.get("generation_wall_sec", 0.0) for x in items) / max(1, total)
        avg_new_tok = sum(_new_tokens(x) for x in items) / max(1, total)
        avg_tok = sum(x.get("tokens", {}).get("total", 0) for x in items) / max(1, total)
        avg_lines = sum(x.get("code_lines", 0) for x in items) / max(1, total)
        avg_mesh = sum(x.get("validation", {}).get("mesh_count", 0) for x in valid_items) / max(1, len(valid_items))
        avg_tri = sum(x.get("validation", {}).get("triangle_count", 0) for x in valid_items) / max(1, len(valid_items))
        avg_cls = (
            sum(len(x.get("validation", {}).get("semantic_classes", [])) for x in valid_items)
            / max(1, len(valid_items))
        )
        avg_sem = (
            sum(x.get("validation", {}).get("semantic_coverage_ratio", 0.0) for x in valid_items)
            / max(1, len(valid_items))
        )
        avg_fps = (
            sum(x.get("validation", {}).get("render_fps_estimate", 0.0) for x in valid_items)
            / max(1, len(valid_items))
        )
        md_lines.append(
            f"| `{model_id}` | `{mode}` | **{len(valid_items)}/{total}** | "
            f"{avg_time:.1f}s | {int(avg_new_tok):,} | {int(avg_tok):,} | {avg_lines:.0f} | "
            f"{avg_mesh:.0f} | {int(avg_tri):,} | {avg_cls:.1f} | {avg_sem:.1%} | {avg_fps:.1f} |"
        )

    md_lines.extend(["", "## Per-Case Breakdown", ""])
    md_lines.append(
        "| Case ID | Domain | Model | Mode | Valid | Gen Time | Turns (Repairs) | New / Total Tokens | Lines | Meshes (Tris) | Ego Move (1s) | Semantic Classes |"
    )
    md_lines.append("| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |")
    for rec in sorted(records, key=lambda r: (str(r.get("case_id")), str(r.get("model_id")), str(r.get("mode")))):
        val = rec.get("validation", {})
        classes = val.get("semantic_classes", [])
        cls_summary = f"{len(classes)} ({', '.join(classes[:5])})" if classes else "0"
        turns = rec.get("planner_turns", 0)
        repairs = rec.get("repair_cycles", 0)
        new_t = _new_tokens(rec)
        tot_t = rec.get("tokens", {}).get("total", 0)
        md_lines.append(
            f"| `{rec.get('case_id')}` | {rec.get('domain')} | `{rec.get('model_id')}` | `{rec.get('mode')}` | "
            f"{'PASS' if val.get('valid') else 'FAIL'} | {rec.get('generation_wall_sec', 0):.1f}s | "
            f"{turns} ({repairs}) | {new_t:,} / {tot_t:,} | {rec.get('code_lines', 0)} | "
            f"{val.get('mesh_count', 0)} ({val.get('triangle_count', 0):,}) | "
            f"{val.get('ego_displacement_m', 0):.2f}m | {cls_summary} |"
        )

    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Build interactive relative HTML gallery with scene/mode/stream filters & live 3D play links
    cards_html: list[str] = []
    all_cases = sorted({str(r.get("case_id")) for r in records if r.get("case_id")})
    all_models = sorted({str(r.get("model_id")) for r in records if r.get("model_id")})

    for rec in sorted(records, key=lambda r: (str(r.get("case_id")), str(r.get("model_id")), str(r.get("mode")))):
        val = rec.get("validation", {})
        rel_dir = rec.get("_rel_dir") or f"{rec.get('run_slug')}/{rec.get('case_id')}"
        case_abs = outputs_root / rel_dir
        profile = rec.get("primary_profile", "720p_24fps")
        cond_base = f"{rel_dir}/conditions_{profile}"
        grid_vid = f"{cond_base}/preview_grid.mp4"
        poster_img = ""
        for cand_rel in (
            f"{rel_dir}/validation_grid.png",
            f"{cond_base}/first_frame_grid.png",
            f"{rel_dir}/diagnostic_grid.png",
        ):
            if (outputs_root / cand_rel).is_file():
                poster_img = cand_rel
                break
        has_live_html = (case_abs / "index.html").is_file()
        live_scene_url = f"{rel_dir}/index.html"
        status_cls = "ok" if val.get("valid") else "fail"
        status_txt = "VALID" if val.get("valid") else "FAILED"
        err_txt = html.escape(val.get("fatal_error") or "")
        sem_cnt = len(val.get("semantic_classes", []))
        repairs = rec.get("repair_cycles", 0)
        poster_attr = f' poster="{html.escape(poster_img)}"' if poster_img else ""
        play_btn_html = (
            f'<a class="play-btn" href="{html.escape(live_scene_url)}" target="_blank" rel="noopener">▶ 交互试玩 3D 场景 (WASD)</a>'
            if has_live_html
            else '<span class="muted" style="margin-left:0">仅保留录制流</span>'
        )
        img_link_html = (
            f'<a class="sub-link" href="{html.escape(poster_img)}" target="_blank" rel="noopener">查看高清静态图</a>'
            if poster_img
            else ""
        )
        i2c_align_rel = f"{rel_dir}/i2c_alignment.png"
        has_i2c_align = (outputs_root / i2c_align_rel).is_file()
        i2c_link_html = (
            f'<a class="sub-link" href="{html.escape(i2c_align_rel)}" target="_blank" rel="noopener">查看首帧对齐图</a>'
            if has_i2c_align
            else ""
        )
        i2c_score = (val.get("i2c_frame0") or {}).get("alignment_score_100")
        i2c_meta_html = f"<span>🎯 首帧对齐: {i2c_score:.1f}</span>" if isinstance(i2c_score, (int, float)) else ""
        cards_html.append(
            f"""
            <div class="card"
                 data-mode="{html.escape(str(rec.get('mode')))}"
                 data-case="{html.escape(str(rec.get('case_id')))}"
                 data-model="{html.escape(str(rec.get('model_id')))}"
                 data-valid="{ '1' if val.get('valid') else '0' }"
                 data-cond-base="{html.escape(cond_base)}">
              <div class="hdr">
                <span class="badge {status_cls}">{status_txt}</span>
                <strong class="model-title">{html.escape(str(rec.get('model_id')))}</strong>
                <span class="mode-tag">{html.escape(str(rec.get('mode')))}</span>
                <span class="muted">{html.escape(str(rec.get('case_id')))}</span>
              </div>
              {
                f'<video class="cond-video" controls loop muted playsinline preload="metadata"{poster_attr} src="{html.escape(grid_vid)}"></video>'
                if val.get("valid")
                else f'<div class="fail-box">渲染校验未通过</div>'
              }
              <div class="meta">
                <span>⏱ {rec.get('generation_wall_sec', 0):.1f}s (修复:{repairs})</span>
                <span>🪙 新Tok: {_new_tokens(rec):,}</span>
                <span>🧊 网格: {val.get('mesh_count', 0)} ({val.get('triangle_count', 0):,} tris)</span>
                <span>🎨 语义: {sem_cnt}类</span>
                <span>🚶 1s位移: {val.get('ego_displacement_m', 0):.2f}m</span>
                {i2c_meta_html}
              </div>
              <div class="actions">
                {play_btn_html}
                {img_link_html}
                {i2c_link_html}
              </div>
              {f'<div class="err">{err_txt}</div>' if err_txt else ''}
            </div>
            """
        )

    case_btns = "".join(
        f'<button class="pill case-btn" data-val="{html.escape(c)}">{html.escape(c)}</button>'
        for c in all_cases
    )
    model_opts = "".join(
        f'<option value="{html.escape(m)}">{html.escape(m)}</option>'
        for m in all_models
    )

    gallery_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>XM-World 15 模型多条件评测画廊</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; padding: 20px 28px 48px; background: #0d1117; color: #e6edf3; font: 14px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif; }}
  .top-bar {{ display: flex; align-items: baseline; justify-content: space-between; flex-wrap: wrap; gap: 12px; margin-bottom: 14px; }}
  h1 {{ margin: 0; font-size: 21px; font-weight: 700; }}
  p.sub {{ margin: 4px 0 0; color: #8b949e; font-size: 13px; }}
  .toolbar {{ position: sticky; top: 0; z-index: 30; background: rgba(13, 17, 23, 0.94); backdrop-filter: blur(8px); border: 1px solid #30363d; border-radius: 10px; padding: 12px 14px; margin-bottom: 18px; display: flex; flex-wrap: wrap; gap: 12px 18px; align-items: center; }}
  .filter-group {{ display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }}
  .filter-label {{ color: #8b949e; font-size: 12px; font-weight: 600; margin-right: 2px; }}
  .pill {{ background: #21262d; color: #c9d1d9; border: 1px solid #30363d; border-radius: 6px; padding: 4px 10px; font-size: 12px; cursor: pointer; transition: all 0.15s; }}
  .pill:hover {{ border-color: #58a6ff; color: #fff; }}
  .pill.active {{ background: #1f6feb; border-color: #388bfd; color: #fff; font-weight: 600; }}
  select.sel {{ background: #21262d; color: #e6edf3; border: 1px solid #30363d; border-radius: 6px; padding: 4px 8px; font-size: 12px; }}
  .count-info {{ margin-left: auto; font-size: 12px; color: #8b949e; font-family: ui-monospace, monospace; }}
  .grid {{ display: grid; gap: 16px; grid-template-columns: repeat(auto-fill, minmax(460px, 1fr)); }}
  .card {{ background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 12px; display: flex; flex-direction: column; }}
  .card.hidden {{ display: none; }}
  .hdr {{ display: flex; align-items: center; gap: 8px; margin-bottom: 8px; flex-wrap: wrap; }}
  .model-title {{ font-size: 14px; color: #f0f6fc; }}
  .mode-tag {{ font-size: 11px; padding: 1px 6px; border-radius: 4px; background: #30363d; color: #c9d1d9; font-family: ui-monospace, monospace; }}
  .badge {{ font-size: 11px; font-weight: 700; padding: 2px 7px; border-radius: 99px; }}
  .badge.ok {{ background: #23863633; color: #3fb950; border: 1px solid #2ea043; }}
  .badge.fail {{ background: #f8514933; color: #ff7b72; border: 1px solid #f85149; }}
  .muted {{ color: #8b949e; font-size: 12px; margin-left: auto; font-family: ui-monospace, monospace; }}
  video {{ width: 100%; aspect-ratio: 16 / 9; border-radius: 6px; background: #010409; display: block; object-fit: contain; }}
  .fail-box {{ width: 100%; aspect-ratio: 16 / 9; border-radius: 6px; background: #1c1214; border: 1px dashed #f8514966; color: #ff7b72; display: flex; align-items: center; justify-content: center; font-size: 13px; }}
  .meta {{ margin-top: 9px; display: flex; flex-wrap: wrap; gap: 6px 12px; font-size: 12px; color: #8b949e; font-family: ui-monospace, monospace; }}
  .actions {{ margin-top: 10px; display: flex; align-items: center; gap: 10px; }}
  .play-btn {{ display: inline-block; padding: 5px 11px; border-radius: 6px; background: #238636; color: #fff; text-decoration: none; font-size: 12px; font-weight: 600; }}
  .play-btn:hover {{ background: #2ea043; }}
  .sub-link {{ color: #58a6ff; text-decoration: none; font-size: 12px; }}
  .sub-link:hover {{ text-decoration: underline; }}
  .err {{ margin-top: 8px; padding: 6px 8px; background: #2d1215; border-radius: 5px; font-size: 11px; color: #ff7b72; white-space: pre-wrap; font-family: ui-monospace, monospace; max-height: 84px; overflow: auto; }}
</style>
</head>
<body>
  <div class="top-bar">
    <div>
      <h1>XM-World 多模型三维生成与 DiT 条件流评测画廊</h1>
      <p class="sub">同步录制 720p@24fps 条件流（左上 Shaded RGB | 右上 Normal | 左下 Depth | 右下 ADE20K Semantic）· 点击卡片按钮可直接交互试玩 WASD 3D 场景</p>
    </div>
    <div>
      <button class="pill" id="playAllBtn">▶ 全部自动播放</button>
      <button class="pill" id="pauseAllBtn">⏸ 全部暂停</button>
    </div>
  </div>

  <div class="toolbar">
    <div class="filter-group" id="modeGroup">
      <span class="filter-label">评测阶段:</span>
      <button class="pill mode-btn active" data-val="stirrup_fast">T2C 终版 (stirrup_fast)</button>
      <button class="pill mode-btn" data-val="oneshot">T2C 首轮 (oneshot)</button>
      <button class="pill mode-btn" data-val="i2c_stirrup_fast">I2C 终版 (i2c_stirrup_fast)</button>
      <button class="pill mode-btn" data-val="i2c_oneshot">I2C 首轮 (i2c_oneshot)</button>
      <button class="pill mode-btn" data-val="ALL">全部模式</button>
    </div>

    <div class="filter-group" id="caseGroup">
      <span class="filter-label">场景筛选:</span>
      <button class="pill case-btn active" data-val="ALL">全部场景</button>
      {case_btns}
    </div>

    <div class="filter-group">
      <span class="filter-label">模型:</span>
      <select class="sel" id="modelSelect">
        <option value="ALL">全部模型 ({len(all_models)})</option>
        {model_opts}
      </select>
    </div>

    <div class="filter-group" id="streamGroup">
      <span class="filter-label">视频通道:</span>
      <button class="pill stream-btn active" data-stream="preview_grid.mp4">2x2 四合一</button>
      <button class="pill stream-btn" data-stream="shaded_rgb.mp4">Shaded RGB</button>
      <button class="pill stream-btn" data-stream="clay_greybox.mp4">Clay 白模</button>
      <button class="pill stream-btn" data-stream="depth.mp4">Depth 深度</button>
      <button class="pill stream-btn" data-stream="normal.mp4">Normal 法线</button>
      <button class="pill stream-btn" data-stream="semantic_ade20k.mp4">ADE20K 语义</button>
    </div>

    <span class="count-info" id="countInfo"></span>
  </div>

  <div class="grid" id="galleryGrid">{''.join(cards_html)}</div>

  <script>
    let curMode = 'stirrup_fast';
    let curCase = 'ALL';
    let curModel = 'ALL';
    let curStream = 'preview_grid.mp4';

    const cards = Array.from(document.querySelectorAll('.card'));
    const countInfo = document.getElementById('countInfo');

    function applyFilters() {{
      let shown = 0;
      for (const c of cards) {{
        const okMode = (curMode === 'ALL') || (c.dataset.mode === curMode);
        const okCase = (curCase === 'ALL') || (c.dataset.case === curCase);
        const okModel = (curModel === 'ALL') || (c.dataset.model === curModel);
        const vis = okMode && okCase && okModel;
        c.classList.toggle('hidden', !vis);
        if (vis) shown++;
      }}
      countInfo.textContent = `显示 ${{shown}} / ${{cards.length}} 组`;
    }}

    document.querySelectorAll('.mode-btn').forEach(btn => {{
      btn.addEventListener('click', () => {{
        document.querySelectorAll('.mode-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        curMode = btn.dataset.val;
        applyFilters();
      }});
    }});

    document.querySelectorAll('.case-btn').forEach(btn => {{
      btn.addEventListener('click', () => {{
        document.querySelectorAll('.case-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        curCase = btn.dataset.val;
        // Auto-switch mode to ALL if selected case only exists in reference/blind demo modes
        if (curCase !== 'ALL' && curMode !== 'ALL') {{
          const anyMatch = cards.some(c => c.dataset.case === curCase && c.dataset.mode === curMode);
          if (!anyMatch) {{
            curMode = 'ALL';
            document.querySelectorAll('.mode-btn').forEach(b => b.classList.toggle('active', b.dataset.val === 'ALL'));
          }}
        }}
        applyFilters();
      }});
    }});

    document.getElementById('modelSelect').addEventListener('change', (e) => {{
      curModel = e.target.value;
      applyFilters();
    }});

    document.querySelectorAll('.stream-btn').forEach(btn => {{
      btn.addEventListener('click', () => {{
        document.querySelectorAll('.stream-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        curStream = btn.dataset.stream;
        cards.forEach(c => {{
          const vid = c.querySelector('video.cond-video');
          if (vid && c.dataset.condBase) {{
            const wasPlaying = !vid.paused;
            const t = vid.currentTime || 0;
            vid.src = `${{c.dataset.condBase}}/${{curStream}}`;
            vid.currentTime = t;
            if (wasPlaying) vid.play().catch(() => {{}});
          }}
        }});
      }});
    }});

    document.getElementById('playAllBtn').addEventListener('click', () => {{
      cards.filter(c => !c.classList.contains('hidden')).forEach(c => {{
        const v = c.querySelector('video.cond-video');
        if (v) v.play().catch(() => {{}});
      }});
    }});

    document.getElementById('pauseAllBtn').addEventListener('click', () => {{
      cards.forEach(c => {{
        const v = c.querySelector('video.cond-video');
        if (v) v.pause();
      }});
    }});

    applyFilters();
  </script>
</body>
</html>
"""
    html_path.write_text(gallery_doc, encoding="utf-8")
    return md_path, html_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize XM-World batch evaluation results.")
    parser.add_argument("--outputs-dir", default=str(REPO_ROOT / "outputs"))
    args = parser.parse_args()
    md_path, html_path = generate_reports(Path(args.outputs_dir))
    print(f"Wrote Markdown leaderboard: {md_path}")
    print(f"Wrote HTML visual gallery:  {html_path}")


if __name__ == "__main__":
    main()
