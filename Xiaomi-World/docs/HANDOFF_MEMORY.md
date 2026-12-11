# XM-World Cross-Device Handoff Memory

> Last Updated: 2026-12-02  
> Purpose: Give any coding agent or researcher on a new device (e.g., a Blender-equipped Linux/Windows/macOS workstation) complete, zero-loss context of XM-World's architecture, completed experiments, research findings, and immediate next steps.

---

## 1. Project Identity & Core Goal
- **Project**: **XM-World** — an **Efficient Code World Model (CWM)** decoupling an upstream Coding Agent + lightweight 3D runtime from a downstream general conditional DiT video renderer.
- **Master Roadmap**: See [`AGENTS.md`](../AGENTS.md) for the locked 4-stage research plan and scope boundaries (`3 domains × 5 cases = 15` benchmarks in `configs/benchmarks_15.yaml`, rigid dynamics only, pure procedural modeling without prefab placement bias).

---

## 2. Completed Work & Empirical Findings So Far

### A. Stage 1 — Pure-Procedural Three.js Pipeline (`COMPLETED`)
- Default prompt-to-playable-world entrypoint: `xm_world.py`.
- Unified batch evaluator: `harness/run_batch.py` (powered by `ArtificialAnalysis/Stirrup` in `third_party/Stirrup` + `harness/workspace_tools.py`).
- Deterministic multi-condition capture: `harness/capture_conditions.py` + `harness/inject_passes.js` (Headless Chromium SwiftShader WebGL2 exporting pixel-aligned `shaded_rgb.mp4`, `clay_greybox.mp4`, `depth.mp4`, `normal.mp4`, `semantic_ade20k.mp4`, `preview_grid.mp4`, `camera_poses.json`).
- **Recent Fixes Already Applied in This Bundle**:
  - `configs/models.yaml` (all 12 models) + `harness/llm_gateway.py` + `harness/run_batch.py` + `xm_world.py`: raised `max_tokens` from `16384` → `65536` (reasoning models consumed `38k–64k` output+thinking tokens on 2,000–2,600 line scenes).
  - `harness/capture_conditions.py`: added `--validate-only` flag for fast headless validation + `diagnostic_grid.png` without full MP4 recording.
  - `skills/`: deliberately kept unmodified (no extra tips added to `skills/xm-world-contract/SKILL.md`).

### B. Stage 2 Local Pre-Eval — Gemini 4 Three-Way Blind Test (`COMPLETED`)
- Full report with 9 diagnostic grids: [`docs/gemini4_carbon_vs_neon_eval.md`](gemini4_carbon_vs_neon_eval.md) and [`docs/leaderboard_report.md`](leaderboard_report.md).
- Tested on 3 unseen cross-domain cases (`R3_alpine_village`, `D2_elevated_highway`, `G1_cyberpunk_megacity`) across `oneshot` and `stirrup_fast` modes:
  - **Gemini 4 Carbon (High)**: `oneshot` 2/3 PASS (`723s`), `stirrup_fast` 3/3 PASS (`1,130s`, `2.17M` total tok).
  - **Gemini 4 Neon (High)**: `oneshot` 3/3 PASS (`369s`), `stirrup_fast` 3/3 PASS (`565s`, `821k` total tok — **2× faster, 62% fewer tokens** than Carbon High).
  - **Gemini 4 Neon (XHigh)**: `oneshot` 3/3 PASS (`444s`, zero `D2` coplanar bridge/road overlap even on Pass@1), `stirrup_fast` 3/3 PASS (`683s`, `1.49M` total tok, highest geometric detail: `1,586` avg meshes).

### C. Literature & Setting Audit (`COMPLETED`)
- Full 8-way comparison & PrevisWorld deep dive: [`docs/cwm_setting_design_comparison.md`](cwm_setting_design_comparison.md).
- Key takeaways:
  1. **PrevisWorld** (`PrevisWorld/PrevisWorld`, Blender 4.5.3 + Harbor + `clay-blender-mcp` + `Codex`/`Claude Code`, no external skills — uses an inline `S0` functional-geometry whitelist in `query.md`):
     - Upstream winners: `GPT-6 Astra + Codex` on Overall (`58.94%`) & T2C (`66.12%`); `Claude Opus 5.5 + Claude Code` on I2C (`65.57%`).
     - **Granularity trade-off**: `L1 Blockout` beats `L2` and `L3` on end-to-end video quality across all 4 video backends (`Realism` drops `3.95 → 3.53 → 2.96` from `L1 → L3`).
  2. **Matrix-Game 4.0** (`SkyworkAI/Matrix-Game`, Apache-2.0): switched from v3 pure-video to decoupled lightweight game engine + Multimodal Coding Agent + 1–2 step causal DiT (480p@60FPS on RTX 5090).
  3. **Best Open-Source T2C Reference Frameworks**: `3DCodeVerse` (`gaoypeng/3dcodeverse`, supports Three.js & Blender `bpy` with multi-agent DAG harness), `EdenLive / EdenGolem` (`VAST-AI-Research/EdenLive`, Three.js prefab baseline), and `PrevisWorld` (Blender `S0` + L1/L2/L3 protocol).

---

## 3. Immediate Next Step on the Blender Device

The user is moving to (or setting up) a **Blender-capable device** to test **Blender (`bpy` / `blender-mcp`) generation quality** and compare it head-to-head against our Three.js results on the same benchmark cases (`R3_alpine_village`, `D2_elevated_highway`, `G1_cyberpunk_megacity`):

1. **Unpack & Bootstrap Python Env**:
   ```bash
   tar -xzf xm_world_handoff_bundle.tar.gz -C xm-world && cd xm-world
   uv venv --python 3.12 .venv
   uv pip install --python .venv/bin/python -e ./third_party/Stirrup playwright pyyaml imageio-ffmpeg numpy pillow python-dotenv
   ```
2. **Verify Blender CLI (recommended Blender 4.5 LTS)**:
   - Linux: `blender --version`
   - macOS (Apple Silicon): `/Applications/Blender.app/Contents/MacOS/Blender --version` (or `brew install --cask blender`)
3. **Recommended Blender Experiment Axes**:
   - **Engine A/B**: Run the same `R3 / D2 / G1` prompts from `configs/benchmarks_15.yaml` in Blender (`bpy` script + headless `--background --python` render of Clay/Shaded RGB + Depth + Normal + Camera path) vs. our existing Three.js results.
   - **Granularity A/B**: Compare **L1 Blockout** (inspired by PrevisWorld `S0` functional whitelist) vs. **L3 Detailed** procedural Blender scenes for generation latency, pass rate, and downstream DiT rendering quality.
   - **Optional I2C**: Add a reference first-frame image (`--ref-image`) to test Image-to-Code (`I2C`) layout & camera alignment.

---

## 4. Key Files Inside This Bundle
- `AGENTS.md` — Persistent project rules & 4-stage roadmap
- `docs/HANDOFF_MEMORY.md` — This handoff summary
- `docs/gemini4_carbon_vs_neon_eval.md` — Full 3-way Gemini 4 blind-test report + `docs/assets/*.png`
- `docs/cwm_setting_design_comparison.md` — 9-axis Setting guide, 8-way CWM comparison, PrevisWorld T2C/I2C/L1-L3 analysis, open-source T2C framework catalog
- `docs/leaderboard_report.md` — Quantitative metrics table from completed Three.js runs
- `configs/benchmarks_15.yaml`, `configs/models.yaml`, `configs/capture_profiles.yaml`
- `harness/`, `skills/`, `vendor/`, `third_party/Stirrup/`, `examples/`, `scripts/`, `api/`
