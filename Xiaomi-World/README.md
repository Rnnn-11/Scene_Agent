# XM-World: Efficient Code World Model Frontend & Batch API Benchmark

`XM-World` decouples **3D World State & Rigid Dynamics** (authored as pure procedural Three.js worlds by Coding Agents) from **High-Fidelity Visual Synthesis** (your downstream DiT renderer), built strictly atop open-source industry standards without prefab-placement lock-in:

- **Agent Harness (AA-3D Standard)**: [`ArtificialAnalysis/Stirrup`](https://github.com/ArtificialAnalysis/Stirrup) equipped with surgical file tools (`read_file`, `write_file`, `edit_file`, `list_files`), `code_exec`, headless Chrome `verify_scene`, and multimodal `view_image`.
- **Pure Procedural 3D Freedom**: Full local [`three@0.186.1`](https://threejs.org/) (`build/` + `examples/jsm/` addons) paired with official [`CloudAI-X/threejs-skills`](https://github.com/CloudAI-X/threejs-skills) — zero external prefab placement libraries, allowing every Coding Agent to showcase its full procedural geometry and hierarchical animation capabilities.
- **Non-Invasive Multi-Condition Capture**: Zero-shader-burden extraction of pixel-aligned `Shaded RGB`, `Clay Greybox`, `Perceptual Depth`, `OpenGL View-Space Normal`, `ADE20K Color150 Semantic Map`, and per-frame `4x4 Camera Poses` at configurable resolutions/FPS.

---

## Directory Layout

```text
Xiaomi-World/
├── xm_world.py                # Default user entrypoint: arbitrary prompt -> controllable 3D scene + DiT streams
├── configs/
│   ├── benchmarks_15.yaml     # 3 domains (roaming, driving, open_game) x 5 pure-intent cases
│   ├── capture_profiles.yaml  # Multi-resolution / FPS condition export profiles (720p@24, 480p@16, 1280x704@24)
│   └── models.yaml            # Aggregated API gateway settings, modes (oneshot / stirrup_fast), and model list
├── skills/
│   ├── xm-world-contract/     # Thin runtime contract (index.html, WASD + window.__WORLD__.step, ADE20K tags)
│   └── threejs-*/             # Official CloudAI-X/threejs-skills (fundamentals, geometry, materials, lighting, animation)
├── vendor/three/              # Local Three.js r186 core build + full official examples/jsm addons
└── harness/
    ├── llm_gateway.py         # Single-file wrapper for your aggregated API key (custom headers/token hooks supported)
    ├── workspace_tools.py     # Claude-Code-grade Read / Write / Edit / List tools for Stirrup sessions
    ├── run_batch.py           # Async multi-model x 15-case runner (Stirrup agentic loop & 1-turn oneshot modes)
    ├── capture_conditions.py  # Headless Chrome validator + synchronized multi-condition MP4 recorder
    ├── inject_passes.js       # Non-invasive Three.js override-material & offscreen crisp render pass extractor
    ├── server.py              # Local static HTTP server for interactive WASD play in Chrome
    └── summarize_results.py   # Generates outputs/leaderboard_report.md & interactive outputs/gallery.html
```

---

## Quick Start

### 1. Default Mode: Generate & Play a Scene from Any User Prompt
Configure `XM_API_BASE_URL` and `XM_API_KEY` in `.env` (copy from `.env.example`), then run:
```bash
.venv/bin/python xm_world.py \
  --prompt "A misty Venetian canal stone arch bridge with cruising gondolas and strolling pedestrians" \
  --ego person --camera first_person --play
```

### 2. Play Any Generated Scene Interactively (`WASD` + Mouse Look)
```bash
.venv/bin/python -m harness.server \
  --dir outputs/subagent_pure_procedural/R2_oriental_courtyard \
  --port 8080
# Open http://127.0.0.1:8080/index.html
```

### 3. Batch Multi-Model × 15-Case API Evaluation
```bash
# Stirrup Agentic Loop (Read/Write/Edit + headless Chrome verify_scene + 2x2 visual self-check):
.venv/bin/python -m harness.run_batch \
  --mode stirrup_fast \
  --profiles 720p_24fps \
  --concurrency 2

# Fast 1-turn One-Shot baseline:
.venv/bin/python -m harness.run_batch \
  --mode oneshot \
  --profiles 720p_24fps \
  --concurrency 4
```
Inspect `outputs/leaderboard_report.md` and `outputs/gallery.html` for side-by-side comparison.
