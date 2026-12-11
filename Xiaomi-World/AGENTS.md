# XM-World Project Memory & Master Research Plan

This file serves as the persistent architectural memory and research roadmap for **XM-World** (`/Users/kj/Documents/Codex/Xiaomi-World`). Keep all engineering and experimental work aligned with the macro goals and hard constraints below.

---

## 1. Research Vision & Core Positioning

- **Goal**: Build **XM-World**, an **Efficient Code World Model (CWM)** following the decoupled paradigm established by *CWM 1.0/2.0 (`arXiv:2608.25927`, `2611.22925`)*, *EdenLive*, *SolarRenderer*, *StreamRender-H3*, and *AgentGarten*:
  - **Upstream World Brain (Coding Agent + Lightweight 3D Runtime)**: Translates user scene prompts into executable 3D scene structure, camera/actor kinematics, and deterministic `WASD` control logic.
  - **Downstream Neural Renderer (General Conditional DiT — already developed by the user)**: Consumes multi-modal structural proxy streams (`Shaded RGB`, `Clay Greybox`, `Depth`, `Normal`, `ADE20K Semantic`, `Camera Poses`) at flexible resolutions/FPS to render consistent, photorealistic or stylized interactive video.
- **Core Differentiator (`Efficient`)**: Optimize the **latency, token efficiency, geometric reliability, and DiT-conditioning synergy** of the upstream Coding Agent pipeline—avoiding bloated hundred-turn debugging loops while maximizing spatial expressiveness.
- **Default System Workflow**:
  `User Natural-Language Scene Prompt` → `Coding Agent Generates Controllable 3D Scene (index.html)` → `Live WASD Control + Synchronized Multi-Condition Stream` → `Downstream DiT Rendering`.

---

## 2. Locked Architectural Decisions & Scope Boundaries

1. **Strict Scope Control (Lean & General)**:
   - **3 Target Scene Domains (`3 × 5 = 15` Benchmark Cases in `configs/benchmarks_15.yaml`)**:
     - `R1–R5`: General Indoor/Outdoor Roaming (outdoor-focused: 4 outdoor + 1 indoor);
     - `D1–D5`: Autonomous Driving Street Scenes;
     - `G1–G5`: Open-World Gameplay Scenes.
   - **Rigid Dynamics Only**: Each scene requires **1 controllable Ego (`person` or `car`)** + **2–8 rigid/hierarchical moving dynamic agents** (walking pedestrians with limb swing, vehicles with rotating wheels, boats, drones).
   - **Out of Scope**: Complex object interactions, runtime scene editing/patching, fluids/destruction/chemistry, game win/loss HUDs, or heavy WASM physics engines.

2. **Pure Procedural Modeling — Zero Prefab Placement Bias**:
   - **Do NOT use prefab/asset-placement libraries** (previously tested `EdenGolem` `VisualFactory` modules were deliberately removed from the contract because prefab placement homogenizes outputs and masks capability differences across LLMs).
   - Agents write **100% native procedural `Three.js` (`three@0.186.1` + official `three/addons/` under `vendor/three/`)**, exercising their full spatial geometry and hierarchical animation capabilities.

3. **Authoritative Standards Only (No Custom DSL / Castles in the Air)**:
   - **Agent Harness**: `AA-3D`'s official open-source `ArtificialAnalysis/Stirrup` (`third_party/Stirrup`) augmented with surgical workspace tools (`read_file`, `write_file`, `edit_file`, `list_files` in `harness/workspace_tools.py`), headless browser `verify_scene`, and multimodal `view_image`.
   - **Skills**: Official `CloudAI-X/threejs-skills` (`skills/threejs-*`) + thin boundary contract `skills/xm-world-contract/SKILL.md` (enforcing only `index.html`, `WASD + window.__WORLD__.step(dt, input)`, and `userData.semantic` ADE20K labels).
   - **Condition Capture**: Non-invasive `harness/inject_passes.js` + `harness/capture_conditions.py` using deterministic CPU `SwiftShader WebGL2` to export pixel-aligned `shaded_rgb.mp4`, `clay_greybox.mp4`, `depth.mp4`, `normal.mp4`, `semantic_ade20k.mp4`, `preview_grid.mp4`, and `camera_poses.json`.

---

## 3. Four-Stage Master Research Plan & Status

### Stage 1: Paradigm Investigation & Pure-Procedural Pipeline Construction — `[COMPLETED]`
- Audited frontend harnesses and formats across *AA-3D (`Stirrup`)*, *EdenLive (`Claude Code + EdenGolem`)*, *CWM 1.0/2.0*, *StreamRender-H3*, *SolarRenderer*, and *AgentGarten*.
- Constructed `xm_world.py` (default prompt-to-playable-scene entrypoint), `harness/run_batch.py` (batch evaluator), `configs/benchmarks_15.yaml`, and deterministic multi-condition capture.
- Validated pure-procedural mode via blind test (`outputs/subagent_pure_procedural/R2_oriental_courtyard`: 1,654 meshes, 115k triangles, 22 ADE20K classes, 100% semantic coverage).

### Stage 2: Multi-Model Coding Agent Batch Empirical Study — `[IN PROGRESS]`
- **Objective**: Systematically benchmark frontier vs. efficient models across all 6 families (`Claude Opus/Sonnet 5.5`, `GPT-6.2 Astra / Sol`, `Gemini 4`, `Qwen4-Max / 3.8-Flash`, `DeepSeek-V4-Pro / V4.1-Flash`, `Kimi-K3.1-Pro`) on `XM-Bench-15`, comparing:
  - `oneshot` (1-turn latency & Pass@1 efficiency baseline) vs. `stirrup_fast` (multi-turn headless validation & visual self-repair).
- **Completed Local Pre-Eval (Gemini 4 3-Way Blind Test on `R3_alpine_village`, `D2_elevated_highway`, `G1_cyberpunk_megacity`)**:
  - Tested `Gemini 4 Carbon (High)` vs. `Gemini 4 Neon (High)` vs. `Gemini 4 Neon (XHigh)` under identical isolated subagents (`xm-bench-runner`) with 2-stage `oneshot` + `stirrup_fast` capture (`720p@24fps`). Full report: `docs/gemini4_carbon_vs_neon_eval.md` and `docs/leaderboard_report.md`.
  - Key findings: `Neon (High)` (`565s`, `821k` tok, `100%` Pass@1) and `Neon (XHigh)` (`683s`, `1,493k` tok, `100%` Pass@1, best geometry/detail) both Pareto-dominate `Carbon (High)` (`1,130s`, `2,170k` tok, `66.7%` Pass@1).
  - Engineering fixes applied: raised `max_tokens` from `16384` to `65536` in `configs/models.yaml` (and gateway/runner defaults) so reasoning models do not truncate; added `--validate-only` flag to `harness/capture_conditions.py`; kept `skills/` unmodified.
- **Completed Literature & Setting Audit (`docs/cwm_setting_design_comparison.md`)**:
  - Compared XM-World against `Matrix-Game 4.0`, `SolarRenderer`, `CWM 2.0`, `GameWM`, `MAVE`, `3DCodeVerse`, `EdenLive/EdenGolem`, `AgentGarten`, and `PrevisWorld`.
  - Key takeaways for next experiments: (1) PrevisWorld shows `L1 Blockout` outperforms `L2/L3` on end-to-end video quality across all 4 video backends (`Realism` drops from `3.95` to `2.96` at `L3`); (2) Next local exploration is testing **Blender (`bpy` / `blender-mcp`)** generation quality vs. **Three.js** on the same scenes, plus optional `I2C` first-frame alignment and `3DCodeVerse` DAG harness comparison.
- **Key Questions to Answer**:
  1. Speed-vs.-quality Pareto frontier across models, engines (`Three.js` vs. `Blender`), and turn budgets;
  2. Common spatial/kinematic failure modes (grounding, scale, heading orientation, semantic completeness) and how minimal harness feedback resolves them;
  3. Procedural geometric expressiveness and proxy granularity (`L1` vs. `L3`) across indoor/outdoor roaming, driving, and open-world domains.
- **Infrastructure Context**:
  - High-capacity Mify gateway (`http://model.mify.ai.srv/anthropic`, key in `api/api_key.txt`) requires `IDC` network (`sgp2-llm-prod-data00.alisgp` → `docker exec -it kj bash`);
  - GPU nodes are air-gapped (used offline for Stage 3 DiT rendering);
  - Self-contained bundles: `xm_world_idc_bundle.tar.gz` (IDC Docker eval) and `xm_world_handoff_bundle.tar.gz` (full project + memory + research reports for cross-machine Blender/local testing).

### Stage 3: Frontend–DiT Joint Conditioning Ablation — `[NEXT]`
- Transfer the Stage 2 multi-condition `.mp4` packs (`720p@24fps`, `480p@16fps`, etc.) to the offline GPU cluster and feed them into the downstream DiT renderer.
- Determine:
  1. **Condition Modality Synergy**: Optimal subset/combination among `Shaded RGB`, `Clay Greybox`, `Depth`, `Normal`, and `ADE20K Semantic` for visual fidelity vs. controllability;
  2. **Minimum Effective Geometry Granularity**: How coarse/lightweight the procedural Three.js geometry can be before DiT temporal consistency or appearance quality degrades (key to `Efficient` CWM!).

### Stage 4: Efficient End-to-End `XM-World` Integration & Acceleration — `[TARGET ENDGAME]`
- Couple the optimal fast frontend generation workflow (`xm_world.py` + real-time WebGL multi-pass stream) with causal few-step DiT streaming for end-to-end interactive world creation and `WASD` exploration.
- Curate top-performing `(Prompt, Validated Procedural Code, Multi-Condition Stream, DiT Render)` trajectories from Stage 2/3 to distill or specialize a fast, low-cost `XM-World` frontend coder (or fast template-free 1-shot policy), achieving fast world synthesis + real-time neural rendering.

---

## 4. Remote 80G GPU Dev-Machine Guide, Lessons Learned & Strict Operating Rules

### A. Connection & Session Reuse Experience
- **Target Working Directory**: `/mnt/images-ks3-hd/workspace/chenkaijin/Agent_tryout/Xiaomi-World`
- **Recommended SSH Multiplexing Entry (scan QR once per 8h session)**:
  ```bash
  ssh -tt -M -S /tmp/xm_gpu_mux.sock -o ControlPersist=8h -o ServerAliveInterval=30 -o ServerAliveCountMax=10 \
    chenkaijin_d-20261203112601-h6j69_22@relay.xiaomi.com
  ```
  - Relay outputs a clickable QR URL (`https://api.relay.xiaomi.com/qr.png?...`). After user scans, send Enter at `Your [EMAIL] password:` and Enter again at `Your [OTP] code:` to enter the remote shell and activate `/tmp/xm_gpu_mux.sock`.
  - Subsequent commands reuse `ssh -S /tmp/xm_gpu_mux.sock chenkaijin_d-20261203112601-h6j69_22@relay.xiaomi.com '<cmd>'` with zero re-scanning.
  - **File Transfer Tip**: Plain `scp` over Xiaomi relay can exit with code `1` even after reaching `100%`; prefer streaming through SSH stdin/stdout (`ssh -S /tmp/xm_gpu_mux.sock ... 'cat > <dst>' < <src>`).

### B. Environment & Performance Findings
- **Hardware & Network**: Ubuntu 22.04.5 LTS (`x86_64`), **NVIDIA M402 80GB HBM3** (Driver `570.124.06`, 20 CPU / 224Gi RAM container quota).
  - **Internal Reachability**: Mify API Gateway (`http://model.mify.ai.srv/anthropic` and `/v1`, `~0.3s` latency, all 6 model families verified) and internal PyPI mirror (`https://pkgs.d.xiaomi.net/artifactory/api/pypi/pypi-virtual/simple`) are directly reachable.
  - **External Network Blocked**: Public internet (`download.blender.org`, `pypi.org`, `github.com`) is unreachable from the node; offline Linux x64 binaries (`blender-4.5.17-linux-x64.tar.xz`, `cpython-3.12.16-linux-x86_64.tar.gz`, `xm_native_clis_linux_x64.tar.gz`, `clay_mcp_addon.py`) are persisted inside `Agent_tryout/Xiaomi-World/.bin_archives/`.
  - **Native CLIs & Skip Flags**: Linux x64 `node v22.17.0`, `@openai/codex` (`0.173.0`), and `@anthropic-ai/claude-code` (`2.1.334`) are installed inside `Agent_tryout/Xiaomi-World/.bin/node/`. Both `harness/run_batch.py` and `harness/run_native_cli.py` support `--skip-capture` (skip multi-frame MP4 rendering) and `--skip-validate` (skip post-run validation + MP4 rendering) for fast generation-only sweeps on this node.
- **Blender & Rendering Characteristics**:
  - Blender Cycles recognizes `NVIDIA M402 80GB HBM3` (`CUDA` & `OPTIX`).
  - `BLENDER_EEVEE_NEXT` works headlessly via EGL without `DISPLAY`, but without host `libEGL_nvidia.so` it uses Mesa software rasterization — markedly slower than local Apple Metal GPU (`~10–45s` for 1-frame 4-pass validation vs. `~3.6s` on Mac Metal).
  - `xvfb-run` hangs in this container (`EXIT=124`), while invoking `Xvfb :<display>` directly works reliably in `~1s` (fixed in `harness/clay_blender_mcp.py`).
  - **JuiceFS Metadata Latency**: `/mnt/images-ks3-hd` is JuiceFS; extracting/scanning thousands of small files is slow — avoid recursive `find` and excessive small-file churn.
- **`3DCodeVerse` Deployment (`Agent_tryout/3dcodeverse/`, Blender 5.2.5 LTS + Python 3.13.18 + Chrome 148)**:
  - Fully self-contained under `Agent_tryout/3dcodeverse/` with `.bin/blender52`, `.venv` (incl. `scipy==1.18.1`, `rtree==1.4.1`, `.venv/pure_deps.zip`), `.bin/chrome_libs` (36 user-space `.so`s), and `.cache/puppeteer/chrome` (Chrome 148).
  - **Key JuiceFS/Chrome Fixes**: (1) Single-file bundled `harness/runtime_js/puppeteer.bundle.cjs` cut Node `require('puppeteer')` from `145.2s → 2.75s` (52.7×); (2) Chrome requires `--disable-gpu-sandbox --use-gl=angle --enable-unsafe-swiftshader --use-angle=swiftshader` and MUST NOT inherit `TMPDIR` pointing to JuiceFS (breaks crashpad/Mojo IPC); (3) Native `codex exec --image <f>` is variadic — pass prompts via `-- -` on stdin (`scripts/run_3dcodeverse_codex.py`); (4) Initial `GPT-6.2-Astra` pilot report saved in `docs/3dcodeverse_gpt62_astra_pilot_report.md`.

### C. MANDATORY HARD CONSTRAINTS (STRICTLY ENFORCE AT ALL TIMES)
1. **Strict Directory Boundary (`Agent_tryout` ONLY)**:
   - ALL work, environment setup, file reads, file writes, caches, and execution on the dev machine MUST be strictly confined to `/mnt/images-ks3-hd/workspace/chenkaijin/Agent_tryout`.
   - **STRICTLY FORBIDDEN** to access, list, read, modify, or delete any directory or file outside `Agent_tryout` (including sibling workspace folders, `/root`, `/opt`, `/usr/local`, `/etc`, etc.).
2. **Command Allowlist & Zero OS/Host Modification**:
   - Permitted commands: basic Linux file operations within `Agent_tryout` (`ls`, `cp`, `mv`, `rm`, `mkdir`, `tar`, `cat`, etc.), Python/environment package management (`pip`, `uv` targeting virtualenvs inside `Agent_tryout`), and running project runtimes (`python`, `blender`, etc.).
   - **STRICTLY FORBIDDEN** to execute OS-level, system-level, or cloud-infrastructure modification or inspection commands — including package managers touching system paths (`apt-get`), editing system files, inspecting or modifying shell history (`history`, `.bash_history`, `.zsh_history`), or probing host/container/cloud internals.
