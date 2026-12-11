"""PrevisWorld-Style Isolated Native CLI Harness Evaluator for XM-World.

Runs frontier models inside their native agent CLIs with strict trial isolation so we can
measure the pure **Harness Effect** (`Stirrup` vs. `Claude Code` vs. `Codex`) on identical
XM-Bench cases, skills, validators, and 720p@24fps multi-condition recording pipelines:

  - `--harness claude-code` -> native `@anthropic-ai/claude-code` CLI (`claude -p ... --output-format stream-json`)
  - `--harness codex`       -> native `@openai/codex` CLI (`codex exec --json --full-auto ...`)

Strict Isolation Guarantees (inspired by PrevisWorld Harbor):
  1. Each trial executes in a fresh ephemeral workspace `/tmp/xm_native_<id>/workspace`
     initialized with `git init` so the CLI cannot traverse upward into `outputs/`, `examples/`,
     or `harness/` (zero workspace leakage).
  2. Each trial gets an isolated `HOME` / `CLAUDE_CONFIG_DIR` / `CODEX_HOME` (zero leakage
     from user global CLAUDE.md, MCP servers, plugins, or memory).
  3. Only the relevant `skills/` subset and a thin `./verify_scene` wrapper binary are placed
     inside the trial workspace. `./verify_scene` automatically snapshots the agent's very
     first `index.html` (or `build_scene.py`) as Pass@1 BEFORE validation, tracks repair cycles,
     and renders `diagnostic_grid.png` for the native CLI's own visual inspection tool.
  4. Post-run, both Pass@1 and Final outputs are validated and recorded into synchronized
     720p@24fps 6-stream condition packs with standard `metrics.json` compatible with
     `harness/summarize_results.py` (`leaderboard_report.md` & `gallery.html`).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter
from typing import Any

import yaml

from harness.capture_blender import (
    get_blender_version,
    record_blender_conditions,
    validate_blender_scene_quick,
)
from harness.capture_conditions import record_multi_conditions, validate_scene_quick
from harness.llm_gateway import resolve_api_key
from harness.run_batch import _compute_code_stats, _dirs_have_identical_code
from harness.server import REPO_ROOT
from harness.summarize_results import generate_reports

SKILLS_DIR = REPO_ROOT / "skills"
LOCAL_NODE_BIN = REPO_ROOT / ".bin" / "node" / "bin"
CLAY_MCP_PYTHON = REPO_ROOT / ".bin" / "clay-mcp" / "bin" / "python"
CLAY_MCP_BRIDGE = Path(__file__).resolve().parent / "clay_blender_mcp.py"


def find_cli_binary(name: str) -> Path:
    local = LOCAL_NODE_BIN / name
    if local.is_file() and os.access(local, os.X_OK):
        return local
    found = shutil.which(name)
    if found:
        return Path(found)
    raise RuntimeError(
        f"Native CLI `{name}` not found! Install via `scripts/setup_native_clis.sh` "
        f"or `npm install -g @anthropic-ai/claude-code @openai/codex`."
    )


def _build_verify_wrapper(
    workspace_dir: Path,
    pass1_snapshot_dir: Path,
    state_json: Path,
    engine: str,
    max_repair_cycles: int,
) -> Path:
    """Create a thin executable `./verify_scene` script inside the isolated trial workspace."""
    venv_py = REPO_ROOT / ".venv" / "bin" / "python"
    py_bin = str(venv_py) if venv_py.is_file() else shutil.which("python3") or "python3"
    entry_file = "build_scene.py" if engine == "blender" else "index.html"
    pass1_copy = "build_scene_pass1.py" if engine == "blender" else "index_pass1.html"
    capture_mod = "harness.capture_blender" if engine == "blender" else "harness.capture_conditions"

    script = f"""#!{py_bin}
import json, os, shutil, subprocess, sys
from pathlib import Path
from time import perf_counter

REPO_ROOT = Path({str(REPO_ROOT)!r})
WS = Path({str(workspace_dir)!r})
PASS1_DIR = Path({str(pass1_snapshot_dir)!r})
STATE_FILE = Path({str(state_json)!r})
ENTRY_FILE = {entry_file!r}
PASS1_COPY = {pass1_copy!r}
MAX_REPAIRS = {int(max_repair_cycles)}

state = json.loads(STATE_FILE.read_text(encoding="utf-8")) if STATE_FILE.is_file() else {{
    "t0": perf_counter(),
    "verify_calls": 0,
    "pass1_captured": False,
    "pass1_wall_sec": None,
}}

entry_path = WS / ENTRY_FILE
blend_path = WS / "scene.blend"
has_artifact = (
    (entry_path.is_file() and entry_path.stat().st_size >= 128)
    or (blend_path.is_file() and blend_path.stat().st_size >= 1024)
)
if not state["pass1_captured"] and has_artifact:
    PASS1_DIR.mkdir(parents=True, exist_ok=True)
    for item in WS.rglob("*"):
        if not item.is_file():
            continue
        rel = item.relative_to(WS)
        if rel.parts[0] in ("skills", ".git") or item.name in ("verify_scene", "diagnostic_grid.png"):
            continue
        if item.suffix.lower() in (".html", ".js", ".mjs", ".css", ".json", ".py", ".blend"):
            dst = PASS1_DIR / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, dst)
    if entry_path.is_file():
        shutil.copy2(entry_path, WS / PASS1_COPY)
    if blend_path.is_file():
        shutil.copy2(blend_path, WS / "scene_pass1.blend")
    state["pass1_captured"] = True
    state["pass1_wall_sec"] = round(perf_counter() - float(state["t0"]), 2)

state["verify_calls"] += 1
repair_cycles = max(0, state["verify_calls"] - 1)
STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")

env = dict(os.environ)
env["PYTHONPATH"] = str(REPO_ROOT) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
proc = subprocess.run(
    [{py_bin!r}, "-m", {capture_mod!r}, "--scene-dir", str(WS), "--output-dir", str(WS), "--validate-only"],
    cwd=str(REPO_ROOT),
    env=env,
    capture_output=True,
    text=True,
)
out = (proc.stdout or "").strip()
err = (proc.stderr or "").strip()
if out:
    print(out)
if err and proc.returncode != 0:
    print(err, file=sys.stderr)

print(f"\\n[verify_scene] repair_cycles_used={{repair_cycles}}/{{MAX_REPAIRS}} | diagnostic_image=diagnostic_grid.png")
if repair_cycles >= MAX_REPAIRS and proc.returncode == 0:
    print(f"IMPORTANT: You have reached {{repair_cycles}}/{{MAX_REPAIRS}} repair cycles with valid=true. Stop editing and finish immediately.")
sys.exit(proc.returncode)
"""
    wrapper = workspace_dir / "verify_scene"
    wrapper.write_text(script, encoding="utf-8")
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    return wrapper


def _prepare_isolated_workspace(
    trial_root: Path,
    pass1_snapshot_dir: Path,
    engine: str,
    max_repair_cycles: int,
) -> tuple[Path, Path, Path]:
    ws = trial_root / "workspace"
    iso_home = trial_root / "home"
    ws.mkdir(parents=True, exist_ok=True)
    iso_home.mkdir(parents=True, exist_ok=True)

    # Copy ONLY the engine-relevant skills (strict isolation from outputs/examples/harness)
    ws_skills = ws / "skills"
    ws_skills.mkdir(exist_ok=True)
    skill_names = (
        ("xm-world-blender-contract",)
        if engine == "blender"
        else (
            "xm-world-contract",
            "threejs-fundamentals",
            "threejs-geometry",
            "threejs-lighting",
            "threejs-materials",
            "threejs-animation",
        )
    )
    for name in skill_names:
        src = SKILLS_DIR / name
        if src.is_dir():
            shutil.copytree(src, ws_skills / name)

    # Initialize an isolated git repo so Codex / Claude Code treat `ws` as repo root
    subprocess.run(["git", "init", "-q"], cwd=str(ws), check=False)

    state_json = trial_root / "verify_state.json"
    state_json.write_text(
        json.dumps({"t0": perf_counter(), "verify_calls": 0, "pass1_captured": False, "pass1_wall_sec": None}),
        encoding="utf-8",
    )
    _build_verify_wrapper(ws, pass1_snapshot_dir, state_json, engine, max_repair_cycles)
    return ws, iso_home, state_json


def _build_task_prompt(case: dict[str, Any], engine: str, max_repair_cycles: int, use_blender_mcp: bool = False, workspace_dir: Path | None = None) -> str:
    if engine == "blender" and use_blender_mcp:
        bver = get_blender_version()
        ws_hint = str(workspace_dir) if workspace_dir else "."
        return (
            f"Build the animated 3D world scene `{case['id']}`: **{case['title']}** using **Blender ({bver}) via the live `blender` MCP server (`clay-blender-mcp`)**.\n\n"
            "Follow this strict isolated PrevisWorld-style benchmark protocol:\n"
            "1. Read `skills/xm-world-blender-contract/SKILL.md` first. Do NOT inspect anything outside the current workspace directory.\n"
            "2. You have a live **`blender` MCP server** connected to a real Blender 4.5 LTS Metal session! "
            "Use its MCP tools (`execute_blender_code`, `get_scene_info`, `get_object_info`, `get_viewport_screenshot`, `describe_node_type`, `bpy_api_lookup`) "
            "to build, inspect, and refine the scene interactively in pure-procedural `bpy`/`bmesh`.\n"
            "   - **Pure Procedural Rule**: Do NOT download or import external PolyHaven, Sketchfab, PolyPizza, Hyper3D, Hunyuan3D, or Tripo assets! Build all geometry, procedural ShaderNodes, lighting, camera keyframes (frames 1..120 at 24fps, +Z up), and 2–8 articulated rigid dynamic agents directly via `bpy`/`bmesh`, tagging visible meshes/parents with `obj['semantic']` (ADE20K labels).\n"
            f"   - **Delivery**: Save the finished live scene to `{ws_hint}/scene.blend` via `bpy.ops.wm.save_as_mainfile(filepath='{ws_hint}/scene.blend')` (and optionally also save your clean reproducible generator script as `build_scene.py`, making sure `scene.blend` is saved AFTER any final edits!).\n"
            "3. Once your complete initial `scene.blend` is saved, run `./verify_scene` via your shell tool to validate `scene.blend` across all 4 XM-World passes and render `diagnostic_grid.png` "
            "(2x2: Shaded RGB | View-Space Normal | Perceptual Depth | ADE20K Semantic).\n"
            "4. Inspect `diagnostic_grid.png` visually (and optionally `get_viewport_screenshot` from multiple angles), then refine the live scene via `blender` MCP and re-save `scene.blend` "
            f"(performing **at most {max_repair_cycles} edit-and-reverify cycles** of `./verify_scene`), then conclude with a brief summary.\n\n"
            f"### Scene Requirements (Adapt to Blender `bpy` +Z Up & Keyframed 5s Timeline)\n"
            f"- Engine: `blender` + `clay-blender-mcp` (`{bver}`, `BLENDER_EEVEE_NEXT`)\n"
            f"- Domain: `{case['domain']}` (`{case['setting']}`)\n"
            f"- Ego Controller: `{case['ego_type']}` (`{case['camera_mode']}`)\n"
            f"- Downstream DiT Appearance Prompt: {case['dit_prompt']}\n\n"
            f"{case['prompt']}"
        )
    if engine == "blender":
        bver = get_blender_version()
        return (
            f"Build the animated 3D world scene `{case['id']}`: **{case['title']}** using **Blender ({bver})**.\n\n"
            "Follow this strict isolated benchmark protocol:\n"
            "1. Read `skills/xm-world-blender-contract/SKILL.md` first. Do NOT inspect anything outside the current workspace directory.\n"
            "2. Author a complete, rich, 100% pure-procedural Blender 4.5 script `build_scene.py` BEFORE running `./verify_scene` "
            "(no external asset packs — build expressive terrain/architecture, procedural shader nodes, golden/moody lighting, "
            "and articulated rigid motion over frames 1..120 at 24fps directly with `bpy`/`bmesh`, tagging visible meshes/parents with `obj['semantic']` "
            "and saving `scene.blend` via `--output`).\n"
            "3. Run `./verify_scene` via your shell tool to execute `build_scene.py` headlessly in Blender and render `diagnostic_grid.png` "
            "(2x2: Shaded RGB | View-Space Normal | Perceptual Depth | ADE20K Semantic).\n"
            "4. Inspect `diagnostic_grid.png` visually (using your image/file reading tool) to check framing, +Z grounding, lighting, actor orientation, and ADE20K semantic colors. "
            f"Perform **at most {max_repair_cycles} edit-and-reverify cycles** on `build_scene.py`, then conclude with a brief summary.\n\n"
            f"### Scene Requirements (Adapt to Blender `bpy` +Z Up & Keyframed 5s Timeline)\n"
            f"- Engine: `blender` (`{bver}`, `BLENDER_EEVEE_NEXT`)\n"
            f"- Domain: `{case['domain']}` (`{case['setting']}`)\n"
            f"- Ego Controller: `{case['ego_type']}` (`{case['camera_mode']}`)\n"
            f"- Downstream DiT Appearance Prompt: {case['dit_prompt']}\n\n"
            f"{case['prompt']}"
        )

    return (
        f"Build the interactive 3D world scene `{case['id']}`: **{case['title']}**.\n\n"
        "Follow this strict isolated benchmark protocol:\n"
        "1. Read `skills/xm-world-contract/SKILL.md` first, plus any needed `skills/threejs-*/SKILL.md` references. "
        "Do NOT access or read any files outside the current workspace directory.\n"
        "2. Author a complete, rich, 100% pure-procedural Three.js `index.html` BEFORE running `./verify_scene` "
        "(no external prefab placement packs — build expressive architectural/terrain geometry and articulated rigid motion "
        "directly with Three.js r186 & `three/addons/`, tag groups/meshes with `userData.semantic`, and expose "
        "`window.__WORLD__ = { scene, camera, renderer, step, getState, meta }`). "
        "(The `./verify_scene` script automatically snapshots your initial `index.html` as Pass@1 before running validation.)\n"
        "3. Run `./verify_scene` via your shell tool to validate `index.html` in headless Chrome WebGL2 and render `diagnostic_grid.png` "
        "(2x2: Shaded RGB | View-Space Normal | Perceptual Depth | ADE20K Semantic).\n"
        "4. Inspect `diagnostic_grid.png` visually (using your file/image viewer tool) to check framing, terrain grounding, actor motion orientation, "
        f"and ADE20K semantic colors. Perform **at most {max_repair_cycles} edit-and-reverify cycles** on `index.html`, then conclude with a brief summary.\n\n"
        f"### Scene Requirements\n"
        f"- Domain: `{case['domain']}` (`{case['setting']}`)\n"
        f"- Ego Controller: `{case['ego_type']}` (`{case['camera_mode']}`)\n"
        f"- Downstream DiT Appearance Prompt: {case['dit_prompt']}\n\n"
        f"{case['prompt']}"
    )


def _parse_claude_stream_json(raw_log: str) -> tuple[int, dict[str, int]]:
    """Extract turns and token usage from Claude Code `--output-format stream-json` NDJSON."""
    turns = 0
    in_tok = cache_read = cache_create = out_tok = 0
    result_usage = None
    for line in raw_log.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        etype = ev.get("type")
        if etype == "assistant":
            turns += 1
            msg = ev.get("message") or {}
            u = msg.get("usage") or {}
            in_tok += int(u.get("input_tokens", 0) or 0)
            cache_read += int(u.get("cache_read_input_tokens", 0) or 0)
            cache_create += int(u.get("cache_creation_input_tokens", 0) or 0)
            out_tok += int(u.get("output_tokens", 0) or 0)
        elif etype == "result":
            if ev.get("num_turns"):
                turns = int(ev["num_turns"])
            if isinstance(ev.get("usage"), dict):
                result_usage = ev["usage"]

    if result_usage:
        in_tok = int(result_usage.get("input_tokens", in_tok) or 0)
        cache_read = int(result_usage.get("cache_read_input_tokens", cache_read) or 0)
        cache_create = int(result_usage.get("cache_creation_input_tokens", cache_create) or 0)
        out_tok = int(result_usage.get("output_tokens", out_tok) or 0)

    uncached = in_tok + cache_create
    total = uncached + cache_read + out_tok
    return turns, {
        "input": uncached + cache_read,
        "uncached_input": uncached,
        "cache_read": cache_read,
        "answer": out_tok,
        "reasoning": 0,
        "new_tokens": uncached + out_tok,
        "total": total,
    }


def _parse_codex_jsonl(raw_log: str) -> tuple[int, dict[str, int]]:
    """Extract turns and token usage from `codex exec --json` NDJSON events."""
    turns = 0
    in_tok = cache_read = out_tok = reason_tok = 0
    for line in raw_log.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        etype = ev.get("type", "")
        if etype == "turn.completed":
            turns += 1
            u = ev.get("usage") or {}
            in_tok += int(u.get("input_tokens", 0) or 0)
            cache_read += int(u.get("cached_input_tokens", 0) or 0)
            out_tok += int(u.get("output_tokens", 0) or 0)
            reason_tok += int(u.get("reasoning_output_tokens", 0) or 0)
    uncached = max(0, in_tok - cache_read)
    total = in_tok + out_tok
    return turns, {
        "input": in_tok,
        "uncached_input": uncached,
        "cache_read": cache_read,
        "answer": max(0, out_tok - reason_tok),
        "reasoning": reason_tok,
        "new_tokens": uncached + out_tok,
        "total": total,
    }


def _copy_authored_outputs(ws: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for item in ws.rglob("*"):
        if not item.is_file():
            continue
        rel = item.relative_to(ws)
        if rel.parts[0] in ("skills", ".git") or item.name == "verify_scene":
            continue
        if item.name == "diagnostic_grid.png" or item.suffix.lower() in (".html", ".js", ".mjs", ".css", ".json", ".py", ".blend", ".glb"):
            out_fp = dst / rel
            out_fp.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, out_fp)


def run_native_trial(
    *,
    harness: str,
    model_id: str,
    model_slug: str,
    case: dict[str, Any],
    engine: str,
    profiles_to_capture: dict[str, dict[str, Any]],
    outputs_root: Path,
    base_url: str,
    api_key: str,
    reasoning_effort: str = "high",
    codex_wire_api: str = "responses",
    max_repair_cycles: int = 2,
    timeout_sec: int = 1800,
    use_blender_mcp: bool = False,
    dry_run: bool = False,
    skip_capture: bool = False,
    skip_validate: bool = False,
) -> dict[str, Any]:
    eng_suffix = "" if engine == "threejs" else f"__{engine}"
    mcp_suffix = "_mcp" if (engine == "blender" and use_blender_mcp) else ""
    h_tag = ("native_claude_code" if harness == "claude-code" else "native_codex") + mcp_suffix
    final_slug = f"{model_id}__{h_tag}{eng_suffix}"
    oneshot_slug = f"{model_id}__oneshot_{h_tag}{eng_suffix}"
    final_dir = outputs_root / final_slug / case["id"]
    oneshot_dir = outputs_root / oneshot_slug / case["id"]

    cli_name = "claude" if harness == "claude-code" else "codex"
    cli_bin = find_cli_binary(cli_name)
    if engine == "blender" and use_blender_mcp:
        if not CLAY_MCP_PYTHON.is_file() or not CLAY_MCP_BRIDGE.is_file():
            raise RuntimeError("clay-blender-mcp is not installed under .bin/clay-mcp!")

    with tempfile.TemporaryDirectory(prefix=f"xm_{h_tag}_{case['id']}_") as tmp_str:
        trial_root = Path(tmp_str)
        ws, iso_home, state_json = _prepare_isolated_workspace(
            trial_root, oneshot_dir, engine=engine, max_repair_cycles=max_repair_cycles
        )
        prompt = _build_task_prompt(
            case, engine=engine, max_repair_cycles=max_repair_cycles,
            use_blender_mcp=use_blender_mcp, workspace_dir=ws,
        )

        # Clean isolated environment (bypass Clash/system proxy for .srv internal hosts)
        pw_cache = os.environ.get("PLAYWRIGHT_BROWSERS_PATH", "").strip()
        if not pw_cache:
            mac_pw = Path.home() / "Library" / "Caches" / "ms-playwright"
            lin_pw = Path.home() / ".cache" / "ms-playwright"
            if mac_pw.is_dir():
                pw_cache = str(mac_pw)
            elif lin_pw.is_dir():
                pw_cache = str(lin_pw)

        env = {
            "PATH": f"{LOCAL_NODE_BIN}:{REPO_ROOT / '.bin' / 'blender'}:{REPO_ROOT / '.venv' / 'bin'}:{os.environ.get('PATH', '')}",
            "HOME": str(iso_home),
            "USER": os.environ.get("USER", "xmworld"),
            "LANG": "en_US.UTF-8",
            "TERM": "xterm-256color",
            "NO_PROXY": "*.srv,model.mify.ai.srv,127.0.0.1,localhost",
            "no_proxy": "*.srv,model.mify.ai.srv,127.0.0.1,localhost",
        }
        if os.environ.get("TMPDIR"):
            env["TMPDIR"] = os.environ["TMPDIR"]
        if pw_cache:
            env["PLAYWRIGHT_BROWSERS_PATH"] = pw_cache

        if harness == "claude-code":
            mcp_cfg = trial_root / "mcp_config.json"
            if engine == "blender" and use_blender_mcp:
                mcp_cfg.write_text(
                    json.dumps(
                        {
                            "mcpServers": {
                                "blender": {
                                    "command": str(CLAY_MCP_PYTHON),
                                    "args": [str(CLAY_MCP_BRIDGE)],
                                    "env": {
                                        "CLAY_BLENDER_LOG": str(trial_root / "blender-mcp.log"),
                                    },
                                }
                            }
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
            else:
                mcp_cfg.write_text('{"mcpServers":{}}', encoding="utf-8")
            env.update(
                {
                    "ANTHROPIC_BASE_URL": base_url.rstrip("/"),
                    "ANTHROPIC_API_KEY": api_key,
                    "ANTHROPIC_MODEL": model_slug,
                    "CLAUDE_CONFIG_DIR": str(iso_home / ".claude"),
                    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
                    "DISABLE_AUTOUPDATER": "1",
                    "IS_SANDBOX": "1",
                    "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "64000",
                }
            )
            cmd = [
                str(cli_bin),
                "-p",
                prompt,
                "--model",
                model_slug,
                "--output-format",
                "stream-json",
                "--verbose",
                "--dangerously-skip-permissions",
                "--no-session-persistence",
                "--strict-mcp-config",
                "--mcp-config",
                str(mcp_cfg),
            ]
            if reasoning_effort and reasoning_effort != "default":
                cmd.extend(["--effort", reasoning_effort])
        else:
            codex_home = iso_home / ".codex"
            codex_home.mkdir(parents=True, exist_ok=True)
            openai_base = base_url.rstrip("/")
            if openai_base.endswith("/anthropic"):
                openai_base = openai_base[: -len("/anthropic")] + "/v1"
            effort_line = (
                f'model_reasoning_effort = "{reasoning_effort}"\n'
                if reasoning_effort and reasoning_effort != "default"
                else ""
            )
            mcp_toml = ""
            if engine == "blender" and use_blender_mcp:
                mcp_toml = (
                    "\n[mcp_servers.blender]\n"
                    f'command = "{CLAY_MCP_PYTHON}"\n'
                    f'args = ["{CLAY_MCP_BRIDGE}"]\n'
                    "startup_timeout_sec = 120\n"
                    "tool_timeout_sec = 300\n"
                    f'env = {{ CLAY_BLENDER_LOG = "{trial_root / "blender-mcp.log"}" }}\n'
                )
            config_toml = (
                'model_provider = "mify"\n'
                f'model = "{model_slug}"\n'
                f"{effort_line}\n"
                "[model_providers.mify]\n"
                'name = "Mify Gateway"\n'
                f'base_url = "{openai_base}"\n'
                'env_key = "XM_API_KEY"\n'
                f'wire_api = "{codex_wire_api}"\n'
                "supports_websockets = false\n"
                f"{mcp_toml}"
            )
            (codex_home / "config.toml").write_text(config_toml, encoding="utf-8")
            env.update(
                {
                    "CODEX_HOME": str(codex_home),
                    "XM_API_KEY": api_key,
                    "OPENAI_API_KEY": api_key,
                    "OPENAI_BASE_URL": openai_base,
                }
            )
            cmd = [
                str(cli_bin),
                "exec",
                "--json",
                "--dangerously-bypass-approvals-and-sandbox",
                "--ephemeral",
                "--ignore-rules",
                "--skip-git-repo-check",
                "-c",
                "shell_environment_policy.inherit=all",
                "-C",
                str(ws),
                "-m",
                model_slug,
                prompt,
            ]

        if dry_run:
            return {
                "dry_run": True,
                "harness": harness,
                "cli_bin": str(cli_bin),
                "model_id": model_id,
                "model_slug": model_slug,
                "case_id": case["id"],
                "engine": engine,
                "isolated_workspace_files": sorted(str(p.relative_to(ws)) for p in ws.rglob("*") if p.is_file() and ".git" not in p.parts),
                "cmd_preview": [c if len(c) < 120 else c[:117] + "..." for c in cmd],
                "env_keys": sorted(env.keys()),
            }

        print(f"[NATIVE-START] harness={harness} engine={engine} model={model_id} ({model_slug}) case={case['id']}", flush=True)
        shutil.rmtree(final_dir, ignore_errors=True)
        final_dir.mkdir(parents=True, exist_ok=True)
        stdout_log = final_dir / "native_cli_stdout.jsonl"
        stderr_log = final_dir / "native_cli_stderr.log"
        t0 = perf_counter()
        timed_out = False
        returncode = 0
        with stdout_log.open("w", encoding="utf-8") as f_out, stderr_log.open("w", encoding="utf-8") as f_err:
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=str(ws),
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=f_out,
                    stderr=f_err,
                    text=True,
                    timeout=timeout_sec,
                )
                returncode = proc.returncode
            except subprocess.TimeoutExpired:
                timed_out = True
                returncode = 124
        wall_sec = perf_counter() - t0

        raw_stdout = stdout_log.read_text(encoding="utf-8", errors="replace")
        raw_stderr = stderr_log.read_text(encoding="utf-8", errors="replace")
        if not raw_stderr:
            stderr_log.unlink(missing_ok=True)
        _copy_authored_outputs(ws, final_dir)

        vstate = json.loads(state_json.read_text(encoding="utf-8"))
        repair_cycles = max(0, int(vstate.get("verify_calls", 0)) - 1)
        if harness == "claude-code":
            turns, tokens = _parse_claude_stream_json(raw_stdout)
        else:
            turns, tokens = _parse_codex_jsonl(raw_stdout)

        gen_error = None
        if timed_out:
            gen_error = f"{harness} timed out after {timeout_sec}s (authored workspace files recovered)"
        elif returncode != 0:
            gen_error = f"{harness} exited with code {returncode}: {(raw_stderr or raw_stdout)[-500:]}"

        val_fn = validate_blender_scene_quick if engine == "blender" else validate_scene_quick
        rec_fn = record_blender_conditions if engine == "blender" else record_multi_conditions
        primary_profile = next(iter(profiles_to_capture.keys()), "")

        def _make_skipped_val(target_dir: Path, err: str | None = None) -> dict[str, Any]:
            entry_exists = (
                (target_dir / "build_scene.py").is_file() or (target_dir / "scene.blend").is_file()
                if engine == "blender"
                else (target_dir / "index.html").is_file()
            )
            return {
                "valid": bool(entry_exists and not err),
                "skipped_validation": True,
                "fatal_error": err or (None if entry_exists else f"Missing scene entry file in {target_dir}"),
            }

        # Validate & record final native harness output
        if skip_validate:
            final_val_dict = _make_skipped_val(final_dir, gen_error)
            final_valid = bool(final_val_dict["valid"])
            final_fatal = final_val_dict["fatal_error"]
            final_captured: list[str] = []
        else:
            final_val = val_fn(final_dir, final_dir / "validation_grid.png", 960, 540)
            if gen_error and not final_val.fatal_error:
                final_val.fatal_error = gen_error
            final_val_dict = final_val.to_dict()
            final_valid = bool(final_val.valid)
            final_fatal = final_val.fatal_error
            final_captured = []
            if final_valid and not skip_capture:
                for prof_name, prof_cfg in profiles_to_capture.items():
                    rec_fn(final_dir, final_dir / f"conditions_{prof_name}", prof_cfg, 5, case.get("dit_prompt", ""))
                    final_captured.append(prof_name)

        code_lines, code_bytes = _compute_code_stats(final_dir)
        final_metrics = {
            "engine": engine,
            "harness": harness,
            "model_id": model_id,
            "model_slug": model_slug,
            "mode": h_tag,
            "run_slug": final_slug,
            "case_id": case["id"],
            "domain": case["domain"],
            "title": case["title"],
            "generation_wall_sec": round(wall_sec, 2),
            "planner_turns": turns,
            "repair_cycles": repair_cycles,
            "code_lines": code_lines,
            "code_bytes": code_bytes,
            "tokens": tokens,
            "validation": final_val_dict,
            "primary_profile": primary_profile,
            "captured_profiles": final_captured,
        }
        (final_dir / "metrics.json").write_text(json.dumps(final_metrics, indent=2, ensure_ascii=False), encoding="utf-8")

        # Also validate & record Pass@1 snapshot if captured
        if not oneshot_dir.is_dir():
            _copy_authored_outputs(ws, oneshot_dir)
        if _dirs_have_identical_code(oneshot_dir, final_dir):
            if (final_dir / "validation_grid.png").is_file():
                shutil.copy2(final_dir / "validation_grid.png", oneshot_dir / "validation_grid.png")
            for prof_name in final_captured:
                src_c = final_dir / f"conditions_{prof_name}"
                dst_c = oneshot_dir / f"conditions_{prof_name}"
                if src_c.is_dir():
                    shutil.rmtree(dst_c, ignore_errors=True)
                    shutil.copytree(src_c, dst_c)
            p1_val_dict = dict(final_val_dict)
            p1_captured = list(final_captured)
        elif skip_validate:
            p1_val_dict = _make_skipped_val(oneshot_dir)
            p1_captured = []
        else:
            p1_val = val_fn(oneshot_dir, oneshot_dir / "validation_grid.png", 960, 540)
            p1_val_dict = p1_val.to_dict()
            p1_captured = []
            if p1_val.valid and not skip_capture:
                for prof_name, prof_cfg in profiles_to_capture.items():
                    rec_fn(oneshot_dir, oneshot_dir / f"conditions_{prof_name}", prof_cfg, 5, case.get("dit_prompt", ""))
                    p1_captured.append(prof_name)

        p1_lines, p1_bytes = _compute_code_stats(oneshot_dir)
        p1_metrics = {
            "engine": engine,
            "harness": harness,
            "model_id": model_id,
            "model_slug": model_slug,
            "mode": f"oneshot_{h_tag}",
            "run_slug": oneshot_slug,
            "case_id": case["id"],
            "domain": case["domain"],
            "title": case["title"],
            "generation_wall_sec": float(vstate.get("pass1_wall_sec") or round(wall_sec, 2)),
            "planner_turns": 1,
            "repair_cycles": 0,
            "code_lines": p1_lines,
            "code_bytes": p1_bytes,
            "tokens": tokens,
            "validation": p1_val_dict,
            "primary_profile": primary_profile,
            "captured_profiles": p1_captured,
        }
        (oneshot_dir / "metrics.json").write_text(json.dumps(p1_metrics, indent=2, ensure_ascii=False), encoding="utf-8")

        status = "PASS" if final_valid else f"FAIL ({final_fatal})"
        print(
            f"[NATIVE-DONE]  harness={harness} model={model_id} case={case['id']} -> "
            f"{status} in {wall_sec:.1f}s (turns={turns}, repairs={repair_cycles})",
            flush=True,
        )
        return final_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="PrevisWorld-style isolated native CLI harness benchmark (Claude Code / Codex).")
    parser.add_argument("--harness", required=True, choices=["claude-code", "codex"], help="Native CLI harness to test")
    parser.add_argument("--model", required=True, help="Model ID from configs/models.yaml (e.g. claude-opus-5-5-high, gpt-6.2-astra-xhigh) or raw slug")
    parser.add_argument("--cases", default="R3_alpine_village,D2_elevated_highway,G1_cyberpunk_megacity", help="Comma-separated case IDs")
    parser.add_argument("--engine", default="threejs", choices=["threejs", "blender"], help="Target 3D runtime engine")
    parser.add_argument("--use-blender-mcp", action="store_true", help="Attach live clay-blender-mcp stdio server (requires --engine blender)")
    parser.add_argument("--profiles", default="720p_24fps", help="Capture profile(s)")
    parser.add_argument("--reasoning-effort", default="default", help="Effort level: default | medium | high | xhigh")
    parser.add_argument("--codex-wire-api", default="responses", choices=["responses", "chat"], help="Codex wire_api protocol")
    parser.add_argument("--max-repair-cycles", type=int, default=2)
    parser.add_argument("--timeout-sec", type=int, default=1800)
    parser.add_argument("--base-url", default="", help="Override gateway base URL")
    parser.add_argument("--outputs-dir", default=str(REPO_ROOT / "outputs"))
    parser.add_argument(
        "--skip-capture",
        action="store_true",
        help="Run post-generation single-frame validation + metrics.json only, skipping multi-frame MP4 capture",
    )
    parser.add_argument(
        "--skip-validate",
        action="store_true",
        help="Skip both post-generation validation render and multi-frame MP4 capture (emit code/blend + metrics.json only)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Build isolated workspace & print exact CLI invocation without calling API")
    args = parser.parse_args()

    models_doc = yaml.safe_load((REPO_ROOT / "configs" / "models.yaml").read_text(encoding="utf-8"))
    bench_doc = yaml.safe_load((REPO_ROOT / "configs" / "benchmarks_15.yaml").read_text(encoding="utf-8"))
    prof_doc = yaml.safe_load((REPO_ROOT / "configs" / "capture_profiles.yaml").read_text(encoding="utf-8"))

    matched = [m for m in models_doc["models"] if m["id"] == args.model or m["model_slug"] == args.model]
    if matched:
        model_id = matched[0]["id"]
        model_slug = matched[0]["model_slug"]
    else:
        model_id = args.model.replace("/", "_")
        model_slug = args.model

    cids = {x.strip() for x in args.cases.split(",") if x.strip()}
    selected_cases = [c for c in bench_doc["cases"] if c["id"] in cids]
    if not selected_cases:
        raise SystemExit(f"No cases matched --cases {args.cases!r}")

    prof_names = [x.strip() for x in args.profiles.split(",") if x.strip()]
    profiles = {name: prof_doc["profiles"][name] for name in prof_names}
    base_url = args.base_url or os.environ.get("XM_API_BASE_URL") or models_doc["gateway"]["default_base_url"]
    api_key = "DRY_RUN_KEY" if args.dry_run else resolve_api_key()
    outputs_root = Path(args.outputs_dir).resolve()

    results = []
    for case in selected_cases:
        res = run_native_trial(
            harness=args.harness,
            model_id=model_id,
            model_slug=model_slug,
            case=case,
            engine=args.engine,
            profiles_to_capture=profiles,
            outputs_root=outputs_root,
            base_url=base_url,
            api_key=api_key,
            reasoning_effort=args.reasoning_effort,
            codex_wire_api=args.codex_wire_api,
            max_repair_cycles=args.max_repair_cycles,
            timeout_sec=args.timeout_sec,
            use_blender_mcp=args.use_blender_mcp,
            dry_run=args.dry_run,
            skip_capture=args.skip_capture,
            skip_validate=args.skip_validate,
        )
        results.append(res)

    if args.dry_run:
        print(json.dumps(results, indent=2, ensure_ascii=False))
    else:
        md_path, html_path = generate_reports(outputs_root)
        print(f"\nNative harness eval done! Updated:\n  - {md_path}\n  - {html_path}")


if __name__ == "__main__":
    main()
