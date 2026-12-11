"""Batch API Evaluation Runner for XM-World (powered by `ArtificialAnalysis/Stirrup`).

Implements the unified Single-Trajectory Two-Stage Benchmark Protocol aligned with Gemini 4:
  - Stage A (`oneshot` / Pass@1): Automatically snapshots the agent's VERY FIRST complete `index.html`
    (plus any local `.js`/`.css` modules) BEFORE any headless validation or edits, recording exact
    Pass@1 wall-clock latency, planner turns, and token usage (`uncached_input`, `cache_read`, `new_tokens`, `total`).
  - Stage B (`stirrup_fast`): Agent runs `verify_scene` (headless Chrome WebGL2 + 2x2 diagnostic grid),
    inspects `diagnostic_grid.png` via `view_image`, and performs at most 2 edit-and-reverify repair cycles.

Both `outputs/{model_id}__oneshot/{case_id}` and `outputs/{model_id}__stirrup_fast/{case_id}` are validated
and recorded into synchronized 6-stream `720p_24fps` condition packs (`shaded_rgb`, `clay_greybox`, `depth`,
`normal`, `semantic_ade20k`, `preview_grid`, `camera_poses.json`).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

import anyio
import yaml
from pydantic import BaseModel, Field

from stirrup import Agent, Tool, ToolResult, ToolUseCountMetadata
from stirrup.core.models import ImageContentBlock, SystemMessage, TextBlock, UserMessage
from stirrup.tools import LocalCodeExecToolProvider, ViewImageToolProvider

from harness.capture_blender import (
    get_blender_version,
    record_blender_conditions,
    validate_blender_scene_quick,
)
from harness.capture_conditions import record_multi_conditions, validate_scene_quick
from harness.llm_gateway import AggregatedGatewayClient
from harness.server import REPO_ROOT
from harness.summarize_results import generate_reports
from harness.workspace_tools import make_workspace_file_tools

SKILLS_DIR = REPO_ROOT / "skills"
SCENE_FILE_EXTS = {".html", ".js", ".mjs", ".css", ".json", ".py"}
IGNORED_TOP_DIRS = {"skills", ".git", "__pycache__"}


def _copy_scene_tree(src_dir: Path, dst_dir: Path) -> None:
    """Copy authored scene files (.html/.js/.css) from workspace `src_dir` to `dst_dir`, excluding skills/."""
    if not src_dir or not src_dir.is_dir():
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in src_dir.rglob("*"):
        if not item.is_file():
            continue
        rel = item.relative_to(src_dir)
        if any(part.startswith(".") for part in rel.parts):
            continue
        if rel.parts[0] in IGNORED_TOP_DIRS:
            continue
        if item.name in ("diagnostic_grid.png", "i2c_alignment.png", "reference_frame.png") or item.suffix.lower() in SCENE_FILE_EXTS:
            out_fp = dst_dir / rel
            out_fp.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, out_fp)


def _compute_code_stats(scene_dir: Path) -> tuple[int, int]:
    """Return `(code_lines, code_bytes)` summed across authored `.html`, `.js`, `.mjs`, `.css` files in `scene_dir`."""
    total_lines = 0
    total_bytes = 0
    if not scene_dir.is_dir():
        return 0, 0
    for fp in sorted(scene_dir.rglob("*")):
        if not fp.is_file():
            continue
        rel = fp.relative_to(scene_dir)
        if rel.parts[0].startswith("conditions_") or fp.name in ("index_pass1.html", "build_scene_pass1.py", "metrics.json", "raw_response.md"):
            continue
        if fp.suffix.lower() in {".html", ".js", ".mjs", ".css", ".py"}:
            raw = fp.read_bytes()
            total_bytes += len(raw)
            total_lines += raw.decode("utf-8", errors="replace").count("\n") + (1 if raw else 0)
    return total_lines, total_bytes


def _dirs_have_identical_code(dir_a: Path, dir_b: Path) -> bool:
    """Check whether `index.html` (and any `.js`/`.mjs`/`.css` files) in two directories are byte-identical."""
    def _gather(d: Path) -> dict[str, bytes]:
        out: dict[str, bytes] = {}
        if not d.is_dir():
            return out
        for fp in sorted(d.rglob("*")):
            if not fp.is_file():
                continue
            rel = fp.relative_to(d)
            if rel.parts[0].startswith("conditions_") or fp.name in ("index_pass1.html", "build_scene_pass1.py"):
                continue
            if fp.suffix.lower() in {".html", ".js", ".mjs", ".css", ".py"}:
                out[str(rel)] = fp.read_bytes()
        return out

    a_map = _gather(dir_a)
    b_map = _gather(dir_b)
    return bool(a_map) and a_map == b_map


@dataclass
class TwoStageSessionTracker:
    """Tracks exact Pass@1 snapshot (`oneshot`) and repair cycles (`stirrup_fast`) within one trajectory."""

    session_t0: float
    client: AggregatedGatewayClient
    oneshot_dir: Path
    stirrup_dir: Path
    engine: str = "threejs"
    max_repair_cycles: int = 2
    pass1_captured: bool = False
    pass1_wall_sec: float = 0.0
    pass1_turns: int = 0
    pass1_tokens: dict[str, int] = field(default_factory=dict)
    verify_calls: int = 0
    repair_cycles: int = 0
    dirty_after_verify: bool = False

    @property
    def entry_filename(self) -> str:
        return "build_scene.py" if self.engine == "blender" else "index.html"

    @property
    def pass1_backup_name(self) -> str:
        return "build_scene_pass1.py" if self.engine == "blender" else "index_pass1.html"

    def snapshot_pass1_if_ready(self, workspace_dir: Path | None) -> None:
        if self.pass1_captured or workspace_dir is None:
            return
        idx = workspace_dir / self.entry_filename
        if not idx.is_file() or idx.stat().st_size < 128:
            return
        self.pass1_captured = True
        self.pass1_wall_sec = perf_counter() - self.session_t0
        self.pass1_turns = len(self.client.call_ledger)
        self.pass1_tokens = self.client.summarize_ledger(self.pass1_turns)
        _copy_scene_tree(workspace_dir, self.oneshot_dir)
        # Remove diagnostic_grid.png if any existed in oneshot_dir
        (self.oneshot_dir / "diagnostic_grid.png").unlink(missing_ok=True)
        self.stirrup_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(idx, self.stirrup_dir / self.pass1_backup_name)
        _copy_scene_tree(workspace_dir, self.stirrup_dir)

    def on_file_modified(self, rel_path: str, op: str, workspace_dir: Path) -> None:
        clean_name = Path(rel_path).name
        # Mirror immediately so nothing is ever lost if session hits max_turns
        _copy_scene_tree(workspace_dir, self.stirrup_dir)
        if not self.pass1_captured and clean_name == self.entry_filename:
            self.snapshot_pass1_if_ready(workspace_dir)
        elif self.verify_calls >= 1:
            self.dirty_after_verify = True

    def on_before_verify(self, workspace_dir: Path) -> None:
        # Catch cases where agent wrote index.html via code_exec instead of write_file
        if not self.pass1_captured:
            self.snapshot_pass1_if_ready(workspace_dir)
        elif self.verify_calls >= 1 and self.dirty_after_verify:
            self.repair_cycles += 1
            self.dirty_after_verify = False
        self.verify_calls += 1

    def on_after_verify(self, workspace_dir: Path) -> None:
        _copy_scene_tree(workspace_dir, self.stirrup_dir)

    def finalize_before_close(self, workspace_dir: Path | None) -> None:
        if workspace_dir is not None:
            if not self.pass1_captured:
                self.snapshot_pass1_if_ready(workspace_dir)
            _copy_scene_tree(workspace_dir, self.stirrup_dir)
        if self.verify_calls >= 1 and self.dirty_after_verify:
            self.repair_cycles += 1
            self.dirty_after_verify = False


class VerifySceneParams(BaseModel):
    """Parameters for verifying the generated 3D scene (Three.js index.html or Blender build_scene.py)."""

    entry_html: str = Field(
        default="index.html",
        description="Relative path to the entry file inside your working directory ('index.html' for Three.js, 'build_scene.py' for Blender).",
    )


def _make_verify_scene_tool(
    code_provider: LocalCodeExecToolProvider,
    render_sem: asyncio.Semaphore,
    tracker: TwoStageSessionTracker,
    engine: str = "threejs",
) -> Tool[VerifySceneParams, ToolUseCountMetadata]:
    """Create a per-session Stirrup Tool that validates the scene in headless Chrome or Blender."""
    entry_name = "build_scene.py" if engine == "blender" else "index.html"

    async def _run_verify(params: VerifySceneParams) -> ToolResult[ToolUseCountMetadata]:
        temp_dir = code_provider.temp_dir
        if temp_dir is None:
            return ToolResult(
                content="ERROR: Execution environment is not initialized.",
                metadata=ToolUseCountMetadata(),
                success=False,
            )
        tracker.on_before_verify(temp_dir)
        target_dir = (temp_dir / params.entry_html).resolve().parent
        diag_img = temp_dir / "diagnostic_grid.png"

        async with render_sem:
            if engine == "blender":
                report = await anyio.to_thread.run_sync(
                    validate_blender_scene_quick,
                    target_dir,
                    diag_img,
                    960,
                    540,
                )
            else:
                report = await anyio.to_thread.run_sync(
                    validate_scene_quick,
                    target_dir,
                    diag_img,
                    960,
                    540,
                )
        tracker.on_after_verify(temp_dir)
        payload = report.to_dict()
        payload["diagnostic_image_in_workspace"] = "diagnostic_grid.png" if diag_img.exists() else None
        align_img = temp_dir / "i2c_alignment.png"
        if align_img.exists():
            payload["i2c_alignment_image_in_workspace"] = "i2c_alignment.png"
        payload["repair_cycles_used"] = tracker.repair_cycles
        payload["max_repair_cycles"] = tracker.max_repair_cycles

        if tracker.repair_cycles >= tracker.max_repair_cycles and report.valid:
            tip = (
                f"\nIMPORTANT: You have completed {tracker.repair_cycles}/{tracker.max_repair_cycles} repair cycles "
                f"and valid=true. Call `finish(paths=['{entry_name}'])` immediately now."
            )
        elif align_img.exists():
            tip = (
                "\nTip: Inspect 'i2c_alignment.png' (Target Reference vs Rendered Frame 0 at t=0.0s) AND "
                "'diagnostic_grid.png' (+1.0s motion check) via `view_image` to verify Frame-0 camera FOV, horizon height, "
                "left/right landmark alignment, grounding, and ADE20K semantics. Perform at most 2 edit-and-reverify cycles "
                f"with `edit_file`, then call `finish(paths=['{entry_name}'])`."
            )
        else:
            tip = (
                "\nTip: Inspect 'diagnostic_grid.png' via `view_image` to verify visual framing, ground contact, "
                "actor orientation, and ADE20K semantic colors. You may perform at most 2 edit-and-reverify cycles "
                f"with `edit_file`, then call `finish(paths=['{entry_name}'])`."
            )
        msg = "Scene verification result:\n" + json.dumps(payload, indent=2, ensure_ascii=False) + tip
        return ToolResult(content=msg, metadata=ToolUseCountMetadata(), success=report.valid)

    desc = (
        "Run Blender 4.5 LTS headlessly on your build_scene.py to generate scene.blend, verify mesh/triangle count, "
        "ADE20K semantic coverage, and animated camera travel (frames 1..120), and render a 2x2 diagnostic screenshot "
        "('diagnostic_grid.png': Shaded RGB | Normal | Depth | Semantic)."
        if engine == "blender"
        else "Launch headless Chrome with local Three.js r186 (/vendor/three/...) mounted, run 1 second of autopilot "
        "stepping on your index.html, check for JS/WebGL errors, verify Ego movement & ADE20K semantic coverage, "
        "and render a 2x2 diagnostic screenshot ('diagnostic_grid.png': Shaded RGB | Normal | Depth | Semantic)."
    )

    return Tool(
        name="verify_scene",
        description=desc,
        parameters=VerifySceneParams,
        executor=_run_verify,
    )


def _extract_html_block(text: str) -> str | None:
    fence = re.search(r"```html\s*(<!DOCTYPE html.*?</html>)\s*```", text, re.DOTALL | re.IGNORECASE)
    if fence:
        return fence.group(1).strip()
    raw = re.search(r"(<!DOCTYPE html.*?</html>)", text, re.DOTALL | re.IGNORECASE)
    if raw:
        return raw.group(1).strip()
    return None


def _extract_python_block(text: str) -> str | None:
    fence = re.search(r"```python\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    if fence:
        return fence.group(1).strip()
    fence2 = re.search(r"```\s*(import\s+.*?)```", text, re.DOTALL)
    if fence2:
        return fence2.group(1).strip()
    return None


def _load_bundled_skills_text(engine: str = "threejs", input_mode: str = "t2c") -> str:
    if engine == "blender":
        names: tuple[str, ...] = ("xm-world-blender-contract",) + (("xm-world-i2c",) if input_mode == "i2c" else ())
    else:
        names = (
            ("xm-world-contract",)
            + (("xm-world-i2c",) if input_mode == "i2c" else ())
            + ("threejs-fundamentals", "threejs-geometry", "threejs-lighting")
        )
    parts: list[str] = []
    for name in names:
        p = SKILLS_DIR / name / "SKILL.md"
        if p.exists():
            parts.append(p.read_text(encoding="utf-8"))
    return "\n\n---\n\n".join(parts)


def _make_ref_image_block(ref_image_path: Path, max_w: int = 1024, max_h: int = 576) -> ImageContentBlock:
    """Downscale reference image cleanly to 1024x576 JPEG for fast, crisp multimodal VLM conditioning."""
    import io
    from PIL import Image

    im = Image.open(ref_image_path).convert("RGB")
    if im.size != (max_w, max_h):
        im = im.resize((max_w, max_h), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return ImageContentBlock(data=buf.getvalue())


async def run_direct_oneshot_case(
    client: AggregatedGatewayClient,
    case: dict[str, Any],
    case_out_dir: Path,
    engine: str = "threejs",
    input_mode: str = "t2c",
    ref_image_path: Path | None = None,
) -> tuple[float, int, dict[str, int]]:
    """Standalone single-turn direct generation without tool calls (`--mode oneshot` without Stirrup)."""
    skills_text = _load_bundled_skills_text(engine=engine, input_mode=input_mode)
    if engine == "blender":
        bver = get_blender_version()
        sys_prompt = (
            f"You are an expert 3D Blender Python (`bpy`) world-building engineer targeting {bver} (`BLENDER_EEVEE_NEXT`).\n"
            "Follow every rule in the XM-World Blender specification below and output ONE complete, self-contained "
            "`build_scene.py` inside a ```python ... ``` code block. Do not omit code or use placeholders.\n\n"
            + skills_text
        )
        return_hint = "Return the complete runnable `build_scene.py` for Blender 4.5 LTS now (+Z up, animated camera & agents across frames 1..120, `obj['semantic']` tags, saving `scene.blend`)."
    else:
        sys_prompt = (
            "You are an expert 3D WebGL & Three.js world-building engineer.\n"
            "Follow every rule in the XM-World specification below and output ONE complete, self-contained "
            "`index.html` inside a ```html ... ``` code block. Do not omit code or use placeholders.\n\n"
            + skills_text
        )
        return_hint = "Return the complete runnable `index.html` now."

    use_pure_i2c = input_mode == "i2c" and ref_image_path is not None and ref_image_path.is_file()
    if use_pure_i2c:
        body_brief = case.get("i2c_prompt") or (
            "Reconstruct the 3D world shown in the attached Frame-0 reference image (`reference_frame.png`) so Frame 0 (`t = 0.0s`) "
            "matches its camera framing, spatial layout, architecture, lighting, and actors, while extrapolating coherent 3D geometry "
            "and smooth `autopilot` + `WASD` motion forward over `5.0s`."
        )
        user_prompt = (
            f"### Pure Image-to-Code (`I2C`) Brief (`{case['id']}`)\n"
            f"- Input Mode: `I2C` (Pure Visual Scene Reconstruction + Minimal Action Intent)\n"
            f"- Engine Runtime: `{engine}`\n"
            f"- Domain: {case['domain']} ({case['setting']})\n"
            f"- Ego Controller: {case['ego_type']} ({case['camera_mode']})\n\n"
            f"{body_brief}\n\n"
            f"{return_hint}"
        )
    else:
        user_prompt = (
            f"### Scene Brief: {case['title']} (`{case['id']}`)\n"
            f"- Input Mode: `{input_mode.upper()}`\n"
            f"- Engine Runtime: `{engine}`\n"
            f"- Domain: {case['domain']} ({case['setting']})\n"
            f"- Ego Type: {case['ego_type']} ({case['camera_mode']})\n"
            f"- Downstream DiT Appearance Target: {case['dit_prompt']}\n\n"
            f"{case['prompt']}\n\n"
            f"{return_hint}"
        )

    user_content: Any = (
        [user_prompt, _make_ref_image_block(ref_image_path)]
        if (use_pure_i2c and ref_image_path is not None)
        else user_prompt
    )

    t0 = perf_counter()
    reply = await client.generate(
        messages=[SystemMessage(content=sys_prompt), UserMessage(content=user_content)],
        tools={},
    )
    elapsed = perf_counter() - t0

    full_text = "\n".join(b.text for b in reply.blocks if isinstance(b, TextBlock))
    (case_out_dir / "raw_response.md").write_text(full_text, encoding="utf-8")
    if engine == "blender":
        py_code = _extract_python_block(full_text)
        if py_code:
            (case_out_dir / "build_scene.py").write_text(py_code, encoding="utf-8")
    else:
        html_code = _extract_html_block(full_text)
        if html_code:
            (case_out_dir / "index.html").write_text(html_code, encoding="utf-8")

    return elapsed, len(client.call_ledger), client.summarize_ledger()


async def run_two_stage_stirrup_case(
    client: AggregatedGatewayClient,
    case: dict[str, Any],
    oneshot_out_dir: Path,
    stirrup_out_dir: Path,
    max_turns: int,
    max_repair_cycles: int,
    render_sem: asyncio.Semaphore,
    engine: str = "threejs",
    input_mode: str = "t2c",
    ref_image_path: Path | None = None,
) -> tuple[TwoStageSessionTracker, float, int, dict[str, int]]:
    """Run unified single-trajectory Two-Stage Stirrup evaluation (matching Gemini 4 setting)."""
    session_t0 = perf_counter()
    tracker = TwoStageSessionTracker(
        session_t0=session_t0,
        client=client,
        oneshot_dir=oneshot_out_dir,
        stirrup_dir=stirrup_out_dir,
        engine=engine,
        max_repair_cycles=max_repair_cycles,
    )
    code_provider = LocalCodeExecToolProvider()
    file_tools = make_workspace_file_tools(code_provider, on_file_modified=tracker.on_file_modified)
    verify_tool = _make_verify_scene_tool(code_provider, render_sem, tracker, engine=engine)
    agent = Agent(
        client=client,
        name=f"xm_builder_{engine}_{case['id']}",
        max_turns=max_turns,
        tools=[*file_tools, code_provider, ViewImageToolProvider(), verify_tool],
    )

    if engine == "blender":
        bver = get_blender_version()
        task_prompt = (
            f"Build the animated 3D world scene `{case['id']}`: **{case['title']}** using **Blender ({bver})**.\n\n"
            "Follow your two-stage evaluation protocol strictly:\n"
            "1. Read `skills/xm-world-blender-contract/SKILL.md` first (using `read_file`). Do NOT write Three.js HTML — you are authoring a pure-procedural **Blender Python (`bpy`)** script!\n"
            "2. Using `write_file`, author a complete, rich, 100% pure-procedural Blender script `build_scene.py` BEFORE running "
            "any validation (no external asset packs — build expressive terrain/architecture, procedural materials, lighting, "
            "and articulated rigid motion over frames 1..120 at 24fps directly with `bpy`/`bmesh`, tag visible objects/parents with "
            "`obj['semantic']`, and save `scene.blend` via `--output`). "
            "(The harness automatically snapshots your initial `build_scene.py` as Pass@1 before verification.)\n"
            "3. Call `verify_scene(entry_html='build_scene.py')` to execute `build_scene.py` in headless Blender, inspect `diagnostic_grid.png` with "
            "`view_image` to check visual framing, terrain grounding (+Z up), actor motion orientation, lighting, and ADE20K semantic colors, "
            f"and perform **at most {max_repair_cycles} edit-and-reverify cycles** on `build_scene.py` using `edit_file`.\n"
            "4. Call `finish` listing `paths=['build_scene.py']`.\n\n"
            f"### Scene Requirements (Adapt to Blender `bpy` +Z Up & Keyframed 5s Timeline)\n"
            f"- Engine: `blender` (`{bver}`, `BLENDER_EEVEE_NEXT`)\n"
            f"- Domain: `{case['domain']}` (`{case['setting']}`)\n"
            f"- Ego Controller: `{case['ego_type']}` (`{case['camera_mode']}`)\n"
            f"- Downstream DiT Appearance Prompt: {case['dit_prompt']}\n\n"
            f"{case['prompt']}"
        )
    else:
        is_i2c = input_mode == "i2c" and ref_image_path is not None and ref_image_path.is_file()
        skill_step = (
            "1. Read BOTH `skills/xm-world-contract/SKILL.md` AND `skills/xm-world-i2c/SKILL.md` first (using `read_file`), "
            "plus any needed `threejs-*` skills (`threejs-fundamentals`, `threejs-geometry`, `threejs-lighting`, `threejs-materials`, `threejs-animation`).\n"
            if is_i2c
            else "1. Read `skills/xm-world-contract/SKILL.md` first (using `read_file`), plus any needed `threejs-*` skills "
            "(`threejs-fundamentals`, `threejs-geometry`, `threejs-lighting`, `threejs-materials`, `threejs-animation`).\n"
        )
        i2c_req = (
            "   - **CRITICAL I2C FIRST-FRAME ALIGNMENT (`t = 0.0s`)**: Study the attached Target Reference Image (`reference_frame.png`, "
            "also placed in your workspace). Calibrate your `PerspectiveCamera` FOV, camera height, pitch/horizon line, road/stream/bridge/gantry/skybridge "
            "vanishing perspective, foreground Ego pose/hood, left-vs-right architectural silhouettes, dynamic actors' initial `t = 0` positions, "
            "and directional sunlight/neon palette so **Frame 0 (`t = 0.0s`, before stepping)** visually aligns with `reference_frame.png`, "
            "while extrapolating full 3D corridor geometry forward along the `5.0s` `autopilot` / `WASD` trajectory!\n"
            if is_i2c
            else ""
        )
        verify_step = (
            "3. Call `verify_scene` to validate `index.html` in headless Chrome, then inspect BOTH `i2c_alignment.png` "
            "(2x2 side-by-side comparison of Target Reference vs your Rendered Frame 0 at `t = 0.0s`!) AND `diagnostic_grid.png` "
            "(`+1.0s` motion check) using `view_image`. Perform **at most "
            f"{max_repair_cycles} edit-and-reverify cycles** on `index.html` using `edit_file` to tighten Frame-0 spatial alignment, grounding, and ADE20K semantics.\n"
            if is_i2c
            else "3. Call `verify_scene` to validate `index.html` in headless Chrome, inspect `diagnostic_grid.png` with "
            "`view_image` to check visual framing, terrain grounding, actor motion orientation, and ADE20K semantic colors, "
            f"and perform **at most {max_repair_cycles} edit-and-reverify cycles** on `index.html` using `edit_file`.\n"
        )
        header_title = (
            f"Build the interactive 3D world scene `{case['id']}` (**Pure Image-to-Code `I2C` Mode** — reconstruct the scene from `reference_frame.png`).\n\n"
            if is_i2c
            else f"Build the interactive 3D world scene `{case['id']}`: **{case['title']}** (Text-to-Code `T2C` Mode).\n\n"
        )
        req_block = (
            f"### Control & Motion Brief (No Textual Scene Spoilers — Infer All Scene Elements Visually from `reference_frame.png`!)\n"
            f"- Input Mode: `I2C`\n"
            f"- Domain: `{case['domain']}` (`{case['setting']}`)\n"
            f"- Ego Controller: `{case['ego_type']}` (`{case['camera_mode']}`)\n\n"
            f"{case.get('i2c_prompt', '')}"
            if is_i2c
            else f"### Scene Requirements\n"
            f"- Input Mode: `T2C`\n"
            f"- Domain: `{case['domain']}` (`{case['setting']}`)\n"
            f"- Ego Controller: `{case['ego_type']}` (`{case['camera_mode']}`)\n"
            f"- Downstream DiT Appearance Prompt: {case['dit_prompt']}\n\n"
            f"{case['prompt']}"
        )
        task_prompt = (
            header_title
            + "Follow your two-stage evaluation protocol strictly:\n"
            + skill_step
            + "2. Using `write_file`, author a complete, rich, 100% pure procedural Three.js `index.html` BEFORE running "
            "any validation (no external prefab placement libraries — build expressive architectural/terrain geometry "
            "and articulated rigid motion directly with Three.js r186 & `three/addons/`, tag groups/meshes with "
            "`userData.semantic`, and expose `window.__WORLD__ = { scene, camera, renderer, step, getState, meta }`). "
            "(The harness automatically snapshots your initial `index.html` as Pass@1 before verification.)\n"
            + i2c_req
            + verify_step
            + "4. Call `finish` listing `paths=['index.html']` (plus any local `.js` modules you created).\n\n"
            + req_block
        )

    use_i2c_ref = input_mode == "i2c" and ref_image_path is not None and ref_image_path.is_file()
    async with agent.session(
        output_dir=stirrup_out_dir,
        skills_dir=SKILLS_DIR,
        cache_on_interrupt=False,
    ) as session:
        try:
            if use_i2c_ref and code_provider.temp_dir is not None and ref_image_path is not None:
                shutil.copy2(ref_image_path, code_provider.temp_dir / "reference_frame.png")
            await session.run(task_prompt)
        finally:
            tracker.finalize_before_close(code_provider.temp_dir)

    total_elapsed = perf_counter() - session_t0
    total_turns = len(client.call_ledger)
    total_tokens = client.summarize_ledger()
    return tracker, total_elapsed, total_turns, total_tokens


async def _validate_and_capture_dir(
    scene_dir: Path,
    case: dict[str, Any],
    profiles_to_capture: dict[str, dict[str, Any]],
    render_sem: asyncio.Semaphore,
    gen_error: str | None = None,
    engine: str = "threejs",
    input_mode: str = "t2c",
    skip_capture: bool = False,
    skip_validate: bool = False,
) -> tuple[Any, list[str], str]:
    """Validate `scene_dir` (`index.html` or `build_scene.py`) and capture multi-condition MP4s if valid."""
    primary_profile = next(iter(profiles_to_capture.keys()), "")
    captured: list[str] = []
    if skip_validate:
        entry_exists = (
            (scene_dir / "build_scene.py").is_file() or (scene_dir / "scene.blend").is_file()
            if engine == "blender"
            else (scene_dir / "index.html").is_file()
        )
        fatal = gen_error or (None if entry_exists else f"Missing scene entry file in {scene_dir}")

        class _SkippedValidationReport:
            def __init__(self, valid: bool, fatal_error: str | None) -> None:
                self.valid = valid
                self.fatal_error = fatal_error

            def to_dict(self) -> dict[str, Any]:
                return {
                    "valid": self.valid,
                    "skipped_validation": True,
                    "fatal_error": self.fatal_error,
                }

        return _SkippedValidationReport(bool(entry_exists and not gen_error), fatal), captured, primary_profile

    val_fn = validate_blender_scene_quick if engine == "blender" else validate_scene_quick
    rec_fn = record_blender_conditions if engine == "blender" else record_multi_conditions
    warmup_n = 0 if input_mode == "i2c" else 5
    async with render_sem:
        val_report = await anyio.to_thread.run_sync(
            val_fn,
            scene_dir,
            scene_dir / "validation_grid.png",
            960,
            540,
        )
        if gen_error and not val_report.fatal_error:
            val_report.fatal_error = gen_error
        if val_report.valid and not skip_capture:
            for prof_name, prof_cfg in profiles_to_capture.items():
                cond_dir = scene_dir / f"conditions_{prof_name}"
                await anyio.to_thread.run_sync(
                    rec_fn,
                    scene_dir,
                    cond_dir,
                    prof_cfg,
                    warmup_n,
                    case.get("dit_prompt", ""),
                )
                captured.append(prof_name)
    return val_report, captured, primary_profile


def _write_metrics_json(
    out_dir: Path,
    *,
    model_cfg: dict[str, Any],
    mode: str,
    case: dict[str, Any],
    gen_wall_sec: float,
    planner_turns: int,
    repair_cycles: int,
    tokens: dict[str, int],
    val_dict: dict[str, Any],
    primary_profile: str,
    captured_profiles: list[str],
    engine: str = "threejs",
    input_mode: str = "t2c",
) -> dict[str, Any]:
    model_id = model_cfg["id"]
    eff_mode = f"i2c_{mode}" if input_mode == "i2c" else mode
    run_slug = f"{model_id}__{eff_mode}" if engine == "threejs" else f"{model_id}__{eff_mode}__{engine}"
    code_lines, code_bytes = _compute_code_stats(out_dir)
    metrics = {
        "input_mode": input_mode,
        "engine": engine,
        "model_id": model_id,
        "model_slug": model_cfg["model_slug"],
        "mode": eff_mode,
        "run_slug": run_slug,
        "case_id": case["id"],
        "domain": case["domain"],
        "title": case["title"],
        "generation_wall_sec": round(gen_wall_sec, 2),
        "planner_turns": planner_turns,
        "repair_cycles": repair_cycles,
        "code_lines": code_lines,
        "code_bytes": code_bytes,
        "tokens": tokens,
        "validation": val_dict,
        "primary_profile": primary_profile,
        "captured_profiles": captured_profiles,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return metrics


def _is_completed_dir(out_dir: Path, engine: str = "threejs") -> bool:
    mf = out_dir / "metrics.json"
    entry = out_dir / ("build_scene.py" if engine == "blender" else "index.html")
    if not mf.is_file() or not entry.is_file():
        return False
    try:
        m = json.loads(mf.read_text(encoding="utf-8"))
        return int(m.get("code_bytes", 0)) > 100 and m.get("tokens", {}).get("total", 0) > 0
    except Exception:
        return False


async def evaluate_single_item(
    sem: asyncio.Semaphore,
    model_cfg: dict[str, Any],
    gateway_cfg: dict[str, Any],
    mode: str,
    mode_cfg: dict[str, Any],
    case: dict[str, Any],
    profiles_to_capture: dict[str, dict[str, Any]],
    outputs_root: Path,
    render_sem: asyncio.Semaphore | None = None,
    verify_sem: asyncio.Semaphore | None = None,
    overwrite: bool = False,
    engine: str = "threejs",
    input_mode: str = "t2c",
    ref_images_dir: Path | None = None,
    skip_capture: bool = False,
    skip_validate: bool = False,
) -> dict[str, Any]:
    effective_render_sem = render_sem or asyncio.Semaphore(1)
    effective_verify_sem = verify_sem or effective_render_sem
    model_id = model_cfg["id"]
    eng_suffix = "" if engine == "threejs" else f"__{engine}"
    mode_prefix = "i2c_" if input_mode == "i2c" else ""
    oneshot_mode_name = f"{mode_prefix}oneshot"
    target_mode_name = f"{mode_prefix}{mode}"

    ref_img_path: Path | None = None
    if input_mode == "i2c":
        rdir = ref_images_dir or (REPO_ROOT / "assets" / "i2c_references")
        for ext in (".png", ".jpg", ".jpeg", ".webp"):
            cand = rdir / f"{case['id']}{ext}"
            if cand.is_file():
                ref_img_path = cand
                break
        if ref_img_path is None:
            raise FileNotFoundError(f"I2C reference image missing for case '{case['id']}' in {rdir}")

    # Check resume skip before acquiring LLM concurrency slot
    if mode != "oneshot":
        oneshot_dir = outputs_root / f"{model_id}__{oneshot_mode_name}{eng_suffix}" / case["id"]
        stirrup_dir = outputs_root / f"{model_id}__{target_mode_name}{eng_suffix}" / case["id"]
        if not overwrite and _is_completed_dir(oneshot_dir, engine=engine) and _is_completed_dir(stirrup_dir, engine=engine):
            print(f"[SKIP]  input={input_mode} engine={engine} model={model_id} case={case['id']} already completed", flush=True)
            return json.loads((stirrup_dir / "metrics.json").read_text(encoding="utf-8"))
    else:
        only_dir = outputs_root / f"{model_id}__{oneshot_mode_name}{eng_suffix}" / case["id"]
        if not overwrite and _is_completed_dir(only_dir, engine=engine):
            print(f"[SKIP]  input={input_mode} engine={engine} model={model_id} mode=oneshot case={case['id']} already completed", flush=True)
            return json.loads((only_dir / "metrics.json").read_text(encoding="utf-8"))

    async with sem:
        print(f"[START] input={input_mode} engine={engine} model={model_id} ({model_cfg['model_slug']}) mode={mode} case={case['id']}", flush=True)
        client = AggregatedGatewayClient(
            model=model_cfg["model_slug"],
            fallback_models=model_cfg.get("fallback_slugs", []),
            max_tokens=int(model_cfg.get("max_tokens", 65536)),
            context_window_tokens=int(model_cfg.get("context_window_tokens", 200000)),
            base_url=model_cfg.get("base_url")
            or os_env_or_none(gateway_cfg.get("base_url_env", "XM_API_BASE_URL"))
            or gateway_cfg.get("default_base_url"),
            api_key=os_env_or_none(gateway_cfg.get("api_key_env", "XM_API_KEY")),
            protocol=model_cfg.get("protocol") or gateway_cfg.get("protocol"),
            timeout=float(gateway_cfg.get("timeout_sec", 420)),
            max_retries=int(gateway_cfg.get("max_retries", 3)),
            extra_kwargs=model_cfg.get("extra_kwargs") or {},
            initial_user_images=[_make_ref_image_block(ref_img_path)] if (input_mode == "i2c" and ref_img_path is not None and mode != "oneshot") else None,
        )

        if mode == "oneshot":
            oneshot_dir = outputs_root / f"{model_id}__{oneshot_mode_name}{eng_suffix}" / case["id"]
            oneshot_dir.mkdir(parents=True, exist_ok=True)
            if ref_img_path is not None:
                shutil.copy2(ref_img_path, oneshot_dir / "reference_frame.png")
            gen_error: str | None = None
            gen_wall_sec = 0.0
            turns = 0
            tokens = client.summarize_ledger()
            try:
                gen_wall_sec, turns, tokens = await run_direct_oneshot_case(
                    client, case, oneshot_dir, engine=engine, input_mode=input_mode, ref_image_path=ref_img_path
                )
            except Exception as exc:
                gen_error = f"Generation failed: {exc}"
                print(f"[ERROR] {model_id} {case['id']}: {gen_error}")
            val_rep, captured, primary_prof = await _validate_and_capture_dir(
                oneshot_dir,
                case,
                profiles_to_capture,
                effective_render_sem,
                gen_error,
                engine=engine,
                input_mode=input_mode,
                skip_capture=skip_capture,
                skip_validate=skip_validate,
            )
            return _write_metrics_json(
                oneshot_dir,
                model_cfg=model_cfg,
                mode="oneshot",
                case=case,
                gen_wall_sec=gen_wall_sec,
                planner_turns=turns,
                repair_cycles=0,
                tokens=tokens,
                val_dict=val_rep.to_dict(),
                primary_profile=primary_prof,
                captured_profiles=captured,
                engine=engine,
                input_mode=input_mode,
            )

        # Unified Single-Trajectory Two-Stage Mode (produces BOTH `__oneshot` and `__stirrup_fast`)
        oneshot_dir = outputs_root / f"{model_id}__{oneshot_mode_name}{eng_suffix}" / case["id"]
        stirrup_dir = outputs_root / f"{model_id}__{target_mode_name}{eng_suffix}" / case["id"]
        if overwrite:
            shutil.rmtree(oneshot_dir, ignore_errors=True)
            shutil.rmtree(stirrup_dir, ignore_errors=True)
        oneshot_dir.mkdir(parents=True, exist_ok=True)
        stirrup_dir.mkdir(parents=True, exist_ok=True)
        if ref_img_path is not None:
            shutil.copy2(ref_img_path, oneshot_dir / "reference_frame.png")
            shutil.copy2(ref_img_path, stirrup_dir / "reference_frame.png")

        gen_error = None
        tracker: TwoStageSessionTracker | None = None
        total_wall_sec = 0.0
        total_turns = 0
        total_tokens = client.summarize_ledger()

        try:
            tracker, total_wall_sec, total_turns, total_tokens = await run_two_stage_stirrup_case(
                client=client,
                case=case,
                oneshot_out_dir=oneshot_dir,
                stirrup_out_dir=stirrup_dir,
                max_turns=int(mode_cfg.get("max_turns", 14)),
                max_repair_cycles=int(mode_cfg.get("max_repair_cycles", 2)),
                render_sem=effective_verify_sem,
                engine=engine,
                input_mode=input_mode,
                ref_image_path=ref_img_path,
            )
        except Exception as exc:
            gen_error = f"Generation failed: {exc}"
            print(f"[ERROR] {model_id} {case['id']}: {gen_error}", flush=True)
            total_turns = len(client.call_ledger)
            total_tokens = client.summarize_ledger()

        # 1. Validate & capture final `stirrup_fast` output
        stirrup_val, stirrup_captured, primary_prof = await _validate_and_capture_dir(
            stirrup_dir,
            case,
            profiles_to_capture,
            effective_render_sem,
            gen_error,
            engine=engine,
            input_mode=input_mode,
            skip_capture=skip_capture,
            skip_validate=skip_validate,
        )
        repair_cycles = tracker.repair_cycles if tracker else 0
        stirrup_metrics = _write_metrics_json(
            stirrup_dir,
            model_cfg=model_cfg,
            mode=mode,
            case=case,
            gen_wall_sec=total_wall_sec,
            planner_turns=total_turns,
            repair_cycles=repair_cycles,
            tokens=total_tokens,
            val_dict=stirrup_val.to_dict(),
            primary_profile=primary_prof,
            captured_profiles=stirrup_captured,
            engine=engine,
            input_mode=input_mode,
        )

        # 2. Validate & capture Pass@1 `oneshot` snapshot (reuse render if code is byte-identical!)
        p1_wall = tracker.pass1_wall_sec if (tracker and tracker.pass1_captured) else total_wall_sec
        p1_turns = tracker.pass1_turns if (tracker and tracker.pass1_captured) else total_turns
        p1_tokens = tracker.pass1_tokens if (tracker and tracker.pass1_captured) else total_tokens

        if _dirs_have_identical_code(oneshot_dir, stirrup_dir):
            for fname in ("validation_grid.png", "i2c_alignment.png"):
                if (stirrup_dir / fname).is_file():
                    shutil.copy2(stirrup_dir / fname, oneshot_dir / fname)
            for prof_name in stirrup_captured:
                src_c = stirrup_dir / f"conditions_{prof_name}"
                dst_c = oneshot_dir / f"conditions_{prof_name}"
                if src_c.is_dir():
                    shutil.rmtree(dst_c, ignore_errors=True)
                    shutil.copytree(src_c, dst_c)
            p1_val_dict = dict(stirrup_val.to_dict())
            if (oneshot_dir / "validation_grid.png").is_file():
                p1_val_dict["preview_grid_path"] = str(oneshot_dir / "validation_grid.png")
            p1_captured = list(stirrup_captured)
        else:
            p1_val, p1_captured, _ = await _validate_and_capture_dir(
                oneshot_dir,
                case,
                profiles_to_capture,
                effective_render_sem,
                gen_error,
                engine=engine,
                input_mode=input_mode,
                skip_capture=skip_capture,
                skip_validate=skip_validate,
            )
            p1_val_dict = p1_val.to_dict()

        _write_metrics_json(
            oneshot_dir,
            model_cfg=model_cfg,
            mode="oneshot",
            case=case,
            gen_wall_sec=p1_wall,
            planner_turns=p1_turns,
            repair_cycles=0,
            tokens=p1_tokens,
            val_dict=p1_val_dict,
            primary_profile=primary_prof,
            captured_profiles=p1_captured,
            engine=engine,
            input_mode=input_mode,
        )

        p1_status = "PASS" if p1_val_dict.get("valid") else "FAIL"
        st_status = "PASS" if stirrup_val.valid else f"FAIL ({stirrup_val.fatal_error})"
        print(
            f"[DONE]  model={model_id} case={case['id']} -> "
            f"Pass@1={p1_status} ({p1_wall:.1f}s) | Stirrup={st_status} ({total_wall_sec:.1f}s, repairs={repair_cycles})",
            flush=True,
        )
        return stirrup_metrics


def os_env_or_none(var_name: str) -> str | None:
    val = os.environ.get(var_name, "").strip()
    return val or None


async def async_main(args: argparse.Namespace) -> None:
    models_doc = yaml.safe_load(Path(args.models_config).read_text(encoding="utf-8"))
    bench_doc = yaml.safe_load(Path(args.benchmarks_config).read_text(encoding="utf-8"))
    prof_doc = yaml.safe_load(Path(args.profiles_config).read_text(encoding="utf-8"))

    if args.mode not in models_doc["modes"]:
        raise SystemExit(f"Unknown --mode '{args.mode}'. Choices: {list(models_doc['modes'])}")
    mode_cfg = models_doc["modes"][args.mode]

    if args.models:
        allow = {x.strip() for x in args.models.split(",") if x.strip()}
        selected_models = [m for m in models_doc["models"] if m["id"] in allow or m["model_slug"] in allow]
    else:
        selected_models = [m for m in models_doc["models"] if m.get("enabled", True)]
    if not selected_models:
        raise SystemExit("No models matched --models filter.")

    selected_cases = bench_doc["cases"]
    if args.domains:
        doms = {x.strip() for x in args.domains.split(",") if x.strip()}
        selected_cases = [c for c in selected_cases if c["domain"] in doms]
    if args.cases:
        cids = {x.strip() for x in args.cases.split(",") if x.strip()}
        selected_cases = [c for c in selected_cases if c["id"] in cids]
    if not selected_cases:
        raise SystemExit("No benchmark cases matched --domains / --cases filter.")

    prof_names = [x.strip() for x in args.profiles.split(",") if x.strip()]
    profiles_to_capture = {name: prof_doc["profiles"][name] for name in prof_names}

    # Fast preflight DNS check so networkless sandboxes fail cleanly before creating output dirs
    import socket
    from urllib.parse import urlparse
    gw_url = os_env_or_none(models_doc["gateway"].get("base_url_env", "XM_API_BASE_URL")) or models_doc["gateway"].get("default_base_url", "")
    gw_host = urlparse(gw_url).hostname
    if gw_host:
        socket.gethostbyname(gw_host)

    outputs_root = Path(args.outputs_dir).resolve()
    sem = asyncio.Semaphore(max(1, args.concurrency))
    render_sem = asyncio.Semaphore(max(1, args.render_concurrency))
    verify_sem = asyncio.Semaphore(max(2, args.render_concurrency + 1))

    # Interleave models across cases so concurrent workers hit different upstream providers simultaneously
    pairs = [
        (m, c)
        for c in selected_cases
        for m in selected_models
    ]

    tasks = [
        evaluate_single_item(
            sem=sem,
            model_cfg=m,
            gateway_cfg=models_doc["gateway"],
            mode=args.mode,
            mode_cfg=mode_cfg,
            case=c,
            profiles_to_capture=profiles_to_capture,
            outputs_root=outputs_root,
            render_sem=render_sem,
            verify_sem=verify_sem,
            overwrite=args.overwrite,
            engine=args.engine,
            input_mode=args.input_mode,
            ref_images_dir=Path(args.ref_images_dir).resolve(),
            skip_capture=args.skip_capture,
            skip_validate=args.skip_validate,
        )
        for m, c in pairs
    ]
    await asyncio.gather(*tasks)
    md_path, html_path = generate_reports(outputs_root)
    print(f"\nBatch completed! Reports generated:\n  - {md_path}\n  - {html_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run XM-World CWM batch API evaluation across models & cases.")
    parser.add_argument("--input-mode", default="t2c", choices=["t2c", "i2c"], help="t2c (Text-to-Code) | i2c (Image-to-Code with Frame-0 reference)")
    parser.add_argument("--ref-images-dir", default=str(REPO_ROOT / "assets" / "i2c_references"), help="Directory containing <case_id>.png Frame-0 reference images for I2C mode")
    parser.add_argument("--engine", default="threejs", choices=["threejs", "blender"], help="3D runtime engine: threejs | blender")
    parser.add_argument("--mode", default="stirrup_fast", help="stirrup_fast (default two-stage) | oneshot | stirrup_thorough")
    parser.add_argument("--models", default="", help="Comma-separated model IDs (empty = all enabled in models.yaml)")
    parser.add_argument("--domains", default="", help="Comma-separated domains: roaming,driving,open_game")
    parser.add_argument("--cases", default="", help="Comma-separated case IDs, e.g. R3_alpine_village,D2_elevated_highway,G1_cyberpunk_megacity")
    parser.add_argument("--profiles", default="720p_24fps", help="Comma-separated capture profiles from capture_profiles.yaml")
    parser.add_argument("--concurrency", type=int, default=4, help="Max concurrent LLM agent sessions")
    parser.add_argument(
        "--render-concurrency",
        type=int,
        default=2,
        help="Max simultaneous headless Chromium WebGL renderers (prevents CPU spikes)",
    )
    parser.add_argument("--overwrite", action="store_true", help="Re-run even if completed metrics.json already exists")
    parser.add_argument(
        "--skip-capture",
        action="store_true",
        help="Validate and emit validation_grid.png + metrics.json only, skipping multi-frame MP4 capture",
    )
    parser.add_argument(
        "--skip-validate",
        action="store_true",
        help="Skip both post-generation validation render and multi-frame MP4 capture (emit code/blend + metrics.json only)",
    )
    parser.add_argument("--models-config", default=str(REPO_ROOT / "configs" / "models.yaml"))
    parser.add_argument("--benchmarks-config", default=str(REPO_ROOT / "configs" / "benchmarks_15.yaml"))
    parser.add_argument("--profiles-config", default=str(REPO_ROOT / "configs" / "capture_profiles.yaml"))
    parser.add_argument("--outputs-dir", default=str(REPO_ROOT / "outputs"))
    args = parser.parse_args()
    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
