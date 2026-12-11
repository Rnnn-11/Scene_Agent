#!/usr/bin/env python3
"""Run 3DCodeVerse benchmark pilots with native Codex CLI (GPT-6.2-Astra) + fresh-context blind judge.

Designed to run inside /mnt/images-ks3-hd/workspace/chenkaijin/Agent_tryout/3dcodeverse on the 80G GPU node
(strictly confined to Agent_tryout; zero external network needed).
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from time import perf_counter
from typing import Any


ROOT_DEFAULT = Path("/mnt/images-ks3-hd/workspace/chenkaijin/Agent_tryout/3dcodeverse")
XM_ROOT_DEFAULT = Path("/mnt/images-ks3-hd/workspace/chenkaijin/Agent_tryout/Xiaomi-World")


def _parse_codex_jsonl(raw_log: str) -> tuple[int, dict[str, int]]:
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
        if ev.get("type") == "turn.completed":
            turns += 1
            u = ev.get("usage") or {}
            in_tok += int(u.get("input_tokens", 0) or 0)
            cache_read += int(u.get("cached_input_tokens", 0) or 0)
            out_tok += int(u.get("output_tokens", 0) or 0)
            reason_tok += int(u.get("reasoning_output_tokens", 0) or 0)
    uncached = max(0, in_tok - cache_read)
    return turns, {
        "input": in_tok,
        "uncached_input": uncached,
        "cache_read": cache_read,
        "output": out_tok,
        "reasoning": reason_tok,
        "new_tokens": uncached + out_tok,
        "total": in_tok + out_tok,
    }


def _write_codex_config(codex_home: Path, model_slug: str, effort: str, base_url: str) -> None:
    codex_home.mkdir(parents=True, exist_ok=True)
    effort_line = f'model_reasoning_effort = "{effort}"\n' if effort and effort != "default" else ""
    cfg = (
        'model_provider = "mify"\n'
        f'model = "{model_slug}"\n'
        f"{effort_line}\n"
        "[model_providers.mify]\n"
        'name = "Mify Gateway"\n'
        f'base_url = "{base_url.rstrip("/")}"\n'
        'env_key = "XM_API_KEY"\n'
        'wire_api = "responses"\n'
        "supports_websockets = false\n"
    )
    (codex_home / "config.toml").write_text(cfg, encoding="utf-8")


def _run_codex(
    *,
    codex_bin: Path,
    codex_home: Path,
    cwd: Path,
    model_slug: str,
    effort: str,
    base_url: str,
    api_key: str,
    prompt: str,
    log_path: Path,
    tmp_dir: Path,
    node_bin_dir: Path,
    images: list[Path] | None = None,
    timeout_sec: int = 1800,
) -> dict[str, Any]:
    _write_codex_config(codex_home, model_slug, effort, base_url)
    env = dict(os.environ)
    env.update(
        {
            "CODEX_HOME": str(codex_home),
            "XM_API_KEY": api_key,
            "OPENAI_API_KEY": api_key,
            "OPENAI_BASE_URL": base_url.rstrip("/"),
            "PATH": f"{node_bin_dir}:{env.get('PATH', '')}",
        }
    )
    cmd = [
        str(codex_bin),
        "exec",
        "--json",
        "--dangerously-bypass-approvals-and-sandbox",
        "--ephemeral",
        "--ignore-rules",
        "--skip-git-repo-check",
        "-c",
        "shell_environment_policy.inherit=all",
        "-C",
        str(cwd),
        "-m",
        model_slug,
    ]
    for img in images or []:
        if img.is_file():
            cmd.extend(["--image", str(img)])
    cmd.extend(["--", "-"])

    t0 = perf_counter()
    timed_out = False
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            env=env,
            input=prompt,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        rc = proc.returncode
        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        rc = 124
        stdout = (exc.stdout or "") if isinstance(exc.stdout, str) else (exc.stdout or b"").decode("utf-8", "replace")
        stderr = (exc.stderr or "") if isinstance(exc.stderr, str) else (exc.stderr or b"").decode("utf-8", "replace")
    wall = round(perf_counter() - t0, 2)

    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(stdout, encoding="utf-8")
    if stderr:
        log_path.with_suffix(".stderr.txt").write_text(stderr, encoding="utf-8")

    turns, tokens = _parse_codex_jsonl(stdout)
    return {
        "returncode": rc,
        "timed_out": timed_out,
        "wall_sec": wall,
        "turns": turns,
        "tokens": tokens,
        "log_path": str(log_path),
    }


def _run_3dcode(c3d_bin: Path, args: list[str], cwd: Path, timeout_sec: int = 600) -> tuple[int, str, str, float]:
    t0 = perf_counter()
    proc = subprocess.run(
        [str(c3d_bin), *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=timeout_sec,
    )
    return proc.returncode, proc.stdout or "", proc.stderr or "", round(perf_counter() - t0, 2)


def _lang_skill_name(language: str) -> str:
    return "3d-lang-" + language.replace("_", "-")


def _plan_ref_name(track: str) -> str:
    mapping = {
        "static_object": "plan-static.md",
        "articulated_object": "plan-articulated.md",
        "scene": "plan-scene.md",
        "graphics": "plan-graphics.md",
    }
    return mapping[track]


def _build_r00_prompt(
    *,
    c3d_root: Path,
    c3d_bin: Path,
    workspace: Path,
    track: str,
    language: str,
    prompt_text: str,
    must_have: list[str],
    dims: list[str],
    references: list[Path],
) -> str:
    harness = c3d_root / "harness"
    skill_main = harness / "skills" / "3dcodeverse" / "SKILL.md"
    skill_lang = harness / "skills" / _lang_skill_name(language) / "SKILL.md"
    plan_ref = harness / "skills" / "3dcodeverse" / "references" / _plan_ref_name(track)

    init_parts = [
        str(c3d_bin),
        "init",
        "--workspace",
        str(workspace),
        "--track",
        track,
        "--language",
        language,
        "--prompt",
        prompt_text,
    ]
    for item in must_have:
        init_parts.extend(["--must-have", item])
    for d in dims:
        init_parts.extend(["--dims", d])
    for ref in references:
        init_parts.extend(["--references", str(ref)])
    init_cmd = shlex.join(init_parts)

    ref_note = ""
    if references:
        ref_list = "\n".join(f"- `{p}`" for p in references)
        ref_note = (
            f"\nReference image(s) have been attached and are at:\n{ref_list}\n"
            "Inspect the reference image(s) carefully BEFORE planning. "
            + (
                "For `static_object`, match the first reference's silhouette, proportions, part set, materials, and visible details, "
                f"and run `{c3d_bin} compare-reference --workspace {workspace}` during your r00 look to inspect outline IoU and silhouette diff.\n"
                if track == "static_object"
                else "For `scene`, match the reference's color palette, atmosphere, lighting contrast, architectural character, and spatial depth.\n"
            )
        )

    look_cmd = (
        f"`{c3d_bin} render-sheet --workspace {workspace}`"
        + (f" and `{c3d_bin} compare-reference --workspace {workspace}`" if references else "")
        if track == "static_object"
        else f"`{c3d_bin} scene-views --workspace {workspace}` and `{c3d_bin} check-placement --workspace {workspace}`"
    )

    return f"""You are running a 3DCodeVerse benchmark round (r00) using Blender 5.2 LTS on a headless GPU machine.

STRICT BOUNDARY: Stay strictly inside `{c3d_root}` (reading skills from `{harness}/skills/` and writing ONLY inside `{workspace}`). Do NOT touch any directory outside `/mnt/images-ks3-hd/workspace/chenkaijin/Agent_tryout`.

Always invoke the `3dcode` instrument by its exact absolute path:
`{c3d_bin}`
NOTE: On this shared filesystem, each `3dcode` call (especially `check`, `render-sheet`, `scene-views`, `compare-reference`) can take 1–4 minutes. Always run every `3dcode` command in the foreground with a generous shell timeout (`>= 300000` ms) and wait for it to finish.

Follow the 3DCodeVerse loop strictly:
1. **Read & Init (Step 0)**: In ONE step, read these three files:
   - `{skill_main}`
   - `{skill_lang}`
   - `{plan_ref}`
   And initialize the workspace with:
   ```bash
   {init_cmd}
   ```
{ref_note}
2. **Plan & Validate (Steps 1–2)**: Write `{workspace}/plan.json` following `{plan_ref}` with exact metric dimensions and concise acceptance items, then run:
   `{c3d_bin} validate-plan --workspace {workspace}`
   Fix any schema/validator errors until PASS.
3. **Author Modular Code & Check (Step 3)**: Write clean, high-detail modular Blender 5.2 `bpy`/`bmesh` code under `{workspace}/src/` following `{skill_lang}` (rich procedural geometry, bevels/chamfers, recessed details, proper multi-slot PBR materials, exact contact flushness, zero placeholder boxes). Run:
   `{c3d_bin} check --workspace {workspace}`
   Fix every ERROR until `check` reports 0 ERRORs.
4. **r00's One Look**: After a clean `check`, run {look_cmd}. Visually inspect the rendered PNG(s) using `view_image`. If anything is visibly broken, detached, misaligned, poorly framed, or fails to read as the target, perform ONE focused edit pass and re-run `{c3d_bin} check --workspace {workspace}` until 0 ERRORs.
5. **Stop BEFORE judging**: Do NOT run `3dcode judge` or `3dcode score` — an external fresh-context blind judge will score your workspace immediately after you finish. Conclude with a concise summary of what you built and the final `3dcode check` verdict.

Target Request:
{prompt_text}
"""


def _build_refine_prompt(
    *,
    c3d_root: Path,
    c3d_bin: Path,
    workspace: Path,
    track: str,
    round_idx: int,
    prev_score_text: str,
    has_references: bool,
) -> str:
    look_cmd = (
        f"`{c3d_bin} render-sheet --workspace {workspace}`"
        + (f" and `{c3d_bin} compare-reference --workspace {workspace}`" if has_references else "")
        if track == "static_object"
        else f"`{c3d_bin} scene-views --workspace {workspace}`"
    )
    return f"""You are running 3DCodeVerse refine round `r{round_idx:02d}` on workspace `{workspace}`.

STRICT BOUNDARY: Stay strictly inside `{c3d_root}` and edit ONLY files under `{workspace}/src/` (and `plan.json` cameras ONLY if a camera finding explicitly requires it). Never open `judge/` files or edit `spec.json`.

Always invoke `3dcode` by its exact absolute path: `{c3d_bin}`
NOTE: Each `3dcode` call can take 1–4 minutes on this shared filesystem — always use a generous shell timeout (`>= 300000` ms) and wait for it to finish.

The fresh-context blind judge scored the previous round and `3dcode score` produced this verdict and improvement list:

```
{prev_score_text.strip()}
```

Instructions:
1. Fix EVERY gate ERROR (`[gate/...]`) first, then address the highest-priority visual/geometric improvement items listed above using surgical edits to the specific modules in `{workspace}/src/`. Keep all unaffected part names, dimensions, and working geometry intact.
2. Run `{c3d_bin} check --workspace {workspace}` and fix any ERRORs until 0 ERRORs remain.
3. Take your ONE refine look using {look_cmd}, open the rendered PNG(s) with `view_image` to confirm the listed items improved visibly, and make at most one final fix + `check` if needed.
4. Do NOT run `3dcode judge` or `3dcode score` — the external blind judge will score `r{round_idx:02d}` next. Conclude with a brief summary of your changes.
"""


def _run_blind_judge_and_score(
    *,
    c3d_root: Path,
    c3d_bin: Path,
    codex_bin: Path,
    node_bin_dir: Path,
    workspace: Path,
    round_idx: int,
    model_slug: str,
    effort: str,
    base_url: str,
    api_key: str,
    timeout_sec: int,
) -> dict[str, Any]:
    rc, out, err, pack_sec = _run_3dcode(
        c3d_bin,
        ["judge", "--workspace", str(workspace), "--round", str(round_idx), "--json"],
        cwd=c3d_root,
        timeout_sec=2400,
    )
    judge_dir = workspace / "judge" / f"r{round_idx:02d}"
    brief_path = judge_dir / "brief.md"
    if not brief_path.is_file():
        # Retry once if check had gate ERRORs (3dcode judge packs on second call with src unchanged)
        rc, out, err, pack_sec2 = _run_3dcode(
            c3d_bin,
            ["judge", "--workspace", str(workspace), "--round", str(round_idx), "--json"],
            cwd=c3d_root,
            timeout_sec=2400,
        )
        pack_sec = round(pack_sec + pack_sec2, 2)

    pack_json: dict[str, Any] = {}
    try:
        pack_json = json.loads(out)
    except Exception:
        pack_json = {"raw_stdout": out, "raw_stderr": err}

    if not brief_path.is_file():
        return {
            "round": round_idx,
            "pack_ok": False,
            "pack_sec": pack_sec,
            "pack_rc": rc,
            "pack_stdout": out[:2000],
            "pack_stderr": err[:2000],
        }

    instruction = (
        (pack_json.get("numbers") or {}).get("instruction")
        or f"Judge ONLY the folder {judge_dir}/. Read brief.md and all images in {judge_dir}/, write {judge_dir}/judgment.json, and reply 'wrote {judge_dir}/judgment.json'."
    )
    images = sorted(p for p in judge_dir.iterdir() if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    judge_agent_md = (c3d_root / "harness" / "agents" / "3d-judge.md").read_text(encoding="utf-8")

    judge_prompt = (
        f"{judge_agent_md}\n\n"
        "---\n"
        "All images from the judge folder are attached to this message in alphabetical filename order:\n"
        + "\n".join(f"- `{p.name}` (`{p}`)" for p in images)
        + "\n\n"
        f"JUDGE INSTRUCTION:\n{instruction}\n\n"
        f"Read `{brief_path}` now, inspect every attached image tile carefully, write the exact valid JSON object to `{judge_dir / 'judgment.json'}`, and reply with ONLY `wrote {judge_dir / 'judgment.json'}`."
    )

    judge_run = _run_codex(
        codex_bin=codex_bin,
        codex_home=workspace / ".codex_home" / f"judge_r{round_idx:02d}",
        cwd=judge_dir,
        model_slug=model_slug,
        effort=effort,
        base_url=base_url,
        api_key=api_key,
        prompt=judge_prompt,
        log_path=workspace / ".logs" / f"judge_r{round_idx:02d}.jsonl",
        tmp_dir=c3d_root / ".tmp",
        node_bin_dir=node_bin_dir,
        images=images,
        timeout_sec=timeout_sec,
    )

    score_rc, score_out, score_err, score_sec = _run_3dcode(
        c3d_bin,
        ["score", "--workspace", str(workspace), "--round", str(round_idx)],
        cwd=c3d_root,
        timeout_sec=600,
    )
    score_path = judge_dir / "score.json"
    score_data = json.loads(score_path.read_text(encoding="utf-8")) if score_path.is_file() else None
    return {
        "round": round_idx,
        "pack_ok": True,
        "pack_sec": pack_sec,
        "judge_images": [str(p) for p in images],
        "judge_run": judge_run,
        "score_rc": score_rc,
        "score_sec": score_sec,
        "score_text": score_out,
        "score_stderr": score_err,
        "score_json": score_data,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--c3d-root", type=Path, default=ROOT_DEFAULT)
    ap.add_argument("--xm-root", type=Path, default=XM_ROOT_DEFAULT)
    ap.add_argument("--workspace", type=Path, required=True)
    ap.add_argument("--track", choices=["static_object", "articulated_object", "scene", "graphics"], required=True)
    ap.add_argument("--language", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--must-have", action="append", default=[])
    ap.add_argument("--dims", action="append", default=[])
    ap.add_argument("--references", action="append", default=[])
    ap.add_argument("--model", default="nxai/gpt-6.2-astra")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--base-url", default="http://model.mify.ai.srv/v1")
    ap.add_argument("--refine-rounds", type=int, default=1)
    ap.add_argument("--builder-timeout", type=int, default=1800)
    ap.add_argument("--judge-timeout", type=int, default=600)
    ap.add_argument("--resume-from-r00-judge", action="store_true")
    args = ap.parse_args()

    c3d_root = args.c3d_root.resolve()
    xm_root = args.xm_root.resolve()
    workspace = args.workspace.resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    (c3d_root / ".tmp").mkdir(parents=True, exist_ok=True)

    c3d_bin = c3d_root / "harness" / "bin" / "3dcode"
    node_bin_dir = xm_root / ".bin" / "node" / "bin"
    codex_bin = node_bin_dir / "codex"
    api_key = (xm_root / "api" / "api_key.txt").read_text(encoding="utf-8").strip()

    references = [Path(p).resolve() for p in args.references]

    print(f"[3DCV-PILOT] workspace={workspace} track={args.track} lang={args.language} model={args.model} ({args.effort})", flush=True)

    summary: dict[str, Any] = {
        "workspace": str(workspace),
        "track": args.track,
        "language": args.language,
        "model": args.model,
        "effort": args.effort,
        "prompt": args.prompt,
        "references": [str(p) for p in references],
        "rounds": [],
    }

    t_total = perf_counter()

    # --- Round 0: Builder ---
    if args.resume_from_r00_judge:
        if (workspace / "pilot_summary.json").is_file():
            prev_sum = json.loads((workspace / "pilot_summary.json").read_text(encoding="utf-8"))
            r00_builder = (prev_sum.get("rounds") or [{}])[0].get("builder") or {"resumed": True}
        else:
            r00_builder = {"resumed": True, "log_path": str(workspace / ".logs" / "builder_r00.jsonl")}
        print(f"[3DCV-PILOT] Resuming from r00 judge (preserving builder stats: wall={r00_builder.get('wall_sec')}s)", flush=True)
    else:
        r00_prompt = _build_r00_prompt(
            c3d_root=c3d_root,
            c3d_bin=c3d_bin,
            workspace=workspace,
            track=args.track,
            language=args.language,
            prompt_text=args.prompt,
            must_have=args.must_have,
            dims=args.dims,
            references=references,
        )
        print("[3DCV-PILOT] Starting r00 builder...", flush=True)
        r00_builder = _run_codex(
            codex_bin=codex_bin,
            codex_home=workspace / ".codex_home" / "builder_r00",
            cwd=workspace,
            model_slug=args.model,
            effort=args.effort,
            base_url=args.base_url,
            api_key=api_key,
            prompt=r00_prompt,
            log_path=workspace / ".logs" / "builder_r00.jsonl",
            tmp_dir=c3d_root / ".tmp",
            node_bin_dir=node_bin_dir,
            images=references,
            timeout_sec=args.builder_timeout,
        )
        print(f"[3DCV-PILOT] r00 builder finished: rc={r00_builder['returncode']} wall={r00_builder['wall_sec']}s turns={r00_builder['turns']} tok={r00_builder['tokens']['total']}", flush=True)

    # --- Round 0: Blind Judge + Score ---
    print("[3DCV-PILOT] Starting r00 judge-pack + blind judge + score...", flush=True)
    r00_judge = _run_blind_judge_and_score(
        c3d_root=c3d_root,
        c3d_bin=c3d_bin,
        codex_bin=codex_bin,
        node_bin_dir=node_bin_dir,
        workspace=workspace,
        round_idx=0,
        model_slug=args.model,
        effort=args.effort,
        base_url=args.base_url,
        api_key=api_key,
        timeout_sec=args.judge_timeout,
    )
    s0 = r00_judge.get("score_json") or {}
    print(f"[3DCV-PILOT] r00 score: overall={s0.get('overall')} passed={s0.get('passed')} caps={s0.get('caps_applied')}", flush=True)
    summary["rounds"].append({"round": 0, "builder": r00_builder, "judge": r00_judge})
    (workspace / "pilot_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # --- Optional Refine Rounds ---
    prev_score_text = r00_judge.get("score_text", "")
    prev_score_json = s0
    for r in range(1, args.refine_rounds + 1):
        if not prev_score_text.strip():
            break
        if prev_score_json.get("passed") and not (prev_score_json.get("improvement_plan") or prev_score_json.get("improvements")):
            print(f"[3DCV-PILOT] Stopping before r{r:02d}: already passed with empty improvement list.", flush=True)
            break

        ref_prompt = _build_refine_prompt(
            c3d_root=c3d_root,
            c3d_bin=c3d_bin,
            workspace=workspace,
            track=args.track,
            round_idx=r,
            prev_score_text=prev_score_text,
            has_references=bool(references),
        )
        print(f"[3DCV-PILOT] Starting r{r:02d} refine builder...", flush=True)
        r_builder = _run_codex(
            codex_bin=codex_bin,
            codex_home=workspace / ".codex_home" / f"builder_r{r:02d}",
            cwd=workspace,
            model_slug=args.model,
            effort=args.effort,
            base_url=args.base_url,
            api_key=api_key,
            prompt=ref_prompt,
            log_path=workspace / ".logs" / f"builder_r{r:02d}.jsonl",
            tmp_dir=c3d_root / ".tmp",
            node_bin_dir=node_bin_dir,
            images=references,
            timeout_sec=args.builder_timeout,
        )
        print(f"[3DCV-PILOT] r{r:02d} refine finished: rc={r_builder['returncode']} wall={r_builder['wall_sec']}s turns={r_builder['turns']} tok={r_builder['tokens']['total']}", flush=True)

        print(f"[3DCV-PILOT] Starting r{r:02d} judge-pack + blind judge + score...", flush=True)
        r_judge = _run_blind_judge_and_score(
            c3d_root=c3d_root,
            c3d_bin=c3d_bin,
            codex_bin=codex_bin,
            node_bin_dir=node_bin_dir,
            workspace=workspace,
            round_idx=r,
            model_slug=args.model,
            effort=args.effort,
            base_url=args.base_url,
            api_key=api_key,
            timeout_sec=args.judge_timeout,
        )
        sr = r_judge.get("score_json") or {}
        print(f"[3DCV-PILOT] r{r:02d} score: overall={sr.get('overall')} passed={sr.get('passed')} caps={sr.get('caps_applied')}", flush=True)
        summary["rounds"].append({"round": r, "builder": r_builder, "judge": r_judge})
        prev_score_text = r_judge.get("score_text", "")
        prev_score_json = sr
        (workspace / "pilot_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    summary["total_wall_sec"] = round(perf_counter() - t_total, 2)
    (workspace / "pilot_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[3DCV-PILOT] DONE total_wall={summary['total_wall_sec']}s -> {workspace / 'pilot_summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
