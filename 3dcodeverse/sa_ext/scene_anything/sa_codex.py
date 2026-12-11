"""Shared battle-tested Codex CLI runner for SceneVerse-SA on the 80G GPU node (Mify gateway).

Creates an isolated per-invocation `CODEX_HOME/config.toml` so parallel Author & Judge workers
never contend on config or session state, parses `--json` JSONL events for exact token accounting
and final assistant text extraction, and never hardcodes API keys.
"""

from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from PIL import Image


DEFAULT_BASE_URL = "http://model.mify.ai.srv/v1"
DEFAULT_API_KEY_FILE = Path("/mnt/images-ks3-hd/workspace/chenkaijin/Agent_tryout/Xiaomi-World/api/api_key.txt")
DEFAULT_NODE_BIN_DIR = Path("/mnt/images-ks3-hd/workspace/chenkaijin/Agent_tryout/Xiaomi-World/.bin/node/bin")


def _encode_image_data_url(img_path: Path, max_side: int = 1024) -> str:
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        w, h = im.size
        if max(w, h) > max_side:
            scale = max_side / float(max(w, h))
            im = im.resize((max(16, int(w * scale)), max(16, int(h * scale))), Image.Resampling.LANCZOS)
        elif min(w, h) < 16:
            im = im.resize((max(32, w), max(32, h)), Image.Resampling.NEAREST)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=88)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"


def _safe_resolve_in_workdir(workdir: Path, rel_path: str) -> Path:
    wd = workdir.resolve()
    cand = (wd / rel_path.lstrip("/")).resolve()
    cand.relative_to(wd)  # raises ValueError if escaping workdir
    return cand


_CHAT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a text file inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path inside workspace, e.g. src/env.py or briefs/scene_graph.json"},
                    "content": {"type": "string", "description": "Complete file contents"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read an existing text file inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path inside workspace"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact substring in an existing file inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files under a relative subdirectory in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "subdir": {"type": "string", "description": "Relative directory (default '.')"},
                },
            },
        },
    },
]


def _execute_chat_tool(workdir: Path, name: str, args_raw: str) -> str:
    try:
        args = json.loads(args_raw) if isinstance(args_raw, str) and args_raw.strip() else {}
    except Exception as exc:
        return f"ERROR: invalid JSON arguments: {exc}"
    try:
        if name == "write_file":
            p = _safe_resolve_in_workdir(workdir, str(args["path"]))
            p.parent.mkdir(parents=True, exist_ok=True)
            content = str(args["content"])
            p.write_text(content, encoding="utf-8")
            return f"OK: wrote {p.relative_to(workdir.resolve())} ({len(content.splitlines())} lines, {len(content)} chars)"
        if name == "read_file":
            p = _safe_resolve_in_workdir(workdir, str(args["path"]))
            if not p.is_file():
                return f"ERROR: file not found: {args['path']}"
            txt = p.read_text(encoding="utf-8", errors="replace")
            return txt[:24000]
        if name == "edit_file":
            p = _safe_resolve_in_workdir(workdir, str(args["path"]))
            if not p.is_file():
                return f"ERROR: file not found: {args['path']}"
            txt = p.read_text(encoding="utf-8", errors="replace")
            old = str(args["old_text"])
            if old not in txt:
                return f"ERROR: old_text not found in {args['path']}"
            p.write_text(txt.replace(old, str(args["new_text"]), 1), encoding="utf-8")
            return f"OK: edited {args['path']}"
        if name == "list_files":
            sub = str(args.get("subdir") or ".")
            p = _safe_resolve_in_workdir(workdir, sub)
            if not p.is_dir():
                return f"ERROR: directory not found: {sub}"
            items = sorted(str(x.relative_to(workdir.resolve())) for x in p.rglob("*") if x.is_file())[:120]
            return "\n".join(items) if items else "(empty)"
        return f"ERROR: unknown tool {name}"
    except Exception as exc:
        return f"ERROR: {exc}"


def _run_openai_chat_agent(
    *,
    model: str,
    workdir: Path,
    prompt: str,
    images: list[Path] | None = None,
    timeout_s: int = 900,
    log_path: Path | None = None,
    base_url: str = DEFAULT_BASE_URL,
    api_key: str = "",
    max_turns: int = 16,
) -> dict[str, Any]:
    """Direct non-streaming OpenAI /v1/chat/completions tool-calling agent for non-GPT models (Qwen, MiniMax, etc.)."""
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    user_content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for img in (images or []):
        if Path(img).is_file():
            try:
                user_content.append({
                    "type": "image_url",
                    "image_url": {"url": _encode_image_data_url(Path(img))},
                })
            except Exception:
                pass

    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are an autonomous 3D coding & scene-planning agent. "
                "Use the provided tools (`write_file`, `read_file`, `edit_file`, `list_files`) "
                "to create and inspect files directly inside the workspace. "
                "When writing files, ALWAYS write complete, runnable code via `write_file` (do not just print code blocks without writing them). "
                "Keep internal reasoning concise and avoid redundant reads of large raw camera/matrix files already summarized in the prompt; emit tool calls promptly. "
                "When all requested files are written (or if asked to output JSON only), finish with a concise final message."
            ),
        },
        {"role": "user", "content": user_content},
    ]

    t0 = time.monotonic()
    stdout_path = log_path if log_path is not None else (workdir / ".codex_homes" / f"chat_{uuid.uuid4().hex[:8]}.jsonl")
    stdout_path.parent.mkdir(parents=True, exist_ok=True)

    jsonl_lines: list[str] = []
    in_tok = cache_read = out_tok = reason_tok = 0
    turns = 0
    final_text = ""

    for turn in range(1, max_turns + 1):
        if time.monotonic() - t0 > timeout_s:
            raise RuntimeError(f"chat agent timed out after {timeout_s}s on turn {turn}")
        max_tok = 16384 if "minimax" in model.lower() else 65536
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "tools": _CHAT_TOOLS,
            "tool_choice": "auto",
            "max_tokens": max_tok,
            "temperature": 0.2,
        }
        body_bytes = json.dumps(payload).encode("utf-8")
        resp_obj: dict[str, Any] | None = None
        last_err = ""
        for attempt in range(1, 6):
            req = urllib.request.Request(url, data=body_bytes, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=min(360, max(60, int(timeout_s - (time.monotonic() - t0))))) as r:
                    cand_obj = json.loads(r.read().decode("utf-8", errors="replace"))
                    if cand_obj.get("error") or not cand_obj.get("choices"):
                        last_err = f"Empty/error 200 payload: {str(cand_obj)[:300]}"
                        if attempt < 5:
                            wait_s = 15 * attempt
                            print(f"[SA-CHAT] {model} {last_err}; retrying in {wait_s}s ({attempt}/5)...", flush=True)
                            time.sleep(wait_s)
                            continue
                        raise RuntimeError(last_err)
                    resp_obj = cand_obj
                    break
            except urllib.error.HTTPError as e:
                err_txt = e.read().decode("utf-8", errors="replace")[:800]
                last_err = f"HTTP {e.code}: {err_txt}"
                if e.code in (429, 500, 502, 503, 504) and attempt < 5:
                    wait_s = 20 * attempt
                    print(f"[SA-CHAT] {model} {e.code} on attempt {attempt}/5; backing off {wait_s}s...", flush=True)
                    time.sleep(wait_s)
                    continue
                raise RuntimeError(f"Mify chat error ({model}): {last_err}") from e
            except Exception as e:
                last_err = str(e)
                if attempt < 5:
                    time.sleep(10 * attempt)
                    continue
                raise RuntimeError(f"Mify chat request failed ({model}): {last_err}") from e

        assert resp_obj is not None
        turns += 1
        u = resp_obj.get("usage") or {}
        p_tok = int(u.get("prompt_tokens", 0) or 0)
        c_tok = int(u.get("completion_tokens", 0) or 0)
        p_det = u.get("prompt_tokens_details") or {}
        c_det = u.get("completion_tokens_details") or {}
        cr = int(p_det.get("cached_tokens", 0) or u.get("cache_read_input_tokens", 0) or 0)
        rt = int(c_det.get("reasoning_tokens", 0) or 0)
        in_tok += p_tok
        cache_read += cr
        out_tok += c_tok
        reason_tok += rt

        choice = (resp_obj.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        content = msg.get("content") or ""
        if isinstance(content, list):
            content = "\n".join(str(x.get("text", "")) for x in content if isinstance(x, dict))
        tool_calls = msg.get("tool_calls") or []

        jsonl_lines.append(json.dumps({
            "type": "turn.completed",
            "usage": {
                "input_tokens": p_tok,
                "cached_input_tokens": cr,
                "output_tokens": c_tok,
                "reasoning_output_tokens": rt,
            },
        }))
        if content:
            final_text = str(content)
            jsonl_lines.append(json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": final_text}}))

        # Flush incrementally so live monitors can observe progress
        stdout_path.write_text("\n".join(jsonl_lines) + "\n", encoding="utf-8")

        if not tool_calls:
            finish_reason = str(choice.get("finish_reason") or "")
            if finish_reason == "length" and turn < max_turns:
                # Model exhausted output tokens on reasoning before emitting tool calls — nudge it to emit immediately
                messages.append({
                    "role": "user",
                    "content": (
                        "Your previous turn hit max_tokens while reasoning before calling tools. "
                        "Keep reasoning very brief and immediately call `write_file` now to write the required file(s)."
                    ),
                })
                continue
            break

        # Append assistant message (preserve reasoning_content if present for MiniMax/Qwen)
        asst_msg: dict[str, Any] = {"role": "assistant", "content": content or None, "tool_calls": tool_calls}
        if msg.get("reasoning_content"):
            asst_msg["reasoning_content"] = msg["reasoning_content"]
        messages.append(asst_msg)

        for tc in tool_calls:
            fn = tc.get("function") or {}
            fname = str(fn.get("name") or "")
            fargs = str(fn.get("arguments") or "{}")
            result = _execute_chat_tool(workdir, fname, fargs)
            jsonl_lines.append(json.dumps({"type": "tool.result", "tool": fname, "result": result[:400]}))
            messages.append({
                "role": "tool",
                "tool_call_id": str(tc.get("id") or f"call_{uuid.uuid4().hex[:8]}"),
                "content": result,
            })
        stdout_path.write_text("\n".join(jsonl_lines) + "\n", encoding="utf-8")

    elapsed = round(time.monotonic() - t0, 2)
    tokens = {
        "input": in_tok,
        "uncached_input": max(0, in_tok - cache_read),
        "cache_read": cache_read,
        "output": out_tok,
        "reasoning": reason_tok,
        "total": in_tok + out_tok,
    }
    return {
        "text": final_text,
        "turns": turns,
        "tokens": tokens,
        "elapsed_s": elapsed,
        "returncode": 0,
    }


def _should_use_chat_agent(model: str) -> bool:
    m = model.lower()
    # Native Codex Responses API is rock-solid for OpenAI GPT-6 / GPT-5 / o-series;
    # non-OpenAI providers (Qwen, MiniMax, DeepSeek, Kimi, Claude, Gemini) run cleanly via /v1/chat/completions.
    if any(k in m for k in ("gpt-", "o1", "o3", "o4", "codex")):
        return False
    return True


def resolve_api_key(api_key_file: Path | None = None) -> str:
    for var in ("XM_API_KEY", "MIFY_API_KEY", "OPENAI_API_KEY"):
        v = os.environ.get(var, "").strip()
        if v:
            return v
    cand = api_key_file or DEFAULT_API_KEY_FILE
    if cand.is_file():
        return cand.read_text(encoding="utf-8").strip()
    raise RuntimeError("No API key found in XM_API_KEY/OPENAI_API_KEY or api_key.txt")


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


def parse_codex_jsonl(raw_log: str) -> tuple[str, int, dict[str, int]]:
    """Extract final assistant text message + exact turn/token counts from `codex exec --json`."""
    turns = 0
    in_tok = cache_read = out_tok = reason_tok = 0
    messages: list[str] = []
    for line in raw_log.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        etype = ev.get("type")
        if etype == "turn.completed":
            turns += 1
            u = ev.get("usage") or {}
            in_tok += int(u.get("input_tokens", 0) or 0)
            cache_read += int(u.get("cached_input_tokens", 0) or 0)
            out_tok += int(u.get("output_tokens", 0) or 0)
            reason_tok += int(u.get("reasoning_output_tokens", 0) or 0)
        elif etype == "item.completed":
            item = ev.get("item") or {}
            if item.get("type") in ("agent_message", "message") and item.get("text"):
                messages.append(str(item["text"]))
            elif item.get("type") == "message" and isinstance(item.get("content"), list):
                parts = [str(c.get("text", "")) for c in item["content"] if isinstance(c, dict) and c.get("text")]
                if parts:
                    messages.append("\n".join(parts))

    uncached = max(0, in_tok - cache_read)
    tokens = {
        "input": in_tok,
        "uncached_input": uncached,
        "cache_read": cache_read,
        "output": out_tok,
        "reasoning": reason_tok,
        "total": in_tok + out_tok,
    }
    final_text = messages[-1] if messages else raw_log
    return final_text, turns, tokens


def run_codex_mify(
    *,
    codex_bin: str,
    model: str,
    effort: str,
    workdir: Path,
    prompt: str,
    images: list[Path] | None = None,
    timeout_s: int = 900,
    log_path: Path | None = None,
    base_url: str = DEFAULT_BASE_URL,
    api_key_file: Path | None = None,
    node_bin_dir: Path | None = None,
    codex_home_root: Path | None = None,
) -> dict[str, Any]:
    api_key = resolve_api_key(api_key_file)
    if _should_use_chat_agent(model):
        return _run_openai_chat_agent(
            model=model,
            workdir=workdir,
            prompt=prompt,
            images=images,
            timeout_s=timeout_s,
            log_path=log_path,
            base_url=base_url,
            api_key=api_key,
        )
    ch_root = codex_home_root or (workdir / ".codex_homes")
    codex_home = ch_root / f"worker_{uuid.uuid4().hex[:10]}"
    _write_codex_config(codex_home, model, effort, base_url)

    env = os.environ.copy()
    nb = node_bin_dir or DEFAULT_NODE_BIN_DIR
    path_prefix = f"{nb}:" if nb.is_dir() else ""
    env.update({
        "CODEX_HOME": str(codex_home),
        "XM_API_KEY": api_key,
        "OPENAI_API_KEY": api_key,
        "OPENAI_BASE_URL": base_url.rstrip("/"),
        "PATH": f"{path_prefix}{env.get('PATH', '')}",
    })

    cmd = [
        codex_bin,
        "exec",
        "--json",
        "--dangerously-bypass-approvals-and-sandbox",
        "--ephemeral",
        "--ignore-rules",
        "--skip-git-repo-check",
        "-c", "shell_environment_policy.inherit=all",
        "-C", str(workdir),
        "-m", model,
    ]
    for img in (images or []):
        if Path(img).is_file():
            cmd.extend(["--image", str(img)])
    cmd.extend(["--", "-"])

    t0 = time.monotonic()
    stdout_path = log_path if log_path is not None else (codex_home / "stdout.jsonl")
    stderr_path = stdout_path.with_suffix(".stderr.txt")
    stdout_path.parent.mkdir(parents=True, exist_ok=True)

    max_attempts = 5
    stdout = stderr = ""
    returncode = 1
    for attempt in range(1, max_attempts + 1):
        with open(stdout_path, "w", encoding="utf-8") as fout, open(stderr_path, "w", encoding="utf-8") as ferr:
            proc = subprocess.run(
                cmd,
                cwd=str(workdir),
                env=env,
                input=prompt,
                stdout=fout,
                stderr=ferr,
                text=True,
                timeout=timeout_s,
            )
        returncode = proc.returncode
        stdout = stdout_path.read_text(encoding="utf-8", errors="replace") if stdout_path.is_file() else ""
        stderr = stderr_path.read_text(encoding="utf-8", errors="replace") if stderr_path.is_file() else ""
        if returncode == 0:
            break
        if ("429" in stdout or "429" in stderr or "Too Many Requests" in stdout) and attempt < max_attempts:
            wait_s = 25 * attempt
            print(f"[SA-CODEX] 429 rate-limit on attempt {attempt}/{max_attempts}; backing off {wait_s}s...", flush=True)
            time.sleep(wait_s)
            continue
        break

    elapsed = round(time.monotonic() - t0, 2)
    final_text, turns, tokens = parse_codex_jsonl(stdout)
    if returncode != 0:
        raise RuntimeError(
            f"codex exec failed (exit {returncode}, {elapsed}s, turns={turns}): {stderr[-800:] or stdout[-800:]}"
        )
    return {
        "text": final_text,
        "turns": turns,
        "tokens": tokens,
        "elapsed_s": elapsed,
        "returncode": returncode,
    }
