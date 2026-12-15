import json
import subprocess
import contextlib
import re
import time
from datetime import datetime, timezone
from copy import deepcopy
from pathlib import Path

from ..workspace import Failure, canonical, digest, write, read, filehash
from ..ledger import Ledger


def output_schema(schema):
    """The CLI uses strict structured output, including nested object definitions."""

    def visit(node):
        if not isinstance(node, dict):
            return
        node.pop("default", None)
        if node.get("type") == "object":
            props = node.setdefault("properties", {})
            props.pop("schema_version", None)
            for key in ("budget", "constraints"):
                if key in props and "properties" not in props[key]:
                    fields = (
                        {"usd": {"type": "number"}}
                        if key == "budget"
                        else {"preserve_camera": {"type": "boolean"}}
                    )
                    props[key] = {"type": "object", "properties": fields}
            node["required"] = list(props)
            node["additionalProperties"] = False
        for child in node.values():
            if isinstance(child, dict):
                visit(child)
            elif isinstance(child, list):
                for item in child:
                    visit(item)

    clean = deepcopy(schema)
    visit(clean)
    return clean


class CodexAgent:
    def __init__(self, cfg, live):
        self.cfg = cfg["codex"]
        self.live = live
        self.limits = cfg["budgets"]

    def invoke(self, stage, root, log, payload, *, images=(), schema=None, edit=False):
        if not self.live:
            raise Failure("live_required", stage)
        root = root.resolve()
        prompt = (
            (Path(__file__).parents[1] / "prompts" / (stage + ".md")).read_text()
            + "\n"
            + json.dumps(payload, ensure_ascii=False)
        )
        log.mkdir(parents=True, exist_ok=True)
        scope_root = next(
            (p for p in log.resolve().parents if (p / "case.json").exists()), None
        )
        budget_root = next((p for p in log.resolve().parents if (p / ".shared-model-budget").is_file()), None)
        if budget_root is not None:
            scope_root = budget_root
        ledger = Ledger(scope_root / "ledger.sqlite") if scope_root else None
        image_hashes = [filehash(image) for image in images]
        key = digest(
            canonical(
                [
                    str(log.resolve()),
                    prompt,
                    self.cfg,
                    image_hashes,
                    schema,
                ]
            )
        )
        receipt = log / "receipt.json"
        if receipt.exists():
            old = read(receipt)
            if (
                old["key"] != key
                or filehash(log / "result.json") != old["result_sha256"]
            ):
                raise Failure("stale_revision", "Codex invocation inputs changed")
            if edit and old["edited_files"] != {
                str(p.relative_to(root)): filehash(p)
                for p in root.rglob("*")
                if p.is_file()
                and p.parts[len(root.parts)]
                in ("src", "public", "spec.json", "plan.json", "scene-plan.json")
            }:
                raise Failure(
                    "reconcile_required",
                    "edited tree differs from completed Codex call",
                )
            if ledger:
                ledger.settle_agent(key, old["tokens"], "succeeded")
            return read(log / "result.json")
        pending = log / "pending.json"
        if pending.exists():
            raise Failure("reconcile_required", f"Unresolved model invocation: {pending}")
        if ledger:
            ledger.reserve_agent(key, self.cfg.get("token_reserve", 32000), self.limits)
        argv = [
            "codex",
            "exec",
            "--ignore-user-config",
            "--skip-git-repo-check",
            "--ephemeral",
            "--json",
            "-s",
            "workspace-write" if edit else "read-only",
            "-C",
            str(root),
            "-m",
            self.cfg["model"],
            "-c",
            "model_reasoning_effort=" + json.dumps(self.cfg["effort"]),
        ]
        if self.cfg.get("shell_tool") is False:
            argv.extend(["--disable", "shell_tool"])
        # Keep request and output on disk before launch, including on interruption.
        write(pending, {"key": key, "model_requested": self.cfg["model"],
                        "effort_requested": self.cfg["effort"], "status": "pending"})
        (log / "prompt.txt").write_text(prompt)
        with contextlib.nullcontext(log) as tmp:
            out = Path(tmp).resolve() / "out.json"
            if schema:
                sp = Path(tmp).resolve() / "schema.json"
                write(sp, output_schema(schema))
                argv += ["--output-schema", str(sp)]
            for image in images:
                argv += ["--image", str(image.resolve())]
            argv += ["-o", str(out), "-"]
            started = time.monotonic()
            invocation = dict(started_at=datetime.now(timezone.utc).isoformat(), stage=stage, model=self.cfg["model"],
                effort=self.cfg["effort"], prompt_sha256=digest(prompt.encode()),
                version=subprocess.check_output(["codex", "--version"], text=True).strip(),
                images=[i.name for i in images], image_sha256=image_hashes,
                status="running", actual_model="unverified", billing_receipt="not_obtained")
            if self.cfg.get("shell_tool") is False:
                invocation["shell_tool"] = False
            write(log / "invocation.json", invocation)
            try:
                with (log / "events.raw.jsonl").open("w") as stdout, (log / "stderr.txt").open("w") as stderr:
                    p = subprocess.run(argv, input=prompt, text=True, stdout=stdout,
                                       stderr=stderr, timeout=self.cfg["timeout_s"])
            except (subprocess.TimeoutExpired, KeyboardInterrupt, OSError) as exc:
                write(log / "invocation.json", {**invocation, "status": "uncertain",
                                               "error_type": type(exc).__name__, "elapsed_s": time.monotonic() - started})
                if ledger:
                    ledger.settle_agent(key, None, "uncertain")
                raise
            (log / "stderr.txt").write_text(re.sub(
                r"(sk-[\w-]+|Bearer [^ ]+)", "[redacted]", (log / "stderr.txt").read_text()))
            events = []
            for line in (log / "events.raw.jsonl").read_text().splitlines():
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                record = {k: e[k] for k in ("type", "usage") if k in e} | {
                    "item_type": e.get("item", {}).get("type")
                }
                if e.get("type") in ("error", "turn.failed"):
                    reason = e.get("message") or e.get("error", {}).get("message", "")
                    record["reason"] = re.sub(
                        r"(sk-[\w-]+|Bearer [^ ]+)", "[redacted]", reason
                    )[:1000]
                events.append(record)
            (log / "events.jsonl").write_text(
                "".join(json.dumps(e) + "\n" for e in events)
            )
            write(
                log / "invocation.json",
                {**invocation, "exit": p.returncode, "status": "returned", "elapsed_s": time.monotonic() - started},
            )
            usage = [
                e["usage"]
                for e in events
                if e.get("type") == "turn.completed"
                and isinstance(e.get("usage"), dict)
            ]
            tokens = (
                sum(v.get("input_tokens", 0) + v.get("output_tokens", 0) for v in usage)
                if usage
                else None
            )
            if [filehash(image) for image in images] != image_hashes:
                if ledger:
                    ledger.settle_agent(key, tokens, "failed")
                raise Failure(
                    "corrupt_artifact", "an attachment changed during the call"
                )
            if p.returncode or not out.exists():
                if ledger:
                    ledger.settle_agent(
                        key, tokens, "uncertain" if tokens is None else "failed"
                    )
                raise Failure(
                    "blocked_live", f"Codex {stage} failed; see {log}/invocation.json"
                )
            result = json.loads(out.read_text()) if schema else out.read_text()
            write(log / "result.json", result)
            edited = (
                {
                    str(p.relative_to(root)): filehash(p)
                    for p in root.rglob("*")
                    if p.is_file()
                    and p.parts[len(root.parts)]
                    in ("src", "public", "spec.json", "plan.json", "scene-plan.json")
                }
                if edit
                else {}
            )
            write(
                receipt,
                {
                    "key": key,
                    "result_sha256": filehash(log / "result.json"),
                    "tokens": tokens,
                    "edited_files": edited,
                },
            )
            if ledger:
                ledger.settle_agent(key, tokens, "succeeded")
            pending.unlink(missing_ok=True)
            return result


TRANSIENT_FAILURE_TOKENS = (
    "429",
    "too many requests",
    "rate limit",
    "502 bad gateway",
    "503 service unavailable",
    "504 gateway timeout",
    "overloaded",
)


def is_transient_codex_failure(log: Path) -> bool:
    """Return True only for a settled failed Codex call caused by transient rate-limit/gateway errors."""
    if (log / "receipt.json").exists():
        return False
    inv_path = log / "invocation.json"
    if not inv_path.is_file():
        return False
    try:
        inv = read(inv_path)
    except Exception:
        return False
    if inv.get("status") != "returned" or not inv.get("exit"):
        return False
    reasons = []
    ev_path = log / "events.jsonl"
    if ev_path.is_file():
        for line in ev_path.read_text(errors="replace").splitlines():
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if rec.get("type") in ("error", "turn.failed") and rec.get("reason"):
                reasons.append(str(rec["reason"]).lower())
    err_path = log / "stderr.txt"
    if err_path.is_file():
        reasons.append(err_path.read_text(errors="replace").lower())
    combined = "\n".join(reasons)
    return any(tok in combined for tok in TRANSIENT_FAILURE_TOKENS)


def invoke_with_transient_retry(
    agent: CodexAgent,
    stage: str,
    root: Path,
    log: Path,
    payload,
    *,
    images=(),
    reset_workspace=None,
    max_retries: int = 3,
    backoff_s: float | None = None,
    **invoke_kwargs,
):
    """Retry Codex calls in fresh log slots on confirmed 429/5xx failures without altering prior ledger rows."""
    if invoke_kwargs.get("edit") and reset_workspace is None:
        max_retries = 0
    if backoff_s is None:
        backoff_s = float(agent.cfg.get("retry_backoff_s", 15.0))
    for attempt in range(max_retries + 1):
        slot = log if attempt == 0 else log.with_name(f"{log.name}-retry-{attempt}")
        if attempt < max_retries and is_transient_codex_failure(slot):
            continue
        if (
            attempt > 0
            and reset_workspace is not None
            and not (slot / "receipt.json").exists()
            and not (slot / "pending.json").exists()
        ):
            reset_workspace()
        try:
            return agent.invoke(stage, root, slot, payload, images=images, **invoke_kwargs)
        except Failure as exc:
            if exc.code == "blocked_live" and attempt < max_retries and is_transient_codex_failure(slot):
                delay = backoff_s * (attempt + 1)
                print(
                    f"Transient Codex failure in {slot.name} ({stage}); retrying in {delay:.0f}s "
                    f"(attempt {attempt + 1}/{max_retries})",
                    flush=True,
                )
                if delay > 0:
                    time.sleep(delay)
                continue
            raise

