import json
import os
import stat
import subprocess
import contextlib
import re
import time
from datetime import datetime, timezone
from copy import deepcopy
from pathlib import Path

from ..workspace import Failure, canonical, digest, write, read, filehash
from ..ledger import Ledger, extract_codex_usage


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


def _inspection_timed_out(log, key):
    """Require an exact, terminated read-only call with no completed answer."""
    if any((log / name).exists() for name in ("receipt.json", "result.json")):
        return False
    try:
        # The CLI can create the output before receiving a response. Preserve
        # the empty file as evidence, but never retry over even partial output.
        try:
            output = (log / "out.json").lstat()
        except FileNotFoundError:
            pass
        else:
            if not stat.S_ISREG(output.st_mode) or output.st_size != 0:
                return False
        pending = read(log / "pending.json")
        invocation = read(log / "invocation.json")
        if not (
            invocation.get("key") == pending.get("key") == key
            and pending.get("status") == "pending"
            and invocation.get("stage") in ("v5_inspect", "p4_inspect")
            and invocation.get("shell_tool") is False
            and invocation.get("status") == "uncertain"
            and invocation.get("error_type") == "TimeoutExpired"
        ):
            return False
        with (log / "events.raw.jsonl").open() as events:
            for line in events:
                event = json.loads(line)
                if event.get("type") == "turn.completed":
                    return False
                if (event.get("item") or {}).get("type") == "agent_message":
                    return False
    except (OSError, ValueError, AttributeError):
        return False
    return True


class CodexAgent:
    def __init__(self, cfg, live):
        self.cfg = cfg["codex"]
        self.live = live
        self.limits = cfg["budgets"]

    def invoke(self, stage, root, log, payload, *, images=(), schema=None, edit=False, target_id=None, role=None):
        if not self.live:
            raise Failure("live_required", stage)
        root = root.resolve()
        prompt = (
            (Path(__file__).parents[1] / "prompts" / (stage + ".md")).read_text()
            + "\n"
            + json.dumps(payload, ensure_ascii=False)
        )
        log.mkdir(parents=True, exist_ok=True)
        resolved_log = log.resolve()
        inferred_role = role or (
            "independent_judge"
            if (self.cfg.get("shell_tool") is False or "independent" in resolved_log.parts)
            else "coworld"
        )
        inferred_target = target_id or resolved_log.name
        meta = {
            "role": inferred_role,
            "stage": stage,
            "target_id": inferred_target,
            "model": self.cfg["model"],
            "effort": self.cfg["effort"],
        }
        scope_root = next(
            (p for p in resolved_log.parents if (p / "case.json").exists()), None
        )
        budget_root = next((p for p in resolved_log.parents if (p / ".shared-model-budget").is_file()), None)
        if budget_root is not None:
            scope_root = budget_root
        ledger = Ledger(scope_root / "ledger.sqlite") if scope_root else None
        image_hashes = [filehash(image) for image in images]
        key = digest(
            canonical(
                [
                    str(resolved_log),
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
                ledger.settle_agent(
                    key,
                    old["tokens"],
                    "succeeded",
                    usage=old.get("usage"),
                    metadata={**meta, "elapsed_s": old.get("elapsed_s")},
                )
            return read(log / "result.json")
        pending = log / "pending.json"
        if pending.exists():
            # The original uncertain charge and evidence stay intact. A separate
            # directory gives the explicitly requested retry its own ledger key.
            retry = log / "timeout-retry"
            if (
                stage in ("v5_inspect", "p4_inspect") and not edit and self.cfg.get("shell_tool") is False
                and log.name != "timeout-retry"
                and (os.environ.get("COWORLD_RETRY_INSPECT_KEY") == key or (retry / "receipt.json").is_file())
                and _inspection_timed_out(log, key)
            ):
                config = dict(self.cfg, timeout_s=self.cfg["timeout_s"] * 2)
                print(f"Inspection timeout recovery: {retry} (limit {config['timeout_s']}s)", flush=True)
                return CodexAgent(dict(codex=config, budgets=self.limits), self.live).invoke(
                    stage, root, retry, payload, images=images, schema=schema,
                    target_id=target_id, role=role,
                )
            raise Failure("reconcile_required", f"Unresolved model invocation: {pending}")
        version = subprocess.check_output(["codex", "--version"], text=True).strip()
        if ledger:
            ledger.reserve_agent(key, self.cfg.get("token_reserve", 32000), self.limits, metadata=meta)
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
                version=version, key=key, timeout_s=self.cfg["timeout_s"],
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
                elapsed = time.monotonic() - started
                partial = extract_codex_usage((log / "events.raw.jsonl").read_text(errors="replace").splitlines())
                write(log / "invocation.json", {**invocation, "status": "uncertain", "usage": partial,
                                               "error_type": type(exc).__name__, "elapsed_s": elapsed})
                if ledger:
                    ledger.settle_agent(key, partial["total_tokens"], "uncertain", usage=partial, metadata={**meta, "elapsed_s": elapsed})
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
            elapsed = time.monotonic() - started
            usage_summary = extract_codex_usage(events)
            tokens = usage_summary["total_tokens"]
            write(
                log / "invocation.json",
                {
                    **invocation,
                    "exit": p.returncode,
                    "status": "failed",
                    "elapsed_s": elapsed,
                    "usage": {
                        k: ("unknown" if v is None else v)
                        for k, v in usage_summary.items()
                    },
                },
            )
            if [filehash(image) for image in images] != image_hashes:
                if ledger:
                    ledger.settle_agent(
                        key, tokens, "failed", usage=usage_summary, metadata={**meta, "elapsed_s": elapsed}
                    )
                raise Failure(
                    "corrupt_artifact", "an attachment changed during the call"
                )
            if p.returncode or not out.exists() or any(e.get("type")=="turn.failed" for e in events):
                if ledger:
                    ledger.settle_agent(
                        key,
                        tokens,
                        "failed",
                        usage=usage_summary,
                        metadata={**meta, "elapsed_s": elapsed},
                    )
                raise Failure(
                    "blocked_live", f"Codex {stage} failed; see {log}/invocation.json"
                )
            try:
                result = json.loads(out.read_text()) if schema else out.read_text()
                if not schema and not result.strip():
                    raise ValueError("blank answer")
            except (OSError, ValueError) as exc:
                if ledger:
                    ledger.settle_agent(key,tokens,"failed",usage=usage_summary,metadata={**meta,"elapsed_s":elapsed})
                raise Failure("invalid_response",stage) from exc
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
                    "usage": usage_summary,
                    "elapsed_s": elapsed,
                    "edited_files": edited,
                },
            )
            if ledger:
                ledger.settle_agent(
                    key, tokens, "succeeded", usage=usage_summary, metadata={**meta, "elapsed_s": elapsed}
                )
            write(log / "invocation.json", {**read(log / "invocation.json"),"status":"succeeded"})
            pending.unlink(missing_ok=True)
            return result
