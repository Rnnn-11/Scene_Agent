"""Launch the pinned native benchmark with a Codex CLI ChatModel transport.

Run with the pinned upstream harness and eval directories first on PYTHONPATH.
The native stage graph, prompts, selection, and scorer are supplied by upstream.
"""

import base64
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import threading

from codeverse3d.agents.backends import parse_codex_jsonl
from codeverse3d.contracts.chat import ChatResponse, ImagePart
from codeverse3d.models import registry
from codeverse3d.models.base import ModelError


# The native layout stage has its own worker pool, independent of agent limits.
_SERIAL = threading.Lock()


class CodexCLITransport:
    provider = "codex-cli"

    def __init__(self, model, timeout_s=600, **_):
        self.model = model
        self.timeout_s = timeout_s

    @property
    def id(self):
        return f"{self.provider}:{self.model}"

    def generate(self, request):
        if os.environ.get("COWORLD_NATIVE_SERIAL") != "1":
            return self._generate(request)
        # Wait before starting the subprocess timer. The benchmark wall clock still runs.
        queued = time.monotonic()
        with _SERIAL:
            waited = time.monotonic() - queued
            print(f"Mify serial dispatch {request.label} queued_s={waited:.2f}", flush=True)
            try:
                return self._generate(request)
            except ModelError as exc:
                if "429" in str(exc) or "too many requests" in str(exc).lower():
                    print("Mify rate limit: cooling down 60s without replaying the request", flush=True)
                    time.sleep(60)
                raise

    def _generate(self, request):
        # Planning is a generation stage and uses the frozen effort for the experiment.
        effort = os.environ.get("COWORLD_NATIVE_REASONING", "high")
        root = Path(os.environ["COWORLD_NATIVE_CALLS"]).resolve()
        root.mkdir(parents=True, exist_ok=True)
        log = Path(tempfile.mkdtemp(prefix="request-", dir=root))
        (log / "invocation.json").write_text(
            json.dumps(
                {
                    "model": self.model,
                    "effort": effort,
                    "billing_receipt": "not_obtained",
                    "status": "running",
                    "stage": request.label,
                    "version": subprocess.check_output(
                        ["codex", "--version"], text=True
                    ).strip(),
                }
            )
            + "\n"
        )
        with tempfile.TemporaryDirectory(prefix="coworld-native-judge-") as temp:
            folder = Path(temp)
            answer = folder / "response.txt"
            command = [
                "codex",
                "exec",
                "--ignore-user-config",
                "--ephemeral",
                "--skip-git-repo-check",
                "--json",
                "-s",
                "read-only",
                "-C",
                str(folder),
                "-m",
                self.model,
                "-c",
                "model_reasoning_effort=" + json.dumps(effort),
                "-o",
                str(answer),
            ]
            prompt = [request.system]
            image_count = 0
            for message in request.messages:
                prompt.append(f"## {message.role}")
                for part in message.parts:
                    if isinstance(part, ImagePart):
                        if part.path:
                            path = Path(part.path).resolve()
                        else:
                            path = folder / f"attachment-{image_count}.png"
                            path.write_bytes(base64.b64decode(part.data_b64 or ""))
                        command.extend(["--image", str(path)])
                        image_count += 1
                        prompt.append(f"Attachment {image_count}: {part.label}")
                    else:
                        prompt.append(part.text)
            if request.response_schema:
                prompt.extend(
                    [
                        "Return only JSON conforming to this schema.",
                        json.dumps(request.response_schema, ensure_ascii=False),
                    ]
                )
            started = time.monotonic()
            def finish(status,code=None):
                path = log / "invocation.json"
                data = json.loads(path.read_text())
                data.update(status=status,exit=code,elapsed_s=time.monotonic()-started)
                path.write_text(json.dumps(data)+"\n")

            with (
                (log / "events.jsonl").open("w") as stdout,
                (log / "stderr.log").open("w") as stderr,
            ):
                try:
                    proc = subprocess.run(
                        [*command, "-"],
                        input="\n\n".join(prompt),
                        text=True,
                        stdout=stdout,
                        stderr=stderr,
                        timeout=min(
                            request.max_wait_s or self.timeout_s, self.timeout_s
                        ),
                    )
                except (subprocess.TimeoutExpired, OSError) as exc:
                    finish("uncertain")
                    raise ModelError(
                        f"Codex CLI transport failed; see {log}: {exc}", attempts=1
                    ) from exc
            finish("failed",proc.returncode)
            events = parse_codex_jsonl((log / "events.jsonl").read_text())
            usage = events.usage(self.model)
            usage.latency_ms = round((time.monotonic() - started) * 1000)
            if proc.returncode or not answer.is_file():
                reason = next(iter(events.errors), "no completed Codex CLI response")
                raise ModelError(f"{reason}; invocation {log}", usage=usage, attempts=1)
            result = answer.read_text().strip()
            (log / "response.txt").write_text(result + "\n")
            parsed = None
            if request.response_schema:
                fence = chr(96) * 3
                try:
                    parsed = json.loads(
                        result.removeprefix(fence + "json").removesuffix(fence).strip()
                    )
                except ValueError as exc:
                    raise ModelError(
                        f"invalid JSON response; invocation {log}",
                        usage=usage,
                        attempts=1,
                    ) from exc
            if not result:
                raise ModelError("empty response",usage=usage,attempts=1)
            finish("succeeded",proc.returncode)
            return ChatResponse(
                text=result,
                parsed=parsed,
                finish_reason="stop",
                usage=usage,
                raw={"attempts": 1, "transport_log": str(log)},
            )


def install_mify_agent():
    """Give only the pinned Codex agent transport its provider credential.

    Other launchers and generated scene processes retain upstream scrubbing.
    """
    expected = os.environ.get("COWORLD_MIFY_WRAPPER_SHA256")
    if not expected:
        return
    from codeverse3d.agents import backends

    wrapper = shutil.which("codex")
    if not wrapper or hashlib.sha256(Path(wrapper).read_bytes()).hexdigest() != expected:
        raise RuntimeError("Mify wrapper differs from frozen wrapper")
    if not os.environ.get("XM_API_KEY", "").strip():
        raise RuntimeError("Missing Mify credential in native parent")

    if not Path(os.environ.get("MIFY_CODEX_BIN", "")).is_absolute():
        raise RuntimeError("Missing absolute path to Mify Codex")

    class MifyAgent(backends.CodexAgent):
        def build_env(self, session):
            env = super().build_env(session)
            if not Path(self.binary).is_absolute() or Path(self.binary).resolve() != Path(wrapper).resolve():
                raise RuntimeError("Unverified Mify agent executable")
            for key in ("MIFY_CODEX_BIN", "MIFY_RESPONSES_BASE_URL", "XM_API_KEY"):
                if key in os.environ:
                    env[key] = os.environ[key]
                else:
                    env.pop(key, None)
            env.pop("OPENAI_API_KEY", None)
            env.pop("CODEX_API_KEY", None)
            return env

        def __init__(self, model, binary=None, reasoning_effort=None):
            if binary and Path(binary).resolve() != Path(wrapper).resolve():
                raise RuntimeError("Unexpected native agent override")
            super().__init__(model, binary=str(Path(wrapper).resolve()), reasoning_effort=reasoning_effort)

    # The pinned registry constructs its agent lazily from this module.
    backends.CodexAgent = MifyAgent


def install_transport():
    install_mify_agent()
    original = registry.build_chat_model

    def build(model_id, **kwargs):
        provider, model = registry.parse_model_id(model_id)
        return (
            CodexCLITransport(model, **kwargs)
            if provider == "codex-cli"
            else original(model_id, **kwargs)
        )

    registry.PROVIDERS = (*registry.PROVIDERS, "codex-cli")
    registry.build_chat_model = build


if __name__ == "__main__":
    install_transport()
    from bench.run_bench import main

    raise SystemExit(main())
