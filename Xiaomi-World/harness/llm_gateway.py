"""Unified LLM Gateway Adapter for XM-World (compatible with Stirrup `LLMClient`).

Supports BOTH:
  1. `anthropic` Messages API protocol (e.g., Mify `http://model.mify.ai.srv/anthropic` -> `/v1/messages`,
     using SSE streaming (`stream: true`) to prevent ALB/Nginx idle timeouts on 50k-token 3D code generation,
     handling `system`, strict alternating `user`/`assistant` turns, `tool_use`/`tool_result`,
     multimodal `ImageContentBlock` screenshots, signed/unsigned `thinking` blocks, automatic `max_tokens`
     step-down, fallback model slugs, and detailed per-call token accounting).
  2. `openai` ChatCompletions API protocol (`/v1/chat/completions`).

Automatically loads API key from `XM_API_KEY`, `.env`, or `api/api_key.txt`.
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import httpx
from dotenv import load_dotenv
from openai import AsyncOpenAI, BadRequestError

from stirrup.clients.utils import to_openai_messages, to_openai_tools, validate_token_budgets
from stirrup.core.exceptions import ContextOverflowError, OutputTokenLimitError
from stirrup.core.models import (
    AssistantBlock,
    AssistantMessage,
    ChatMessage,
    Content,
    EmptyParams,
    ImageContentBlock,
    LLMClient,
    ReasoningBlock,
    RedactedReasoningBlock,
    SignedReasoningBlock,
    SystemMessage,
    TextBlock,
    TokenUsage,
    Tool,
    ToolCall,
    ToolMessage,
    UserMessage,
)

load_dotenv()

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_KEY_FILE = REPO_ROOT / "api" / "api_key.txt"


@dataclass
class CallUsageRecord:
    """Detailed per-turn token & latency record aligned with XM-World / Gemini-4 benchmark schema."""

    wall_sec: float
    input: int
    uncached_input: int
    cache_read: int
    answer: int
    reasoning: int
    new_tokens: int
    total: int
    model_used: str


def resolve_api_key(explicit_key: str | None = None) -> str:
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()
    env_key = (
        os.environ.get("XM_API_KEY")
        or os.environ.get("ANTHROPIC_API_KEY")
        or os.environ.get("OPENROUTER_API_KEY")
    )
    if env_key and env_key.strip():
        return env_key.strip()
    if DEFAULT_KEY_FILE.is_file():
        file_key = DEFAULT_KEY_FILE.read_text(encoding="utf-8").strip()
        if file_key:
            return file_key
    raise RuntimeError("Missing API key! Provide api/api_key.txt or set XM_API_KEY in .env.")


def _content_to_anthropic_blocks(content: Content) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    blocks: list[dict[str, Any]] = []
    for item in content:
        if isinstance(item, str):
            if item:
                blocks.append({"type": "text", "text": item})
        elif isinstance(item, ImageContentBlock):
            b64_url = item.to_base64_url()
            header, b64_data = b64_url.split(",", 1)
            media_type = header.split(";")[0].replace("data:", "") or "image/png"
            blocks.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": media_type,
                        "data": b64_data,
                    },
                }
            )
    return blocks


def _to_anthropic_tools(tools: dict[str, Tool]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for t in tools.values():
        schema = (
            t.parameters.model_json_schema()
            if t.parameters is not EmptyParams
            else {"type": "object", "properties": {}}
        )
        if "type" not in schema:
            schema["type"] = "object"
        out.append(
            {
                "name": t.name,
                "description": t.description,
                "input_schema": schema,
            }
        )
    return out


def _to_anthropic_payload(msgs: Sequence[ChatMessage]) -> tuple[str | None, list[dict[str, Any]]]:
    """Convert Stirrup ChatMessages to Anthropic `(system, messages)` with merged consecutive roles."""
    sys_parts: list[str] = []
    raw_turns: list[dict[str, Any]] = []

    for m in msgs:
        if isinstance(m, SystemMessage):
            blocks = _content_to_anthropic_blocks(m.content)
            sys_parts.extend(b["text"] for b in blocks if b.get("type") == "text")
        elif isinstance(m, UserMessage):
            blocks = _content_to_anthropic_blocks(m.content)
            if blocks:
                raw_turns.append({"role": "user", "content": blocks})
        elif isinstance(m, ToolMessage):
            inner = _content_to_anthropic_blocks(m.content)
            tool_res: dict[str, Any] = {
                "type": "tool_result",
                "tool_use_id": m.tool_call_id,
                "content": inner if inner else "OK",
            }
            if not getattr(m, "args_was_valid", True):
                tool_res["is_error"] = True
            raw_turns.append({"role": "user", "content": [tool_res]})
        elif isinstance(m, AssistantMessage):
            a_blocks: list[dict[str, Any]] = []
            for b in m.blocks:
                if isinstance(b, SignedReasoningBlock):
                    a_blocks.append({"type": "thinking", "thinking": b.content, "signature": b.signature})
                elif isinstance(b, RedactedReasoningBlock):
                    a_blocks.append({"type": "redacted_thinking", "data": b.data})
                elif isinstance(b, TextBlock) and b.text:
                    a_blocks.append({"type": "text", "text": b.text})
                elif isinstance(b, ToolCall):
                    try:
                        parsed_input = json.loads(b.arguments) if b.arguments else {}
                    except json.JSONDecodeError:
                        parsed_input = {}
                    a_blocks.append(
                        {
                            "type": "tool_use",
                            "id": b.tool_call_id,
                            "name": b.name,
                            "input": parsed_input if isinstance(parsed_input, dict) else {},
                        }
                    )
            if a_blocks:
                raw_turns.append({"role": "assistant", "content": a_blocks})

    merged: list[dict[str, Any]] = []
    for turn in raw_turns:
        if merged and merged[-1]["role"] == turn["role"]:
            merged[-1]["content"].extend(turn["content"])
        else:
            merged.append({"role": turn["role"], "content": list(turn["content"])})

    system_str = "\n\n".join(p for p in sys_parts if p.strip()) or None
    return system_str, merged


def _strip_images_from_anthropic_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Fallback for text-only LLM endpoints that reject base64 image blocks."""
    cleaned: list[dict[str, Any]] = []
    for turn in messages:
        new_content: list[dict[str, Any]] = []
        for blk in turn.get("content", []):
            if blk.get("type") == "image":
                new_content.append(
                    {
                        "type": "text",
                        "text": "[Image omitted: this model endpoint is text-only; rely on verify_scene JSON metrics instead.]",
                    }
                )
            elif blk.get("type") == "tool_result" and isinstance(blk.get("content"), list):
                sub: list[dict[str, Any]] = []
                for item in blk["content"]:
                    if isinstance(item, dict) and item.get("type") == "image":
                        sub.append(
                            {
                                "type": "text",
                                "text": "[Screenshot omitted: text-only model endpoint; rely on verify_scene JSON report.]",
                            }
                        )
                    else:
                        sub.append(item)
                new_content.append({**blk, "content": sub})
            else:
                new_content.append(blk)
        cleaned.append({"role": turn["role"], "content": new_content})
    return cleaned


def _sanitize_openai_tool_images(oai_messages: list[dict[str, Any]], strip_all: bool = False) -> list[dict[str, Any]]:
    """Ensure `image_url` blocks inside `role: 'tool'` are lifted to a trailing `role: 'user'` message.

    OpenAI `/v1/chat/completions` requires:
      1. `role: 'tool'` content to be string or text-only parts (rejects `image_url` inside `tool`);
      2. Every `tool_call_id` from an `assistant` message to be answered by `role: 'tool'` BEFORE the next `user` turn.
    """
    cleaned: list[dict[str, Any]] = []
    pending_user_images: list[dict[str, Any]] = []

    def _flush_pending_images() -> None:
        nonlocal pending_user_images
        if pending_user_images:
            cleaned.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Diagnostic screenshot(s) returned by tool call:"},
                        *pending_user_images,
                    ],
                }
            )
            pending_user_images = []

    for m in oai_messages:
        role = m.get("role")
        if role != "tool":
            _flush_pending_images()
            if strip_all and isinstance(m.get("content"), list):
                txt_only = [
                    p if p.get("type") != "image_url" else {"type": "text", "text": "[Image omitted: text-only endpoint]"}
                    for p in m["content"]
                ]
                cleaned.append({**m, "content": txt_only})
            else:
                cleaned.append(m)
            continue

        content = m.get("content")
        if isinstance(content, list):
            text_parts: list[str] = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    if not strip_all:
                        pending_user_images.append(part)
                    text_parts.append("[Screenshot attached in following user message]")
                elif isinstance(part, dict) and part.get("type") == "text":
                    text_parts.append(part.get("text", ""))
            cleaned.append({**m, "content": "\n".join(p for p in text_parts if p) or "OK"})
        else:
            cleaned.append({**m, "content": content if content else "OK"})

    _flush_pending_images()
    return cleaned


async def _post_openai_sse(
    http_client: httpx.AsyncClient,
    endpoint: str,
    headers: dict[str, str],
    body: dict[str, Any],
) -> tuple[int, dict[str, Any], str]:
    """Execute an OpenAI `/v1/chat/completions` request with SSE streaming (`stream: true`)."""
    req_body = {**body, "stream": True, "stream_options": {"include_usage": True}}
    async with http_client.stream("POST", endpoint, headers=headers, json=req_body) as resp:
        if resp.status_code != 200:
            err_bytes = await resp.aread()
            return resp.status_code, {}, err_bytes.decode("utf-8", errors="replace")

        ctype = resp.headers.get("content-type", "").lower()
        if "text/event-stream" not in ctype:
            raw_bytes = await resp.aread()
            return 200, json.loads(raw_bytes.decode("utf-8", errors="replace")), ""

        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_calls_by_idx: dict[int, dict[str, Any]] = {}
        finish_reason: str | None = None
        usage: dict[str, Any] = {}
        sse_err: str | None = None

        async for line in resp.aiter_lines():
            if not line or not line.startswith("data:"):
                continue
            payload_str = line[5:].strip()
            if not payload_str or payload_str == "[DONE]":
                continue
            try:
                ev = json.loads(payload_str)
            except json.JSONDecodeError:
                continue

            if ev.get("error"):
                sse_err = json.dumps(ev["error"], ensure_ascii=False)
                break

            if ev.get("usage"):
                usage = ev["usage"]

            choices = ev.get("choices") or []
            if not choices:
                continue
            c0 = choices[0]
            if c0.get("finish_reason"):
                finish_reason = c0["finish_reason"]
            delta = c0.get("delta") or {}
            if delta.get("reasoning_content"):
                reasoning_parts.append(delta["reasoning_content"])
            if delta.get("content"):
                text_parts.append(delta["content"])
            for tc_delta in delta.get("tool_calls") or []:
                idx = int(tc_delta.get("index", 0))
                slot = tool_calls_by_idx.setdefault(idx, {"id": "", "name": "", "args": []})
                if tc_delta.get("id"):
                    slot["id"] = tc_delta["id"]
                fn = tc_delta.get("function") or {}
                if fn.get("name"):
                    slot["name"] += fn["name"]
                if fn.get("arguments"):
                    slot["args"].append(fn["arguments"])

        if sse_err:
            return 502, {}, f"OpenAI SSE error: {sse_err}"

        assembled_tcs = [
            {
                "id": slot["id"] or f"call_{idx}",
                "type": "function",
                "function": {"name": slot["name"], "arguments": "".join(slot["args"])},
            }
            for idx, slot in sorted(tool_calls_by_idx.items())
        ]
        msg_dict: dict[str, Any] = {
            "role": "assistant",
            "content": "".join(text_parts) or None,
        }
        if reasoning_parts:
            msg_dict["reasoning_content"] = "".join(reasoning_parts)
        if assembled_tcs:
            msg_dict["tool_calls"] = assembled_tcs

        return 200, {"choices": [{"message": msg_dict, "finish_reason": finish_reason}], "usage": usage}, ""


async def _post_anthropic_sse(
    http_client: httpx.AsyncClient,
    endpoint: str,
    headers: dict[str, str],
    body: dict[str, Any],
) -> tuple[int, dict[str, Any], str]:
    """Execute an Anthropic `/v1/messages` request with SSE streaming (`stream: true`).

    Returns `(status_code, assembled_message_dict, error_text)`.
    Automatically handles upstreams that return `application/json` even when `stream: true` is set.
    """
    stream_body = {**body, "stream": True}
    async with http_client.stream("POST", endpoint, headers=headers, json=stream_body) as resp:
        if resp.status_code != 200:
            err_bytes = await resp.aread()
            return resp.status_code, {}, err_bytes.decode("utf-8", errors="replace")

        ctype = resp.headers.get("content-type", "").lower()
        if "text/event-stream" not in ctype:
            raw_bytes = await resp.aread()
            data = json.loads(raw_bytes.decode("utf-8", errors="replace"))
            return 200, data, ""

        blocks_by_idx: dict[int, dict[str, Any]] = {}
        usage: dict[str, int] = {}
        stop_reason: str | None = None
        sse_error: str | None = None

        async for line in resp.aiter_lines():
            if not line or not line.startswith("data:"):
                continue
            payload_str = line[5:].strip()
            if not payload_str or payload_str == "[DONE]":
                continue
            try:
                ev = json.loads(payload_str)
            except json.JSONDecodeError:
                continue

            etype = ev.get("type")
            if etype == "error":
                err_obj = ev.get("error") or ev
                sse_error = json.dumps(err_obj, ensure_ascii=False)
                break
            elif etype == "message_start":
                msg_obj = ev.get("message") or {}
                if msg_obj.get("stop_reason"):
                    stop_reason = msg_obj["stop_reason"]
                msg_u = msg_obj.get("usage") or {}
                for k, v in msg_u.items():
                    if isinstance(v, int):
                        usage[k] = v
            elif etype == "content_block_start":
                idx = int(ev.get("index", 0))
                cb = dict(ev.get("content_block") or {})
                if cb.get("type") == "tool_use":
                    cb["_json_parts"] = []
                blocks_by_idx[idx] = cb
            elif etype == "content_block_delta":
                idx = int(ev.get("index", 0))
                cb = blocks_by_idx.setdefault(idx, {})
                delta = ev.get("delta") or {}
                dtype = delta.get("type")
                if dtype == "text_delta":
                    cb["type"] = cb.get("type") or "text"
                    cb["text"] = cb.get("text", "") + delta.get("text", "")
                elif dtype == "thinking_delta":
                    cb["type"] = cb.get("type") or "thinking"
                    cb["thinking"] = cb.get("thinking", "") + delta.get("thinking", "")
                elif dtype == "signature_delta":
                    cb["signature"] = cb.get("signature", "") + delta.get("signature", "")
                elif dtype == "input_json_delta":
                    cb["type"] = cb.get("type") or "tool_use"
                    cb.setdefault("_json_parts", []).append(delta.get("partial_json", ""))
            elif etype == "message_delta":
                d = ev.get("delta") or {}
                if d.get("stop_reason"):
                    stop_reason = d["stop_reason"]
                u2 = ev.get("usage") or {}
                for k, v in u2.items():
                    if isinstance(v, int) and v > 0:
                        usage[k] = v
                    elif isinstance(v, dict) and v:
                        usage[k] = v

        if sse_error:
            return 502, {}, f"SSE stream error: {sse_error}"

        assembled_blocks: list[dict[str, Any]] = []
        for idx in sorted(blocks_by_idx):
            cb = blocks_by_idx[idx]
            json_parts = cb.pop("_json_parts", None)
            if json_parts is not None:
                joined = "".join(json_parts).strip()
                if joined:
                    try:
                        cb["input"] = json.loads(joined)
                    except json.JSONDecodeError:
                        cb["input"] = {}
                        cb["_invalid_json"] = True
                elif "input" not in cb:
                    cb["input"] = {}
            assembled_blocks.append(cb)

        return 200, {"content": assembled_blocks, "usage": usage, "stop_reason": stop_reason}, ""


class AggregatedGatewayClient(LLMClient):
    """Stirrup-compatible LLMClient supporting Mify `/anthropic` SSE streaming and OpenAI APIs."""

    def __init__(
        self,
        model: str,
        max_tokens: int = 64_000,
        *,
        fallback_models: list[str] | None = None,
        context_window_tokens: int = 200_000,
        base_url: str | None = None,
        api_key: str | None = None,
        protocol: str | None = None,
        proxy_url: str | None = None,
        default_headers: dict[str, str] | None = None,
        timeout: float = 420.0,
        max_retries: int = 3,
        extra_kwargs: dict[str, Any] | None = None,
        initial_user_images: list[ImageContentBlock] | None = None,
    ) -> None:
        validate_token_budgets(max_tokens, context_window_tokens)
        self._model = model
        self._fallback_models = [m for m in (fallback_models or []) if m and m != model]
        self._max_tokens = max_tokens
        self._context_window_tokens = context_window_tokens
        self._extra_kwargs = extra_kwargs or {}
        self._timeout = timeout
        self._max_retries = max_retries
        self._strip_images = False
        self._initial_user_images = list(initial_user_images or [])
        self.call_ledger: list[CallUsageRecord] = []

        resolved_url = (
            base_url
            or os.environ.get("XM_API_BASE_URL")
            or os.environ.get("ANTHROPIC_BASE_URL")
            or "http://model.mify.ai.srv/anthropic"
        ).rstrip("/")
        self._base_url = resolved_url
        self._api_key = resolve_api_key(api_key)
        self._headers = dict(default_headers or {})
        self._proxy_url = proxy_url or os.environ.get("XM_PROXY_URL") or None

        if protocol:
            self._protocol = protocol.lower()
        elif resolved_url.endswith("/anthropic") or "anthropic" in resolved_url:
            self._protocol = "anthropic"
        else:
            self._protocol = "openai"

        self._prefer_legacy_max_tokens = False
        if self._protocol == "openai":
            oai_base = self._base_url
            if oai_base.endswith("/anthropic"):
                oai_base = oai_base[: -len("/anthropic")] + "/v1"
            elif not oai_base.endswith("/v1"):
                oai_base = f"{oai_base}/v1"
            oai_http_kwargs: dict[str, Any] = {
                "timeout": httpx.Timeout(connect=30.0, read=max(180.0, timeout), write=90.0, pool=30.0),
                "trust_env": bool(self._proxy_url),
            }
            if self._proxy_url:
                oai_http_kwargs["proxy"] = self._proxy_url
            self._openai_client = AsyncOpenAI(
                api_key=self._api_key,
                base_url=oai_base,
                default_headers=self._headers or None,
                timeout=timeout,
                max_retries=max_retries,
                http_client=httpx.AsyncClient(**oai_http_kwargs),
            )

    @property
    def max_tokens(self) -> int:
        return self._max_tokens

    @property
    def context_window_tokens(self) -> int:
        return self._context_window_tokens

    @property
    def model_slug(self) -> str:
        return self._model

    def summarize_ledger(self, up_to_calls: int | None = None) -> dict[str, int]:
        """Aggregate detailed token metrics matching the exact Gemini-4 / XM-World schema."""
        subset = self.call_ledger if up_to_calls is None else self.call_ledger[:up_to_calls]
        uncached = sum(r.uncached_input for r in subset)
        cache_read = sum(r.cache_read for r in subset)
        inp = sum(r.input for r in subset)
        ans = sum(r.answer for r in subset)
        reas = sum(r.reasoning for r in subset)
        return {
            "input": inp,
            "uncached_input": uncached,
            "cache_read": cache_read,
            "answer": ans,
            "reasoning": reas,
            "new_tokens": uncached + ans + reas,
            "total": inp + ans + reas,
        }

    def _with_initial_images(self, messages: list[ChatMessage]) -> list[ChatMessage]:
        if not self._initial_user_images:
            return messages
        out = list(messages)
        for i, m in enumerate(out):
            if isinstance(m, UserMessage):
                existing = [m.content] if isinstance(m.content, str) else list(m.content)
                out[i] = UserMessage(content=[*existing, *self._initial_user_images])
                break
        return out

    async def generate(
        self,
        messages: list[ChatMessage],
        tools: dict[str, Tool],
    ) -> AssistantMessage:
        eff_messages = self._with_initial_images(messages)
        if self._protocol == "anthropic":
            return await self._generate_anthropic(eff_messages, tools)
        return await self._generate_openai(eff_messages, tools)

    async def _generate_anthropic(
        self,
        messages: list[ChatMessage],
        tools: dict[str, Tool],
    ) -> AssistantMessage:
        endpoint = (
            self._base_url if self._base_url.endswith("/v1/messages") else f"{self._base_url}/v1/messages"
        )
        system_str, anth_messages = _to_anthropic_payload(messages)
        if self._strip_images:
            anth_messages = _strip_images_from_anthropic_messages(anth_messages)

        candidate_slugs = [self._model, *self._fallback_models]
        headers = {
            "x-api-key": self._api_key,
            "Authorization": f"Bearer {self._api_key}",
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
            **self._headers,
        }

        # Streaming read timeout allows up to `self._timeout` sec BETWEEN SSE chunks
        http_timeout = httpx.Timeout(connect=30.0, read=max(180.0, self._timeout), write=90.0, pool=30.0)
        client_kwargs: dict[str, Any] = {"timeout": http_timeout, "trust_env": bool(self._proxy_url)}
        if self._proxy_url:
            client_kwargs["proxy"] = self._proxy_url

        last_err: Exception | None = None
        t0 = perf_counter()
        data: dict[str, Any] = {}
        active_slug = self._model

        for attempt in range(self._max_retries + 1):
            active_slug = candidate_slugs[min(attempt, len(candidate_slugs) - 1)]
            body: dict[str, Any] = {
                "model": active_slug,
                "max_tokens": self._max_tokens,
                "messages": anth_messages,
                **self._extra_kwargs,
            }
            if system_str:
                body["system"] = system_str
            if tools:
                body["tools"] = _to_anthropic_tools(tools)

            try:
                async with httpx.AsyncClient(**client_kwargs) as http_client:
                    status, data, err_txt = await _post_anthropic_sse(http_client, endpoint, headers, body)

                    if status == 200:
                        last_err = None
                        break

                    low_err = err_txt.lower()
                    if any(k in low_err for k in ("prompt is too long", "context_length", "maximum context length")):
                        raise ContextOverflowError(err_txt)

                    # Step down max_tokens automatically if upstream enforces a lower output cap (32768 / 16384 / 8192)
                    if status in (400, 422) and any(
                        k in low_err for k in ("max_tokens", "max_completion_tokens", "range of", "less than or equal")
                    ) and body["max_tokens"] > 8192:
                        for fallback_cap in (32768, 16384, 8192):
                            if body["max_tokens"] > fallback_cap:
                                body["max_tokens"] = fallback_cap
                                self._max_tokens = fallback_cap
                                status_c, data_c, err_c = await _post_anthropic_sse(
                                    http_client, endpoint, headers, body
                                )
                                if status_c == 200:
                                    data = data_c
                                    last_err = None
                                    break
                                err_txt = err_c
                        if last_err is None:
                            break

                    # Text-only endpoint fallback: strip image blocks once and retry immediately
                    if status in (400, 422) and any(
                        k in low_err for k in ("image", "vision", "multimodal", "media_type", "image_url")
                    ):
                        self._strip_images = True
                        anth_messages = _strip_images_from_anthropic_messages(anth_messages)
                        body["messages"] = anth_messages
                        status_v, data_v, err_v = await _post_anthropic_sse(http_client, endpoint, headers, body)
                        if status_v == 200:
                            data = data_v
                            last_err = None
                            break
                        err_txt = err_v

                    last_err = RuntimeError(f"HTTP {status} from {endpoint} ({active_slug}): {err_txt[:500]}")
            except ContextOverflowError:
                raise
            except Exception as exc:
                last_err = exc
                if "nodename nor servname" in str(exc) or "Temporary failure in name resolution" in str(exc):
                    raise

            if attempt < self._max_retries:
                await asyncio.sleep(2.0 * (attempt + 1))

        t1 = perf_counter()
        if last_err is not None:
            raise last_err

        stop_reason = data.get("stop_reason")
        hit_max_tokens = stop_reason in ("max_tokens", "length")
        if hit_max_tokens and not tools:
            raise OutputTokenLimitError(
                model_slug=self.model_slug,
                max_tokens=self._max_tokens,
                provider_reason=str(stop_reason),
            )

        blocks: list[AssistantBlock] = []
        think_chars = 0
        ans_chars = 0

        for item in data.get("content", []):
            btype = item.get("type")
            if btype == "thinking":
                sig = item.get("signature")
                txt = item.get("thinking", "")
                think_chars += len(txt)
                # Skip signed thinking if hit_max_tokens truncated the signature mid-stream
                if sig and not hit_max_tokens:
                    blocks.append(SignedReasoningBlock(content=txt, signature=sig))
                elif txt:
                    blocks.append(ReasoningBlock(content=txt))
            elif btype == "redacted_thinking":
                blocks.append(RedactedReasoningBlock(data=item.get("data", "")))
            elif btype == "text":
                txt = item.get("text", "")
                ans_chars += len(txt)
                if txt:
                    blocks.append(TextBlock(text=txt))
            elif btype == "tool_use":
                if hit_max_tokens or item.get("_invalid_json"):
                    # Do not emit half-streamed truncated tool_use call; recover cleanly on next turn
                    continue
                raw_in = item.get("input", {})
                arg_str = json.dumps(raw_in, ensure_ascii=False) if isinstance(raw_in, dict) else str(raw_in)
                ans_chars += len(arg_str)
                blocks.append(
                    ToolCall.from_provider(
                        provider_id=item.get("id", "tool_0"),
                        name=item.get("name", ""),
                        arguments=arg_str,
                    )
                )

        if hit_max_tokens and tools:
            blocks.append(
                TextBlock(
                    text=(
                        f"[SYSTEM WARNING: Your previous turn hit the max_tokens output limit ({self._max_tokens} tokens) "
                        "and truncated the tool call. Please write slightly more concise modular code (e.g. 800-1300 lines, "
                        "or split scene geometry into `world_scene.js` imported by `index.html`) using `write_file` now.]"
                    )
                )
            )

        usage = data.get("usage") or {}
        raw_in = int(usage.get("input_tokens", 0) or 0)
        cache_create = int(usage.get("cache_creation_input_tokens", 0) or 0)
        cache_read = int(usage.get("cache_read_input_tokens", 0) or 0)
        uncached_in = raw_in + cache_create
        total_in = uncached_in + cache_read
        out_tok = int(usage.get("output_tokens", 0) or 0)

        # Use exact upstream `output_tokens_details.thinking_tokens` when provided (e.g. Claude 5.5 / Kimi),
        # otherwise estimate proportionally from explicit `thinking` text length.
        out_details = usage.get("output_tokens_details") or usage.get("completion_tokens_details") or {}
        explicit_think_tok = int(
            out_details.get("thinking_tokens", 0) or out_details.get("reasoning_tokens", 0) or 0
        ) if isinstance(out_details, dict) else 0

        if explicit_think_tok > 0:
            reason_tok = min(out_tok, explicit_think_tok)
        elif think_chars > 0 and (think_chars + ans_chars) > 0 and out_tok > 0:
            reason_tok = int(round(out_tok * (think_chars / (think_chars + ans_chars))))
            reason_tok = min(out_tok, max(0, reason_tok))
        else:
            reason_tok = 0
        ans_tok = max(0, out_tok - reason_tok)

        self.call_ledger.append(
            CallUsageRecord(
                wall_sec=t1 - t0,
                input=total_in,
                uncached_input=uncached_in,
                cache_read=cache_read,
                answer=ans_tok,
                reasoning=reason_tok,
                new_tokens=uncached_in + ans_tok + reason_tok,
                total=total_in + ans_tok + reason_tok,
                model_used=active_slug,
            )
        )

        return AssistantMessage(
            blocks=blocks,
            token_usage=TokenUsage(input=total_in, answer=ans_tok, reasoning=reason_tok),
            request_start_time=t0,
            request_end_time=t1,
        )

    async def _generate_openai(
        self,
        messages: list[ChatMessage],
        tools: dict[str, Tool],
    ) -> AssistantMessage:
        oai_base = self._base_url
        if oai_base.endswith("/anthropic"):
            oai_base = oai_base[: -len("/anthropic")] + "/v1"
        elif not oai_base.endswith("/v1") and not oai_base.endswith("/chat/completions"):
            oai_base = f"{oai_base}/v1"
        endpoint = oai_base if oai_base.endswith("/chat/completions") else f"{oai_base}/chat/completions"

        oai_messages = _sanitize_openai_tool_images(to_openai_messages(messages), strip_all=self._strip_images)
        candidate_slugs = [self._model, *self._fallback_models]
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "content-type": "application/json",
            **self._headers,
        }
        http_timeout = httpx.Timeout(connect=30.0, read=max(240.0, self._timeout), write=90.0, pool=30.0)
        client_kwargs: dict[str, Any] = {"timeout": http_timeout, "trust_env": bool(self._proxy_url)}
        if self._proxy_url:
            client_kwargs["proxy"] = self._proxy_url

        last_err: Exception | None = None
        t0 = perf_counter()
        data: dict[str, Any] = {}
        active_slug = self._model

        for attempt in range(self._max_retries + 1):
            active_slug = candidate_slugs[min(attempt, len(candidate_slugs) - 1)]
            token_key = "max_tokens" if self._prefer_legacy_max_tokens else "max_completion_tokens"
            body: dict[str, Any] = {
                "model": active_slug,
                "messages": oai_messages,
                token_key: self._max_tokens,
                **self._extra_kwargs,
            }
            if tools:
                body["tools"] = to_openai_tools(tools)
                body["tool_choice"] = "auto"

            try:
                async with httpx.AsyncClient(**client_kwargs) as http_client:
                    status, data, err_txt = await _post_openai_sse(http_client, endpoint, headers, body)
                    if status == 200:
                        last_err = None
                        break

                    low_err = err_txt.lower()
                    if any(k in low_err for k in ("context_length", "maximum context length", "prompt is too long")):
                        raise ContextOverflowError(err_txt)

                    if status in (400, 422) and not self._prefer_legacy_max_tokens and "max_completion_tokens" in low_err and "unsupported" in low_err:
                        self._prefer_legacy_max_tokens = True
                        body.pop("max_completion_tokens", None)
                        body["max_tokens"] = self._max_tokens
                        status, data, err_txt = await _post_openai_sse(http_client, endpoint, headers, body)
                        if status == 200:
                            last_err = None
                            break
                        low_err = err_txt.lower()

                    if status in (400, 422) and any(
                        k in low_err for k in ("max_completion_tokens", "max_tokens", "less than or equal", "range of")
                    ) and self._max_tokens > 8192:
                        tkey = "max_tokens" if self._prefer_legacy_max_tokens else "max_completion_tokens"
                        for fallback_cap in (32768, 16384, 8192):
                            if self._max_tokens > fallback_cap:
                                self._max_tokens = fallback_cap
                                body[tkey] = fallback_cap
                                status_c, data_c, err_c = await _post_openai_sse(http_client, endpoint, headers, body)
                                if status_c == 200:
                                    data = data_c
                                    last_err = None
                                    break
                                err_txt = err_c
                        if last_err is None:
                            break

                    # If fallback slug doesn't support `xhigh`, step down `reasoning_effort` from `xhigh` -> `high`
                    if status in (400, 422, 500) and body.get("reasoning_effort") == "xhigh":
                        body["reasoning_effort"] = "high"
                        status_e, data_e, err_e = await _post_openai_sse(http_client, endpoint, headers, body)
                        if status_e == 200:
                            data = data_e
                            last_err = None
                            break

                    last_err = RuntimeError(f"HTTP {status} from {endpoint} ({active_slug}): {err_txt[:500]}")
            except ContextOverflowError:
                raise
            except Exception as exc:
                last_err = exc
                if "nodename nor servname" in str(exc) or "Temporary failure in name resolution" in str(exc):
                    raise

            if attempt < self._max_retries:
                await asyncio.sleep(3.0 * (attempt + 1))

        t1 = perf_counter()
        if last_err is not None:
            raise last_err

        choice = (data.get("choices") or [{}])[0]
        finish_reason = choice.get("finish_reason")
        hit_max_tokens = finish_reason in ("max_tokens", "length")
        if hit_max_tokens and not tools:
            raise OutputTokenLimitError(
                model_slug=self.model_slug,
                max_tokens=self._max_tokens,
                provider_reason=str(finish_reason),
            )

        msg = choice.get("message") or {}
        blocks: list[AssistantBlock] = []
        reasoning_content = msg.get("reasoning_content")
        if reasoning_content:
            blocks.append(ReasoningBlock(content=reasoning_content))
        if msg.get("content"):
            blocks.append(TextBlock(text=msg["content"]))
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments") or ""
            if hit_max_tokens:
                continue
            try:
                if raw_args.strip():
                    json.loads(raw_args)
            except json.JSONDecodeError:
                continue
            blocks.append(
                ToolCall.from_provider(
                    provider_id=tc.get("id", "call_0"),
                    name=fn.get("name", ""),
                    arguments=raw_args,
                )
            )

        if hit_max_tokens and tools:
            blocks.append(
                TextBlock(
                    text=(
                        f"[SYSTEM WARNING: Your previous turn hit the output token limit ({self._max_tokens} tokens) "
                        "and truncated the tool call. Please write slightly more concise modular code (e.g. 800-1400 lines) "
                        "using `write_file` now.]"
                    )
                )
            )

        usage = data.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens", 0) or usage.get("input_tokens", 0) or 0)
        out_tok = int(usage.get("completion_tokens", 0) or usage.get("output_tokens", 0) or 0)
        comp_details = usage.get("completion_tokens_details") or usage.get("output_tokens_details") or {}
        prompt_details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
        reason_tok = int(comp_details.get("reasoning_tokens", 0) or comp_details.get("thinking_tokens", 0) or 0)
        cache_read = int(prompt_details.get("cached_tokens", 0) or usage.get("cache_read_input_tokens", 0) or 0)
        uncached_in = max(0, in_tok - cache_read)
        ans_tok = max(0, out_tok - reason_tok)

        self.call_ledger.append(
            CallUsageRecord(
                wall_sec=t1 - t0,
                input=in_tok,
                uncached_input=uncached_in,
                cache_read=cache_read,
                answer=ans_tok,
                reasoning=reason_tok,
                new_tokens=uncached_in + ans_tok + reason_tok,
                total=in_tok + ans_tok + reason_tok,
                model_used=active_slug,
            )
        )

        return AssistantMessage(
            blocks=blocks,
            token_usage=TokenUsage(input=in_tok, answer=ans_tok, reasoning=reason_tok),
            request_start_time=t0,
            request_end_time=t1,
        )
