"""Probe Mify internal gateway connectivity, auth format, and live model availability."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from time import perf_counter

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
API_KEY_FILE = REPO_ROOT / "api" / "api_key.txt"

CANDIDATE_MODELS = [
    # Claude
    "nxai/claude-opus-5-5",
    "ppio/anthropic/claude-opus-5-5",
    "nxai/claude-sonnet-5-5",
    "ppio/anthropic/claude-sonnet-5-5",
    "nxai/claude-haiku-5-5",
    # GPT
    "nxai/gpt-6.2-astra",
    "nxai/gpt-6-astra",
    "azure_openai/gpt-6-astra",
    "hippo/gpt-6-astra",
    "hippo/gpt-6.1-sol",
    "nxai/gpt-6-sol",
    # Gemini
    "vertex_ai/gemini-4-argon",
    # Qwen
    "tongyi/qwen4-max",
    "tongyi/qwen3.8-flash",
    # DeepSeek
    "tongyi/deepseek-v4.1-flash",
    "volcengine_maas/deepseek-v4.1-flash",
    "tongyi/deepseek-v4-pro-0813",
    "volcengine_maas/deepseek-v4-pro",
    # Kimi
    "moonshot/kimi-k3.1-pro",
    "moonshot/kimi-k3",
]


async def probe_endpoints(api_key: str) -> None:
    test_model = "nxai/claude-sonnet-5-5"
    anthropic_url = "http://model.mify.ai.srv/anthropic/v1/messages"
    openai_url = "http://model.mify.ai.srv/v1/chat/completions"

    print("=== 1. Probing Endpoint & Proxy Transport ===")
    for trust_env in (False, True):
        async with httpx.AsyncClient(timeout=20.0, trust_env=trust_env) as client:
            # Test Anthropic Messages endpoint
            try:
                t0 = perf_counter()
                r = await client.post(
                    anthropic_url,
                    headers={
                        "x-api-key": api_key,
                        "Authorization": f"Bearer {api_key}",
                        "anthropic-version": "2023-06-01",
                        "content-type": "application/json",
                    },
                    json={
                        "model": test_model,
                        "max_tokens": 16,
                        "messages": [{"role": "user", "content": "Reply with OK"}],
                    },
                )
                print(
                    f"  [Anthropic /anthropic/v1/messages | trust_env={trust_env}] "
                    f"HTTP {r.status_code} in {perf_counter()-t0:.2f}s -> {r.text[:180]}"
                )
            except Exception as exc:
                print(f"  [Anthropic /anthropic/v1/messages | trust_env={trust_env}] ERROR: {exc}")

            # Also check if OpenAI /v1/chat/completions exists on the same host
            try:
                t0 = perf_counter()
                r2 = await client.post(
                    openai_url,
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "content-type": "application/json",
                    },
                    json={
                        "model": test_model,
                        "max_tokens": 16,
                        "messages": [{"role": "user", "content": "Reply with OK"}],
                    },
                )
                print(
                    f"  [OpenAI    /v1/chat/completions   | trust_env={trust_env}] "
                    f"HTTP {r2.status_code} in {perf_counter()-t0:.2f}s -> {r2.text[:180]}"
                )
            except Exception as exc:
                print(f"  [OpenAI    /v1/chat/completions   | trust_env={trust_env}] ERROR: {exc}")


async def probe_one_model(client: httpx.AsyncClient, api_key: str, model: str) -> dict:
    url = "http://model.mify.ai.srv/anthropic/v1/messages"
    t0 = perf_counter()
    try:
        r = await client.post(
            url,
            headers={
                "x-api-key": api_key,
                "Authorization": f"Bearer {api_key}",
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": model,
                "max_tokens": 32,
                "tools": [
                    {
                        "name": "ping_tool",
                        "description": "Echo check",
                        "input_schema": {
                            "type": "object",
                            "properties": {"ok": {"type": "boolean"}},
                            "required": ["ok"],
                        },
                    }
                ],
                "messages": [{"role": "user", "content": "Call ping_tool with ok=true, or say OK."}],
            },
        )
        dt = round(perf_counter() - t0, 2)
        if r.status_code == 200:
            data = r.json()
            types = [b.get("type") for b in data.get("content", [])]
            return {"model": model, "ok": True, "status": 200, "sec": dt, "blocks": types}
        return {"model": model, "ok": False, "status": r.status_code, "sec": dt, "err": r.text[:160]}
    except Exception as exc:
        return {"model": model, "ok": False, "status": -1, "sec": round(perf_counter() - t0, 2), "err": str(exc)[:160]}


async def main() -> None:
    api_key = API_KEY_FILE.read_text(encoding="utf-8").strip()
    await probe_endpoints(api_key)

    print("\n=== 2. Probing Candidate Models & Tool-Call Support (/anthropic/v1/messages) ===")
    async with httpx.AsyncClient(timeout=35.0, trust_env=False) as client:
        sem = asyncio.Semaphore(5)

        async def _guarded(m: str) -> dict:
            async with sem:
                return await probe_one_model(client, api_key, m)

        results = await asyncio.gather(*[_guarded(m) for m in CANDIDATE_MODELS])
        for res in results:
            if res["ok"]:
                print(f"  [PASS] {res['model']:<36} ({res['sec']:>5.2f}s) blocks={res['blocks']}")
            else:
                print(f"  [FAIL] {res['model']:<36} ({res['sec']:>5.2f}s) HTTP {res['status']}: {res['err']}")

    out_file = REPO_ROOT / "outputs" / "gateway_probe.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
