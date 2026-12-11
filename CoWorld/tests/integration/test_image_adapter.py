import base64
import io
from types import SimpleNamespace

import httpx
import pytest
from PIL import Image

from coworld.adapters.image_api import ImageAPI
from coworld.workspace import Failure


@pytest.mark.parametrize(
    "case",
    [
        "png",
        "base64",
        "url",
        "async",
        "429",
        "timeout",
        "bad",
        "wrong_size",
        "redirect",
    ],
)
def test_http(tmp_path, cfg, monkeypatch, case):
    monkeypatch.setenv("COWORLD_TEST_AUTH", "fixture")
    profile = {
        **cfg["image"],
        "auth_env": "COWORLD_TEST_AUTH",
        "endpoint": "https://fixture.invalid/edit",
        "sizes": [[64, 32]],
        "poll_interval_s": 0,
        "media_hosts": ["cdn.invalid"],
    }
    im = Image.new("RGB", (32, 32) if case == "wrong_size" else (64, 32), "purple")
    data = io.BytesIO()
    im.save(data, format="PNG")
    raw = data.getvalue()
    request = tmp_path / "input.png"
    request.write_bytes(raw)
    calls = []

    def handler(req):
        calls.append(req)
        if case == "timeout":
            raise httpx.ReadTimeout("accepted", request=req)
        if case == "429":
            return httpx.Response(429)
        if case == "bad":
            return httpx.Response(200, json={"data": [{"b64_json": "!!"}]})
        if case == "async" and req.method == "POST":
            return httpx.Response(
                202, json={"id": "job", "status_url": "https://fixture.invalid/status"}
            )
        if case in ("url", "redirect") and req.method == "POST":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "url": "https://cdn.invalid/img"
                            if case == "url"
                            else "http://127.0.0.1/x"
                        }
                    ]
                },
            )
        if case == "png" or req.url.host == "cdn.invalid":
            return httpx.Response(
                200,
                content=raw,
                headers={"content-type": "image/png", "x-request-id": "abc"},
            )
        return httpx.Response(
            200,
            json={"data": [{"b64_json": base64.b64encode(raw).decode()}]},
            headers={"x-request-id": "abc"},
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        a = ImageAPI(profile, client)

        def run():
            return a.generate(
                SimpleNamespace(prompt="timber", seed=0), request, tmp_path / "out.png"
            )

        if case in ("429", "timeout", "bad", "wrong_size", "redirect"):
            with pytest.raises(Failure):
                run()
        else:
            assert run()["seed_used"] is None
            assert Image.open(tmp_path / "out.png").size == (64, 32)
        if case == "url":
            assert "authorization" not in calls[-1].headers
        if case == "timeout":
            assert len(calls) == 1
