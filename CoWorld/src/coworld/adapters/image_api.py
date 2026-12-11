import base64
import io
import os
import time
from urllib.parse import urlsplit

import httpx
from PIL import Image

from ..workspace import Failure
from .base import Capabilities


class ImageAPI:
    def __init__(self, profile, client=None):
        self.p = profile
        self.client = client

    def capabilities(self):
        return Capabilities(
            False,
            True,
            False,
            self.p.get("supports_seed", False),
            tuple(map(tuple, self.p["sizes"])),
            1,
            self.p["max_bytes"],
        )

    def preflight(self):
        if not os.environ.get(self.p["auth_env"]):
            raise Failure("blocked_live", "missing " + self.p["auth_env"])

    def _checked_url(self, url, hosts):
        parts = urlsplit(url)
        if (
            parts.scheme != "https"
            or parts.hostname not in hosts
            or parts.username
            or parts.password
        ):
            raise Failure("bad_media", "unregistered HTTPS origin")
        return url

    def _get_media(self, client, url):
        safe = self._checked_url(url, self.p.get("media_hosts", []))
        with client.stream("GET", safe, follow_redirects=False) as response:
            if response.status_code != 200 or not response.headers.get(
                "content-type", ""
            ).startswith("image/"):
                raise Failure("bad_media", "invalid media response")
            body = bytearray()
            for chunk in response.iter_bytes():
                body.extend(chunk)
                if len(body) > self.p["max_bytes"]:
                    raise Failure("bad_media", "download exceeds profile")
        return bytes(body)

    def generate(self, query, frame, out, request_key=None):
        self.preflight()
        cap = self.capabilities()
        if frame.stat().st_size > cap.max_bytes:
            raise Failure("unsupported_condition", "input exceeds provider byte limit")
        size = cap.sizes[0]
        fields = {
            "model": self.p["model"],
            "prompt": query.prompt,
            "size": "%dx%d" % size,
            "n": "1",
            "output_format": "png",
        }
        if cap.supports_seed and query.seed is not None:
            fields["seed"] = str(query.seed)
        headers = {"Authorization": "Bearer " + os.environ[self.p["auth_env"]]}
        if request_key and self.p.get("idempotency_header"):
            headers[self.p["idempotency_header"]] = request_key
        start = time.monotonic()
        deadline = start + self.p["request_timeout_s"]
        with httpx.Client(
            timeout=self.p["request_timeout_s"], follow_redirects=False
        ) as default:
            client = self.client or default
            try:
                for attempt in range(self.p["max_attempts"]):
                    with frame.open("rb") as f:
                        response = client.post(
                            self.p["endpoint"],
                            headers=headers,
                            data=fields,
                            files={"image": ("input.png", f, "image/png")},
                        )
                    if (
                        response.status_code != 429
                        or attempt + 1 >= self.p["max_attempts"]
                    ):
                        break
                    delay = float(response.headers.get("retry-after", 1))
                    if delay < 0 or time.monotonic() + delay >= deadline:
                        break
                    time.sleep(delay)
                req_id = response.headers.get("x-request-id")
                if response.status_code == 202:
                    job = response.json()
                    req_id = req_id or job.get("id")
                    url = self._checked_url(
                        job["status_url"], [urlsplit(self.p["endpoint"]).hostname]
                    )
                    while time.monotonic() < deadline:
                        response = client.get(url, headers=headers)
                        if response.status_code != 202:
                            break
                        time.sleep(
                            min(
                                self.p.get("poll_interval_s", 1),
                                max(0, deadline - time.monotonic()),
                            )
                        )
                    if response.status_code == 202:
                        raise Failure("uncertain_charge", f"pending request {req_id}")
                if response.status_code == 429:
                    raise Failure("rate_limited", "429")
                if response.status_code >= 500:
                    raise Failure(
                        "uncertain_charge",
                        f"HTTP {response.status_code}, request {req_id}",
                    )
                if response.is_error:
                    raise Failure("provider_rejected", str(response.status_code))
                data = {}
                if response.headers.get("content-type", "").startswith("image/"):
                    raw = response.content
                else:
                    data = response.json()
                    item = data["data"][0]
                    if "b64_json" in item:
                        encoded = item["b64_json"]
                        if len(encoded) > 4 * cap.max_bytes / 3 + 4:
                            raise ValueError("output exceeds limit")
                        raw = base64.b64decode(encoded, validate=True)
                    else:
                        raw = self._get_media(client, item["url"])
                if len(raw) > cap.max_bytes:
                    raise ValueError("image exceeds byte limit")
                with Image.open(io.BytesIO(raw)) as im:
                    if im.size != size or im.format not in ("PNG", "JPEG", "WEBP"):
                        raise ValueError("unexpected size or MIME")
                    im.load()
                    im.convert("RGB").save(out)
            except httpx.TransportError as e:
                raise Failure("uncertain_charge", type(e).__name__) from e
            except (KeyError, ValueError, IndexError, OSError) as e:
                raise Failure("bad_media", str(e)) from e
        return dict(
            provider_id=req_id,
            usage=data.get("usage"),
            elapsed_s=time.monotonic() - start,
            seed_used=query.seed if cap.supports_seed else None,
            model_revision=self.p["model"],
            first_frame_eligible=False,
            geometry_eligible=False,
        )
