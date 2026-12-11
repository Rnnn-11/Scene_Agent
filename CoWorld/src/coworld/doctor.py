import platform
import subprocess
from pathlib import Path

from .adapters.image_api import ImageAPI
from .adapters.flux import LocalFlux
from .adapters.solar import Solar
from .case_import import git, load_case
from .workspace import Failure, config, read, write, filehash


def command(args):
    p = subprocess.run(args, capture_output=True, text=True, timeout=100)
    return {"exit": p.returncode, "output": (p.stdout or p.stderr).strip()}


def doctor(cfg, out):
    import json

    checks = {}
    locks = config("configs/upstreams.lock.yaml")
    for name in ("verse", "solar"):
        actual = git(cfg[name], "rev-parse", "HEAD").decode().strip()
        checks[name] = {
            "actual": actual,
            "expected": locks[name]["commit"],
            "ok": actual == locks[name]["commit"],
        }
    checks["cases"] = {
        k: load_case(k, repo=Path(cfg["verse"]))["content_sha256"]
        for k in config("configs/cases.yaml")
    }
    exe = Path(cfg["verse"]) / "harness/bin/3dcode"
    checks["doctor"] = json.loads(command([exe, "doctor", "--json"])["output"])
    checks["tools"] = [*json.loads(command([exe, "list", "--json"])["output"])]
    checks["python"] = platform.python_version()
    checks["node"] = command(["node", "--version"])
    checks["codex"] = command(["codex", "--version"])
    checks["login"] = command(["codex", "login", "status"])
    checks["gpu"] = command(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,memory.free",
            "--format=csv",
        ]
    )
    p = Path("runs/probes/default.result.json")
    checks["multi_image"] = read(p) if p.exists() else {"status": "unverified"}
    checks["image_auth_env"] = cfg["image"]["auth_env"]
    blocks = {}
    for name, adapter in [
        (
            "image",
            LocalFlux(cfg["flux"])
            if cfg["image"].get("backend") == "flux"
            else ImageAPI(cfg["image"]),
        ),
        ("solar", Solar(cfg)),
    ]:
        try:
            adapter.preflight()
        except Failure as e:
            blocks[name] = str(e)
    rows = checks["doctor"]
    required = {"chrome webgl", "node", "three", "puppeteer", "python"}
    ready = all(
        any(x["check"] == k and x["status"] == "OK" for x in rows) for k in required
    )
    ready = ready and all(checks[k]["ok"] for k in ("verse", "solar"))
    result = {
        "schema_version": 1,
        "engineering": "ready" if ready else "failed",
        "reference_status": "blocked_live" if blocks else "configured",
        "blockers": blocks,
        "checks": checks,
        "lock_sha256": filehash(Path("configs/upstreams.lock.yaml")),
    }
    write(out, result)
    return result
