import json
import subprocess
import time
from pathlib import Path

from .workspace import Failure, write


class Harness:
    def __init__(self, vendor="vendor/3dcodeverse", timeout=600):
        self.bin = (Path(vendor) / "harness/bin/3dcode").resolve()
        self.timeout = timeout

    def run(self, tool, workspace, round=0, args=(), *, log=None, require=True):
        argv = [
            str(self.bin),
            tool,
            "--workspace",
            str(workspace.resolve()),
            "--round",
            str(round),
            *args,
            "--json",
        ]
        start = time.monotonic()
        try:
            p = subprocess.run(
                argv, capture_output=True, text=True, timeout=self.timeout
            )
            try:
                obs = json.loads(p.stdout)
                if not isinstance(obs, dict) or type(obs.get("ok")) != bool:
                    raise ValueError("missing boolean ok")
                status = (
                    "tool_error"
                    if p.returncode or obs.get("failed")
                    else ("pass" if obs["ok"] else "negative")
                )
            except ValueError:
                obs, status = {"stdout": p.stdout[-8000:]}, "tool_error"
            result = dict(
                status=status,
                observation=obs,
                exit=p.returncode,
                stderr=p.stderr[-4000:],
            )
        except (OSError, subprocess.TimeoutExpired) as e:
            result = dict(status="tool_error", error=str(e))
        result.update(argv=argv, elapsed_s=time.monotonic() - start)
        if log:
            write(log, result)
        if require and result["status"] != "pass":
            raise Failure(result["status"], f"{tool}: {log or result}")
        return result
