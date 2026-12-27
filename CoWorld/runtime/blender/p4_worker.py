"""Sandboxed read-only diagnostic worker. No build, validation or delivery requests."""

import json
import os
import runpy
import sys
import traceback
from pathlib import Path

import bpy


def serve():
    root, out = map(Path, sys.argv[-3:-1])
    module = runpy.run_path(str(root / "runner.py"))
    for i, line in enumerate(sys.stdin, 1):
        name, request = json.loads(line)
        if name not in ("precheck", "capture"):
            raise ValueError("invalid action")
        batch = out / str(i)
        batch.mkdir()
        fn = module[name]
        fn.__globals__["OUT"] = batch
        # Mask rendering replaces materials. Always reset from the immutable snapshot.
        bpy.ops.wm.open_mainfile(filepath=str(root / "scene.blend"), use_scripts=False)
        result = fn(request)
        (batch / "report.json").write_text(json.dumps(result, allow_nan=False))
        (batch / "done").touch()


if __name__ == "__main__":
    try:
        serve()
    except BaseException:  # noqa: BLE001 - terminate Blender on any uncaught worker error
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    os._exit(0)
