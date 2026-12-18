#!/usr/bin/env python3
"""Run the two pinned scene_blender workers under the Xiaomi file and syscall policy."""

import ctypes
import os
import sys
from pathlib import Path

runtime = Path(__file__).resolve().parents[2] / "CoWorld/runtime/blender"
sys.path.insert(0, str(runtime))
from v5_landlock import confine_files, confine_syscalls


def main(args):
    exe = Path(os.environ["BASELINE_BLENDER"]).resolve()
    ws = Path(os.environ["BASELINE_WS"]).resolve()
    workers = Path(os.environ["BASELINE_WORKERS"]).resolve()
    scratch = Path(os.environ["BASELINE_SCRATCH"]).resolve()
    worker = Path(args[args.index("--python") + 1]).resolve()
    if worker == workers / "run_bpy_scene.py":
        out = Path(args[args.index("--out") + 1]).resolve()
    elif worker == workers / "render_bpy_scene.py":
        out = Path.cwd().resolve()
    else:
        raise ValueError("Unexpected Blender worker")
    if not out.is_relative_to(ws) or out == ws:
        raise ValueError(f"Unexpected output directory {out}")
    resources = [workers, "/usr/share", "/usr/lib", "/lib", "/lib64"]
    resources.extend(d for d in exe.parent.iterdir() if d.is_dir() and d.name in ("lib", "5.2"))
    os.umask(0o077)
    env = {"HOME": str(scratch), "TMPDIR": str(scratch), "LANG": "C.UTF-8", "PYTHONNOUSERSITE": "1"}
    ctypes.CDLL("libseccomp.so.2")
    confine_files(exe, worker, ws, out, scratch, resources)
    confine_syscalls()
    # Preserve the pinned worker's exit status after its synchronous writes.
    # PulseAudio teardown can hang with sockets blocked, as in the V5 worker.
    runner = f"""import runpy, os, sys, traceback
try:
    runpy.run_path({str(worker)!r}, run_name="__main__")
except SystemExit as exc:
    code = exc.code if isinstance(exc.code, int) else 1
except BaseException:
    traceback.print_exc()
    code = 2
else:
    code = 2
sys.stdout.flush()
sys.stderr.flush()
os._exit(code)
"""
    start = args.index("--python")
    os.execve(
        exe,
        [
            str(exe),
            "-b",
            "-noaudio",
            "--disable-autoexec",
            *args[1:start],
            "--python-expr",
            runner,
            *args[start + 2 :],
        ],
        env,
    )


if __name__ == "__main__":
    main(sys.argv[1:])
