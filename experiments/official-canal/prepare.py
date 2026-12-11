#!/usr/bin/env python3
"""Freeze a fresh one-pair canal-town protocol in an installed CoWorld checkout."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess

from coworld.case_import import load_case
from coworld.workspace import config, filehash, write


NATIVE = "42677226a856f645304439f7f28a0529cfa028f5"
RENDERER = "55d00d059d6d57a71eae9b73eccb910e773d6166"
MODEL = "nxai/gpt-6.2-astra"


def git(path, *args):
    return subprocess.check_output(["git", "-C", path, *args], text=True).strip()


def pinned(path, expected=None):
    commit = git(path, "rev-parse", "HEAD")
    if expected and commit != expected:
        raise SystemExit(f"{path} needs commit {expected}; found {commit}")
    if git(path, "status", "--porcelain"):
        raise SystemExit(f"{path} has pending changes; use a clean comparison checkout.")
    return commit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True, help="Pinned native 3DCodeVerse checkout")
    parser.add_argument("--native-python", type=Path, required=True, help="Its installed Python executable")
    parser.add_argument("--run", required=True, help="Name of a new run folder")
    parser.add_argument("--local-media", action="store_true", help="Enable the locked local FLUX and Wan adapters")
    args = parser.parse_args()
    if args.run in ("", ".", "..") or Path(args.run).name != args.run:
        raise SystemExit("--run must be a single run-directory name")
    run = Path("runs") / args.run
    if run.exists():
        raise SystemExit(f"{run} already exists; pick a new name for this protocol")
    wrapper = Path(__file__).resolve().parent / "bin/codex"
    codex = shutil.which("codex")
    if not codex or Path(codex).resolve() != wrapper:
        raise SystemExit("Put the experiment's bin/ directory first on PATH.")
    native = args.native.resolve()
    native_python = args.native_python.absolute()
    if not os.access(native_python, os.X_OK):
        raise SystemExit(f"Native Python is unavailable at {native_python}")
    renderer = Path("vendor/3dcodeverse").resolve()
    if not (native / "eval/bench/run_bench.py").is_file():
        raise SystemExit("Native checkout is missing the upstream evaluation directory.")
    for dep in (native, renderer):
        runtime = (dep / "harness/runtime_js").resolve()
        three = runtime / "node_modules/three/build/three.module.js"
        if not three.is_file() or not three.resolve().is_relative_to(runtime):
            raise SystemExit(f"Install the locked runtime dependencies inside {runtime}")

    coworld = Path.cwd()
    coworld_commit = pinned(coworld)
    repository = Path(git(coworld, "rev-parse", "--show-toplevel"))
    source_path = coworld.relative_to(repository).as_posix()
    source_tree = git(repository, "rev-parse", f"HEAD:{source_path}" if source_path != "." else "HEAD^{tree}")
    pinned(native, NATIVE)
    pinned(renderer, RENDERER)
    protocol = config("configs/prompt-scene-comparison.draft.yaml")
    case = load_case(protocol["case"]["id"])
    if case["content_sha256"] != protocol["case"]["content_sha256"] or len(case["must_have"]) != 12:
        raise SystemExit("The frozen official prompt or its twelve acceptance items changed.")
    cfg = config("configs/prompt-scene-multimodal.yaml")
    cfg["codex"].update(model=MODEL, effort="high", timeout_s=1200)
    cfg["independent_judge"] = {**cfg["codex"], "effort": "medium", "timeout_s": 360, "shell_tool": False}
    # Keep SQLite token accounting available without an operational token cap.
    cfg["budgets"].update(tokens=2**62, model_calls=20)
    cfg["whole_scene_repairs"] = 1
    cfg["review_layout_media"] = args.local_media
    if not args.local_media:
        cfg["layout_proposals"] = []
    inputs = sorted(p for area in ("src/coworld", "runtime", "configs") for p in Path(area).rglob("*")
                    if p.is_file() and "__pycache__" not in p.parts)
    protocol.update(status="frozen", scope="preliminary", groups=1, configuration=cfg,
                    implementation={str(p): filehash(p) for p in inputs},
                    conclusion_scope="one independently generated pilot pair on the official canal task")
    protocol["modeling"]["model"] = MODEL
    protocol["sides"]["coworld"].update(commit=coworld_commit, source_path=source_path, source_tree=source_tree)
    protocol["sides"]["native"].update(commit=NATIVE, checkout=str(native), rounds=2, max_minutes=60,
                                       python=str(native_python))
    protocol["scoring"].update(renderer_commit=RENDERER, judge=cfg["independent_judge"],
                               sampling={"frame_times_s": [0, 1.5], "timing_fps": 60, "timing_window_s": 1.5},
                               wall_limit_s=3600, final_acceptance_groups=3)
    protocol["runtime"] = {
        "codex": subprocess.check_output([codex, "--version"], text=True).strip(),
        "model_transport": "mify/responses",
        "gateway_base_url": os.environ.get("MIFY_RESPONSES_BASE_URL", "http://model.mify.ai.srv/v1").rstrip("/"),
        "wrapper_sha256": filehash(wrapper),
        "local_media_enabled": args.local_media,
    }
    run.mkdir(parents=True, exist_ok=False)
    write(run / "frozen.json", protocol)
    print(run / "frozen.json")


if __name__ == "__main__":
    main()
