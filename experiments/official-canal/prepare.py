#!/usr/bin/env python3
"""Freeze a fresh one-pair canal-town protocol in an installed CoWorld checkout."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess

from coworld.adapters.flux import LocalFlux
from coworld.adapters.qwen_image import LocalQwenImageEdit
from coworld.adapters.wan import WanText2Video, WanVace
from coworld.case_import import load_case
from coworld.workspace import Failure, config, filehash, write


NATIVE = "42677226a856f645304439f7f28a0529cfa028f5"
RENDERER = "55d00d059d6d57a71eae9b73eccb910e773d6166"
MODEL = "nxai/gpt-6.2-astra"
WAN_SOURCE = "11d35765586ea69455b97a0df07cc7bd116b2586951ba71472e7a19b3258739f"


def git(path, *args):
    return subprocess.check_output(["git", "-C", path, *args], text=True).strip()


def pinned(path, expected=None):
    commit = git(path, "rev-parse", "HEAD")
    if expected and commit != expected:
        raise SystemExit(f"{path} needs commit {expected}; found {commit}")
    if git(path, "status", "--porcelain"):
        raise SystemExit(f"{path} has pending changes; use a clean comparison checkout.")
    return commit


def configure_local_media(
    cfg,
    media_python,
    media_weights,
    wan_dependencies,
    media_profile="flux-wan-vace",
    image_weights=None,
):
    if not os.access(media_python, os.X_OK):
        raise SystemExit(f"Media Python is unavailable at {media_python}; pass --media-python.")
    for executable in ("ffmpeg", "ffprobe"):
        if not shutil.which(executable):
            raise SystemExit(f"{executable} is required for the local video pipeline.")
    weights = media_weights.resolve()
    offline = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    if media_profile in ("wan-t2v", "qwen-wan-t2v"):
        t2v_weights = weights if (weights / "diffusion_pytorch_model.safetensors").is_file() else weights / "wan21-t2v-1.3b"
        cfg["video"] = {"backend": "wan_t2v"}
        cfg["wan"].update(
            python=str(media_python.absolute()),
            weights=str(t2v_weights),
            lock="configs/wan21-t2v-1.3b.lock.json",
            repo="third_party/wan2.1",
            dependencies=str(wan_dependencies.resolve()) if wan_dependencies else None,
            timeout_s=900,
        )
        wan = WanText2Video(cfg)
        probes = [("Wan T2V", wan, {**offline, "PYTHONPATH": os.pathsep.join(map(str, (*wan.dependencies, wan.repo)))})]
        provenance = {}
        if media_profile == "qwen-wan-t2v":
            img_dir = (
                image_weights.resolve()
                if image_weights is not None
                else weights / "qwen-image-edit"
            )
            cfg["image"] = {"backend": "qwen_image_edit", "profile": "qwen-image-edit-local"}
            cfg["qwen_image"] = {
                "python": str(media_python.absolute()),
                "weights": str(img_dir),
                "timeout_s": 900,
                "steps": 28,
                "seed": 0,
            }
            cfg["layout_proposals"] = ["image", "video"]
            qwen_img = LocalQwenImageEdit(cfg["qwen_image"])
            try:
                provenance["qwen_image_edit"] = qwen_img.preflight()
            except (Failure, OSError) as exc:
                raise SystemExit(f"Local media preflight failed: {exc}") from exc
            probes.insert(0, ("Qwen-Image-Edit", qwen_img, offline))
        else:
            cfg["layout_proposals"] = ["video"]
        try:
            wan_prov = wan.preflight()
        except (Failure, OSError) as exc:
            raise SystemExit(f"Local media preflight failed: {exc}") from exc
        if wan_prov["upstream_code_sha256"] != WAN_SOURCE:
            raise SystemExit("Vendored Wan code does not match the pilot's source fingerprint.")
        provenance["wan_t2v"] = wan_prov
        for name, adapter, env in probes:
            try:
                probe = subprocess.run([adapter.python, adapter.worker, "--help"], env=env, capture_output=True,
                                       text=True, timeout=480)
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise SystemExit(f"{name} runtime import failed: {exc}") from exc
            if probe.returncode:
                raise SystemExit(f"{name} runtime import failed:\n{probe.stderr[-2000:]}")
        return provenance

    cfg["flux"].update(python=str(media_python.absolute()), weights=str(weights / "flux2-klein-4b"))
    cfg["wan"].update(python=str(media_python.absolute()), weights=str(weights / "wan21-vace-1.3b"),
                      repo="third_party/wan2.1",
                      dependencies=str(wan_dependencies.resolve()) if wan_dependencies else None)
    flux, wan = LocalFlux(cfg["flux"]), WanVace(cfg)
    try:
        provenance = {"flux": flux.preflight(), "wan": wan.preflight()}
    except (Failure, OSError) as exc:
        raise SystemExit(f"Local media preflight failed: {exc}") from exc
    if provenance["wan"]["upstream_code_sha256"] != WAN_SOURCE:
        raise SystemExit("Vendored Wan code does not match the pilot's source fingerprint.")

    wan_env = {**offline, "PYTHONPATH": os.pathsep.join(map(str, (*wan.dependencies, wan.repo)))}
    for name, adapter, env in (("FLUX", flux, offline), ("Wan", wan, wan_env)):
        try:
            probe = subprocess.run([adapter.python, adapter.worker, "--help"], env=env, capture_output=True,
                                   text=True, timeout=360)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise SystemExit(f"{name} runtime import failed: {exc}") from exc
        if probe.returncode:
            raise SystemExit(f"{name} runtime import failed:\n{probe.stderr[-2000:]}")
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True, help="Pinned native 3DCodeVerse checkout")
    parser.add_argument("--native-python", type=Path, required=True, help="Its installed Python executable")
    parser.add_argument("--run", required=True, help="Name of a new run folder")
    versions = parser.add_mutually_exclusive_group()
    parser.add_argument("--specialists", action="store_true", help="Enable V4 district, building, environment and motion specialists.")
    versions.add_argument("--v4", action="store_true", help="Freeze layered search with independent canal-v2 evidence")
    parser.add_argument("--max-calls", type=int, help="V4 CoWorld total Codex cap including final judge")
    versions.add_argument("--v3", action="store_true", help="Freeze the hierarchical workflow with serial model transport")
    parser.add_argument("--groups", type=int, choices=(1, 3), default=1)
    parser.add_argument("--native-minutes", type=int, choices=(60,180), default=60)
    parser.add_argument("--world-repairs", type=int, choices=range(0,9), default=3)
    parser.add_argument("--coverage-repair", action="store_true", help="Freeze internal coverage inspection and a single scoped repair")
    parser.add_argument("--local-media", action="store_true", help="Enable the locked local media adapters")
    parser.add_argument("--media-profile", choices=("flux-wan-vace", "wan-t2v", "qwen-wan-t2v"), default="flux-wan-vace",
                        help="Select which locked local media stack to freeze")
    parser.add_argument("--media-python", type=Path, default=Path(".venv-media/bin/python"))
    parser.add_argument("--media-weights", type=Path, default=Path("vendor/weights"))
    parser.add_argument("--image-weights", type=Path, help="Optional separate image model checkpoint directory")
    parser.add_argument("--wan-dependencies", type=Path, help="Optional extra Wan package directory")
    args = parser.parse_args()
    if args.specialists and not args.v4:
        parser.error("--specialists requires --v4")
    if args.max_calls is not None and not args.v4:
        parser.error("--max-calls requires --v4")
    if args.run in ("", ".", "..") or Path(args.run).name != args.run:
        raise SystemExit("--run must be a single run-directory name")
    run = Path("runs") / args.run
    if run.exists():
        raise SystemExit(f"{run} already exists; pick a new name for this protocol")
    wrapper = Path(__file__).resolve().parent / "bin/codex"
    transport = wrapper
    if args.v3 or args.v4:
        wrapper = wrapper.parents[1] / "serial/codex"
    codex = shutil.which("codex")
    if not codex or Path(codex).resolve() != wrapper:
        raise SystemExit(f"Put {wrapper.parent} first on PATH.")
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
    if args.coverage_repair:
        cfg["coverage_repair"] = True
    cfg["review_layout_media"] = args.local_media
    if args.local_media:
        media_provenance = configure_local_media(
            cfg,
            args.media_python,
            args.media_weights,
            args.wan_dependencies,
            args.media_profile,
            args.image_weights,
        )
    else:
        cfg["layout_proposals"] = []
        media_provenance = None
    if args.v3 or args.v4:
        from coworld.world.scheduler import configure
        configure(cfg)
        cfg['world_repairs'] = args.world_repairs
    if args.v4:
        from coworld.world.pipeline import settings
        cfg = settings(cfg, external=True, max_calls=args.max_calls, specialists=args.specialists)
        cfg['independent_judge']['timeout_s'] = 1200
    inputs = sorted(p for area in ("src/coworld", "runtime", "configs", "third_party/wan2.1")
                    for p in Path(area).rglob("*")
                    if p.is_file() and "__pycache__" not in p.parts)
    protocol.update(status="frozen", scope="preliminary" if args.groups==1 else "formal", groups=args.groups, configuration=cfg,
                    implementation={str(p): filehash(p) for p in inputs},
                    conclusion_scope=("one independently generated pilot pair on the official canal task" if args.groups==1
                                      else "three independent pairs on the official canal task"))
    protocol["modeling"]["model"] = MODEL
    protocol["sides"]["coworld"].update(commit=coworld_commit, source_path=source_path, source_tree=source_tree)
    protocol["sides"]["native"].update(commit=NATIVE, checkout=str(native), rounds=2, max_minutes=args.native_minutes,
                                       python=str(native_python))
    protocol["scoring"].update(renderer_commit=RENDERER, judge=cfg["independent_judge"],
                               sampling={"frame_times_s": [0, 1.5], "timing_fps": 60, "timing_window_s": 1.5},
                               wall_limit_s=3600, final_acceptance_groups=3)
    if args.v4:
        from coworld.temporal import PASSAGE
        protocol["scoring"]["sampling"].update(evidence="canal-v2", passage_times_s=PASSAGE)
    protocol["runtime"] = {
        "codex": subprocess.check_output([codex, "--version"], text=True).strip(),
        "model_transport": "mify/responses",
        "gateway_base_url": os.environ.get("MIFY_RESPONSES_BASE_URL", "http://model.mify.ai.srv/v1").rstrip("/"),
        "wrapper_sha256": filehash(wrapper),
        "local_media_enabled": args.local_media,
        "local_media_profile": args.media_profile if args.local_media else None,
        "local_media_provenance": media_provenance,
    }
    if args.v3 or args.v4:
        protocol["runtime"].update(serial=True, transport_sha256=filehash(transport))
    run.mkdir(parents=True, exist_ok=False)
    write(run / "frozen.json", protocol)
    print(run / "frozen.json")


if __name__ == "__main__":
    main()
