"""Default Interactive Prompt-to-Controllable-3D-World Entrypoint for XM-World.

Takes any natural-language user scene prompt, invokes the Stirrup Coding Agent to build a
controllable (`WASD` + look) pure procedural Three.js world, validates & exports multi-condition
DiT streams (`shaded_rgb`, `clay_greybox`, `depth`, `normal`, `semantic_ade20k`), and optionally
starts a live local server for interactive play.

Usage:
    .venv/bin/python xm_world.py --prompt "A misty Venetian canal bridge with cruising gondolas and strolling pedestrians" --play
"""

from __future__ import annotations

import argparse
import asyncio
import functools
import re
import time
import webbrowser
from pathlib import Path

import yaml

from harness.llm_gateway import resolve_api_key
from harness.run_batch import evaluate_single_item
from harness.server import REPO_ROOT, ThreadingTCPServer, XMWorldRequestHandler


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9\u4e00-\u9fff]+", "_", text).strip("_")[:32]
    return f"custom_{int(time.time())}_{slug or 'scene'}"


async def _generate(args: argparse.Namespace, case_id: str) -> Path:
    models_doc = yaml.safe_load((REPO_ROOT / "configs" / "models.yaml").read_text(encoding="utf-8"))
    prof_doc = yaml.safe_load((REPO_ROOT / "configs" / "capture_profiles.yaml").read_text(encoding="utf-8"))

    enabled_models = [m for m in models_doc["models"] if m.get("enabled", True)]
    if args.model:
        matched = [m for m in models_doc["models"] if m["id"] == args.model or m["model_slug"] == args.model]
        if not matched:
            # Allow passing an arbitrary model slug on the fly
            model_cfg = {
                "id": args.model.replace("/", "_"),
                "model_slug": args.model,
                "max_tokens": 65536,
                "context_window_tokens": 200000,
            }
        else:
            model_cfg = matched[0]
    else:
        model_cfg = enabled_models[0]

    mode_cfg = models_doc["modes"].get(args.mode, {"max_turns": 6})
    case = {
        "id": case_id,
        "domain": "custom",
        "setting": "general",
        "title": args.prompt[:60],
        "ego_type": args.ego,
        "camera_mode": args.camera,
        "dit_prompt": args.dit_prompt or args.prompt,
        "prompt": args.prompt,
    }
    profiles = {p.strip(): prof_doc["profiles"][p.strip()] for p in args.profiles.split(",") if p.strip()}
    outputs_root = Path(args.outputs_dir).resolve()

    metrics = await evaluate_single_item(
        sem=asyncio.Semaphore(1),
        model_cfg=model_cfg,
        gateway_cfg=models_doc["gateway"],
        mode=args.mode,
        mode_cfg=mode_cfg,
        case=case,
        profiles_to_capture=profiles,
        outputs_root=outputs_root,
        engine=args.engine,
    )
    scene_dir = outputs_root / metrics["run_slug"] / case_id
    return scene_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a controllable 3D world & DiT condition streams from a user prompt.")
    parser.add_argument("--prompt", required=True, help="Natural language description of the 3D world & motion")
    parser.add_argument("--dit-prompt", default="", help="Optional appearance prompt for downstream DiT")
    parser.add_argument("--engine", default="threejs", choices=["threejs", "blender"], help="3D engine backend: threejs | blender")
    parser.add_argument("--ego", default="person", choices=["person", "car", "boat", "aircraft"], help="Main controller type")
    parser.add_argument("--camera", default="first_person", help="first_person | third_person | ego_hood")
    parser.add_argument("--model", default="", help="Model ID from configs/models.yaml or raw model slug")
    parser.add_argument("--mode", default="stirrup_fast", choices=["oneshot", "stirrup_fast", "stirrup_thorough"])
    parser.add_argument("--profiles", default="720p_24fps", help="Comma-separated condition capture profiles")
    parser.add_argument("--outputs-dir", default=str(REPO_ROOT / "outputs"))
    parser.add_argument("--play", action="store_true", help="Launch local interactive server & open in browser after generation")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    resolve_api_key()

    case_id = _slugify(args.prompt)
    scene_dir = asyncio.run(_generate(args, case_id))
    print(f"\nScene & multi-condition streams ready at: {scene_dir}")

    entry_file = "explore.html" if args.engine == "blender" else "index.html"
    if args.play and (scene_dir / entry_file).is_file():
        handler = functools.partial(XMWorldRequestHandler, scene_dir=scene_dir, quiet=False)
        with ThreadingTCPServer(("127.0.0.1", args.port), handler) as httpd:
            url = f"http://127.0.0.1:{args.port}/{entry_file}"
            print(f"Interactive WASD scene live at: {url}")
            webbrowser.open(url)
            httpd.serve_forever()


if __name__ == "__main__":
    main()
