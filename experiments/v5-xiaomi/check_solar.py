"""Run a fresh Blender trajectory through the production Solar adapter, without Mify."""
import argparse
import os
from pathlib import Path
import sys

from launcher import smoke
from local_blender import stage_blender


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--first", type=Path, help="Optional matching appearance anchor")
    parser.add_argument("--reuse-structure", action="store_true", help="Reuse this probe's verified Blender clip")
    parser.add_argument("--blender-only", action="store_true")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo / "CoWorld/src"))
    from coworld.guidance import SingleGPUVideoAdapter, SingleGPUVideoConfig
    from coworld.v5.pipeline import _render_and_encode_structure_video

    from coworld.workspace import filehash, read

    run = args.out.resolve()
    run.mkdir(parents=True, exist_ok=True)
    print("Output", run, flush=True)
    if args.reuse_structure:
        video = run / "structure_trajectory.mp4"
        meta = read(run / "structure-video-meta.json")
        if filehash(video) != meta["sha256"]:
            raise SystemExit("Structure video changed")
    else:
        blender = Path(os.environ["BLENDER_BIN"]).absolute()
        if blender.is_relative_to("/mnt"):
            blender = stage_blender(blender, Path(f"/tmp/coworld-v5-blender-{os.getuid()}"))
        os.environ["PATH"] = str(blender.parent) + os.pathsep + os.environ["PATH"]
        backend, ws, ir = smoke("landlock", run, return_scene=True)
        video, _, meta = _render_and_encode_structure_video(
            backend=backend, ws=ws, ir=ir, out_dir=run, num_frames=158, fps=24,
        )
    print("Blender trajectory", meta, flush=True)
    if args.blender_only:
        return
    cfg = SingleGPUVideoConfig(
        gpu_lock_path=str(repo/"CoWorld/runs/.v531-gpu0.lock"),
        qwen_weights=os.environ.get("QWEN_WEIGHTS"),
        **SingleGPUVideoConfig.solar_paths(),
    )
    receipt = SingleGPUVideoAdapter(cfg).generate(
        structure_video=video, first_frame=args.first, out_dir=run/"video",
        prompt="A single moving block in a neutral studio. Preserve its silhouette and motion.",
    )
    print("PASS", receipt.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
