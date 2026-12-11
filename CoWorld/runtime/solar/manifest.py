"""Verify the pinned checkpoint bytes and record their paths on the current host."""

import argparse
from pathlib import Path

from coworld.workspace import config, filehash, read, write


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--h3", type=Path, required=True)
    parser.add_argument("--loras", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--deployment-license-verified", action="store_true", required=True
    )
    args = parser.parse_args()
    pins = config("configs/upstreams.lock.yaml")["weights"]
    h3 = read("configs/minimax-h3-files.lock.json")
    if h3["revision"] != pins["h3"]["revision"]:
        raise ValueError("H3 file lock and revision lock disagree")
    manifest_files = {}
    for root, items in ((args.h3, h3["files"]), (args.loras, pins["solar"]["files"])):
        for name, expected in items.items():
            path = (root / name).resolve()
            if filehash(path) != expected:
                raise ValueError(f"Checkpoint hash differs from lock: {path}")
            manifest_files[str(path)] = expected
            print(f"Verified {name}", flush=True)
    index = (args.h3 / "modular_model_index.json").resolve()
    manifest_files[str(index)] = filehash(index)
    write(
        args.out,
        {
            "h3_revision": h3["revision"],
            "solar_revision": pins["solar"]["revision"],
            "deployment_license_verified": args.deployment_license_verified,
            "files": manifest_files,
        },
    )


if __name__ == "__main__":
    main()
