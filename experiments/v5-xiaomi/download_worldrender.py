"""Download only the two WorldRender adapters. Pass an optional destination directory."""
import hashlib
import os
from pathlib import Path
import sys

FILES = [
    ("dmad", "ZhengmingYu/DMAD", "17c0d9cf1f271105d0a9b91551ebef44d5837a8a",
     "minimax_h3/dmad_minimax_h3_4step_lora_critic.safetensors", 1383674304,
     "61d0865d6bf426e328caeab6610a28a677c68e9f2f04c607657c6451e38b5980"),
    ("worldrender", "TencentARC/WorldRender", "51018f766ac07192fcc93ae057c4441e8c6383f6",
     "worldrender-h3-ref2va-proxy-control-lora.safetensors", 4150865584,
     "5c9b5cbfe8a8ca22c94279dc0b8d3a33ddce21f85d7318523ceb7e52abd34557"),
]

def verify(path, size, digest):
    if path.stat().st_size != size:
        raise SystemExit(f"Unexpected size: {path}")
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            sha.update(block)
    if sha.hexdigest() != digest:
        raise SystemExit(f"SHA256 mismatch: {path}")
    print("Verified", path, flush=True)

def main(root):
    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    from huggingface_hub import hf_hub_download
    for folder, repo, revision, name, size, digest in FILES:
        dest = root / folder / name
        if not dest.exists():
            print("Downloading", repo, name, flush=True)
            try:
                path = hf_hub_download(repo, name, revision=revision,
                    local_dir=root / ".incoming" / folder, token=folder == "worldrender")
            except Exception as exc:
                raise SystemExit(f"{repo}: {type(exc).__name__}. Check network, HF login and model access.") from None
            verify(Path(path), size, digest)
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.replace(path, dest)
            print("Installed", dest)
        else:
            verify(dest, size, digest)

if __name__ == "__main__":
    default = Path(os.getenv("VLM", "/mnt/vlm-ks3/chenkaijin")) / "ckpt" / "WorldRender"
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else default)
