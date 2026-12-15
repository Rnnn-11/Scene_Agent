"""Spool native round-zero evidence locally, keeping scores and calls in the run."""
import hashlib
from pathlib import Path
import shutil
import tempfile

from PIL import Image

from ..harness import Harness
from ..workspace import Failure, copy_source, describe, filehash, read, write


def source_id(work):
    # codeverse3d.workspace.Workspace.src_hash at 55d00d05.
    h = hashlib.sha256()
    for name in ("src", "public"):
        for path in sorted((work / name).rglob("*")):
            if path.is_file() and not {"node_modules", "__pycache__"}.intersection(path.parts):
                h.update(path.relative_to(work).as_posix().encode())
                h.update(path.read_bytes())
    return h.hexdigest()[:16]


def validate(work, pack_dir, expected):
    pack = read(pack_dir / "pack.json")
    if (pack["rubric"] != "scene" or pack["round"] != 0 or pack["src_hash"] != source_id(work)
            or describe(work) != expected or not pack["renders"]["views"]):
        raise Failure("stale_revision", "Judge pack does not match the scene")
    images = sorted(pack_dir.glob("img_*.png"))
    if not images or sorted(Path(i["path"]).name for i in pack["images"]) != [i.name for i in images]:
        raise Failure("invalid_evidence", "Judge image list mismatch")
    for image in images:
        with Image.open(image) as im:
            im.verify()
    return {p.name: filehash(p) for p in [pack_dir / "pack.json", pack_dir / "brief.md", *images]}


def prepare(work, rating, cfg, *, imported=None):
    """Never run git add on shared storage. Publish a verified packet atomically."""
    dest = work / "judge/r00"
    record = dest / "local-evidence.json"
    expected = describe(work)
    if record.is_file():
        saved = read(record)
        if saved["source"] != expected or validate(work, dest, expected) != saved["hashes"]:
            raise Failure("corrupt_artifact", str(dest))
        return saved
    if dest.exists() or (rating / "call").exists():
        raise Failure("reconcile_required", f"Existing untracked judge state at {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cw3-judge-") as tmp:
        if imported is not None:
            local = imported.resolve() / "workspace"
            obs = read(local.parent / "judge-retry.json")
            if not obs.get("ok") or obs.get("failed"):
                raise Failure("invalid_evidence", "Imported judge did not succeed")
        else:
            local = Path(tmp) / "workspace"
            copy_source(work, local)
            if describe(local) != expected:
                raise Failure("stale_revision", "Local judge copy mismatch")
            print("Rendering native judge packet:", rating, flush=True)
            rating.mkdir(exist_ok=True, parents=True)
            with tempfile.NamedTemporaryFile(dir=rating, prefix="native-", suffix=".json", delete=False) as log:
                pass
            obs = Harness(cfg["verse"], timeout=1200).run("judge", local, log=Path(log.name))["observation"]
        src = local / "judge/r00"
        if (Path(obs["numbers"]["dir"]).resolve() != src or src.is_symlink()
                or any(p.is_symlink() for p in src.rglob("*"))
                or any((src / p).exists() for p in ("score.json", "judgment.json"))):
            raise Failure("invalid_evidence", "Expected an unscored local judge packet")
        saved = dict(source=expected, hashes=validate(local, src, expected),
                     workspace=str(local), imported=imported is not None, observation=obs)
        with tempfile.TemporaryDirectory(dir=dest.parent) as staging:
            staged = Path(staging) / "r00"
            shutil.copytree(src, staged)
            if validate(work, staged, expected) != saved["hashes"]:
                raise Failure("corrupt_artifact", str(staged))
            write(staged / "local-evidence.json", saved)
            staged.rename(dest)
        return saved
