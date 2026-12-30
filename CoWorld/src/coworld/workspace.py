import contextlib
import fcntl
import hashlib
import json
import os
import re
import shutil
import tempfile
import time
from pathlib import Path

import yaml


class Failure(Exception):
    def __init__(self, code, detail):
        self.code = code
        super().__init__(detail)


def canonical(obj):
    return json.dumps(
        obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def filehash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def config(path):
    return yaml.safe_load(Path(path).read_text())


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False).encode())
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def contained(root, ref):
    rel = Path(ref)
    if rel.is_absolute() or ".." in rel.parts or not rel.parts:
        raise Failure("invalid_path", str(ref))
    root = Path(root).resolve()
    path = root / rel
    if path.resolve() != path:
        raise Failure("invalid_path", str(ref))
    return path


def runpath(name):
    if not re.fullmatch(r"[\w-]+", name):
        raise Failure("invalid_path", name)
    return contained(Path("runs"), name)


@contextlib.contextmanager
def lock(path, *, timeout_s: float | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as stream:
        if timeout_s is None:
            fcntl.flock(stream, fcntl.LOCK_EX)
        else:
            deadline = time.monotonic() + max(0.0, float(timeout_s))
            while True:
                try:
                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            f"timed out after {timeout_s:.1f}s waiting for lock {path}"
                        )
                    time.sleep(0.05)
        yield


def materialize_internal_symlinks(ws):
    """Replace safe in-workspace file symlinks with regular copies before snapshotting."""
    ws_root = Path(ws).resolve()
    changed = []
    for root in ("src", "public"):
        base = ws_root / root
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_symlink():
                continue
            rel = path.relative_to(ws_root).as_posix()
            try:
                target = path.resolve(strict=True)
            except OSError as exc:
                raise Failure("invalid_path", rel) from exc
            if not target.is_relative_to(ws_root) or not target.is_file():
                raise Failure("invalid_path", rel)
            data = target.read_bytes()
            path.unlink()
            path.write_bytes(data)
            changed.append(rel)
    return changed


def inventory(ws):
    result = {}
    for root in ("src", "public", "spec.json", "plan.json"):
        target = ws / root
        for path in [target, *sorted(target.rglob("*"))]:
            rel = path.relative_to(ws).as_posix()
            if path.is_symlink():
                raise Failure("invalid_path", rel)
            if path.is_file():
                result[rel] = ["file", filehash(path)]
            elif path.is_dir():
                result[rel] = ["dir"]
            elif path.exists():
                raise Failure("invalid_path", rel)
    return result


def describe(ws):
    items = inventory(ws)
    tree = {k: v for k, v in items.items() if k not in ("spec.json", "plan.json")}
    return dict(
        tree_sha256=digest(canonical(tree)),
        spec_sha256=items["spec.json"][1],
        plan_sha256=items["plan.json"][1],
    )


def snapshot(run, ws, case, parent=None, registry=None):
    hashes = describe(ws)
    revision = digest(canonical([case, hashes, parent]))
    folder = run / "snapshots" / revision
    folder.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=folder.parent))
    try:
        copy_source(ws, tmp / "workspace")
        write(tmp / "registry.json", registry or [])
        with lock(folder.parent / ".snapshot.lock"):
            if not folder.exists():
                os.rename(tmp, folder)
            elif describe(folder / "workspace") != hashes:
                raise Failure("corrupt_snapshot", revision)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return dict(
        schema_version=1,
        case_id=case,
        revision=revision,
        parent_revision=parent,
        workspace_ref=str((folder / "workspace").relative_to(run)),
        registry_ref=str((folder / "registry.json").relative_to(run)),
        **hashes,
    )


def copy_source(src, dst):
    inventory(src)
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("spec.json", "plan.json", "src", "public"):
        p = src / name
        if p.is_dir():
            shutil.copytree(p, dst / name, dirs_exist_ok=True)
        elif p.is_file():
            shutil.copy2(p, dst / name)


def verified(run, snap):
    from .contracts import SceneSnapshot

    SceneSnapshot.model_validate(snap)
    ws = contained(run, snap["workspace_ref"])
    hashes = describe(ws)
    if (
        any(snap[k] != v for k, v in hashes.items())
        or digest(canonical([snap["case_id"], hashes, snap["parent_revision"]]))
        != snap["revision"]
    ):
        raise Failure("corrupt_snapshot", snap["revision"])
    return ws
