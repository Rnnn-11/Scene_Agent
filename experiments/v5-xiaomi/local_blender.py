"""Stage a portable Blender installation once, away from the shared filesystem."""

import fcntl
import hashlib
import os
import re
import shutil
import stat
import tempfile
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def _copy_bundle(source, entries, dest):
    # Limit outstanding reads. JuiceFS is particularly slow for serial small-file opens.
    files = deque(entries)
    pending = deque()
    copied = 0
    began = last = time.monotonic()
    with ThreadPoolExecutor(max_workers=8) as pool:
        while files or pending:
            while files and len(pending) < 16:
                path = files.popleft()
                target = dest / path.relative_to(source)
                if path.is_symlink():
                    linked = path.resolve(strict=True).relative_to(source)
                    target.symlink_to(os.path.relpath(dest / linked, target.parent))
                elif path.is_dir():
                    target.mkdir()
                    files.extend(p for p in path.iterdir() if p.name != '__pycache__')
                elif path.is_file():
                    pending.append(pool.submit(shutil.copy, path, target))
                else:
                    raise RuntimeError(f'Unexpected file in Blender bundle: {path}')
            if pending:
                pending.popleft().result()
                copied += 1
            now = time.monotonic()
            if now - last >= 10:
                print(f'Blender cache: {copied} files copied in {now - began:.0f}s', flush=True)
                last = now
    print(f'Blender cache ready: {copied} files in {time.monotonic() - began:.1f}s', flush=True)


def stage_blender(binary, cache):
    """Cache only the executable, libraries and versioned resource directories."""
    binary = Path(binary).resolve(strict=True)
    source = binary.parent
    versions = sorted(
        p for p in source.iterdir() if re.fullmatch(r'\d+\.\d+', p.name) and p.is_dir()
    )
    if not versions:
        raise RuntimeError(f'Expected a portable Blender distribution under {source}')
    entries = [binary, *versions]
    if (source / 'lib').is_dir():
        entries.append(source / 'lib')
    cache.mkdir(mode=0o700, exist_ok=True)
    info = cache.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise RuntimeError(f'Unsafe Blender cache directory: {cache}')
    identity = [(str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in entries]
    name = hashlib.sha256(repr(identity).encode()).hexdigest()[:24]
    target = cache / name
    with (cache / '.lock').open('a+') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        if not target.exists():
            print(f'Staging Blender from {source} to {target}', flush=True)
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                stage = Path(tmp) / 'runtime'
                stage.mkdir()
                _copy_bundle(source, entries, stage)
                stage.rename(target)
        executable = target / 'blender'
        if not executable.is_file() or not os.access(executable, os.X_OK):
            raise RuntimeError(f'Cannot execute cached Blender: {executable}')
        return executable
