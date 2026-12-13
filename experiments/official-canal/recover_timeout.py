"""Fork a blocked first build for diagnostic recovery outside the frozen comparison."""

import argparse
import shutil
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

from coworld.generation import generate_scene
from coworld.scene_completion import complete_scene
from coworld.workspace import Failure, describe, filehash, lock, read, runpath, write


def fork_timeout(pair, rescue, target):
    cell = pair / "group-01/coworld"
    engine = cell / "engine"
    state = read(engine / "generation-state.json")
    log = engine / "calls/build-0"
    invocation = read(log / "invocation.json")
    if (state["status"] != "blocked" or state["stage"] != "build-0"
            or state["completed"] != ["intent", "plan", "prebuild-layout"]
            or invocation["status"] != "uncertain" or invocation.get("error_type") != "TimeoutExpired"
            or not (log / "pending.json").is_file() or (log / "receipt.json").exists()):
        raise Failure("invalid_recovery", "Expected a blocked first build with a recorded timeout")

    source = engine / "candidates/c000/workspace"
    hashes = read(rescue / "source.json")
    if describe(source) != hashes or describe(rescue / "workspace") != hashes:
        raise Failure("stale_revision", "The inspected source and first build differ")
    cfg = read(engine / "generation-config.json")
    if cfg != read(pair / "frozen.json")["configuration"]:
        raise Failure("stale_revision", "Generation configuration changed")
    origin = dict(scope="diagnostic_recovery", original_run=pair.name, source=hashes,
                  protocol_sha256=filehash(pair / "frozen.json"),
                  invocation_sha256=filehash(log / "invocation.json"))
    if target.exists():
        if read(target / "recovery.json") != origin:
            raise Failure("run_exists", str(target))
        return cfg

    # Keep the original pending call and charge reservation. A new repair uses a new key.
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        fork = Path(tmp) / "engine"
        shutil.copytree(engine, fork, symlinks=True,
                        ignore=shutil.ignore_patterns("*.sqlite*", ".generate.lock"))
        if any(p.is_symlink() for p in fork.rglob("*")):
            raise Failure("invalid_path", "Unexpected symlink in recovery inputs")
        if describe(fork / "candidates/c000/workspace") != hashes:
            raise Failure("stale_revision", "Source changed during recovery")
        with closing(sqlite3.connect(f"file:{cell.resolve()}/ledger.sqlite?mode=ro", uri=True)) as source_db:
            with closing(sqlite3.connect(fork / "ledger.sqlite")) as budget:
                source_db.backup(budget)
                key = read(log / "pending.json")["key"]
                row = budget.execute("SELECT status FROM agent_calls WHERE key=?", (key,)).fetchone()
                if row != ("uncertain",):
                    raise Failure("reconcile_required", "Missing uncertain build reservation")
                media = engine / "ledger.sqlite"
                if media.is_file():
                    with closing(sqlite3.connect(media.resolve().as_uri() + "?mode=ro", uri=True)) as records, budget:
                        budget.executemany("INSERT INTO requests VALUES (?,?,?,?,?,?,?,?)",
                                           records.execute("SELECT * FROM requests"))
        (fork / ".shared-model-budget").touch()
        write(fork / "recovery.json", origin)
        fork.rename(target)
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-run", required=True)
    parser.add_argument("--rescue", required=True, help="Inspected rescue folder name under runs/")
    parser.add_argument("--run", required=True, help="Separate diagnostic run name")
    parser.add_argument("--live", action="store_true", help="Allow budgeted repair and review calls")
    args = parser.parse_args()
    pair, rescue, target = map(runpath, (args.from_run, args.rescue, args.run))
    with lock(target.parent / f".{target.name}.recovery.lock"):
        cfg = fork_timeout(pair, rescue, target)
        print(f"Diagnostic recovery: {target}", flush=True)
        generate_scene(target, None, cfg, resume=True, live=args.live, prepare_only=not args.live)
        if args.live:
            result = complete_scene(target, cfg)
            print("Diagnostic delivery:", target / "completion/delivery.json", "score:", result["score"])


if __name__ == "__main__":
    main()
