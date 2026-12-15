"""Make an offline diagnostic fork of a blocked world-author generation."""
import argparse
import shutil
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

from ..generation import generate_scene
from ..scene_completion import complete_scene
from ..scene_records import artifact
from ..workspace import Failure, canonical, digest, filehash, lock, read, runpath, write
from .scheduler import Module
from .syntax import check_module


def _copy_budget_ledger(engine, fork):
    cell = engine.parent
    shared = cell / "ledger.sqlite"
    if (cell / ".shared-model-budget").is_file() and shared.is_file():
        with closing(sqlite3.connect(f"file:{shared.resolve()}?mode=ro", uri=True)) as src_db:
            with closing(sqlite3.connect(fork / "ledger.sqlite")) as dst_db:
                src_db.backup(dst_db)
                media = engine / "ledger.sqlite"
                if media.is_file():
                    with closing(sqlite3.connect(f"file:{media.resolve()}?mode=ro", uri=True)) as media_db, dst_db:
                        dst_db.executemany(
                            "INSERT OR IGNORE INTO requests VALUES (?,?,?,?,?,?,?,?)",
                            media_db.execute("SELECT * FROM requests"),
                        )
        (fork / ".shared-model-budget").touch()
    elif (engine / "ledger.sqlite").is_file():
        with closing(sqlite3.connect(f"file:{(engine / 'ledger.sqlite').resolve()}?mode=ro", uri=True)) as src_db:
            with closing(sqlite3.connect(fork / "ledger.sqlite")) as dst_db:
                src_db.backup(dst_db)


def recover(engine, target):
    engine = engine.resolve()
    target = Path(target)
    if target.exists() or target.resolve().is_relative_to(engine):
        raise Failure("run_exists", str(target))
    state = read(engine / "generation-state.json")
    if state["status"] != "blocked" or state["stage"] != "world":
        raise Failure("invalid_stage", "Expected a blocked world stage")
    if any(p.is_symlink() for p in engine.rglob("*")):
        raise Failure("unsafe_path", "Recovery requires a self-contained engine")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        fork = Path(tmp) / "engine"
        shutil.copytree(
            engine, fork, symlinks=True,
            ignore=shutil.ignore_patterns("*.sqlite*", ".generate.lock", ".completion.lock"),
        )
        _copy_budget_ledger(engine, fork)
        report = dict(scope="diagnostic_only", original=str(engine), recovered=[])
        write(fork / "diagnostic-fork.json", report)
        for job in sorted((fork / "world/tasks").glob("author-*")):
            if (job / "done.json").exists():
                continue
            request = read(job / "request.json")
            key = digest(canonical(request))
            call = job / "call"
            original = engine / call.relative_to(fork)
            receipt = read(call / "receipt.json")
            expected = digest(canonical([
                str(original), (call / "prompt.txt").read_text(),
                {**request["model"], "shell_tool": False},
                [ref["sha256"] for ref in request["images"]], Module.model_json_schema(),
            ]))
            if (request["stage"] != "world_author" or read(job / "state.json")["key"] != key
                    or receipt["key"] != expected
                    or receipt["result_sha256"] != filehash(call / "result.json")):
                raise Failure("stale_revision", job.name)
            raw = Module.model_validate(read(call / "result.json"))
            source, error = check_module(raw.source, job / "syntax-0.json")
            if error:
                raise Failure("invalid_module", error[:500])
            write(job / "result.json", Module(source=source).model_dump())
            output = artifact(fork, job / "result.json").model_dump()
            write(job / "done.json", dict(key=key, output=output))
            write(job / "state.json", dict(status="generated", key=key))
            report["recovered"].append(dict(
                task=job.name,
                original_receipt=receipt["key"],
                syntax_audit=artifact(fork, job / "syntax-0.json").model_dump(),
                output=output,
            ))
        if not report["recovered"]:
            raise Failure("missing_task", "No incomplete author task")
        write(fork / "diagnostic-fork.json", report)
        fork.rename(target)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True, type=Path)
    parser.add_argument("--run", required=True)
    parser.add_argument("--live", action="store_true", help="Resume generation and completion on the diagnostic fork")
    args = parser.parse_args()
    target = runpath(args.run)
    with lock(target.parent / f".{target.name}.world-recover.lock"):
        if target.exists():
            info = read(target / "diagnostic-fork.json")
            if info.get("original") != str(args.engine.resolve()):
                raise Failure("run_exists", str(target))
            print("Reusing existing diagnostic fork:", target, flush=True)
        else:
            print(recover(args.engine, target), flush=True)
        cfg = read(target / "generation-config.json")
        generate_scene(target, None, cfg, resume=True, live=args.live, prepare_only=not args.live)
        if args.live:
            result = complete_scene(target, cfg)
            print("Diagnostic delivery:", target / "completion/delivery.json", "score:", result.get("score"))
