import json
import sqlite3

from .contracts import RunManifest
from .workspace import read, write, config


def summarize(run, cfg):
    if not (run / "run.json").exists() or not (run / "head.json").exists():
        return
    state = read(run / "run.json")
    base = read(run / "base.json")
    head = read(run / "head.json")
    image = video = reserved = known = unknown = 0
    db = run / "ledger.sqlite"
    if db.exists():
        with sqlite3.connect(db) as con:
            rows = con.execute(
                "SELECT mode,status,reserved,charged FROM requests"
            ).fetchall()
            for mode, status, res, charge in rows:
                image += mode == "image"
                video += mode == "video"
                reserved += res
                known += charge or 0
                unknown += charge is None and bool(res)
    tokens = 0
    for path in run.rglob("events.jsonl"):
        if not any(p.name in ("workspace", "snapshots") for p in path.parents):
            for line in path.read_text().splitlines():
                e = json.loads(line)
                if e.get("type") == "turn.completed":
                    usage = e.get("usage", {})
                    tokens += usage.get("input_tokens", 0) + usage.get(
                        "output_tokens", 0
                    )
    result = RunManifest(
        run_id=run.name,
        case_id=head["case_id"],
        base_revision=base["revision"],
        current_revision=head["revision"],
        status=state["status"],
        stop_reason=state.get("stop_reason"),
        arm=state.get("arm"),
        backend=state.get("backend", state.get("generator", "unknown")),
        resources={
            "codex_profile": cfg["codex"],
            "preflight": "preflight.json",
            "head_tree_sha256": head["tree_sha256"],
        },
        locks={
            "upstreams": config("configs/upstreams.lock.yaml"),
            "case_sha256": read(run / "case.json")["content_sha256"],
            "plan_sha256": head["plan_sha256"],
            "spec_sha256": head["spec_sha256"],
        },
        seed_block=state.get("seed_block", 0),
        limits=cfg["budgets"],
        expenses={
            "known_usd": known,
            "reserved_usd": reserved,
            "unknown_charges": unknown,
            "image_attempts": image,
            "video_attempts": video,
            "observed_codex_tokens": tokens,
            "wall_s": state.get("elapsed_s"),
        },
    )
    write(run / "manifest.json", result.model_dump())
    return result
