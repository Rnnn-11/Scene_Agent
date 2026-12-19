import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

from .workspace import Failure, write

TOKEN_FIELDS = (
    "input_tokens",
    "cached_input_tokens",
    "output_tokens",
    "reasoning_tokens",
    "total_tokens",
)
STANDARD_ROLES = ("coworld", "native", "independent_judge")


def is_track_only(limits) -> bool:
    """Return True when budget accounting is token-only without call/token caps."""
    if not isinstance(limits, dict):
        return False
    return bool(limits.get("track_only") or limits.get("budget_mode", limits.get("mode")) == "track_only")


def _opt_int(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value >= 0:
        return value
    return None


def _single_usage(entry: dict) -> dict:
    inp = _opt_int(entry.get("input_tokens"))
    out = _opt_int(entry.get("output_tokens"))
    cached = _opt_int(entry.get("cached_input_tokens"))
    if cached is None and isinstance(entry.get("input_tokens_details"), dict):
        cached = _opt_int(entry["input_tokens_details"].get("cached_tokens"))
    reasoning = _opt_int(entry.get("reasoning_tokens", entry.get("reasoning_output_tokens")))
    if reasoning is None and isinstance(entry.get("output_tokens_details"), dict):
        reasoning = _opt_int(entry["output_tokens_details"].get("reasoning_tokens"))
    # Total tokens strictly equals input + output; cached and reasoning are subsets.
    total = (inp + out) if (inp is not None and out is not None) else None
    return {
        "input_tokens": inp,
        "cached_input_tokens": cached,
        "output_tokens": out,
        "reasoning_tokens": reasoning,
        "total_tokens": total,
    }


def normalize_usage(raw_usage) -> dict:
    """Normalize a usage dict or list of turn usage dicts; missing values stay None (never 0)."""
    empty = {k: None for k in TOKEN_FIELDS}
    if not raw_usage:
        return empty
    entries = [raw_usage] if isinstance(raw_usage, dict) else list(raw_usage)
    parsed = [_single_usage(e) for e in entries if isinstance(e, dict)]
    if not parsed:
        return empty

    def _sum_complete(key):
        vals = [p[key] for p in parsed]
        if any(v is None for v in vals):
            return None
        return sum(vals)

    def _sum_optional_subset(key):
        vals = [p[key] for p in parsed if p[key] is not None]
        return sum(vals) if vals else None

    inp = _sum_complete("input_tokens")
    out = _sum_complete("output_tokens")
    cached = _sum_optional_subset("cached_input_tokens")
    reasoning = _sum_optional_subset("reasoning_tokens")
    total = (inp + out) if (inp is not None and out is not None) else None
    return {
        "input_tokens": inp,
        "cached_input_tokens": cached,
        "output_tokens": out,
        "reasoning_tokens": reasoning,
        "total_tokens": total,
    }


def extract_codex_usage(events) -> dict:
    """Extract normalized token usage from Codex JSONL event dicts or raw JSONL lines."""
    usages = []
    for item in events:
        if isinstance(item, str):
            try:
                item = json.loads(item)
            except ValueError:
                continue
        if (
            isinstance(item, dict)
            and item.get("type") in ("turn.completed","turn.failed")
            and isinstance(item.get("usage"), dict)
        ):
            usages.append(item["usage"])
    return normalize_usage(usages)


def _export_token_value(value):
    return "unknown" if value is None else int(value)


def _summarize_rows(rows: list[dict]) -> dict:
    statuses = {"succeeded": 0, "failed": 0, "uncertain": 0, "reserved": 0}
    for row in rows:
        st = row["status"]
        statuses[st] = statuses.get(st, 0) + 1
    unknown_calls = sum(1 for row in rows if row["total_tokens"] is None)
    summary = {
        "calls": len(rows),
        "succeeded": statuses["succeeded"],
        "failed": statuses["failed"],
        "uncertain": statuses["uncertain"],
        "reserved": statuses["reserved"],
        "unknown_usage_calls": unknown_calls,
        "usage_complete": unknown_calls == 0,
    }
    for field in TOKEN_FIELDS:
        known = [row[field] for row in rows if row[field] is not None]
        if not rows:
            summary[field] = 0
        elif not known:
            summary[field] = "unknown"
        else:
            summary[field] = sum(known)
    elapsed_vals = [row["elapsed_s"] for row in rows if row["elapsed_s"] is not None]
    summary["elapsed_s"] = round(sum(elapsed_vals), 3) if elapsed_vals else 0.0
    return summary


class Ledger:
    def __init__(self, path):
        self.path = Path(path)
        with self.transaction() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS requests
            (key TEXT,attempt INTEGER,mode TEXT,status TEXT,reserved REAL,charged REAL,result TEXT,
             created REAL,PRIMARY KEY(key,attempt))""")
            db.execute(
                "CREATE TABLE IF NOT EXISTS events(revision TEXT PRIMARY KEY,payload TEXT)"
            )
            db.execute("""CREATE TABLE IF NOT EXISTS agent_calls
                (key TEXT PRIMARY KEY,status TEXT,reserved INTEGER,tokens INTEGER,started REAL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS usage_events
                (key TEXT PRIMARY KEY,role TEXT NOT NULL,stage TEXT NOT NULL,target_id TEXT,
                 model TEXT,effort TEXT,input_tokens INTEGER,cached_input_tokens INTEGER,
                 output_tokens INTEGER,reasoning_tokens INTEGER,total_tokens INTEGER,
                 elapsed_s REAL,status TEXT NOT NULL,updated_at REAL NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS reference_traces
                (trace_id TEXT PRIMARY KEY,request_id TEXT NOT NULL,design_id TEXT NOT NULL,
                 target_node_id TEXT NOT NULL,tx_id TEXT NOT NULL,status TEXT NOT NULL,
                 payload TEXT NOT NULL,updated_at REAL NOT NULL)""")

    def record_reference_trace(self, trace_id: str, payload: dict):
        with self.transaction() as db:
            db.execute(
                """INSERT OR REPLACE INTO reference_traces
                   (trace_id,request_id,design_id,target_node_id,tx_id,status,payload,updated_at)
                   VALUES (?,?,?,?,?,?,?,?)""",
                (
                    trace_id,
                    str(payload.get("request_id", "")),
                    str(payload.get("design_id", "")),
                    str(payload.get("target_node_id", "")),
                    str(payload.get("tx_id", "")),
                    str(payload.get("status", "")),
                    json.dumps(payload, sort_keys=True),
                    time.time(),
                ),
            )

    def list_reference_traces(self) -> list[dict]:
        with self.transaction() as db:
            rows = db.execute(
                "SELECT payload FROM reference_traces ORDER BY updated_at, trace_id"
            ).fetchall()
        return [json.loads(r[0]) for r in rows]

    @contextmanager
    def transaction(self):
        db = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        try:
            db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        finally:
            db.close()

    def reserve(self, key, mode, cost, limits):
        with self.transaction() as db:
            row = db.execute(
                "SELECT status,result,attempt FROM requests WHERE key=? ORDER BY attempt DESC LIMIT 1",
                (key,),
            ).fetchone()
            if row:
                if row[0] == "succeeded":
                    return json.loads(row[1])
                if row[0] in ("reserved", "uncertain"):
                    raise Failure("reconcile_required", key)
            if not is_track_only(limits):
                total, count = db.execute(
                    """SELECT COALESCE(SUM(COALESCE(charged,reserved)),0),
                  COALESCE(SUM(CASE WHEN mode=? THEN 1 ELSE 0 END),0) FROM requests""",
                    (mode,),
                ).fetchone()
                if total + cost > limits["usd"] or count >= limits[mode]:
                    raise Failure("budget_exceeded", mode)
            db.execute(
                "INSERT INTO requests VALUES (?,?,?,'reserved',?,NULL,NULL,?)",
                (key, (row[2] + 1 if row else 1), mode, cost, time.time()),
            )

    def settle(self, key, status, result, charged=None):
        with self.transaction() as db:
            cursor = db.execute(
                "UPDATE requests SET status=?,result=?,charged=? WHERE key=? AND status='reserved'",
                (status, json.dumps(result), charged, key),
            )
            if cursor.rowcount != 1:
                existing = db.execute(
                    "SELECT status,result FROM requests WHERE key=? ORDER BY attempt DESC LIMIT 1",
                    (key,),
                ).fetchone()
                if (
                    not existing
                    or existing[0] != status
                    or json.loads(existing[1]) != result
                ):
                    raise Failure("ledger_conflict", key)

    def recover(self, key, receipt, root):
        from .reference import verify_media
        from .workspace import read

        if not receipt.exists():
            return
        result = read(receipt)
        if result.get("status") != "succeeded" or not result.get("artifacts"):
            raise Failure("invalid_receipt", str(receipt))
        for ref in result["artifacts"]:
            verify_media(root, ref)
        self.settle(key, "succeeded", result, result["usage"].get("charged_usd"))

    def publish(self, snap):
        with self.transaction() as db:
            db.execute(
                "INSERT OR IGNORE INTO events VALUES (?,?)",
                (snap["revision"], json.dumps(snap)),
            )

    def reserve_agent(self, key, reserve, limits, *, metadata=None):
        now = time.time()
        with self.transaction() as db:
            row = db.execute(
                "SELECT status FROM agent_calls WHERE key=?", (key,)
            ).fetchone()
            if row:
                raise Failure("reconcile_required", key)
            if not is_track_only(limits):
                used, count = db.execute(
                    "SELECT COALESCE(SUM(COALESCE(tokens,reserved)),0),COUNT(*) FROM agent_calls"
                ).fetchone()
                if (
                    count >= limits.get("model_calls", 20)
                    or used + reserve > limits["tokens"]
                ):
                    raise Failure("budget_exceeded", "Codex call/token reserve")
            db.execute(
                "INSERT INTO agent_calls VALUES (?,'reserved',?,NULL,?)",
                (key, reserve, now),
            )
            if metadata:
                db.execute(
                    """INSERT INTO usage_events
                       (key,role,stage,target_id,model,effort,
                        input_tokens,cached_input_tokens,output_tokens,reasoning_tokens,total_tokens,
                        elapsed_s,status,updated_at)
                       VALUES (?,?,?,?,?,?,NULL,NULL,NULL,NULL,NULL,NULL,'reserved',?)
                       ON CONFLICT(key) DO UPDATE SET
                        role=excluded.role, stage=excluded.stage, target_id=excluded.target_id,
                        model=excluded.model, effort=excluded.effort,
                        status='reserved', updated_at=excluded.updated_at""",
                    (
                        key,
                        metadata.get("role", "coworld"),
                        metadata.get("stage", "unknown"),
                        metadata.get("target_id"),
                        metadata.get("model"),
                        metadata.get("effort"),
                        now,
                    ),
                )

    def settle_agent(self, key, tokens, status, *, usage=None, metadata=None, export=True):
        now = time.time()
        norm = normalize_usage(usage) if usage is not None else {k: None for k in TOKEN_FIELDS}
        # Preserve legacy single total integer only if rich breakdown was not supplied.
        if norm["total_tokens"] is None and isinstance(tokens, int) and not isinstance(tokens, bool):
            norm["total_tokens"] = tokens
        total_for_legacy = norm["total_tokens"]
        with self.transaction() as db:
            db.execute(
                "UPDATE agent_calls SET status=?,tokens=? WHERE key=?",
                (status, total_for_legacy, key),
            )
            existing = db.execute(
                "SELECT role,stage,target_id,model,effort,elapsed_s FROM usage_events WHERE key=?",
                (key,),
            ).fetchone()
            meta = metadata or {}
            role = meta.get("role") or (existing[0] if existing else "coworld")
            stage = meta.get("stage") or (existing[1] if existing else "unknown")
            target_id = meta.get("target_id") if "target_id" in meta else (existing[2] if existing else None)
            model = meta.get("model") or (existing[3] if existing else None)
            effort = meta.get("effort") or (existing[4] if existing else None)
            elapsed_s = meta.get("elapsed_s") if "elapsed_s" in meta else (existing[5] if existing else None)
            db.execute(
                """INSERT INTO usage_events
                   (key,role,stage,target_id,model,effort,
                    input_tokens,cached_input_tokens,output_tokens,reasoning_tokens,total_tokens,
                    elapsed_s,status,updated_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(key) DO UPDATE SET
                    role=excluded.role,
                    stage=excluded.stage,
                    target_id=COALESCE(excluded.target_id, usage_events.target_id),
                    model=COALESCE(excluded.model, usage_events.model),
                    effort=COALESCE(excluded.effort, usage_events.effort),
                    input_tokens=COALESCE(excluded.input_tokens,usage_events.input_tokens),
                    cached_input_tokens=COALESCE(excluded.cached_input_tokens,usage_events.cached_input_tokens),
                    output_tokens=COALESCE(excluded.output_tokens,usage_events.output_tokens),
                    reasoning_tokens=COALESCE(excluded.reasoning_tokens,usage_events.reasoning_tokens),
                    total_tokens=COALESCE(excluded.total_tokens,usage_events.total_tokens),
                    elapsed_s=COALESCE(excluded.elapsed_s, usage_events.elapsed_s),
                    status=excluded.status,
                    updated_at=excluded.updated_at""",
                (
                    key,
                    role,
                    stage,
                    target_id,
                    model,
                    effort,
                    norm["input_tokens"],
                    norm["cached_input_tokens"],
                    norm["output_tokens"],
                    norm["reasoning_tokens"],
                    norm["total_tokens"],
                    elapsed_s,
                    status,
                    now,
                ),
            )
        if export:
            self.export_usage()

    def record_usage(
        self,
        key: str,
        *,
        role: str = "coworld",
        stage: str = "unknown",
        target_id: str | None = None,
        model: str | None = None,
        effort: str | None = None,
        usage=None,
        status: str = "succeeded",
        elapsed_s: float | None = None,
        export: bool = True,
    ):
        """Idempotently record or update one model invocation across CoWorld, Native, or Independent Judge."""
        norm = normalize_usage(usage)
        now = time.time()
        with self.transaction() as db:
            db.execute(
                """INSERT INTO usage_events
                   (key,role,stage,target_id,model,effort,
                    input_tokens,cached_input_tokens,output_tokens,reasoning_tokens,total_tokens,
                    elapsed_s,status,updated_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(key) DO UPDATE SET
                    role=excluded.role,
                    stage=excluded.stage,
                    target_id=COALESCE(excluded.target_id, usage_events.target_id),
                    model=COALESCE(excluded.model, usage_events.model),
                    effort=COALESCE(excluded.effort, usage_events.effort),
                    input_tokens=COALESCE(excluded.input_tokens,usage_events.input_tokens),
                    cached_input_tokens=COALESCE(excluded.cached_input_tokens,usage_events.cached_input_tokens),
                    output_tokens=COALESCE(excluded.output_tokens,usage_events.output_tokens),
                    reasoning_tokens=COALESCE(excluded.reasoning_tokens,usage_events.reasoning_tokens),
                    total_tokens=COALESCE(excluded.total_tokens,usage_events.total_tokens),
                    elapsed_s=COALESCE(excluded.elapsed_s, usage_events.elapsed_s),
                    status=excluded.status,
                    updated_at=excluded.updated_at""",
                (
                    key,
                    role,
                    stage,
                    target_id,
                    model,
                    effort,
                    norm["input_tokens"],
                    norm["cached_input_tokens"],
                    norm["output_tokens"],
                    norm["reasoning_tokens"],
                    norm["total_tokens"],
                    elapsed_s,
                    status,
                    now,
                ),
            )
        if export:
            self.export_usage()

    def export_usage(self, out_dir: Path | None = None) -> tuple[Path, Path]:
        """Export deduplicated usage_ledger.jsonl and usage_summary.json next to ledger.sqlite."""
        dest = Path(out_dir) if out_dir is not None else self.path.parent
        dest.mkdir(parents=True, exist_ok=True)
        with self.transaction() as db:
            raw_rows = db.execute(
                """SELECT key,role,stage,target_id,model,effort,
                          input_tokens,cached_input_tokens,output_tokens,reasoning_tokens,total_tokens,
                          elapsed_s,status,updated_at
                   FROM usage_events ORDER BY rowid ASC"""
            ).fetchall()
        cols = (
            "key", "role", "stage", "target_id", "model", "effort",
            "input_tokens", "cached_input_tokens", "output_tokens", "reasoning_tokens", "total_tokens",
            "elapsed_s", "status", "updated_at",
        )
        rows = [dict(zip(cols, r)) for r in raw_rows]

        jsonl_path = dest / "usage_ledger.jsonl"
        lines = []
        for row in rows:
            record = {
                "key": row["key"],
                "role": row["role"],
                "stage": row["stage"],
                "target_id": row["target_id"],
                "model": row["model"],
                "effort": row["effort"],
                "input_tokens": _export_token_value(row["input_tokens"]),
                "cached_input_tokens": _export_token_value(row["cached_input_tokens"]),
                "output_tokens": _export_token_value(row["output_tokens"]),
                "reasoning_tokens": _export_token_value(row["reasoning_tokens"]),
                "total_tokens": _export_token_value(row["total_tokens"]),
                "elapsed_s": round(row["elapsed_s"], 3) if row["elapsed_s"] is not None else None,
                "status": row["status"],
            }
            lines.append(json.dumps(record, ensure_ascii=False))
        jsonl_path.write_text(("\n".join(lines) + "\n") if lines else "")

        roles_present = list(STANDARD_ROLES) + sorted({r["role"] for r in rows} - set(STANDARD_ROLES))
        by_role = {
            role: _summarize_rows([r for r in rows if r["role"] == role])
            for role in roles_present
        }
        stages = sorted({r["stage"] for r in rows})
        by_stage = {
            stage: _summarize_rows([r for r in rows if r["stage"] == stage])
            for stage in stages
        }
        summary = {
            "schema_version": 1,
            "billing_status": "not_obtained",
            "accounting_rules": {
                "total_tokens": "input_tokens + output_tokens",
                "subset_fields": ["cached_input_tokens", "reasoning_tokens"],
                "missing_usage_marker": "unknown",
                "deduplicated_by": "key",
            },
            "overall": _summarize_rows(rows),
            "by_role": by_role,
            "by_stage": by_stage,
        }
        summary_path = dest / "usage_summary.json"
        write(summary_path, summary)
        return jsonl_path, summary_path
