import json
import sqlite3
import time
from contextlib import contextmanager

from .workspace import Failure


class Ledger:
    def __init__(self, path):
        self.path = path
        with self.transaction() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS requests
            (key TEXT,attempt INTEGER,mode TEXT,status TEXT,reserved REAL,charged REAL,result TEXT,
             created REAL,PRIMARY KEY(key,attempt))""")
            db.execute(
                "CREATE TABLE IF NOT EXISTS events(revision TEXT PRIMARY KEY,payload TEXT)"
            )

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

    def reserve_agent(self, key, reserve, limits):
        with self.transaction() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS agent_calls
                (key TEXT PRIMARY KEY,status TEXT,reserved INTEGER,tokens INTEGER,started REAL)""")
            row = db.execute(
                "SELECT status FROM agent_calls WHERE key=?", (key,)
            ).fetchone()
            if row:
                raise Failure("reconcile_required", key)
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
                (key, reserve, time.time()),
            )

    def settle_agent(self, key, tokens, status):
        with self.transaction() as db:
            db.execute(
                "UPDATE agent_calls SET status=?,tokens=? WHERE key=?",
                (status, tokens, key),
            )
