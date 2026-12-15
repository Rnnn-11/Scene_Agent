import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from coworld.adapters.codex import (
    CodexAgent,
    invoke_with_transient_retry,
    is_transient_codex_failure,
)
from coworld.ledger import Ledger
from coworld.workspace import Failure, read, write


def _cfg(backoff=0.0):
    return {
        "codex": {
            "model": "test-model",
            "effort": "low",
            "timeout_s": 30,
            "retry_backoff_s": backoff,
        },
        "budgets": {"model_calls": 10, "tokens": 1_000_000},
    }


def _seed_429_failure(run: Path, log: Path, key: str = "prior-429-key"):
    write(log / "pending.json", {"key": key, "status": "pending"})
    write(log / "invocation.json", {"status": "returned", "exit": 1})
    (log / "events.jsonl").write_text(
        json.dumps({"type": "turn.failed", "reason": "exceeded retry limit, last status: 429 Too Many Requests"}) + "\n"
    )
    (log / "stderr.txt").write_text("")
    ledger = Ledger(run / "ledger.sqlite")
    ledger.reserve_agent(key, 32000, _cfg()["budgets"])
    ledger.settle_agent(key, None, "uncertain")


def test_resumes_after_prior_429_preserves_ledger_and_resets_workspace(tmp_path, monkeypatch):
    run = tmp_path / "run"
    write(run / "case.json", {"case_id": "scn_test"})
    (run / ".shared-model-budget").touch()
    work = run / "completion/whole-repair-0/workspace"
    (work / "src").mkdir(parents=True)
    (work / "src/scene.js").write_text("// dirty partial edit from failed 429")
    call_dir = run / "completion/whole-repair-0/call"
    _seed_429_failure(run, call_dir)

    assert is_transient_codex_failure(call_dir)

    resets = []

    def reset_ws():
        resets.append(True)
        (work / "src/scene.js").write_text("// clean parent")

    def fake_check_output(argv, **kwargs):
        return "codex-cli 0.173.0\n"

    def fake_run(argv, *, input, text, stdout, stderr, timeout):
        assert (work / "src/scene.js").read_text() == "// clean parent"
        out_path = Path(argv[argv.index("-o") + 1])
        (work / "src/scene.js").write_text("// repaired scene")
        out_path.write_text("repaired ok")
        stdout.write(json.dumps({"type": "turn.completed", "usage": {"input_tokens": 100, "output_tokens": 50}}) + "\n")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("coworld.adapters.codex.subprocess.check_output", fake_check_output)
    monkeypatch.setattr("coworld.adapters.codex.subprocess.run", fake_run)

    agent = CodexAgent(_cfg(), True)
    res = invoke_with_transient_retry(
        agent,
        "scene_repair",
        work,
        call_dir,
        {"findings": []},
        reset_workspace=reset_ws,
        edit=True,
    )
    assert res == "repaired ok"
    assert len(resets) == 1
    assert (call_dir / "pending.json").exists()
    assert (call_dir.with_name("call-retry-1") / "receipt.json").is_file()

    # Both the failed 429 attempt and the succeeded retry remain accounted for in ledger.sqlite.
    with Ledger(run / "ledger.sqlite").transaction() as db:
        counts = dict(db.execute("SELECT status, COUNT(*) FROM agent_calls GROUP BY status"))
    assert counts == {"uncertain": 1, "succeeded": 1}

    # Re-invoking on resume must reuse call-retry-1 without resetting the edited workspace.
    resets.clear()
    res2 = invoke_with_transient_retry(
        agent,
        "scene_repair",
        work,
        call_dir,
        {"findings": []},
        reset_workspace=reset_ws,
        edit=True,
    )
    assert res2 == "repaired ok"
    assert resets == []
    assert (work / "src/scene.js").read_text() == "// repaired scene"


def test_live_429_retries_in_next_slot(tmp_path, monkeypatch):
    run = tmp_path / "run"
    write(run / "case.json", {"case_id": "scn_test"})
    work = run / "work"
    work.mkdir(parents=True)
    call_dir = run / "judge/call"
    attempts = []

    monkeypatch.setattr("coworld.adapters.codex.subprocess.check_output", lambda *a, **k: "codex-cli 0.173.0\n")

    def fake_run(argv, *, input, text, stdout, stderr, timeout):
        attempts.append(argv)
        out_path = Path(argv[argv.index("-o") + 1])
        if len(attempts) == 1:
            stdout.write(json.dumps({"type": "turn.failed", "error": {"message": "429 Too Many Requests"}}) + "\n")
            return SimpleNamespace(returncode=1)
        out_path.write_text('{"ok": true}')
        stdout.write(json.dumps({"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": 5}}) + "\n")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("coworld.adapters.codex.subprocess.run", fake_run)

    res = invoke_with_transient_retry(CodexAgent(_cfg(), True), "judge", work, call_dir, {"brief": "hi"})
    assert res == '{"ok": true}'
    assert len(attempts) == 2
    assert is_transient_codex_failure(call_dir)
    assert (call_dir.with_name("call-retry-1") / "receipt.json").is_file()


def test_non_transient_or_interrupted_call_never_retries(tmp_path):
    run = tmp_path / "run"
    write(run / "case.json", {"case_id": "scn_test"})
    work = run / "work"
    work.mkdir(parents=True)
    call_dir = run / "call"
    write(call_dir / "pending.json", {"key": "k", "status": "pending"})
    write(call_dir / "invocation.json", {"status": "running"})

    assert not is_transient_codex_failure(call_dir)
    with pytest.raises(Failure) as exc_info:
        invoke_with_transient_retry(CodexAgent(_cfg(), True), "judge", work, call_dir, {"brief": "hi"})
    assert exc_info.value.code == "reconcile_required"


def test_edit_without_reset_workspace_does_not_skip_prior_429(tmp_path):
    run = tmp_path / "run"
    write(run / "case.json", {"case_id": "scn_test"})
    work = run / "work"
    work.mkdir(parents=True)
    call_dir = run / "call"
    _seed_429_failure(run, call_dir)

    with pytest.raises(Failure) as exc_info:
        invoke_with_transient_retry(CodexAgent(_cfg(), True), "scene_repair", work, call_dir, {"findings": []}, edit=True)
    assert exc_info.value.code == "reconcile_required"
