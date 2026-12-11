import pytest
from coworld.contracts import ValidationReport
from coworld.ledger import Ledger
from coworld.loop import publish
from coworld.workspace import Failure, copy_source, snapshot, verified, write


def test_reconcile_published_head(tmp_path, garden):
    r, base, c = garden
    a = snapshot(tmp_path, verified(r, base), base["case_id"])
    w = tmp_path / "candidate"
    copy_source(verified(r, base), w)
    (w / "src/bridge.js").write_text((w / "src/bridge.js").read_text() + "\n")
    b = snapshot(tmp_path, w, a["case_id"], a["revision"])
    v = ValidationReport(
        base_revision=a["revision"],
        candidate_revision=b["revision"],
        verdict="accept",
        findings=[],
        diff_ref="d",
        gate_ref="g",
        render_refs=[],
        measurements={},
        score_ref=None,
    )
    ledger = Ledger(tmp_path / "ledger.sqlite")
    write(tmp_path / "head.json", b)
    publish(tmp_path, a, b, v, ledger)
    publish(tmp_path, a, b, v, ledger)
    with ledger.transaction() as db:
        assert db.execute("select count(*) from events").fetchone() == (1,)
    write(tmp_path / "head.json", dict(a, revision="later"))
    with pytest.raises(Failure):
        publish(tmp_path, a, b, v, ledger)


def test_recover_completed_media_before_settlement(tmp_path):
    from coworld.workspace import write
    from coworld.capture import media_ref

    db = Ledger(tmp_path / "ledger.sqlite")
    key = "one"
    limits = {"image": 1, "usd": 1.0}
    assert db.reserve(key, "image", 0.5, limits) is None
    media = tmp_path / "frame.png"
    media.write_bytes(b"recovery fixture")
    receipt = tmp_path / "result.json"
    result = {
        "status": "succeeded",
        "artifacts": [media_ref(tmp_path, media)],
        "usage": {"charged_usd": 0.3},
    }
    write(receipt, result)
    db.recover(key, receipt, tmp_path)
    assert db.reserve(key, "image", 0.5, limits) == result
    media.write_bytes(b"tampered")
    with pytest.raises(Failure):
        db.recover(key, receipt, tmp_path)
