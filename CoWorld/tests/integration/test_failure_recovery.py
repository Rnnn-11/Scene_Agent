import pytest

from coworld.loop import Loop, fork
from coworld.workspace import read, verified
from coworld.ledger import Ledger


def test_head_published_before_event(tmp_path, garden, cfg, monkeypatch):
    r = tmp_path / "crash"
    fork(garden[0], r)
    base = read(r / "base.json")
    old = Ledger.publish

    def interrupted(self, s):
        if s["parent_revision"]:
            raise RuntimeError("injected interruption after head replacement")
        return old(self, s)

    with monkeypatch.context() as local:
        local.setattr(Ledger, "publish", interrupted)
        with pytest.raises(RuntimeError, match="injected interruption"):
            Loop({**cfg, "rounds": 1}).run(r, "both", "fixture")
    head = read(r / "head.json")
    assert head["parent_revision"] == base["revision"]
    verified(r, head)
    done = Loop({**cfg, "rounds": 1}).run(r, "both", "fixture", resume=True)
    assert done["revision"] == head["revision"]
    with Ledger(r / "ledger.sqlite").transaction() as db:
        assert db.execute("select count(*) from requests").fetchone() == (2,)
        assert db.execute("select count(*) from events").fetchone() == (2,)
