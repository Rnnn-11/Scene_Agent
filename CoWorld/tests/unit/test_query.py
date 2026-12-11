from concurrent.futures import ThreadPoolExecutor

import pytest

from coworld.ledger import Ledger
from coworld.query import template, validate_decision, request_key
from coworld.workspace import Failure, read


@pytest.mark.parametrize(
    "arm,decision",
    [("code-only", "skip"), ("image", "image"), ("video", "video"), ("both", "both")],
)
def test_modes(arm, decision, garden):
    cap = read(garden[2] / "manifest.json")
    q = template(arm, cap, "timber")
    validate_decision(q, arm, cap)
    assert q.decision == decision
    if arm != "code-only":
        with pytest.raises(Failure):
            validate_decision(q, "code-only", cap)
        with pytest.raises(Failure):
            validate_decision(q, arm, {**cap, "revision": "other"})
        req = q.requests[0]
        assert request_key(req, "image", "a", ["x"]) != request_key(
            req, "image", "b", ["x"]
        )


def test_concurrent_charge_cache_and_budget(tmp_path):
    db = Ledger(tmp_path / "ledger.sqlite")
    limits = {"image": 1, "usd": 0.3}

    def reserve(i):
        try:
            return db.reserve("key", "image", 0.3, limits)
        except Failure as e:
            return e.code

    with ThreadPoolExecutor(2) as pool:
        a, b = pool.map(reserve, range(2))
    assert {a, b} == {None, "reconcile_required"}
    db.settle("key", "succeeded", {"id": "receipt"}, 0.25)
    assert reserve(0) == {"id": "receipt"}
    with pytest.raises(Failure, match="image"):
        db.reserve("other", "image", 0.3, limits)


def test_uncertain_blocks_resubmission_and_accounts_for_reserve(tmp_path):
    db = Ledger(tmp_path / "ledger.sqlite")
    limits = {"image": 4, "usd": 0.4}
    db.reserve("key", "image", 0.3, limits)
    db.settle("key", "uncertain", {"error": "timeout"})
    for key, code in [("key", "reconcile_required"), ("different", "budget_exceeded")]:
        with pytest.raises(Failure) as caught:
            db.reserve(key, "image", 0.3, limits)
        assert caught.value.code == code


def test_agent_token_and_call_reservation(tmp_path):
    db = Ledger(tmp_path / "ledger.sqlite")
    lim = {"tokens": 100, "model_calls": 1}
    db.reserve_agent("p1", 80, lim)
    with pytest.raises(Failure):
        db.reserve_agent("p1", 80, lim)
    db.settle_agent("p1", 30, "succeeded")
    with pytest.raises(Failure):
        db.reserve_agent("p2", 10, lim)
