from coworld.loop import Loop, fork
from coworld.workspace import read


def test_full_fixture(tmp_path, garden, cfg):
    r = tmp_path / "loop"
    fork(garden[0], r)
    result = Loop(cfg).run(r, "both", "fixture")
    assert result["completed_round"] == 2 and result["status"] == "complete"
    assert read(r / "base.json")["revision"] != read(r / "head.json")["revision"]
    assert len(list(r.glob("rounds/*/*/published.json"))) == 2
    assert Loop(cfg).run(r, "both", "fixture", True) == result
