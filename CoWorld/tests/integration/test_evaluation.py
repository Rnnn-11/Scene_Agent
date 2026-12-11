import json

from coworld.evaluate import cells, report
from coworld.workspace import config


def test_frozen_matrix_and_missing(tmp_path):
    exp = config("configs/experiment.yaml")
    assert [len(list(cells(exp, s))) for s in ("offline", "pilot", "extended")] == [
        4,
        4,
        24,
    ]
    dest = tmp_path / "evaluation"
    dest.mkdir()
    rows = [
        dict(
            stage="pilot",
            case_id=c,
            block=b,
            arm=a,
            status="blocked_live",
            score=None,
            wall_s=0,
            usd=0,
            reason="absent",
        )
        for c, b, a in cells(exp, "pilot")
    ]
    (dest / "cells.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert (
        report(tmp_path)["scored"] == 0 and "缺失" in (dest / "report.md").read_text()
    )
