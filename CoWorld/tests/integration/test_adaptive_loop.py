from coworld.loop import Loop, fork
from coworld.workspace import read


def test_adaptive_loop_records_diagnosis_decisions_outcome_and_resume(
    garden, cfg, tmp_path
):
    source, _, _ = garden
    run = tmp_path / "adaptive"
    fork(source, run)
    result = Loop({**cfg, "adaptive": True}).run(run, "code-only", "fixture")
    assert result["status"] == "complete"
    assert result["completed_round"] == 2
    first = run / "rounds/r01"
    second = run / "rounds/r02"
    for folder in (first, second):
        decision = read(folder / "policy.json")
        assert decision["mode"] == "code-only"
        assert read(folder / "diagnosis.json")["revision"] == decision["revision"]
        outcome = read(folder / "policy-outcome.json")
        assert outcome["status"] in ("accept", "reject")
        assert outcome["selection"] == decision
    assert read(first / "next-decision.json") == read(second / "policy.json")
    assert (
        Loop({**cfg, "adaptive": True}).run(run, "code-only", "fixture", resume=True)
        == result
    )
