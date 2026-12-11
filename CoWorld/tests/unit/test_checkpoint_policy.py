import pytest

from coworld.experiment_runner import experiment_summary
from coworld.global_best import eligible, summarize


def summary(*scores):
    return summarize([{"overall": score} for score in scores])


def test_repeat_and_aa_floor_before_promotion():
    config = {"repeats": 2, "min_gain": 0.02}
    assert eligible(summary(0.9), summary(0.6, 0.61), 0.03, config) == "provisional"
    assert (
        eligible(summary(0.62, 0.63), summary(0.6, 0.61), 0.03, config)
        == "below_noise_floor"
    )
    assert eligible(summary(0.65, 0.67), summary(0.6, 0.61), 0.03, config) == "promoted"
    assert summary(0.61, 0.65)["median"] == pytest.approx(0.63)
    assert summary(0.61, 0.65)["stdev"] == pytest.approx(0.0282842712)


def test_report_pairs_common_start_and_reports_interaction():
    rows = []
    for block in range(3):
        for arm, score in [
            ("code-only", 0.5),
            ("image", 0.55),
            ("video", 0.61),
            ("both", 0.7),
        ]:
            rows.append(
                {
                    "case_id": "coast",
                    "block": block,
                    "arm": arm,
                    "score": score,
                    "baseline_revision": "other"
                    if block == 2 and arm == "both"
                    else "base",
                    "score_source": "independent_live",
                    "status": "scored",
                    "wall_s": 1,
                    "scores": [{"scores": {"layout": score}}],
                }
            )
    report = experiment_summary(rows)
    assert report["contrasts"]["interaction"]["n"] == 2
    assert report["contrasts"]["interaction"]["mean"] == pytest.approx(0.04)
    assert report["contrasts"]["video_vs_A"]["n"] == 3
    assert report["arms"]["image"]["dimensions"]["layout"] == pytest.approx(0.55)
