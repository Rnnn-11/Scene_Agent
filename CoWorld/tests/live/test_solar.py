import os
import pytest
from coworld.adapters.solar import Solar
from coworld.workspace import Failure

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.getenv("COWORLD_LIVE") != "1", reason="live opt-in required"),
]


def test_official_clip(tmp_path, cfg):
    a = Solar(cfg)
    a.preflight()
    if cfg["budgets"]["gpu_seconds"] < a.p["timeout_s"]:
        raise Failure("budget_exceeded", "GPU reservation")
    demo = a.repo / "examples/sem-highway_synthwave"
    assert a.generate(
        demo / "structure.mp4",
        demo / "prompt.txt",
        tmp_path / "out.mp4",
        demo / "first.png",
    )["ffprobe"]
