import os
import pytest

from coworld.loop import fork
from coworld.query import template
from coworld.reference import generate
from coworld.workspace import read, runpath

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.getenv("COWORLD_LIVE") != "1", reason="live opt-in required"),
]


def test_image(tmp_path, cfg):
    run = tmp_path / "image"
    fork(runpath("coastal-base"), run)
    cap = run / "baseline-capture"
    dec = template(
        "image",
        read(cap / "manifest.json"),
        "Preserve this view and refine the cottage timber.",
    )
    result = generate(run, dec, "image", cap, run / "refs", cfg, "image-api", True)
    assert result["status"] == "succeeded", result
