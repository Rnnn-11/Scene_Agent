from pathlib import Path

import pytest

from coworld.baseline import baseline
from coworld.workspace import config, read


@pytest.fixture
def cfg():
    return config("configs/mvp.yaml")


@pytest.fixture(scope="session")
def garden(tmp_path_factory):
    p = Path("runs/smoke")
    if not (p / "base.json").exists():
        p = tmp_path_factory.mktemp("base") / "garden"
        baseline(
            p, "scn_easy_japanese_garden", config("configs/mvp.yaml"), False, "loop"
        )
    state = read(p / "run.json")
    return (
        p,
        read(p / "base.json"),
        p / state.get("base_capture_ref", state["capture_ref"]),
    )
