import pytest

from coworld.adapters.solar import Solar
from coworld.capture import video_probe
from coworld.workspace import Failure


def test_locked_video(garden, cfg):
    path = garden[2] / "structure.mp4"
    p = cfg["solar_profile"]
    assert video_probe(path, p)["width"] == 1344
    for bad in ({"width": 768}, {"frames": 157}, {"fps": 25}):
        with pytest.raises(Failure):
            video_probe(path, {**p, **bad})


def test_missing_weights(cfg, monkeypatch):
    monkeypatch.delenv("COWORLD_WEIGHT_MANIFEST", raising=False)
    with pytest.raises(Failure, match="COWORLD_WEIGHT_MANIFEST"):
        Solar(cfg).preflight()
