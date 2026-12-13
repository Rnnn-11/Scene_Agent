import pytest
from PIL import Image

from coworld.temporal import PASSAGE, evidence_packet, survey
from coworld.workspace import Failure, read, write


def test_independent_canal_evidence(tmp_path):
    layout = survey({"zones": [
        {"name": "Canal", "bbox": {"center": [1, -1, 2], "extents": [14, 2, 60]}},
        {"name": "ArchedBridge", "bbox": {"center": [1, 3, -7], "extents": [16, 4, 5]}}
    ]})
    assert layout["crossing"] == -7 and layout["length"] == 60
    routes = [f"route-{i:04}.png" for i in (0, 30, 60, 90)]
    aux = ["channel.png", *(f"bank-{s}-{i}.png" for s in "ab" for i in range(4)),
           *(f"span-{int(t*60)}.png" for t in PASSAGE)]
    trace = dict(frames=routes, auxiliary=[dict(name=n) for n in aux],
                 trajectory=[dict(eye_m=[0, i / 60, 0], t_s=i / 60,
                                  swept_intersection=None, proximity=[]) for i in range(91)])
    trace["trajectory"][38]["proximity"] = [{"near_plane_uv": [1, -1]}]
    write(tmp_path / "probe.json", layout)
    write(tmp_path / "trajectory.json", trace)
    for i, name in enumerate(routes + aux):
        Image.new("RGB", (960, 540), (i, 0, 0)).save(tmp_path / name)
    data = evidence_packet(tmp_path, trace, layout)
    assert len(data["frames"]) == 9
    assert data["report"]["possible_contact_count"] == 1
    assert data["report"]["route_samples"][-1][1] == 1.5
    assert data["report"]["possible_hull_tracks"] == []
    assert "passed" not in data["report"]
    saved = read(tmp_path / "evidence.json")
    assert saved["panels"]["panel-3.png"] == aux[-4:]
    with Image.open(data["frames"][-1]) as panel:
        assert panel.getpixel((960, 540)) == (20, 0, 0)
    with pytest.raises(Failure, match="Incomplete"):
        evidence_packet(tmp_path, dict(trace, frames=routes[:2]), layout)
    with pytest.raises(Failure, match="reordered"):
        evidence_packet(tmp_path, dict(trace, auxiliary=trace["auxiliary"][1:]), layout)
    (tmp_path / "channel.png").write_bytes(b"changed")
    with pytest.raises(Failure, match="changed"):
        evidence_packet(tmp_path, trace, layout)
