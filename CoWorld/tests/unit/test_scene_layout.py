from types import SimpleNamespace

import pytest
from PIL import Image

from coworld.scene_layout import _draw, _guide_video, propose_layouts
from coworld.scene_records import LayoutProposal
from coworld.workspace import Failure, read


def test_schematic_precedes_native_scene_and_keeps_relations_unverified(tmp_path):
    plan = SimpleNamespace(
        regions=[
            SimpleNamespace(center=[1, 2, 3], extents=[10, 5, 8], id="a", zone="Quay")
        ],
        spatial_relations=["quay connects to stairway"],
    )
    (tmp_path / "scene-plan.json").write_text("{}")
    paths, images = propose_layouts(
        tmp_path,
        plan,
        "a canal quay",
        {
            "layout_proposals": [],
            "budgets": {"gpu_seconds": 0},
        },
    )
    assert images == [tmp_path / "layout-proposals/plan-view.png"]
    generated = LayoutProposal.model_validate(read(paths[0]))
    assert generated.source_snapshot is None
    assert generated.unverified_relations == plan.spatial_relations
    assert not (tmp_path / "head.json").exists()
    preview = tmp_path / generated.artifacts[0].path
    with Image.open(preview) as img:
        assert img.size == (832, 480)
    preview.write_bytes(b"changed")
    with pytest.raises(Failure) as error:
        propose_layouts(
            tmp_path,
            plan,
            "a canal quay",
            {
                "layout_proposals": [],
                "budgets": {"gpu_seconds": 0},
            },
        )
    assert error.value.code == "corrupt_artifact"


def test_static_guide_has_native_video_dimensions(tmp_path):
    plan = SimpleNamespace(
        regions=[
            SimpleNamespace(center=[0, 0, 0], extents=[1, 1, 1], id="a", zone="Quay")
        ],
    )
    still, guide = tmp_path / "guide.png", tmp_path / "guide.mp4"
    _draw(plan, 64, 48).save(still)
    _guide_video(still, guide, {"frames": 5, "fps": 16, "width": 64, "height": 48})
    assert guide.is_file()
