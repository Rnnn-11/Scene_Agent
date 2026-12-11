import pytest

from coworld.reference_assets import ReferenceAsset, check_inputs
from coworld.workspace import Failure, write


def test_input_manifest_preserves_order_and_content(tmp_path):
    path = tmp_path / "refs.json"
    first = [{"artifact": {"sha256": "a"}}, {"artifact": {"sha256": "b"}}]
    write(path, first)
    check_inputs(path, first)
    with pytest.raises(Failure, match="attachments changed"):
        check_inputs(path, list(reversed(first)))


def test_reference_schema_keeps_image_provenance():
    fields = ReferenceAsset.model_json_schema()["properties"]
    assert {
        "asset_id",
        "scene_revision",
        "object_ids",
        "artifact",
        "purposes",
        "size",
    } <= set(fields)
