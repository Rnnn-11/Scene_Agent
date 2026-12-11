from copy import deepcopy

import pytest
from PIL import Image

from coworld.capture import media_ref
from coworld.loop import fork, stage
from coworld.workspace import Failure, contained, read


@pytest.mark.parametrize(
    "mode,role", [("image", "target_reference"), ("video", "video_keyframe")]
)
def test_planner_editor_receive_verified_assets(
    garden, cfg, tmp_path, monkeypatch, mode, role
):
    source, base, _ = garden
    run = tmp_path / "experiment"
    fork(source, run)
    capture = run / "baseline-capture"
    folder = run / "rounds/r01/attempt-0"
    image = run / "target.png"
    Image.new("RGB", (32, 32), "blue").save(image)
    provenance = {"reference_frame": 24} if mode == "video" else {}
    refs = [
        {
            "status": "succeeded",
            "mode": mode,
            "artifacts": [media_ref(run, image, **provenance)],
        }
    ]
    calls = []

    def invoke(self, name, ws, log, payload, *, images, **kwargs):
        calls.append((payload, images))
        if payload["mode"] == "editing":
            return ""
        asset = next(a for a in payload["reference_assets"] if a["role"] == role)
        obj = next(
            o for o in payload["registry"] if o["object_id"] == asset["object_ids"][0]
        )
        return {
            "base_revision": base["revision"],
            "stop_reason": None,
            "protected_ids": [],
            "edits": [
                {
                    "object_id": obj["object_id"],
                    "intent": "appearance",
                    "expected_change": "Wood finish",
                    "evidence_ids": asset["evidence_ids"],
                    "allowed_paths": obj["edit_paths"],
                    "geometry_check": None,
                }
            ],
        }

    monkeypatch.setattr("coworld.loop.CodexAgent.invoke", invoke)
    stage(run, cfg, "live-stack", True, base, capture, refs, folder, ["appearance"])
    assert len(calls) == 2
    for payload, images in calls:
        assert image in images
        metadata = next(a for a in payload["reference_assets"] if a["role"] == role)
        assert any(a["role"] == "object_crop" for a in payload["reference_assets"])
        assert contained(run, metadata["artifact"]["path"]) == image
        assert metadata["artifact"]["sha256"] == refs[0]["artifacts"][0]["sha256"]
        assert metadata["scene_revision"] == base["revision"]
    assert read(folder / "editor-inputs.json") == calls[1][0]["reference_assets"]
    changed = deepcopy(refs)
    Image.new("RGB", (32, 32), "green").save(image)
    changed[0]["artifacts"][0] = media_ref(run, image, **provenance)
    with pytest.raises(Failure) as failure:
        stage(
            run, cfg, "live-stack", True, base, capture, changed, folder, ["appearance"]
        )
    assert failure.value.code == "stale_revision"
    assert len(calls) == 2
