from copy import deepcopy

from coworld.region_generation import refine_region
from coworld.scene_records import artifact
from coworld.workspace import read, snapshot, write


def test_regional_candidate_is_isolated_and_neighbor_edits_become_proposals(
    tmp_path, cfg, monkeypatch
):
    parent = tmp_path / "original"
    source = parent / "source"
    for name in ("src/zones/quay.js", "src/zones/village.js", "spec.json", "plan.json"):
        p = source / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{}")
    registry = {
        "registry": [
            {"object_id": "q", "zone_id": "Quay"},
            {"object_id": "v", "zone_id": "Village"},
        ],
        "environment": {},
        "cameras": [],
    }
    head = snapshot(parent, source, "case", registry=registry)
    write(parent / "head.json", head)
    write(parent / "case.json", {"case_id": "case"})
    write(
        parent / "scene-plan.json",
        {
            "intent_sha256": "plan-input",
            "regions": [
                {
                    "id": i,
                    "zone": name,
                    "center": [0, 0, 0],
                    "extents": [1, 1, 1],
                    "editable_paths": [f"src/zones/{i}.js"],
                    "shared_resources": [],
                    "neighbors": [],
                }
                for i, name in [("quay", "Quay"), ("village", "Village")]
            ],
            "spatial_relations": [],
            "capabilities": [],
            "edit_granularity": "region",
            "assumptions": [],
            "acceptance": [
                {
                    "id": "passage",
                    "text": "passable",
                    "hard": True,
                    "intent_ids": [],
                    "method": "probe",
                },
            ],
        },
    )
    evidence = parent / "measurement.json"
    write(evidence, {"fixture": "valid staging evidence"})
    review = parent / "review.json"
    write(
        review,
        {
            "candidate_revision": head["revision"],
            "stable": True,
            "retained_candidates": [head["revision"]],
            "local_trial_questions": [],
            "findings": [
                {
                    "id": "passage",
                    "status": "pass",
                    "evidence": [artifact(parent, evidence).model_dump()],
                    "reason": "fixture",
                }
            ],
        },
    )

    def edit(_self, stage, ws, *_args, **_kwargs):
        assert stage == "scene_region"
        (ws / "src/zones/quay.js").write_text("scoped change")
        return {
            "summary": "changed quay",
            "scope_proposals": ["Adjust the village later"],
        }

    def validate(_self, _workspace, logs):
        gates = {
            name: {"status": "pass"}
            for name in (
                "build",
                "check",
                "scene-probe",
                "check-placement",
                "scene-views",
            )
        }
        for key, value in gates.items():
            write(logs / f"{key}.json", value)
        return gates

    def capture(_self, _workspace, logs, _revision):
        changed = deepcopy(registry)
        changed["registry"][1]["transform"] = [1]
        write(logs / "registry.json", changed)

    monkeypatch.setattr("coworld.region_generation.CodexAgent.invoke", edit)
    monkeypatch.setattr(
        "coworld.region_generation.ThreeSceneAdapter.validate", validate
    )
    monkeypatch.setattr("coworld.region_generation.ThreeSceneAdapter.capture", capture)
    run = tmp_path / "candidate"
    result = refine_region(run, parent, review, ["quay"], cfg, live=True)
    assert result["status"] == "rejected"
    assert result["scope_proposals"] == ["v", "Adjust the village later"]
    assert read(parent / "head.json") == head
    assert read(run / "scope.json")["protected_changes"] == ["v"]
    assert (
        refine_region(run, parent, review, ["quay"], cfg, live=True, resume=True)
        == result
    )

    pending = read(review)
    pending.update(stable=False, local_trial_questions=["passable"])
    write(review, pending)
    trial = tmp_path / "trial"
    result = refine_region(trial, parent, review, ["quay"], cfg, live=True, trial_criterion="passage")
    assert result["status"] == "rejected"
    assert read(trial / "request.json")["local_trial"]["criterion"] == "passage"
    assert read(parent / "head.json") == head
