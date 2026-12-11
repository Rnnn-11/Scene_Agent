from coworld.diagnosis import SceneDiagnosis, diagnose
from coworld.workspace import write


def test_diagnosis_resolves_objects_regions_and_unknowns(tmp_path):
    registry, judge, view = [
        tmp_path / name for name in ("registry.json", "score.json", "rgb-000.png")
    ]
    write(
        registry,
        {
            "registry": [
                {"object_id": "boat-1", "node_name": "Boat", "zone_id": "Harbour"},
                {"object_id": "boat-2", "node_name": "Boat", "zone_id": "Harbour"},
            ]
        },
    )
    issues = [
        {
            "target": t,
            "kind": k,
            "severity": "major",
            "detail": "Observed defect",
            "evidence": "Overview, upper left",
        }
        for t, k in [
            ("boat-1", "material"),
            ("Harbour", "layout"),
            ("overall", "composition"),
            ("Boat", "effect"),
            ("Missing", "lighting"),
        ]
    ]
    write(
        judge,
        {
            "overall": 0.6,
            "issues": issues,
            "improvement_plan": [
                {
                    "target": "boat-1",
                    "kind": "material",
                    "instruction": "Vary paint",
                    "expected_gain": 0.04,
                }
            ],
        },
    )
    view.write_bytes(b"captured")
    snap = dict(revision="abc", tree_sha256="tree")
    result = diagnose(snap, registry, judge, [view])
    assert [(d.scope, d.affected_objects) for d in result.defects] == [
        ("object", ["boat-1"]),
        ("region", ["boat-1", "boat-2"]),
        ("global", []),
        ("unknown", []),
        ("unknown", []),
    ]
    assert result.defects[0].recommended_action == "Vary paint"
    assert result.defects[0].evidence_refs[0].endswith("#/issues/0")
    assert result.defects[3].category == "unknown"
    assert result.defects[4].confidence is None
    assert SceneDiagnosis.model_validate_json(result.model_dump_json()) == result
    view.write_bytes(b"replaced")
    assert diagnose(snap, registry, judge, [view]).views != result.views
    assert diagnose(snap, registry).defects == []
