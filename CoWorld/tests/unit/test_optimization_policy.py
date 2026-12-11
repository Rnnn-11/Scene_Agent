from coworld.diagnosis import Defect, SceneDiagnosis
from coworld.optimization_policy import select


def test_policy_reprioritizes_grounded_defect_and_preserves_arm():
    def defect(category, object_id, impact):
        return Defect(
            defect_id=category,
            category=category,
            severity="major",
            scope="object",
            affected_objects=[object_id],
            affected_region="Harbour",
            evidence_refs=["score"],
            confidence=None,
            recommended_action="Improve",
            expected_impact=impact,
            detail="Observed",
        )

    diagnosis = SceneDiagnosis(
        revision="abc",
        source_sha256="tree",
        registry_sha256="registry",
        judge_sha256="score",
        views={},
        history_sha256=None,
        score=0.55,
        defects=[
            defect("appearance", "boat", 0.2),
            defect("animation", "boat", 0.1),
            defect("geometry", "absent", 0.9),
        ],
    )
    registry = [{"object_id": "boat", "editable": True}]
    decision = select(diagnosis, registry, "both", [], [])
    assert decision["mode"] == "image"
    next_ = select(diagnosis, registry, "both", [], [decision["fingerprint"]])
    assert next_["mode"] == "video"
    frozen_image_arm = select(
        diagnosis, registry, "image", [], [decision["fingerprint"]]
    )
    assert frozen_image_arm["mode"] == "code-only"
    assert frozen_image_arm["defect_id"] == "animation"
