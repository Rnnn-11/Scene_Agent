"""WM1 recheck is restricted to fine-detail uncertainty and leaves raw receipts immutable."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from coworld.guidance import QwenDaemonClient, run_visual_guidance
from coworld.v5 import p5_refs
from coworld.v5.pipeline import _selected_reference
from coworld.workspace import Failure, filehash, read, write


def run(
    tmp_path,
    *,
    verdict=None,
    scope="global_anchor",
    scores=(0.77, 0.42, 0.78),
    fabricated=None,
    placeholders=None,
    semantic=None,
    enable_review=True,
    relative=False,
    mode="appearance",
):
    src = tmp_path / "studio.png"
    Image.new("RGB", (896, 512), (90, 95, 100)).save(src)
    dest = tmp_path / "wide"
    dest.mkdir(exist_ok=True)
    write(dest / "image-camera-plan.json", {"camera": {"frame": 1}})
    calls = []
    reviews = []

    def audit(source, target, mode, folder):
        i = len(calls)
        calls.append(folder)
        return p5_refs.RefAudit(
            approved=False,
            craft_score=scores[i],
            missing_objects=["fine spokes on far exhibit"],
            fabricated_objects=fabricated or [],
            placeholder_remnants=placeholders or [],
            retry_hint="recover the original details",
            reason="Some details are ambiguous.",
        ).model_dump()

    def compare(stage, payload, schema, images, *, once):
        assert stage == "p5_ref_audit" and once
        assert payload["attachments"] == ["real_render", "edited_reference"]
        assert len(calls) == len(scores)
        reviews.append(images)
        return schema(
            **(
                {
                    "approved": True,
                    "only_unresolved_details": True,
                    "craft_score": 0.77,
                    "unresolved_details": ["spokes"],
                    "reason": "Intact silhouette.",
                }
                | (verdict or {})
            )
        )

    def review(source, target, audit):
        return p5_refs.review_anchor_details(
            source, target, audit, call=compare, brief={}, relative=relative
        )

    result = run_visual_guidance(
        QwenDaemonClient(mock=True),
        dest_dir=dest,
        scope=scope,
        target_id="study",
        source_image=src,
        visible_context="exhibition",
        refinement_focus="natural finish",
        reference_mode=mode,
        max_repairs=len(scores) - 1,
        p5_audit_fn=audit,
        review_anchor_fn=review if enable_review else None,
        recover_palette=relative,
        semantic_review=semantic,
    )
    return result, reviews


def test_reviewed_first_frame_replays_without_overwriting_rejected_image(tmp_path):
    rejected, _ = run(tmp_path, enable_review=False)
    assert not rejected.admitted
    raw = tmp_path / "wide-repair-2"
    raw_hash = filehash(raw / "guidance-result.json")
    selected, reviews = run(tmp_path)
    assert len(reviews) == 1 and Path(reviews[0][1]).parent == raw
    assert selected.generation_metrics["backend_executions"] == 0
    assert selected.admitted and selected.tier == "Material Only"
    assert (
        not selected.admission.geometry_authorized
        and not selected.admission.rejection_codes
    )
    assert {"geometry", "silhouette", "layout", "change_count"} <= set(
        selected.admission.forbidden_uses
    )
    assert "lighting" not in selected.admission.allowed_uses
    assert raw_hash == filehash(raw / "guidance-result.json")
    assert not read(raw / "admission.json")["admitted"]
    dest = Path(selected.bundle_dir)
    assert filehash(raw / "target.png") == filehash(dest / "target.png")
    assert read(dest / "image-camera-plan.json")["camera"] == {"frame": 1}
    assert (
        read(dest / "admission.json")
        == read(dest / "guidance-result.json")["admission"]
    )
    assert len(selected.generation_metrics["admission_attempts"]) == 3
    assert not any(
        a["admitted"] for a in selected.generation_metrics["admission_attempts"]
    )
    receipt = SimpleNamespace(
        allowed=True,
        requested_modality="image",
        outcome="reused",
        request_id="mock",
        artifact_paths=[*selected.generation_metrics["attempt_dirs"], str(dest)],
        artifact_hashes={
            str(dest / f): filehash(dest / f)
            for f in ("target.png", "guidance-result.json")
        },
    )
    assert _selected_reference(receipt)[0] == selected
    (dest / "target.png").write_bytes(b"altered")
    with pytest.raises(Failure, match="stale|invalid reference"):
        _selected_reference(receipt)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"fabricated": ["new tower"]},
        {"placeholders": ["large slabs"], "mode": "redesign"},
        {"scores": (0.64,)},
        {"scope": "hero_prototype"},
        {"scope": "region"},
        {"mode": "concept"},
        {"semantic": {"key_object_score": 0.3, "structural_hallucination": True}},
    ],
)
def test_wrong_scope_or_hard_failure_never_enters_detail_review(tmp_path, kwargs):
    result, reviews = run(tmp_path, **kwargs)
    assert not result.admitted and not reviews


@pytest.mark.parametrize(
    "verdict",
    [
        {"approved": False, "mode_arg": "redesign"},
        {"craft_score": 0.6},
        {"only_unresolved_details": False, "mode_arg": "redesign"},
        {"unresolved_details": [], "mode_arg": "redesign"},
        {"missing_objects": ["balcony"], "mode_arg": "redesign"},
        {"fabricated_objects": ["new tree"]},
        {"placeholder_remnants": ["slab"], "mode_arg": "redesign"},
    ],
)
def test_no_promotion_if_structural_loss_or_uncertain_presence(tmp_path, verdict):
    v = dict(verdict)
    mode = v.pop("mode_arg", "appearance")
    result, reviews = run(tmp_path, verdict=v, mode=mode)
    assert not result.admitted and len(reviews) == 1
    assert not (tmp_path / "wide-material").exists()


def test_appearance_mode_zero_hallucination_falls_back_to_material_only(tmp_path):
    """In appearance mode (where Qwen cannot redesign whitebox geometry), a high-craft
    zero-fabrication global anchor with distant whitebox remnants or small-prop notes
    falls back cleanly to Material Only in a separate derivative folder."""
    result, reviews = run(
        tmp_path,
        mode="appearance",
        placeholders=["distant flat quay end through arch"],
        verdict={
            "approved": False,
            "only_unresolved_details": False,
            "craft_score": 0.78,
            "missing_objects": ["small distant bicycle"],
            "fabricated_objects": [],
            "placeholder_remnants": ["distant flat quay end"],
        },
    )
    assert len(reviews) == 1
    assert result.admitted and result.tier == "Material Only"
    assert not result.admission.geometry_authorized
    assert Path(result.bundle_dir).name == "wide-material"
    assert not read(tmp_path / "wide-repair-2/admission.json")["admitted"]


def test_detail_review_cannot_upgrade_lighting_only(tmp_path, monkeypatch):
    from coworld.guidance import visual_guide

    original = visual_guide.validate_reference

    def lighting_only(*args, **kwargs):
        report, decision = original(*args, **kwargs)
        decision = decision.model_copy(
            update={"tier": "Lighting Only", "allowed_uses": ["lighting"]}
        )
        return report, decision

    monkeypatch.setattr(visual_guide, "validate_reference", lighting_only)
    result, reviews = run(tmp_path, scores=(0.99,))
    assert not result.admitted and not reviews


def test_p8_verified_inherited_placeholder_retains_material_reference(tmp_path):
    result, _ = run(
        tmp_path,
        relative=True,
        placeholders=["distant block"],
        verdict={
            "approved": False,
            "only_unresolved_details": False,
            "unresolved_details": [],
            "material_safe": True,
            "placeholder_remnants": ["distant block"],
        },
    )
    assert result.admitted and result.tier == "Material Only"
    assert not result.admission.geometry_authorized
    assert Path(result.bundle_dir).name == "wide-material"


def test_p8_redesign_with_placeholder_remnants_recovers_via_palette_anchor(tmp_path):
    """In P8 (recover_palette=True), a high-craft zero-hallucination redesign candidate
    with distant placeholder_remnants and small missing_objects must enter RelativeAnchorReview
    and fall back to _palette_anchor (global RGB curves on untouched source.png) rather than
    silently denying E3 video."""
    src = tmp_path / "studio.png"
    Image.new("RGB", (896, 512), (90, 95, 100)).save(src)
    dest = tmp_path / "wide"
    dest.mkdir(exist_ok=True)
    write(dest / "image-camera-plan.json", {"camera": {"frame": 1}})
    audit_modes = []

    def audit(source, target, mode_arg, folder):
        audit_modes.append(mode_arg)
        if mode_arg == "palette":
            return {
                **p5_refs.PaletteAudit(
                    approved=True,
                    palette_safe=True,
                    craft_score=0.79,
                    missing_objects=[],
                    fabricated_objects=[],
                    placeholder_remnants=[],
                    reason="Global palette preserved source geometry cleanly.",
                ).model_dump(),
                "source_sha256": filehash(source),
                "target_sha256": filehash(target),
            }
        return {
            **p5_refs.RefAudit(
                approved=False,
                craft_score=0.81,
                missing_objects=["cropped rowboat at lower left"],
                fabricated_objects=[],
                placeholder_remnants=["distant trees resemble straight sticks"],
                retry_hint="restore cropped boat",
                reason="Warm light reads well but cropped edge prop missing.",
            ).model_dump(),
            "source_sha256": filehash(source),
            "target_sha256": filehash(target),
        }

    def compare(stage, payload, schema, images, *, once):
        return schema(
            approved=False,
            only_unresolved_details=False,
            craft_score=0.81,
            unresolved_details=[],
            missing_objects=["cropped rowboat at lower left"],
            fabricated_objects=[],
            placeholder_remnants=["distant trees resemble straight sticks"],
            material_safe=False,
            reason="Cropped foreground boat omitted; palette only.",
        )

    def review(source, target, prev_audit):
        return p5_refs.review_anchor_details(
            source, target, prev_audit, call=compare, brief={}, relative=True
        )

    result = run_visual_guidance(
        QwenDaemonClient(mock=True),
        dest_dir=dest,
        scope="global_anchor",
        target_id="scene_global",
        source_image=src,
        visible_context="canal",
        refinement_focus="golden hour masonry",
        reference_mode="redesign",
        max_repairs=1,
        p5_audit_fn=audit,
        review_anchor_fn=review,
        recover_palette=True,
    )
    assert "palette" in audit_modes
    assert result.admitted and result.tier == "Material Only"
    assert not result.admission.geometry_authorized
    assert Path(result.bundle_dir).name == "wide-palette"
    assert result.generation_metrics.get("palette_transfer") is not None
