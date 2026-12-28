"""Offline and real-Blender scene-independent tests for CoWorld V5 P5."""

import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image
from pydantic import ValidationError

from coworld.backends import BlenderNativeBackend
from coworld.backends.base import build_inspection_cameras, CameraSpec, CaptureBundle
from coworld.guidance import (
    QwenDaemonClient,
    ReferenceReceipt,
    run_visual_guidance,
)
from coworld.optimization.hero_refine import BlindABVerdict, transact
from coworld.scene_records import ScenePlan
from coworld.v5 import V5Config, V5Drivers, p4_compare, p5_art, p5_overview, p5_refine, p5_refs, p5_scene, run_v5
from coworld.v5.agent_decisions import LookdevAdjustment
from coworld.v5.p4_judge import Comparison, aggregate, reasons_for, weights
from coworld.v5.p4_review import EditReview
from coworld.v5.p4_views import regression
from coworld.v5.pipeline import _resolve_paired_limits
from coworld.v5.requirements import Inventory
from coworld.workspace import Failure, filehash, read, write
from coworld.world.ir import ParametricStyle, Prototype, RecursiveNode, WorldIR
from coworld.world.lookdev import LookdevSnapshot, lookdev_from_intent
from coworld.world.style import StyleBible


def _scene():
    plan = ScenePlan(
        intent_sha256="test",
        capabilities=[],
        assumptions=[],
        spatial_relations=[],
        edit_granularity="object",
        regions=[
            {
                "id": "east",
                "zone": "Studio",
                "center": [0.0, 2.0, 0.0],
                "extents": [16.0, 8.0, 14.0],
                "editable_paths": [],
                "shared_resources": [],
                "neighbors": [],
            }
        ],
        acceptance=[
            {
                "id": "open",
                "text": "reopen",
                "intent_ids": [],
                "method": "native_reopen",
                "hard": True,
            }
        ],
    )
    proto = Prototype(
        id="block",
        authoring_mode="parametric",
        category="prop",
        brief="Display plinth",
        checks=["surface"],
        parametric=ParametricStyle(archetype="prop_solid"),
    )
    nodes = [
        RecursiveNode(
            id=nid,
            parent="east",
            region="east",
            depth=1,
            layer="core",
            accessible=False,
            authoring_mode="parametric",
            prototype_id="block",
            base=[x, 0.0, 0.0],
            size=[1.0, 1.0, 1.0],
            brief="Plinth",
            checks=["grounded"],
        )
        for x, nid in ((-2.5, "left"), (2.5, "right"))
    ]
    return WorldIR(style="studio", prototypes=[proto], nodes=nodes), plan


def _style():
    return StyleBible(
        architecture_language="studio",
        geometry_vocabulary=["boxes"],
        material_palette=["wood"],
        color_palette=["#997755"],
        lighting="daylight",
        weather="clear",
        detail_density="high",
        age_and_weathering="light",
        vegetation="none",
        forbidden_features=[],
    )


def test_p5_opt_in_and_fingerprint_isolation():
    p4_d = V5Config(arm="E3", p4="D")
    assert "p5" not in p4_d.model_dump()
    p5 = V5Config(arm="E3", p5=True)
    assert p5.p5 and p5.p4 == "D" and p5.p3 and p5.active_views and p5.graded_ab
    assert _resolve_paired_limits(p5).limits_hash() == _resolve_paired_limits(p4_d).limits_hash()
    assert _resolve_paired_limits(p5).max_repair_rounds == _resolve_paired_limits(p4_d).max_repair_rounds
    with pytest.raises(ValidationError):
        V5Config(arm="Q1", p5=True)
    with pytest.raises(ValidationError):
        V5Config(arm="E3", p4="B", p5=True)


def test_p5_art_priorities_representative_and_batches(tmp_path):
    ir, plan = _scene()
    img_a = tmp_path / "a.png"
    img_b = tmp_path / "b.png"
    Image.new("RGB", (100, 100), (120, 120, 120)).save(img_a)
    Image.new("RGB", (100, 100), (130, 120, 110)).save(img_b)
    cap = SimpleNamespace(
        cameras=[
            SimpleNamespace(name="v0", track=0, model_dump=lambda: {"name": "v0", "track": 0}),
            SimpleNamespace(name="v1", track=None, model_dump=lambda: {"name": "v1", "track": None}),
        ],
        rgb_paths={"v0": str(img_a), "v1": str(img_b)},
        coverage={
            "left": {"per_view": {"v0": 2500, "v1": 400}},
            "right": {"per_view": {"v0": 300, "v1": 200}},
        },
    )
    inv = Inventory(
        requirements=[
            {
                "index": 0,
                "rules": [
                    {
                        "subject": "plinths",
                        "minimum": 2,
                        "instances": [{"subject_id": "left"}, {"subject_id": "right"}],
                    }
                ],
            }
        ]
    )
    fams = p5_art.priorities(ir, cap, inv)
    assert fams["block"]["grade"] == "S" and fams["block"]["best"] == "left"
    qm = SimpleNamespace(
        entries={
            "block": SimpleNamespace(
                instance_evidence={
                    "left": {"verified_views": 2, "assessment": {"issues": []}},
                    "right": {"verified_views": 1, "assessment": {"issues": ["chipped edge"]}},
                }
            )
        }
    )
    assert p5_art.representative(ir, "block", fams, qm) == "right"

    def bad_call(stage, payload, schema, images, check=None):
        bad = schema(
            assessment="checked",
            treatments=[
                p5_art.Treatment(
                    prototype="block",
                    instance="right",
                    view="missing_view",
                    grade="S",
                    defect="boxy",
                    design="add trim",
                    placeholder=True,
                )
            ],
        )
        return check(bad) if check else bad

    with pytest.raises(Failure, match="cite a visible subject and view"):
        p5_art.review(ir, plan, cap, inv, {}, None, bad_call, tmp_path / "dir", "pre_anchor", None, set(), LookdevSnapshot())

    def good_call(stage, payload, schema, images, check=None):
        good = schema(
            assessment="block needs bevels",
            treatments=[
                p5_art.Treatment(
                    prototype="block",
                    instance="left",
                    view="v0",
                    grade="S",
                    defect="placeholder prism",
                    design="carved stone plinth with recessed panel",
                    placeholder=True,
                )
            ],
        )
        return check(good) if check else good

    out = p5_art.review(ir, plan, cap, inv, {}, None, good_call, tmp_path / "dir2", "pre_anchor", None, set(), LookdevSnapshot())
    batches = p5_art.batches(p5_art.Direction.model_validate(out["direction"]), out["families"])
    assert len(batches) == 1 and batches[0][0].prototype == "block"


def test_p5_scene_layout_protections():
    ir, plan = _scene()
    inv = Inventory(
        requirements=[
            {
                "index": 0,
                "rules": [
                    {
                        "subject": "plinths",
                        "minimum": 2,
                        "instances": [{"subject_id": "left"}, {"subject_id": "right"}],
                    }
                ],
            }
        ]
    )
    # Removing an original / non-optional node is strictly rejected.
    with pytest.raises(Failure, match="protected deletion"):
        p5_scene.layout_candidate(ir, plan, p5_scene.Layout(remove=["left"], reason="drop"), inv, set())

    # Adding optional dressing succeeds and emits a new hero_code prototype.
    add_layout = p5_scene.Layout(
        add=[
            p5_scene.Dressing(
                id="lamp_opt",
                family="lamp_proto",
                category="lamp",
                region="east",
                support="terrain",
                base=[0.0, 0.0, 2.5],
                size=[0.4, 0.8, 0.4],
                brief="Small studio floor lamp",
            )
        ],
        reason="add subtle accent lamp",
    )
    trial, touched, sources = p5_scene.layout_candidate(ir, plan, add_layout, inv, set())
    assert "lamp_opt" in touched and sources == {"lamp_proto": None}
    assert any(n.id == "lamp_opt" for n in trial.nodes)

    # Removing the newly added optional node succeeds ONLY when listed in `optional`.
    rem_trial, rem_touched, _ = p5_scene.layout_candidate(
        trial, plan, p5_scene.Layout(remove=["lamp_opt"], reason="remove optional"), inv, {"lamp_opt"}
    )
    assert "lamp_opt" in rem_touched and not any(n.id == "lamp_opt" for n in rem_trial.nodes)

    # Splitting a proper subset of a shared family creates a dedicated hero_code prototype seeded from parent.
    split_layout = p5_scene.Layout(
        split=[p5_scene.Split(family="block_right", instances=["right"], design="Unique right plinth")],
        reason="differentiate right plinth",
    )
    strial, stouched, ssources = p5_scene.layout_candidate(ir, plan, split_layout, inv, set())
    assert stouched == {"right"} and ssources == {"block_right": "block"}
    assert next(n for n in strial.nodes if n.id == "right").prototype_id == "block_right"


def test_p5_refs_mode_audit_guards_and_first_frame(tmp_path):
    assert p5_refs.choose_reference_mode(scope="hero_prototype", target_id="block", placeholder_targets={"block"}) == "redesign"
    assert p5_refs.choose_reference_mode(scope="hero_prototype", target_id="block", placeholder_targets=set()) == "appearance"
    assert p5_refs.choose_reference_mode(scope="global_anchor", target_id="scene_global", placeholder_targets=set()) == "appearance"

    allowed, forbidden = p5_refs.spatial_permission_guards(
        allowed_uses=["material_detail", "geometry_layout", "spatial_placement"],
        forbidden_uses=[],
        geometric_verified=False,
    )
    assert allowed == ["material_detail"]
    assert set(p5_refs.SPATIAL_LOCK_FORBIDDEN) <= set(forbidden)

    src = tmp_path / "src.png"
    Image.new("RGB", (64, 64), (90, 95, 100)).save(src)
    daemon = QwenDaemonClient(mock=True)
    audit_calls = []

    def audit_fn(source_path, edited_path, ref_mode, attempt_dir):
        idx = len(audit_calls)
        audit_calls.append((source_path, edited_path, ref_mode))
        if idx == 0:
            return p5_refs.RefAudit(
                approved=False,
                craft_score=0.35,
                missing_objects=["carved trim"],
                placeholder_remnants=["flat block"],
                retry_hint="render carved stone flutes instead of a plain box",
                reason="placeholder geometry remains",
            ).model_dump()
        return p5_refs.RefAudit(
            approved=True,
            craft_score=0.88,
            reason="clean material and craft detail",
        ).model_dump()

    res = run_visual_guidance(
        daemon,
        dest_dir=tmp_path / "guide",
        scope="hero_prototype",
        target_id="block",
        source_image=str(src),
        source_mask=None,
        style_bible=_style(),
        style_fallback="studio",
        visible_context="plinth in studio",
        refinement_focus="carved stone plinth",
        max_repairs=2,
        reference_mode="redesign",
        p5_audit_fn=audit_fn,
    )
    assert res.admitted and len(audit_calls) == 2
    assert res.generation_metrics["reference_mode"] == "redesign"
    assert len(res.generation_metrics["admission_attempts"]) == 2
    assert res.generation_metrics["admission_attempts"][0]["p5_audit"]["approved"] is False
    assert res.generation_metrics["admission_attempts"][1]["p5_audit"]["approved"] is True

    # In appearance mode, if all retries fail only p5_ref_audit on minor fidelity while
    # RGB validation passed, craft_score >= 0.65, and fabricated_objects is empty,
    # downgrade honestly to Material Only instead of discarding the anchor.
    def strict_appearance_audit(source_path, edited_path, ref_mode, attempt_dir):
        return p5_refs.RefAudit(
            approved=False,
            craft_score=0.78,
            missing_objects=["distant small bicycle"],
            fabricated_objects=[],
            retry_hint="restore distant bicycle",
            reason="minor small-prop loss in wide shot",
        ).model_dump()

    res_mat = run_visual_guidance(
        daemon,
        dest_dir=tmp_path / "guide-app",
        scope="global_anchor",
        target_id="scene_global",
        source_image=str(src),
        source_mask=None,
        style_bible=_style(),
        style_fallback="studio",
        visible_context="canal town",
        refinement_focus="golden hour canal",
        max_repairs=1,
        reference_mode="appearance",
        p5_audit_fn=strict_appearance_audit,
        review_anchor_fn=lambda source, target, audit: {
            "source_sha256": filehash(source), "target_sha256": filehash(target),
            "only_unresolved_details": True, "unresolved_details": ["spokes"],
            "approved": True, "craft_score": .78, "reason": "Silhouettes intact.",
        },
    )
    assert res_mat.admitted and res_mat.tier == "Material Only"
    assert not res_mat.admission.geometry_authorized
    assert len(res_mat.generation_metrics["admission_attempts"]) == 2
    assert read(Path(res_mat.bundle_dir) / "guidance-result.json")["tier"] == "Material Only"

    # Fabricated objects must still be hard-rejected even with high craft_score.
    def hallucinated_audit(source_path, edited_path, ref_mode, attempt_dir):
        return p5_refs.RefAudit(
            approved=False,
            craft_score=0.82,
            fabricated_objects=["extra clock tower"],
            reason="hallucinated tower",
        ).model_dump()

    res_rej = run_visual_guidance(
        daemon,
        dest_dir=tmp_path / "guide-halluc",
        scope="global_anchor",
        target_id="scene_global",
        source_image=str(src),
        source_mask=None,
        style_bible=_style(),
        style_fallback="studio",
        visible_context="canal town",
        refinement_focus="golden hour canal",
        max_repairs=1,
        reference_mode="appearance",
        p5_audit_fn=hallucinated_audit,
    )
    assert not res_rej.admitted and res_rej.tier == "Rejected"

    # preferred_first_frame prefers same-target admitted image receipt over global anchor.
    global_img = tmp_path / "global.png"
    hero_img = tmp_path / "hero_target.png"
    Image.new("RGB", (32, 32), (10, 20, 30)).save(global_img)
    Image.new("RGB", (32, 32), (40, 50, 60)).save(hero_img)
    router = SimpleNamespace(
        receipts=[
            ReferenceReceipt(
                request_id="rq-wm2-sched-block",
                dedup_key="k1",
                group="E3",
                query_policy="hybrid",
                world_revision="rev1",
                stage="S5",
                purpose="WM2",
                trigger_kind="scheduled",
                requested_modality="image",
                allowed=True,
                outcome="adopted",
                artifact_hashes={str(hero_img): filehash(hero_img)},
            )
        ]
    )
    assert p5_refs.preferred_first_frame(router, "block", fallback=global_img) == hero_img
    assert p5_refs.preferred_first_frame(router, "other_proto", fallback=global_img) == global_img
    chosen = Path(res.bundle_dir)
    rec = router.receipts[0]
    rec.artifact_paths = [str(tmp_path / "guide"), str(chosen)]
    rec.artifact_hashes = {str(f): filehash(f) for f in (chosen / "target.png", chosen / "guidance-result.json")}
    assert p5_refs.preferred_first_frame(router, "block", revision="rev1") == chosen / "target.png"
    assert p5_refs.preferred_first_frame(router, "block", revision="rev2") is None
    assert p5_refs.preferred_first_frame(router, "block", revision="rev1", scope="region") is None
    (chosen / "target.png").write_bytes(b"changed")
    with pytest.raises(Failure, match="invalid reference"):
        p5_refs.preferred_first_frame(router, "block", revision="rev1")


def test_p5_refine_video_frames_and_ast_partial_retention(tmp_path):
    frames = []
    colors = [(10, 10, 10), (11, 10, 10), (240, 20, 20), (20, 230, 30), (25, 30, 240)]
    for i, c in enumerate(colors):
        p = tmp_path / f"f{i}.png"
        Image.new("RGB", (32, 32), c).save(p)
        frames.append(str(p))
    # Deterministic novelty selection picks 3 well-separated frames.
    picked = p5_refine.select_video_frames({"keyframe_paths": frames}, max_select=3)
    assert len(picked) == 3 and frames[1] not in picked
    # Valid model override is honored; invalid indices fall back safely.
    picked_model = p5_refine.select_video_frames(
        {"keyframe_paths": frames},
        max_select=2,
        call=lambda *a, **kw: p5_refine.VideoFrameSelection(indices=[0, 4], reason="distinct"),
        out_dir=tmp_path,
    )
    assert picked_model == [frames[0], frames[4]]

    before_src = (
        "SHARED = 1\n\n"
        "def _good_part():\n"
        "    return 10\n\n"
        "def _bad_part():\n"
        "    return 20\n\n"
        "def _coupled_part():\n"
        "    return _bad_part() + 1\n\n"
        "def build():\n"
        "    return _good_part() + _bad_part()\n"
    )
    after_src = (
        "SHARED = 1\n\n"
        "def _good_part():\n"
        "    return 99\n\n"
        "def _bad_part():\n"
        "    return -500\n\n"
        "def _coupled_part():\n"
        "    return _bad_part() + 2\n\n"
        "def build():\n"
        "    return _good_part() + _bad_part()\n"
    )
    changed = p5_refine.changed_top_level_helpers(before_src, after_src)
    assert set(changed) == {"_good_part", "_bad_part", "_coupled_part"}
    assert p5_refine.independent_helpers(before_src, after_src, ["_good_part"])
    assert not p5_refine.independent_helpers(before_src, after_src, ["_coupled_part"])
    spliced = p5_refine.splice_helpers(before_src, after_src, ["_good_part"])
    assert "return 99" in spliced and "return 20" in spliced and "-500" not in spliced
    compile(spliced, "<spliced>", "exec")


def test_p5_flexible_ab_judge_thresholds():
    keys = ["v0", "v1", "v2", "v3"]
    # Priority is material (+0.25); non-priority spatial has small fluctuation (-0.06).
    rows = [
        Comparison(
            pairs=[
                {
                    "view": k,
                    "A": {"geometry": 0.85, "material": 0.90, "spatial": 0.74},
                    "B": {"geometry": 0.75, "material": 0.65, "spatial": 0.80},
                    "confidence": 0.72,
                    "evidence": "Rich material grain with tiny shadow shift",
                }
                for k in keys
            ]
        )
    ]
    w = weights("material")
    # P4 strict mode rejects the -0.06 spatial drop.
    v_strict = aggregate(rows, keys, w, flexible=False)
    assert "spatial_regression" in reasons_for(v_strict, "A", w, flexible=False)
    # P5 flexible mode accepts because priority/net gain is strong and drop is minor non-priority.
    v_flex = aggregate(rows, keys, w, flexible=True)
    assert not reasons_for(v_flex, "A", w, flexible=True)

    # Serious loss is STILL strictly rejected under P5 flexible mode.
    rows[0].pairs[0].serious_loss_in = "A"
    assert "explicit_regression" in reasons_for(aggregate(rows, keys, w, flexible=True), "A", w, flexible=True)

    # Priority-dimension drop (-0.06 on material) is STILL strictly rejected under P5 flexible mode.
    rows_prio_drop = [
        Comparison(
            pairs=[
                {
                    "view": k,
                    "A": {"geometry": 0.95, "material": 0.74, "spatial": 0.95},
                    "B": {"geometry": 0.60, "material": 0.80, "spatial": 0.60},
                    "confidence": 0.70,
                    "evidence": "Material regressed",
                }
                for k in keys
            ]
        )
    ]
    assert "material_regression" in reasons_for(
        aggregate(rows_prio_drop, keys, w, flexible=True), "A", w, flexible=True
    )


@pytest.mark.skipif(not shutil.which("blender"), reason="needs Blender")
def test_real_blender_p5_scene_layout_and_lighting(tmp_path, monkeypatch):
    ir, plan = _scene()
    base_ld = lookdev_from_intent("exhibition studio", interior=False)
    base_ld = base_ld.model_copy(
        update={
            "color_management": base_ld.color_management.model_copy(
                update={"exposure": 0.0, "protocol_locked": True}
            )
        }
    ).freeze_at_s4()
    ir.environment["lookdev"] = base_ld.model_dump()
    b = BlenderNativeBackend({"sandbox": "landlock", "size": [128, 96], "samples": 1, "timeout_s": 60})
    ws = tmp_path / "ws"
    b.assemble(ir, plan, ws)
    inv = Inventory(requirements=[{"index": 0, "rules": []}])
    monkeypatch.setattr("coworld.optimization.hero_refine.secrets.choice", lambda _: "A")

    def make_judge():
        votes = []

        def judge(a, b_views, meta):
            votes.append(1)
            return BlindABVerdict(
                winner="A" if len(votes) == 1 else "B",
                accepted=True,
                gain=0.16,
                geometry=0.9,
                material=0.9,
                spatial=0.92,
                other_scores={"geometry": 0.75, "material": 0.75, "spatial": 0.76},
            )

        return judge

    def author_dressing(packet, target_ws):
        for rel in packet["allowed_paths"]:
            (target_ws / rel).write_text(
                "import bpy\n"
                "from assets.parametric_kit import _add_box, make_varied_pbr_material\n"
                "def build(instance_spec, collection, root_origin):\n"
                "    nid = instance_spec['id']\n"
                "    sx, sy, sz = instance_spec['size']\n"
                "    anchor = bpy.data.objects.new(nid, None)\n"
                "    anchor.location = tuple(instance_spec['base'])\n"
                "    anchor.parent = root_origin\n"
                "    collection.objects.link(anchor)\n"
                "    mat = make_varied_pbr_material(f'mat_{nid}', '#c88844', instance_id=nid)\n"
                "    _add_box(f'{nid}_solid', (sx, sy, sz), (0.0, sy / 2.0, 0.0), mat, anchor, collection, nid)\n"
                "    return anchor\n"
            )

    promoted_layout = []
    add_layout = p5_scene.Layout(
        add=[
            p5_scene.Dressing(
                id="pedestal_opt",
                family="pedestal_opt_proto",
                category="pedestal",
                region="east",
                support="terrain",
                base=[0.0, 0.0, 2.2],
                size=[0.7, 0.9, 0.7],
                brief="Optional foreground pedestal",
            )
        ],
        reason="add optional foreground pedestal",
    )
    out_layout = p5_scene.propose(
        ir=ir,
        plan=plan,
        inventory=inv,
        optional=set(),
        backend=b,
        ws=ws,
        root=tmp_path / "prop-layout",
        brief={},
        author=author_dressing,
        judge=make_judge(),
        lighting=None,
        layout=add_layout,
        lookdev=LookdevSnapshot.model_validate(ir.environment["lookdev"]),
        promote=lambda target_ws, trial: promoted_layout.append(trial),
    )
    assert out_layout.accepted and len(promoted_layout) == 1
    assert any(n.id == "pedestal_opt" for n in promoted_layout[0].nodes)

    promoted_light = []
    adj = LookdevAdjustment(
        keep_current=False,
        sun_elevation_deg=32.0,
        sun_energy=4.5,
        exposure=0.25,
        rationale="Lift grazing sunlight and warm balance",
    )
    out_light = p5_scene.propose(
        ir=ir,
        plan=plan,
        inventory=inv,
        optional=set(),
        backend=b,
        ws=ws,
        root=tmp_path / "prop-light",
        brief={},
        author=None,
        judge=make_judge(),
        lighting=adj,
        layout=None,
        lookdev=LookdevSnapshot.model_validate(ir.environment["lookdev"]),
        promote=lambda target_ws, trial: promoted_light.append(trial),
    )
    assert out_light.accepted and len(promoted_light) == 1
    new_ld = LookdevSnapshot.model_validate(promoted_light[0].environment["lookdev"])
    assert new_ld.frozen and new_ld.color_management.protocol_locked and new_ld.lights[0].energy == pytest.approx(4.5)


@pytest.mark.skipif(not shutil.which("blender"), reason="needs Blender")
def test_real_blender_p5_partial_helper_retention(tmp_path, monkeypatch):
    ir, plan = _scene()
    ir = WorldIR(
        style="studio",
        prototypes=[
            Prototype(
                id="block",
                authoring_mode="hero_code",
                category="prop",
                brief="Display plinth",
                checks=["surface"],
            )
        ],
        nodes=[n.model_copy(update={"authoring_mode": "hero_code"}) for n in ir.nodes],
    )
    b = BlenderNativeBackend({"sandbox": "landlock", "size": [128, 96], "samples": 1, "timeout_s": 60})
    ws = tmp_path / "ws"
    base_src = (
        "import bpy\n"
        "from assets.parametric_kit import _add_box, make_varied_pbr_material\n"
        "def _base_color():\n"
        "    return '#707070'\n\n"
        "def _top_scale():\n"
        "    return 1.0\n\n"
        "def build(instance_spec, collection, root_origin):\n"
        "    nid = instance_spec['id']\n"
        "    sx, sy, sz = instance_spec['size']\n"
        "    s = _top_scale()\n"
        "    anchor = bpy.data.objects.new(nid, None)\n"
        "    anchor.location = tuple(instance_spec['base'])\n"
        "    anchor.parent = root_origin\n"
        "    collection.objects.link(anchor)\n"
        "    mat = make_varied_pbr_material(f'mat_{nid}', _base_color(), instance_id=nid)\n"
        "    _add_box(f'{nid}_solid', (sx * s, sy, sz * s), (0.0, sy / 2.0, 0.0), mat, anchor, collection, nid)\n"
        "    return anchor\n"
    )
    b.assemble(ir, plan, ws, custom_sources={"block": base_src})
    before = b.capture_views_and_masks(ws, tmp_path / "before", ir=ir, cameras=regression(ir)[:2])
    monkeypatch.setattr("coworld.optimization.hero_refine.secrets.choice", lambda _: "A")

    def author(packet, cand_ws):
        p = cand_ws / "assets/block.py"
        txt = p.read_text()
        txt = txt.replace("'#707070'", "'#d83828'")
        txt = txt.replace("return 1.0", "return 0.72")
        p.write_text(txt)

    calls = []

    def judge(a, b_views, meta):
        calls.append(1)
        if len(calls) in (1, 2):
            # Initial attempt (primary + swap): mixed result (material up, geometry down -> rejected).
            return BlindABVerdict(
                winner="A" if len(calls) == 1 else "B",
                accepted=True,
                gain=0.05,
                geometry=0.60,
                material=0.92,
                spatial=0.80,
                other_scores={"geometry": 0.85, "material": 0.70, "spatial": 0.80},
                remaining_issues=["geometry shrunk"],
            )
        # Partial retention retry (primary + swap): only _base_color retained -> clean swapped win!
        return BlindABVerdict(
            winner="A" if len(calls) == 3 else "B",
            accepted=True,
            gain=0.18,
            geometry=0.85,
            material=0.92,
            spatial=0.80,
            other_scores={"geometry": 0.85, "material": 0.70, "spatial": 0.80},
        )

    def obs_call(stage, payload, schema, images, **opts):
        if stage == "p4_inspection_plan":
            return schema(priority="material")
        if stage == "p4_inspection_review":
            return schema(action="accept")
        if stage == "p5_partial":
            return schema(retain_functions=["_base_color"], reason="keep color improvement, drop scale regression")
        raise AssertionError(stage)

    review = EditReview(V5Config(arm="Q3", p5=True), obs_call, {}, None, {})
    out = transact(
        ir=ir,
        plan=plan,
        backend=b,
        ws=ws,
        wd=tmp_path / "edit-partial",
        packet={},
        allowed={"assets/block.py"},
        author=author,
        judge=judge,
        before=before,
        stage="hero_refine",
        target="block",
        qm=None,
        max_repairs=2,
        audit_swap=True,
        p4=review,
    )
    assert out.accepted and review.visual_retry
    final_src = (ws / "assets/block.py").read_text()
    assert "'#d83828'" in final_src and "return 1.0" in final_src and "return 0.72" not in final_src


@pytest.mark.skipif(not shutil.which("blender"), reason="needs Blender")
def test_real_blender_p5_matched_with_p4_d_end_to_end(tmp_path, monkeypatch):
    from coworld.v5.paired_q import export_shared_s3_baseline
    from coworld.v5.pipeline import workspace_hash

    ir, plan = _scene()
    style = _style()
    ld = lookdev_from_intent("exhibition studio", interior=False).freeze_at_s4()
    ir.environment["lookdev"] = ld.model_dump()
    b = BlenderNativeBackend({"sandbox": "landlock", "size": [128, 96], "samples": 1, "timeout_s": 60})
    s3_ws = tmp_path / "s3-ws"
    asm = b.assemble(ir, plan, s3_ws)
    ir = ir.model_copy(
        update={
            "prototypes": [
                p.model_copy(update=asm.prototype_refs[p.id]) for p in ir.prototypes
            ]
        }
    )
    b._ensure(s3_ws, ir)
    s3_dir = tmp_path / "shared-s3"
    export_shared_s3_baseline(
        dest_dir=s3_dir,
        prompt="exhibition studio",
        ir_dict=ir.model_dump(),
        plan_dict=plan.model_dump(),
        style_dict=style.model_dump(),
        source_ws=s3_ws,
        workspace_hash=workspace_hash(s3_ws),
        lookdev_hash=ld.lookdev_hash(),
    )
    monkeypatch.setattr("coworld.optimization.hero_refine.secrets.choice", lambda _: "A")

    phases = []

    def make_drivers():
        palette = ["#c81818", "#1859c8", "#209c44", "#c89018", "#8838c8"]
        author_idx = [0]

        def author(packet, cand_ws):
            col = palette[author_idx[0] % len(palette)]
            author_idx[0] += 1
            for rel in packet["allowed_paths"]:
                p = cand_ws / rel
                txt = p.read_text()
                for old_col in [ir.prototypes[0].parametric.primary_color, *palette]:
                    if old_col in txt and old_col != col:
                        txt = txt.replace(old_col, col, 1)
                        break
                p.write_text(txt)

        vote_parity = [0]

        def judge(a, b_views, meta):
            # Alternate A then B for each paired primary+swapped call so valid edits commit cleanly.
            w = "A" if vote_parity[0] % 2 == 0 else "B"
            vote_parity[0] += 1
            return BlindABVerdict(
                winner=w,
                accepted=True,
                gain=0.14,
                geometry=0.92,
                material=0.94,
                spatial=0.92,
                other_scores={"geometry": 0.78, "material": 0.80, "spatial": 0.78},
            )

        def obs_call(stage, payload, schema, images, **opts):
            check = opts.get("check")
            if stage == "p4_inspection_plan":
                return schema(priority="material")
            if stage == "p4_inspection_review":
                return schema(action="accept")
            if stage == "p4_visual_gap":
                res = schema(gaps=[])
                return check(res) if check else res
            if stage == "p5_ref_audit":
                return schema(approved=True, craft_score=0.9, reason="clean edit")
            if stage == "p5_direct":
                phases.append(payload["phase"])
                if phases == ["pre_anchor", "pre_check"]:
                    raise RuntimeError("crash after first accepted batch")
                if payload["phase"] == "pre_anchor":
                    view = next(iter(payload["measured"]["left"]))
                    res = schema(
                        assessment="upgrade plinth surface before anchor",
                        treatments=[
                            p5_art.Treatment(
                                prototype="block",
                                instance="left",
                                view=view,
                                grade="S",
                                defect="plain coarse block",
                                design="refined painted stone plinth",
                                placeholder=True,
                            )
                        ],
                    )
                else:
                    res = schema(
                        assessment="lift exposure slightly in final review",
                        treatments=[p5_art.Treatment(
                            prototype="block", instance="left", view=next(iter(payload["measured"]["left"])),
                            grade="A", defect="insufficient contrast", design="painted stone with contrasting trim"
                        )] if payload["phase"] == "final_review" else [],
                        lighting=LookdevAdjustment(
                            keep_current=False,
                            sun_energy=4.2,
                            exposure=0.2,
                            rationale="subtle lift for clarity",
                        ),
                    )
                return check(res) if check else res
            if stage == "p5_video_frames":
                return schema(indices=[0], reason="best frame")
            if stage == "p5_partial":
                return schema(retain=[], reason="none")
            if stage == "p5_overview_camera":
                if payload["round"] == 1:
                    return schema(
                        approved=False,
                        verdicts=[
                            p5_overview.ViewVerdict(name=c["name"], qualified=(c["name"] != "overview_main"))
                            for c in payload["cameras"]
                        ],
                        updates=[
                            p5_overview.OverviewCameraUpdate(
                                name="overview_main",
                                position=[0.0, 2.4, 7.2],
                                target=[0.0, 0.5, 0.0],
                                fov=52.0,
                                reason="bring establishing view closer to plinths",
                            )
                        ],
                        summary="tighten overview_main framing",
                    )
                return schema(
                    approved=True,
                    verdicts=[
                        p5_overview.ViewVerdict(name=c["name"], qualified=True)
                        for c in payload["cameras"]
                    ],
                    updates=[],
                    summary="all overview cameras qualified",
                )
            raise AssertionError(stage)

        return V5Drivers(
            plan_fn=lambda *_: (plan, ir, style),
            requirements_fn=lambda ctx: {"requirements": [{"index": 0, "rules": []}]},
            observation_fn=obs_call,
            author_global_fn=author,
            author_hero_fn=author,
            ab_judge_fn=judge,
            inspect_fn=lambda *_: {
                k: {"geometry": 0.95, "material": 0.96, "spatial": 0.93}
                for k in ["block", "region/east"]
            },
            independent_judge_fn=lambda brief, views, dynamic: {
                "overall": 0.91,
                "passed": True,
                "findings": [
                    {
                        "index": 0,
                        "passed": True,
                        "evidence": "visible",
                        "views": [next(iter(views))],
                    }
                ],
            },
            backend_cfg={"sandbox": "landlock", "timeout_s": 60},
        )

    p4_run = tmp_path / "run-p4-d"
    p5_run = tmp_path / "run-p5"
    p4_cfg = V5Config(
        arm="Q3",
        p4="D",
        qwen_mock=True,
        shared_s3_baseline=str(s3_dir),
        blender_capture_samples=1,
        blender_capture_size=[128, 96],
        max_capture_attempts=1,
    )
    p5_cfg = V5Config(
        arm="Q3",
        p5=True,
        qwen_mock=True,
        shared_s3_baseline=str(s3_dir),
        blender_capture_samples=1,
        blender_capture_size=[128, 96],
        max_capture_attempts=1,
    )
    out_p4 = run_v5(p4_run, "exhibition studio", p4_cfg, make_drivers())
    drivers = make_drivers()
    with pytest.raises(RuntimeError, match="crash after first accepted batch"):
        run_v5(p5_run, "exhibition studio", p5_cfg, drivers)
    out_p5 = run_v5(p5_run, "exhibition studio", p5_cfg, drivers, resume=True)
    assert phases == ["pre_anchor", "pre_check", "pre_check", "final_review"]
    assert "p5-final-batch-0" in out_p5["checkpoints"]
    def saved(key):
        return read(p5_run / "receipts" / (out_p5["checkpoints"][key] + ".json"))
    assert saved("p5-pre-batch-0")["version"] != saved("p5-pre-anchor")["revision"]
    assert saved("p5-pre-batch-0")["version"] == saved("p5-art-ready")["revision"]

    assert out_p4["status"] == "scored" and out_p5["status"] == "scored"
    assert (p5_run / "stage2/coarse-original/scene.blend").is_file()
    assert (p5_run / "stage3/p5-overview/cameras.json").is_file()
    assert (p5_run / "stage3/p5-pre-anchor/direction.json").is_file()
    assert (p5_run / "stage5/p5-final-review/direction.json").is_file()
    ov_data = read(p5_run / "stage3/p5-overview/cameras.json")
    assert ov_data["qualified"] and ov_data["rounds"] == 2
    atlas_bundle = read(p5_run / "atlas/capture-bundle.json")
    atlas_main = next(c for c in atlas_bundle["cameras"] if c["name"] == "overview_main")
    assert atlas_main["position"] == pytest.approx([0.0, 2.4, 7.2])
    scene_changes = read(p5_run / "v531/p5-scene-changes.json")
    assert any(c["kind"] == "lighting" and c["accepted"] for c in scene_changes)
    rep_p5 = read(p5_run / "experiment-report.json")
    assert rep_p5["paired_q"]["profile"] == "p5"

    table = p4_compare.compare([p4_run, p5_run])
    assert [r["profile"] for r in table["runs"]] == ["p4-D", "p5"]
    assert table["runs"][1]["delta_fixed_camera"] == 0
    assert read(p4_run/"atlas/fixed/capture-bundle.json")["cameras"] == saved("fixed-atlas")["capture"]["cameras"]


def test_core_bounds_overview_ignores_huge_background_and_slab():
    ir, _ = _scene()
    ir.prototypes.append(
        Prototype(
            id="hills",
            authoring_mode="parametric",
            category="terrain",
            brief="Distant hills",
            checks=["grounded"],
            parametric=ParametricStyle(archetype="prop_solid"),
        )
    )
    ir.nodes.append(
        RecursiveNode(
            id="outer_hills",
            parent="east",
            region="east",
            depth=1,
            layer="background",
            accessible=False,
            authoring_mode="parametric",
            prototype_id="hills",
            base=[0.0, 0.0, 0.0],
            size=[300.0, 12.0, 300.0],
            brief="Outer hills",
            checks=["grounded"],
        )
    )
    ir.nodes.append(
        RecursiveNode(
            id="long_slab",
            parent="east",
            region="east",
            depth=1,
            layer="core",
            accessible=False,
            authoring_mode="parametric",
            prototype_id="block",
            base=[0.0, 0.0, 0.0],
            size=[100.0, 0.5, 100.0],
            brief="Flat base slab",
            checks=["grounded"],
        )
    )
    _, cams = build_inspection_cameras(ir, interior=False)
    main = cams[0]
    # Must stay anchored near the core plinths (~8m away), NOT 250m+ out in orbit.
    assert abs(main.position[2]) < 20.0 and main.position[1] < 12.0


def test_p5_lookdev_constraints_exposed_to_director(tmp_path):
    ir, plan = _scene()
    img = tmp_path / "v0.png"
    Image.new("RGB", (64, 64), (100, 100, 100)).save(img)
    cap = SimpleNamespace(
        cameras=[SimpleNamespace(name="v0", track=0, model_dump=lambda: {"name": "v0", "track": 0})],
        rgb_paths={"v0": str(img)},
        coverage={"left": {"per_view": {"v0": 1000}}, "right": {"per_view": {"v0": 800}}},
    )
    inv = Inventory(requirements=[{"index": 0, "rules": []}])
    ld = lookdev_from_intent("exhibition studio", interior=False)
    ld = ld.model_copy(
        update={
            "color_management": ld.color_management.model_copy(update={"protocol_locked": True}),
            "shared_state": {"declared_sun_angles": {"sun_elevation_deg": 20.0}},
        }
    )
    seen = {}

    def cap_call(stage, payload, schema, images, check=None):
        seen.update(payload["lookdev_constraints"])
        res = schema(assessment="ok", treatments=[])
        return check(res) if check else res

    p5_art.review(ir, plan, cap, inv, {}, None, cap_call, tmp_path / "dir", "final_review", None, set(), ld)
    assert seen["protocol_locked"] is True
    assert "exposure" in seen["locked_fields"] and "sun_elevation_deg" in seen["locked_fields"]
    assert "exposure" not in seen["editable_fields"] and "sun_elevation_deg" not in seen["editable_fields"]
    assert "sun_energy" in seen["editable_fields"] and "sky_strength" in seen["editable_fields"]


@pytest.mark.skipif(not shutil.which("blender"), reason="needs Blender")
def test_real_blender_per_track_sampling_avoids_cartesian_explosion(tmp_path):
    ir, plan = _scene()
    ir.camera_graph = [
        {"points": [[0.0, 2.0, 7.0], [0.0, 2.5, 5.5]], "target": [0.0, 0.5, 0.0], "frames": [1, 121]},
        {"points": [[4.0, 2.0, 6.0]], "target": [0.0, 0.5, 0.0], "frames": [1]},
        {"points": [[-4.0, 2.0, 6.0], [-4.0, 2.5, 5.0]], "target": [0.0, 0.5, 0.0], "frames": [501, 641]},
        {"points": [[0.0, 2.0, -7.0]], "target": [0.0, 0.5, 0.0], "frames": [501]},
    ]
    b = BlenderNativeBackend({"sandbox": "landlock", "size": [128, 96], "samples": 1, "timeout_s": 60})
    ws = tmp_path / "ws"
    b.assemble(ir, plan, ws)
    cap = b.capture_views_and_masks(ws, tmp_path / "cap", ir=ir)
    shot_names = sorted(c.name for c in cap.cameras if c.name.startswith("shot_"))
    # Track 0: [1, 61, 121]; Track 1 (static): [1]; Track 2: [501, 571, 641]; Track 3 (static): [501] -> 8 shots (not 4*7=28!).
    assert shot_names == sorted([
        "shot_0_1", "shot_0_61", "shot_0_121",
        "shot_1_1",
        "shot_2_501", "shot_2_571", "shot_2_641",
        "shot_3_501",
    ])


def test_overview_approval_requires_consistency(tmp_path):
    ir, plan = _scene()
    def capture(*args, cameras, **kw):
        paths = {}
        for c in cameras:
            path = tmp_path / (c.name + ".png")
            Image.new("RGB", (64, 64), "gray").save(path)
            paths[c.name] = str(path)
        return CaptureBundle(backend="blender", capture_mode="exterior", cameras=cameras,
                             rgb_paths=paths, out_dir=str(tmp_path))
    def call(stage, ctx, schema, images, **kw):
        return schema(approved=True, verdicts=[dict(name="overview_main", qualified=False,
                      issue="occluded")], summary="inconsistent")
    try:
        _, _, report = p5_overview.qualify_overview_cameras(
            ir=ir, plan=plan, backend=SimpleNamespace(capture_views_and_masks=capture), ws=tmp_path,
            out_dir=tmp_path, brief={}, call=call)
    except Failure as exc:
        assert exc.code in ("invalid_response", "invalid_inspection")
        return
    assert not report["qualified"]


def test_splice_missing_import():
    parent = "def draw(x): return x\ndef build(): return draw(2)\n"
    candidate = "import math\ndef draw(x): return math.sin(x)\ndef build(): return draw(3)\n"
    assert not p5_refine.independent_helpers(parent, candidate, ["draw"])


@pytest.mark.skipif(not shutil.which("blender"), reason="needs Blender")
def test_previous_default_camera_reopen(tmp_path):
    ir, plan = _scene()
    ir.nodes.append(RecursiveNode(id="backdrop", parent="east", region="east", depth=1,
        layer="background", accessible=False, authoring_mode="parametric", prototype_id="block",
        base=[0,0,-5], size=[15,2,1], brief="Backdrop", checks=["grounded"]))
    # Exact default camera returned by 64e9097 for this fixture.
    old = CameraSpec(name="overview_main", position=[0,8.7,18.335], target=[0,1,-5])
    b = BlenderNativeBackend(dict(sandbox="landlock", size=[128,96], samples=1, timeout_s=60))
    ws = tmp_path / "scene"
    from unittest.mock import patch
    with patch("coworld.backends.blender.build_inspection_cameras", return_value=("exterior", [old])):
        b.assemble(ir, plan, ws)
    b._ensure(ws, ir)
    meta = read(ws / "world-ir-meta.json")
    assert meta["default_view"] == old.model_dump()
    meta["default_view"]["position"][1] += 0.5
    write(ws / "world-ir-meta.json", meta)
    with pytest.raises(Failure, match="inconsistent scene metadata"):
        b._ensure(ws, ir)


def test_budget_priority_and_reservation():
    items = [SimpleNamespace(prototype=str(i), grade=g, placeholder=True)
             for i, g in enumerate("SAAABBB")]
    families = {t.prototype: dict(editable=True, rank=1) for t in items}
    batches = p5_art.batches(SimpleNamespace(treatments=items), families)
    assert [t.grade for group in batches for t in group] == list("SAAABBB")
    limits = _resolve_paired_limits(V5Config(arm="E3", p5=True))
    for n, win in [(limits.max_repair_rounds, False), (limits.max_candidate_commits, True)]:
        edits = [{"accepted": win}] * (n - 3)
        assert not p5_art.capacity(limits, edits)
        assert p5_art.capacity(limits, edits, final=True, reserve=2) == 1
        assert p5_art.capacity(limits, edits, final=True) == 3


def test_select_from_whole_video(tmp_path, monkeypatch):
    mp4 = tmp_path / "test.mp4"
    mp4.touch()
    frames = []
    for i in range(12):
        path = tmp_path / f"f{i}.png"
        Image.new("RGB", (16, 16), (i*20, 12, 8)).save(path)
        frames.append(str(path))
    monkeypatch.setattr(p5_refine, "decode_video_keyframes",
                        lambda video, dest, max_frames: frames[:max_frames])
    selected = p5_refine.select_video_frames(
        {"keyframe_paths": frames[:4], "output_video": str(mp4)})
    assert frames[-1] in selected and len(selected) == 3


def test_last_camera_update_needs_another_vote(tmp_path):
    ir, plan = _scene()
    calls = []

    def capture(*args, cameras, **kwargs):
        rgb = {}
        for c in cameras:
            path = tmp_path / (c.name + ".png")
            Image.new("RGB", (48, 48), "gray").save(path)
            rgb[c.name] = str(path)
        return CaptureBundle(backend="blender", capture_mode="exterior", cameras=cameras,
                             rgb_paths=rgb, out_dir=str(tmp_path))

    def review(stage, packet, schema, images, **kwargs):
        calls.append(packet["review_only"])
        return schema(approved=False, summary="main view blocked",
                      verdicts=[dict(name=c["name"], qualified=c["name"] != "overview_main")
                                for c in packet["cameras"]],
                      updates=[dict(name="overview_main", position=[0, 2, 6],
                                    target=[0, 1, 0], reason="move closer")])

    _, _, report = p5_overview.qualify_overview_cameras(
        ir=ir, plan=plan, backend=SimpleNamespace(capture_views_and_masks=capture),
        ws=tmp_path, out_dir=tmp_path, brief={}, call=review, max_rounds=1)
    assert calls == [False, True]
    assert report["history"][0]["applied_updates"] == ["overview_main"]
    assert not report["qualified"] and not report["history"][1]["applied_updates"]


def test_fixed_motion_views_ignore_final_camera_paths():
    from coworld.v5.evidence import paired_cameras, paired_samples

    ir, _ = _scene()
    ir.motion_graph = [dict(node_id="left", frames=[1, 40, 90], points=[[0, 0, x] for x in range(3)])]
    cameras = paired_cameras(ir)
    samples = [dict(frame=n, cameras={"edited": {}}, motion={"left": {}}) for n in [1, 20, 40, 90]]
    selected = paired_samples(SimpleNamespace(cameras=cameras), samples)
    assert [s["frame"] for s in selected] == [1, 40, 90]
    assert all(not s["cameras"] for s in selected)
    assert all(c.track is None for c in cameras)


@pytest.mark.skipif(not shutil.which("blender"), reason="requires Blender")
def test_p6_split_rechecks_each_module_and_resumes(tmp_path, monkeypatch):
    ir, plan = _scene()
    ir.prototypes.append(ir.prototypes[0].model_copy(update={"id": "partner"}))
    ir.nodes[1].prototype_id = "partner"
    monkeypatch.setattr("coworld.optimization.hero_refine.secrets.choice", lambda _: "A")
    authored = []
    inspected = []

    def author(packet, ws):
        if not packet.get("asset_design"):
            return
        authored.append(packet["allowed_paths"])
        for path in packet["allowed_paths"]:
            module = ws / path
            text = module.read_text()
            if "partner" in path:
                text = text.replace("    return build_parametric", "    instance_spec['base'][0] += 10\n    return build_parametric")
            else:
                text = text.replace(ir.prototypes[0].parametric.primary_color, "#143acb")
            module.write_text(text)

    def observe(stage, ctx, schema, images, **kwargs):
        if stage == "p6_design":
            return schema(designs=[dict(
                controls=dict(projection=0.9, detail_density=1., roughness=0.65, shape_variation=0.5),
                prototype=p.id, detail="standard", silhouette="block", components="slab",
                materials="paint", variation="wear") for p in ir.prototypes])
        if stage == "p5_overview_camera":
            return schema(approved=True, summary="visible", verdicts=[dict(name=c["name"], qualified=True)
                                                                    for c in ctx["cameras"]])
        if stage == "p6_environment":
            return schema(assessment="sufficient depth")
        if stage == "p6_audit":
            inspected.append(ctx["phase"])
            if inspected == ["pre_anchor","pre_check"]:
                raise RuntimeError("interruption after split")
            return schema(findings=[dict(prototype=n.prototype_id, instance=n.id,
                status="refine" if len(inspected)==1 else "verified", evidence="surface finish",
                view=next(iter(ctx["measured"][n.id])), design="refine finish") for n in ir.nodes])
        if stage == "p4_inspection_plan":
            return schema(priority="material")
        if stage == "p4_inspection_review":
            return schema(action="accept")
        if stage == "p4_visual_gap":
            return kwargs["check"](schema(gaps=[]))
        if stage == "p5_ref_audit":
            return schema(approved=True, craft_score=.9, reason="adequate")
        raise AssertionError(stage)

    votes = iter(["A","B"])
    def judge(*args):
        return BlindABVerdict(winner=next(votes),accepted=True,gain=.16,geometry=.95,material=.94,spatial=.93,
                              other_scores=dict(geometry=.78,material=.78,spatial=.78))

    cfg = V5Config(arm="Q3",p6=True,qwen_mock=True,blender_capture_size=[128,96],
                   blender_capture_samples=1,max_failed_repairs=1,max_capture_attempts=1)
    drivers = V5Drivers(plan_fn=lambda *_:(plan, ir, _style()), observation_fn=observe,
        requirements_fn=lambda ctx: {"requirements":[{"index":0,"rules":[]}]},
        author_global_fn=author,author_hero_fn=author,ab_judge_fn=judge,
        inspect_fn=lambda *_:{k:dict(geometry=.95,material=.95,spatial=.95) for k in ("block","partner","region/east")},
        independent_judge_fn=lambda brief,views,dynamic:dict(overall=.91,passed=True,
            findings=[dict(index=0,passed=True,evidence="visible",views=[next(iter(views))])]),
        backend_cfg=dict(sandbox="landlock",timeout_s=90))
    with pytest.raises(RuntimeError, match="interruption after split"):
        run_v5(tmp_path, "Two colored plinths", cfg, drivers)
    state = run_v5(tmp_path, "Two colored plinths", cfg, drivers, resume=True)
    assert state["status"] == "scored", state.get("error")
    assert len(authored) == 2 and all(len(paths) == 2 for paths in authored)
    outcomes = state["refinement_outcomes"]
    assert outcomes[0]["status"] == "reverted_gate"
    assert sorted(o["status"] for o in outcomes[1:3]) == ["accepted","reverted_gate"]
    assets = Path(state["workspace"]) / "assets"
    assert "#143acb" in (assets/"block.py").read_text()
    assert "+= 10" not in (assets/"partner.py").read_text()
