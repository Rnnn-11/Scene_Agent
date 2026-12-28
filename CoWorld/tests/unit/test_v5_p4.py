"""Offline, scene-independent P4 tests."""

import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from coworld.backends import BlenderNativeBackend
from coworld.optimization.hero_refine import BlindABVerdict
from coworld.scene_records import ScenePlan
from coworld.v5 import V5Config
from coworld.v5.evidence import quality_map
from coworld.v5.p4_judge import Comparison, aggregate, reasons_for, weights
from coworld.v5.p4_quality import affected, combine, measured
from coworld.v5.p4_review import independent
from coworld.v5.p4_views import observe, regression
from coworld.v5.pipeline import _resolve_paired_limits
from coworld.workspace import Failure, read, write
from coworld.world.ir import ParametricStyle, Prototype, RecursiveNode, WorldIR


def scene():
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
                "center": [1.0, 2.0, 0.0],
                "extents": [14.0, 8.0, 12.0],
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
        for x, nid in ((-2.0, "left"), (2.0, "right"))
    ]
    return WorldIR(style="studio", prototypes=[proto], nodes=nodes), plan


def test_p4_opt_in():
    old = V5Config(arm="E3", p3=True)
    assert "p4" not in old.model_dump()
    for profile in "ABCD":
        cfg = V5Config(arm="E3", p4=profile)
        assert (
            cfg.p3
            and cfg.active_views == (profile != "B")
            and cfg.graded_ab == (profile != "A")
        )
        assert (
            _resolve_paired_limits(cfg).limits_hash()
            == _resolve_paired_limits(old).limits_hash()
        )


def test_graded_ab_and_serious_loss():
    keys = [f"v{i}" for i in range(19)]
    rows = [
        Comparison(
            pairs=[
                {
                    "view": k,
                    "A": {"geometry": 0.8, "material": 0.77},
                    "B": {"geometry": 0.81, "material": 0.8 if k == "v18" else 0.5},
                    "confidence": 0.85,
                    "evidence": "Surface detail",
                }
                for k in keys[i : i + 8]
            ]
        )
        for i in range(0, 19, 8)
    ]
    w = weights("material")
    v = aggregate(rows, keys, w)
    assert v.winner == "A" and not reasons_for(v, "A", w) and reasons_for(v, "B", w)
    rows[-1].pairs[-1].serious_loss_in = "A"
    assert "explicit_regression" in reasons_for(aggregate(rows, keys, w), "A", w)
    assert reasons_for(v, "A", weights("motion"))
    with pytest.raises(Failure):
        aggregate(rows, keys[:-1], w)


def test_unsupported_dimensions_and_instance_issues():
    ir, _ = scene()
    cap = SimpleNamespace(
        cameras=[1, 2],
        coverage={
            n.id: {"verified_views": 2, "views": 2, "per_view": {"a": 800, "b": 690}}
            for n in ir.nodes
        },
    )
    cfg = V5Config(arm="Q3", p4="D")
    row = {
        "views": ["a"],
        "confidence": {"geometry": 0.9, "motion": 0.9, "material": 0.2},
        "geometry": 0.3,
        "material": 0.4,
        "motion": 0.8,
        "issues": ["missing inlay"],
    }
    evidence = measured(
        ir,
        {"cameras": [{"name": "a", "frame": 1}], "coverage": cap.coverage},
        ["a"],
        {"right": row},
    )
    assert evidence["right"]["motion"] is None and evidence["right"]["material"] is None
    updates = {
        "block": {"geometry": 0.96, "material": 0.9, "spatial": 0.9},
        "right": combine([evidence["right"]]),
    }
    entry = quality_map(ir, cfg, cap, updates).entries["block"]
    assert "right missing inlay" in entry.unresolved_issues
    assert 0.3 < entry.geometry.score < 0.96
    for item in cap.coverage.values():
        item.update(views=0, verified_views=0)
    entry = quality_map(ir, cfg, cap, updates).entries["block"]
    assert entry.capture_attempts == 0 and not entry.is_verified()
    assert "block" in affected(ir, ["assets/block.py"], {})
    assert not independent(ir, ["assets/block.py"], ["assets/other.py"])


@pytest.mark.skipif(not shutil.which("blender"), reason="needs Blender")
def test_real_read_session_and_stale_rejection(tmp_path):
    ir, plan = scene()
    b = BlenderNativeBackend(
        {"sandbox": "landlock", "size": [128, 96], "samples": 1, "timeout_s": 40}
    )
    ws = tmp_path / "ws"
    b.assemble(ir, plan, ws)
    with b.diagnostic_session(ws, ir, tmp_path / "diagnostic"):
        one = b.capture_views_and_masks(
            ws, tmp_path / "a", ir=ir, cameras=regression(ir)[:1]
        )
        two = b.capture_views_and_masks(
            ws, tmp_path / "b", ir=ir, cameras=regression(ir)[:1]
        )
        assert one.coverage == two.coverage
        assert (
            read(tmp_path / "a/diagnostic-worker.json")["pid"]
            == read(tmp_path / "b/diagnostic-worker.json")["pid"]
        )
        assert read(tmp_path / "b/diagnostic-worker.json")["request"] == 2
        with pytest.raises(Failure, match="workspace changed"):
            b._worker("capture", tmp_path, tmp_path / "bad", {})
    assert b.validate_gates(ws, tmp_path / "final", ir=ir, use_cache=False).passed
    assert not (tmp_path / "final/diagnostic-worker.json").exists()
    cap, report = observe(b, ws, tmp_path / "review", ir, None, {}, persistent=True)
    assert 4 <= len(cap.cameras) <= 32 and report["attempts"][0]["checked"] == 2


def test_camera_contract():
    from coworld.v5.p4_camera import Curve, revised

    ir, _ = scene()
    ir.camera_graph = [
        {
            "points": [[0, 1, 10], [0, 2, 6], [0, 3, 2]],
            "target": [0, 0, 0],
            "frames": [1, 5, 9],
        }
    ]

    def trial(pt):
        return revised(
            ir, Curve(track=0, points=[[0, 1, 10], pt, [0, 3, 2]], reason="smoother")
        )

    assert trial([0, 2, 6.4]).camera_graph[0]["frames"] == [1, 5, 9]
    assert trial([0, 0.2, 6]) is None and trial([1, 2, 6]) is None
    assert ir.camera_graph[0]["points"][1] == [0, 2, 6]


@pytest.mark.skipif(not shutil.which("blender"), reason="needs Blender")
def test_p4_crash_resume_and_blind_candidate_repair(tmp_path, monkeypatch):
    from coworld.v5 import V5Drivers, run_v5
    from coworld.world.style import StyleBible

    ir, plan = scene()
    style = StyleBible(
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
    cfg = V5Config(
        arm="Q3",
        p4="D",
        qwen_mock=True,
        blender_capture_samples=1,
        blender_capture_size=[128, 96],
        max_capture_attempts=1,
    )
    run = tmp_path / "run"
    authored = []
    monkeypatch.setattr(
        "coworld.optimization.hero_refine.secrets.choice", lambda _: "A"
    )

    def author(packet, ws):
        source = ws / "assets/block.py"
        authored.append(packet)
        if len(authored) == 1:
            raise RuntimeError("simulated crash")
        if len(authored) == 2:
            source.write_text(
                source.read_text().replace(
                    ir.prototypes[0].parametric.primary_color, "#c81818"
                )
            )
        elif packet.get("visual_retry"):
            assert "#c81818" in source.read_text()
            source.write_text(source.read_text().replace("#c81818", "#1859c8"))

    votes = []

    def judge(a, b, meta):
        votes.append(1)
        if len(votes) == 1:
            return BlindABVerdict(
                winner="B",
                accepted=True,
                gain=0.12,
                material=0.92,
                other_scores={"material": 0.8},
            )
        return BlindABVerdict(
            winner="A" if len(votes) == 2 else "B",
            accepted=True,
            gain=0.15,
            material=0.95,
            other_scores={"material": 0.8},
        )

    def observe_model(stage, context, model, images, **opts):
        if stage == "p4_inspection_plan":
            return model(priority="material")
        if stage == "p4_inspection_review":
            return model(action="accept")
        if stage == "p4_visual_gap":
            return opts["check"](model(gaps=[]))
        raise AssertionError(stage)

    drivers = V5Drivers(
        plan_fn=lambda *_: (plan, ir, style),
        requirements_fn=lambda ctx: {"requirements": [{"index": 0, "rules": []}]},
        observation_fn=observe_model,
        author_global_fn=author,
        ab_judge_fn=judge,
        inspect_fn=lambda *_: {
            k: {"geometry": 0.95, "material": 0.96, "spatial": 0.93}
            for k in ["block", "region/east"]
        },
        independent_judge_fn=lambda brief, views, dynamic: {
            "overall": 0.9,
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
        backend_cfg={"sandbox": "landlock", "timeout_s": 45},
    )
    with pytest.raises(RuntimeError, match="simulated crash"):
        run_v5(run, "exhibition studio", cfg, drivers)
    done = run_v5(run, "exhibition studio", cfg, drivers, resume=True)
    assert done["status"] == "scored"
    assert (
        done["refinement_outcomes"][0]["visual_retry"]
        and done["refinement_outcomes"][0]["accepted"]
    )
    assert len(votes) == 3
    assert (run / "atlas/capture-bundle.json").exists()
    assert read(run / "experiment-report.json")["paired_q"]["profile"] == "p4-D"


def test_occlusion_requires_target_and_no_other_warning(tmp_path):
    from coworld.v5.p4_views import checked

    ir, _ = scene()
    cams = regression(ir)
    results = [
        {
            "name": c.name,
            "status": "uncertain",
            "target_node_id": "left",
            "visible_ratio": 1.0,
            "near_occluders": ["left"],
            "reasons": ["foreground_near_occlusion:left(1.00)"],
        }
        for c in cams
    ]
    results[0]["visible_ratio"] = 0.65
    # Ground support / adjacent context at frame edges may appear after the target in near_occluders.
    results[0]["near_occluders"] = ["left", "ground_slab", "rail_0"]
    results[1]["near_occluders"] = ["right", "left"]
    results[1]["reasons"] = ["foreground_near_occlusion:right(1.00)"]
    results[2]["reasons"].append("open_mesh_parity:left")
    results[3]["status"] = "invalid"
    b = SimpleNamespace(precheck_cameras=lambda *a, **kw: {"results": results})
    assert checked(b, tmp_path, tmp_path, ir, [(c, "left") for c in cams]) == [
        (cams[0], "left")
    ]
    # Heavily occluded close-ups (< 0.35 visibility) are still rejected.
    results[0]["visible_ratio"] = 0.2
    assert checked(b, tmp_path, tmp_path, ir, [(c, "left") for c in cams]) == []


def test_count_gaps_drive_detail_and_shared_views():
    from coworld.v5.requirements import Inventory, cameras, measure

    ir, _ = scene()
    inventory = Inventory(
        requirements=[
            {
                "index": 0,
                "rules": [
                    {
                        "subject": "exhibits",
                        "minimum": 2,
                        "instances": [{"subject_id": k} for k in ("left", "right")],
                    }
                ],
            }
        ]
    )
    coverage = {
        "left": {"per_view": {"close": 620}},
        "right": {"per_view": {"other": 240}},
    }
    gaps = measure(ir, inventory, coverage, [])
    assert gaps[0]["status"] == "unverified"
    rigs = cameras(ir, inventory, gaps=gaps)
    assert len(rigs) == 2
    for row in coverage.values():
        row["per_view"]["both"] = 560
    assert not cameras(ir, inventory, gaps=measure(ir, inventory, coverage, []))


def test_reference_tiers_and_single_video(tmp_path):
    from coworld.v5.p4_review import references, retention
    from coworld.workspace import filehash

    files = []
    for i in range(8):
        path = tmp_path / f"{i}.png"
        Image.new("RGB", (64, 64), (80, i, 180)).save(path)
        files.append(str(path))
    image = {
        "target_image": files[0],
        "allowed_uses": ["color"],
        "forbidden_uses": ["placement"],
    }
    video = {"keyframe_paths": files[1:6]}
    wm0 = {"shots": [{"image_path": files[7], "image_sha256": filehash(files[7])}]}
    refs = references(
        {"qwen_reference": image, "video_reference": video}, wm0, None, set(), []
    )
    assert [r["role"] for r in refs] == ["qwen_reference"] + ["video_reference"] * 3 + [
        "wm0"
    ]
    assert refs[0]["forbidden_uses"] == ["placement"]
    usage = {
        "selected": [refs[0]["sha256"]],
        "sent": [refs[0]["sha256"]],
        "committed": {"0.png": filehash(files[0])},
    }
    out = [{"target_id": "test", "reference_usage": usage, "changed_files": ["0.png"]}]
    assert retention(out, tmp_path)[0]["unchanged"] == ["0.png"]
    Path(files[0]).write_bytes(b"changed")
    assert retention(out, tmp_path)[0]["unchanged"] == []
    Path(files[7]).write_bytes(b"changed")
    with pytest.raises(Failure):
        references({}, wm0, None, set(), [])


def test_surgical_partition():
    ir, _ = scene()
    ir.nodes[1].prototype_id = "another"
    changed = ["assets/block.py", "assets/another.py"]
    assert independent(ir, changed, changed[:1])
    ir.nodes[1].support = ir.nodes[0].id
    assert not independent(ir, changed, changed[:1])


@pytest.mark.skipif(not shutil.which("blender"), reason="needs Blender")
def test_real_camera_curve_and_verified_visibility(tmp_path, monkeypatch):
    from coworld.v5.p4_camera import Choices, Curve, refine
    from coworld.v5.p4_views import resolve_visibility

    ir, plan = scene()
    ir.camera_graph = [
        {
            "points": [[0.0, 1.0, 10.0], [0.0, 1.5, 8.0], [0.0, 2.0, 6.0]],
            "target": [0.0, 0.5, 0.0],
            "frames": [1, 5, 9],
        }
    ]
    b = BlenderNativeBackend(
        {"sandbox": "landlock", "size": [160, 120], "samples": 1, "timeout_s": 60}
    )
    ws = tmp_path / "ws"
    b.assemble(ir, plan, ws)
    old = b.capture_views_and_masks(
        ws, tmp_path / "a", ir=ir, cameras=regression(ir)[:2]
    )
    new = old.model_copy(deep=True)
    assert resolve_visibility(b, ws, ws, tmp_path / "vis", ir, old, new, ["left"])
    assert old.cameras == new.cameras and len(old.cameras) > 2
    monkeypatch.setattr(
        "coworld.optimization.hero_refine.secrets.choice", lambda _: "A"
    )
    calls = []

    def judge(a, b, meta):
        assert meta["frames"] == [1, 3, 5, 7, 9]
        calls.append(1)
        return BlindABVerdict(
            winner="A" if len(calls) == 1 else "B",
            accepted=True,
            gain=0.15,
            spatial=0.95,
            other_scores={"spatial": 0.8},
        )

    c = Curve(
        track=0,
        points=[[0.0, 1.0, 10.0], [0.0, 1.7, 8.0], [0.0, 2.0, 6.0]],
        reason="improve framing",
    )
    chosen = []
    rows = refine(
        ir,
        b,
        ws,
        tmp_path / "trials",
        {},
        lambda *_: Choices(candidates=[c]),
        judge,
        2,
        lambda _, proposal: chosen.append(proposal),
    )
    assert rows[0].accepted and len(chosen) == 1
    assert (
        ir.camera_graph[0]["points"][1][1] == 1.5
        and chosen[0].camera_graph[0]["points"][1][1] == 1.7
    )


def test_measurement_below_verified_threshold_keeps_local_warning():
    ir, _ = scene()
    cap = SimpleNamespace(
        cameras=[1, 2],
        coverage={
            "left": {"verified_views": 2, "views": 2, "per_view": {"a": 700, "b": 760}},
            "right": {"verified_views": 0, "views": 1, "per_view": {"a": 210}},
        },
    )
    cfg = V5Config(arm="E3", p4="D")
    row = {"views": ["a"], "geometry": 0.2, "issues": ["damaged trim"]}
    entry = quality_map(ir, cfg, cap, {"right": row}).entries["block"]
    assert "right damaged trim" in entry.unresolved_issues
    assert entry.geometry.score is None


def test_no_rescue_formal_loss_or_existing_supplement(tmp_path):
    from coworld.v5.p4_views import formal_losses, resolve_visibility

    ir, _ = scene()
    cam = regression(ir)[0].model_copy(update={"track": 0})
    old = SimpleNamespace(
        cameras=[cam], coverage={"left": {"per_view": {cam.name: 620, "a": 550}}}
    )
    new = SimpleNamespace(coverage={"left": {"per_view": {cam.name: 0, "a": 550}}})
    assert formal_losses(old, new) == {"left"}
    assert not resolve_visibility(None, None, None, tmp_path, ir, old, new, ["left"])
    cam.track = None
    cam.name = "visibility_0_0"
    assert not resolve_visibility(None, None, None, tmp_path, ir, old, new, ["left"])


def test_camera_change_cannot_modify_other_scene_content():
    from coworld.v5.p4_camera import unchanged_scene

    data = {
        "signatures": {"1": {"mesh": "one"}},
        "environment": {"light": 1},
        "samples": [
            {"frame": 1, "motion": {"subject": 1}, "cameras": {"0": 1, "1": 2}}
        ],
    }
    new = dict(data, samples=[dict(data["samples"][0], cameras={"0": 2, "1": 2})])
    assert unchanged_scene(data, new, 0)
    assert not unchanged_scene(data, new, 1)
    for key in ("signatures", "environment", "samples"):
        assert not unchanged_scene(data, dict(new, **{key: {}}), 0)


def test_comparison_rejects_unpaired_runs(monkeypatch):
    from coworld.v5 import p4_compare

    monkeypatch.setattr(
        p4_compare,
        "summarize",
        lambda name: ((name, {}, "offline_mock"), {"profile": name}),
    )
    with pytest.raises(Failure, match="different baseline"):
        p4_compare.compare(["p3", "p4-A"])


def test_live_adapter_uses_ordered_pairs_masks_and_reference_receipt(
    tmp_path, monkeypatch
):
    from coworld.adapters.codex import CodexAgent
    from coworld.v5.live_drivers import make_live_drivers
    from coworld.workspace import filehash

    ir, _ = scene()
    model = {"model": "mock", "effort": "medium", "timeout_s": 1}
    cfg = V5Config(
        arm="E3", p4="D", model_config_frozen={"judge": model, "author": model}
    )
    drivers = make_live_drivers(tmp_path, cfg)
    write(tmp_path / "case.json", {"must_have": ["exhibits"]})
    a, b = {}, {}
    for i in range(9):
        for group, color in ((a, 50), (b, 70)):
            path = tmp_path / f"{color}_{i}.png"
            Image.new("RGB", (48, 32), (color, i, 30)).save(path)
            group[f"v{i}"] = str(path)
    calls = []

    def invoke(self, stage, root, log, payload, *, images, **kwargs):
        ctx = payload["input"]
        calls.append((stage, len(images)))
        if stage == "p4_compare":
            assert ctx["A"] == ctx["B"]
            assert [filehash(p) for p in images] == [
                filehash(v[k]) for v in (a, b) for k in ctx["A"]
            ]
            assert ctx["frames"] == [int(k[1:]) + 1 for k in ctx["A"]]
            return {
                "pairs": [
                    {
                        "view": k,
                        "A": {"material": 0.6},
                        "B": {"material": 0.8},
                        "confidence": 0.92,
                        "evidence": "visible grain",
                    }
                    for k in ctx["A"]
                ]
            }
        if stage == "p4_inspect":
            return {
                "scores": {
                    "left": {
                        "views": ["v0"],
                        "confidence": {"material": 0.85},
                        "material": 0.5,
                    },
                    "right": {
                        "views": ["v0"],
                        "confidence": {"material": 0.9},
                        "material": 0.6,
                    },
                }
            }
        assert stage == "v5_build" and str(tmp_path) not in str(ctx)
        assert ctx["reference_selection"][0]["path"] == "attachment_1"
        assert filehash(images[1]) == filehash(b["v2"])
        return {"files": {}}

    monkeypatch.setattr(CodexAgent, "invoke", invoke)
    verdict = drivers.ab_judge_fn(
        a, b, {"weights": weights("material"), "frames": list(range(1, 10))}
    )
    assert verdict.accepted and verdict.winner == "B"
    cap = {
        "rgb_paths": {"v0": a["v0"]},
        "cameras": [{"name": "v0", "frame": 1}],
        "temporal": {},
        "coverage": {
            "left": {"per_view": {"v0": 560}},
            "right": {"per_view": {"v0": 0}},
        },
    }
    result = drivers.inspect_fn(ir, cap, tmp_path, None)
    assert list(result) == ["left"] and result["left"]["material"] == 0.5
    (tmp_path / "module.py").write_text("pass")
    ref = {"role": "scheduled", "path": b["v2"], "sha256": filehash(b["v2"])}
    packet = {
        "real_views": cap["rgb_paths"],
        "allowed_paths": ["module.py"],
        "reference_selection": [ref],
    }
    assert ref["sha256"] in drivers.author_hero_fn(packet, tmp_path)
    assert calls == [
        ("p4_compare", 16),
        ("p4_compare", 2),
        ("p4_inspect", 1),
        ("v5_build", 2),
    ]
    Path(ref["path"]).write_bytes(b"changed")
    with pytest.raises(Failure, match="selected reference changed"):
        drivers.author_hero_fn(packet, tmp_path)


def test_visibility_repair_retries_candidate_once_and_preserves_parent(tmp_path):
    from coworld.optimization.hero_refine import transact
    from coworld.v5.p4_review import EditReview

    ir, plan = scene()
    ws = tmp_path / "workspace"
    path = "assets/block.py"
    (ws / "assets").mkdir(parents=True)
    (ws / path).write_text("version = 0")
    cam = regression(ir)[0].model_copy(update={"track": 0})

    def capture(pixels):
        return SimpleNamespace(
            cameras=[cam],
            coverage={"left": {"pixels": pixels, "per_view": {cam.name: pixels}}},
        )

    def gates(folder, *_, **kwargs):
        checks = {
            "blender_reopen_and_bvh": {
                "signatures": {"1": {"left": (folder / path).read_text()}}
            }
        }
        return SimpleNamespace(passed=True, checks=checks)

    def render(*_, **kwargs):
        return capture(0)

    calls = []

    def edit(packet, folder):
        calls.append((folder / path).read_text())
        if len(calls) == 2:
            assert packet["repair"]["lost_visibility"]["left"][cam.name] == 650
        (folder / path).write_text(f"version = {len(calls)}")

    review = EditReview(V5Config(arm="Q3", p4="B"), None, {}, None, {})
    result = transact(
        ir=ir,
        plan=plan,
        backend=SimpleNamespace(validate_gates=gates, capture_views_and_masks=render),
        ws=ws,
        wd=tmp_path / "edit",
        packet={},
        allowed={path},
        author=edit,
        judge=None,
        before=capture(650),
        stage="hero_refine",
        target="block",
        qm=None,
        max_repairs=2,
        p4=review,
    )
    assert result.status == "reverted_gate" and result.gate_errors == [
        "lost visibility",
        "left",
    ]
    assert (
        calls == ["version = 0", "version = 1"]
        and (ws / path).read_text() == "version = 0"
    )


def test_blind_motion_evidence_is_track_and_batch_local():
    from coworld.v5.p4_judge import assessable_motion, camera_sequences

    ir, _ = scene()
    camera, other = regression(ir)[:2]
    cameras = [camera, other, camera.model_copy(update={"frame": 9})]
    frames = [c.frame for c in cameras]
    sequences = camera_sequences(cameras)
    assert assessable_motion(frames, sequences) == {0, 2}
    assert not assessable_motion(frames[:2], sequences[:2])
    assert not assessable_motion(frames, [])
