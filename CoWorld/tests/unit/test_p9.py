"""P9 contract tests with a real Blender process and deterministic local media doubles."""

import runpy
import shutil
from pathlib import Path

import pytest

from coworld.v5 import V5Config, V5Drivers, run_v5
from coworld.v5.p9.media import Caption
from coworld.v5.wm0_ideation import P9ConceptPlan
from coworld.workspace import Failure, read

fixture = runpy.run_path(str(Path(__file__).with_name("test_v531_review3.py")))


def concepts(_):
    return P9ConceptPlan(
        rationale="Test concept",
        shared_style_anchor="neutral limestone",
        shots=[{"shot_id": "main", "prompt": "A courtyard beacon"}],
    )


def caption():
    return {
        "summary": "A slow push in.",
        "detailed_description": "A limestone tower. [Shot 1] "
        + "A pale limestone courtyard fills the entire camera frame. " * 40,
        "overall_soundscape": "Light wind.",
    }


@pytest.mark.skipif(
    not all(shutil.which(k) for k in ("blender", "ffmpeg", "ffprobe")),
    reason="needs Blender & ffmpeg",
)
@pytest.mark.parametrize("arm", ["E3", "Q3"])
def test_p9_delivery(tmp_path, arm):
    cfg = V5Config(
        arm=arm,
        p9=True,
        p9_actions=3,
        flux_mock=True,
        qwen_mock=True,
        video_mock=True,
        blender_capture_size=[128, 96],
        blender_capture_samples=1,
        max_capture_attempts=1,
    )
    calls = []

    def observe(stage, data, schema, images, check=None):
        calls.append(stage)
        answers = {
            "p9_concepts": {
                "direction": "neutral",
                "adopt": {"main": "proportions"},
                "exclusions": [],
            },
            "p9_gaps": {
                "priorities": [
                    {
                        "owner": "courtyard",
                        "evidence": "overview",
                        "correction": "warmer",
                        "verification": "rear",
                    }
                ],
                "ignored_reference_changes": [],
            },
            "p9_leaf": {"source": fixture["HERO_V1"], "interfaces": "ground"},
            "p9_assemble": {"interfaces": "fits"},
            "p9_qwen": {"prompt": "Add soft limestone grain.", "preserve": ["beacon"]},
            "p9_pick": {"selected": 0, "feedback": "aligned"},
            "p9_solar": caption(),
            "p9_action": {
                "action": "edit",
                "targets": ["hero_beacon"],
                "goal": "change stone",
                "memory": "limestone",
                "unresolved": [],
            },
            "p9_edit": {
                "rationale": "warm",
                "sources": {
                    "hero_beacon": fixture["HERO_V1"].replace("0.45,", "0.56,")
                },
            },
            "p9_review": {
                "decision": "COMPLETE",
                "evidence": "warmer",
                "next_step": "inspect rear",
                "unresolved": [],
            },
            "p9_tour": {
                "rationale": "rear",
                "cameras": [
                    {"name": "rear", "position": [2, 3, -7], "target": [0, 1, 0]}
                ],
            },
            "p9_signoff": {"complete": True, "evidence": "checked", "unresolved": []},
        }
        if stage == "p9_action" and calls.count(stage) == 1:
            raise Failure("blocked_live", "synthetic disconnection")
        if arm == "Q3" and stage == "p9_review" and calls.count(stage) == 1:
            answers[stage]["decision"] = "REVISE"
        if arm == "Q3" and stage == "p9_edit" and calls.count(stage) == 2:
            assert "0.56," in data["current_sources"]["hero_beacon"]
            answers[stage]["sources"]["hero_beacon"] = fixture["HERO_V1"].replace(
                "0.45,", "0.65,"
            )
        if stage == "p9_pick" and arm == "E3":
            answers[stage]["selected"] = None if calls.count(stage) == 1 else 1
        obj = schema(**answers[stage])
        return check(obj) if check else obj

    drivers = V5Drivers(
        plan_fn=lambda *_: (fixture["_plan"](), fixture["_ir"](), fixture["_style"]()),
        wm0_plan_fn=concepts,
        observation_fn=observe,
        independent_judge_fn=fixture["_ok_judge"],
        requirements_fn=lambda ctx: {"requirements": [{"index": 0, "rules": []}]},
        backend_cfg={"sandbox": "landlock", "timeout_s": 90},
    )
    with pytest.raises(Failure, match="synthetic disconnection"):
        run_v5(tmp_path, fixture["PROMPT"], cfg, drivers)
    first = read(tmp_path / "v5-state.json")
    assert "synthetic disconnection" in first["error"], first["error"]
    state = run_v5(tmp_path, None, cfg, drivers, resume=True)
    assert state["status"] == "scored", state["error"]
    assert calls.count("p9_leaf") == 1
    assert calls.count("p9_qwen") == (2 if arm == "E3" else 1)
    assert calls.count("p9_solar") == int(arm == "E3")
    report = read(tmp_path / "experiment-report.json")
    assert report["paired_q"]["profile"] == "p9"
    assert report["guidance"] == "offline_mock"
    assert state["stop_decision"]["reason"] == "model_complete"
    assert state["refinement_outcomes"][-1]["accepted"]
    assert calls.count("p9_concepts") == calls.count("p9_gaps") == 1
    if arm == "Q3":
        assert state["refinement_outcomes"][0]["status"] == "revise"
    assert read(tmp_path / "p9/final-roam.json")["custom_views"] == 1
    if arm == "E3":
        record = read(tmp_path / "p9/reference/global/reference.json")
        assert record["image"].endswith("qwen-1.png")
        assert (
            record["solar"]["receipt"]["first_frame_sha256"]
            == record["choices"][1]["hashes"][record["image"]]
        )
        text = (tmp_path / "p9/reference/global/solar/prompt.txt").read_text()
        assert text == Caption(**caption()).full()


def test_profile_and_six_concepts(tmp_path):
    from coworld.guidance import FluxDevConfig, FluxDevT2IAdapter
    from coworld.v5.wm0_ideation import WM0ConceptPlan, run_flux_wm0_ideation

    cfg = V5Config(arm="E3", p9=True)
    assert cfg.p3 and cfg.enable_wm0 and cfg.fast and cfg.perf
    assert cfg.blender_capture_size == [896, 512]
    assert V5Config.model_validate(cfg.model_dump()) == cfg
    assert "p9" not in V5Config(arm="Q3", p8=True).model_dump()
    for other in [
        {"arm": "E2"},
        {"arm": "E3", "p8": True},
        {"arm": "Q3", "shared_s3_baseline": "x"},
    ]:
        with pytest.raises(ValueError):
            V5Config(p9=True, **other)
    data = concepts(None).model_dump()
    data["shots"].extend(
        {"shot_id": f"extra{i}", "prompt": "visible joint", "purpose": "hero_craft"}
        for i in range(5)
    )
    with pytest.raises(ValueError):
        WM0ConceptPlan.model_validate(data)
    args = {
        "adapter": FluxDevT2IAdapter(
            FluxDevConfig(mock=True, gpu_lock_path=str(tmp_path / "lock"))
        ),
        "out_dir": tmp_path,
        "brief": {"prompt": "Toy"},
        "intent": {},
        "p9": True,
    }
    bundle = run_flux_wm0_ideation(wm0_plan_fn=lambda _: data, **args)
    assert len(bundle["shots"]) == 6
    assert (
        run_flux_wm0_ideation(wm0_plan_fn=lambda _: pytest.fail("repeat"), **args)
        == bundle
    )


def test_recursive_groups_and_subtree_translation(tmp_path, monkeypatch):
    from coworld.v5.p9.holons import construct, owners, plan_groups, translate

    monkeypatch.setenv("COWORLD_LLM_CONCURRENCY", "2")
    seed = fixture["_ir"]()
    plan = fixture["_plan"]()
    model = seed.nodes[0]
    group = model.model_copy(
        update={
            "id": "assembly",
            "authoring_mode": "group",
            "prototype_id": None,
            "needs_subdivision": True,
        }
    )
    seed.nodes = [
        group,
        group.model_copy(update={"id": "sibling", "base": [6.0, 0.0, 0.0]}),
    ]

    def expand(stage, ctx, schema, check):
        parent = ctx["parent"]
        member = model.model_copy(
            update={
                "id": f"block_{parent}",
                "parent": parent,
                "depth": 2,
                "base": ctx["members"][0]["base"],
            }
        )
        return check(schema(children=[member], rationale="contact"))

    scene = plan_groups(tmp_path, seed, plan, expand)
    assert len(scene.nodes) == 4
    assert not any(n.needs_subdivision for n in scene.nodes)
    order = []

    def pose(stage, ctx, schema, pictures, check):
        order.append(ctx["parent"])
        assert ctx["measured"]["revision"] == "tested"
        return check(schema(interfaces="stable"))

    construct(
        tmp_path,
        scene,
        plan,
        pose,
        {"hero_beacon": {"interfaces": "base"}},
        {"hero_beacon": "module"},
        lambda ir: ({"revision": "tested"}, []),
    )
    assert set(order[:2]) == {"assembly", "sibling"}
    assert order[2:] == ["courtyard", "@scene"]
    assert owners(scene, ["hero_beacon"], [])["owner"] == "courtyard"
    scene.motion_graph = [
        {"node_id": "block_assembly", "points": [[0, 0, 0], [0, 0, 2]]}
    ]
    translate(scene, {"assembly": [1, 0, 0]})
    assert scene.nodes[2].base == [1, 0, 0]
    assert scene.motion_graph[0]["points"][-1] == [1, 0, 2]
    with pytest.raises(Failure, match="ambiguous"):
        translate(scene, {"assembly": [1, 0, 0], "block_assembly": [1, 0, 0]})


def test_negative_contracts(tmp_path):
    from coworld.backends import CameraSpec
    from coworld.v5.p9.versions import Edit, apply, artifacts, validate
    from coworld.v5.p9.workflow import poses

    ir = fixture["_ir"]()
    plan = fixture["_plan"]()
    with pytest.raises(ValueError, match="unknown asset"):
        apply(ir, {}, Edit(sources={"../scene_main": "no"}, rationale="external"), plan)
    with pytest.raises(Failure, match="outside_region"):
        apply(
            ir,
            {},
            Edit(translations={"beacon_01": [30, 0, 0]}, rationale="invalid"),
            plan,
        )
    assert ir.nodes[0].base == [0, 0, 0]
    cam = CameraSpec(name="valid", position=[0, 1, 4], target=[0, 0, 0])
    with pytest.raises(ValueError):
        poses([cam, cam])
    for text in [
        "[Shot 1] too short",
        "test " * 360 + "[Shot 2]",
        "[Shot 1] <Video 1> " + "world " * 360,
    ]:
        with pytest.raises(ValueError):
            Caption(**dict(caption(), detailed_description=text))
    path = tmp_path / "evidence"
    path.write_text("a")
    recorded = {"hashes": artifacts([path])}
    path.write_text("b")
    with pytest.raises(Failure, match="changed P9"):
        validate(recorded)


def test_rejected_batch_reopens_on_resume_without_substitution(tmp_path):
    from types import SimpleNamespace

    from PIL import Image

    from coworld.v5.p9.media import reference

    cache = {}

    def receipt(key, fn):
        if key not in cache:
            cache[key] = fn()
        return cache[key]

    src = tmp_path / "structure.png"
    Image.new("RGB", (24, 24), "gray").save(src)
    edits = []

    class Daemon:
        def edit(self, *, image, prompt, out, seed):
            assert image == src
            edits.append(out)
            Image.new("RGB", (24, 24), (0, seed, 0)).save(out)

    def ask(stage, ctx, schema, files, **kw):
        if stage == "p9_qwen":
            return schema(prompt="Detailed edges", preserve=["silhouette"])
        assert stage == "p9_pick"
        return schema(
            selected=1 if len(edits) == 3 else None, feedback="Inspect silhouette"
        )

    args = (
        tmp_path,
        "local",
        SimpleNamespace(
            revisions={"a": (fixture["_ir"](), {}, None)},
            cfg=SimpleNamespace(max_failed_repairs=1, qwen_mock=True),
            receipt=receipt,
        ),
        "a",
        SimpleNamespace(
            rgb_paths={"view": str(src)}, cameras=[SimpleNamespace(name="view")]
        ),
        ask,
        Daemon(),
        None,
        None,
        "inspect",
        False,
    )
    with pytest.raises(Failure, match="no model-selected"):
        reference(*args)
    assert len(edits) == 2
    selected = reference(*args)
    assert selected["decision"]["selected"] == 2
    assert selected["image"] == str(edits[-1])
    assert reference(*args) == selected
    assert len(edits) == 3
    edits[-1].write_bytes(b"stale")
    with pytest.raises(Failure, match="changed P9 evidence"):
        reference(*args)


def test_p9_serial_downshift(tmp_path, monkeypatch):
    from threading import get_ident

    from coworld.v5.p9.holons import wave
    from coworld.workspace import write

    monkeypatch.setenv("COWORLD_LLM_CONCURRENCY", "4")
    write(tmp_path / "p9/serial.json", {"reason": "rate_limit_or_5xx"})
    assert wave(tmp_path, ["b", "a"], lambda _: get_ident()) == {
        "a": get_ident(),
        "b": get_ident(),
    }
