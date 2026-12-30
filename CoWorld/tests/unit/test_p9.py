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
    import time
    from threading import get_ident

    from coworld.v5.live_drivers import _effective_effort
    from coworld.v5.p9.holons import wave
    from coworld.workspace import write

    monkeypatch.setenv("COWORLD_LLM_CONCURRENCY", "4")
    write(tmp_path / "p9/serial.json", {"reason": "rate_limit_or_5xx"})
    assert wave(tmp_path, ["b", "a"], lambda _: get_ident()) == {
        "a": get_ident(),
        "b": get_ident(),
    }
    # Expired cooldown automatically restores concurrency.
    write(
        tmp_path / "p9/serial.json",
        {"reason": "rate_limit_or_5xx", "until": time.time() - 5.0},
    )
    from coworld.v5.p9.holons import _serial_active

    assert not _serial_active(tmp_path)
    assert _effective_effort("p9_pick", "high") == "low"
    assert _effective_effort("p9_action", "high") == "medium"
    assert _effective_effort("p9_edit", "high") == "high"
    assert _effective_effort("p9_leaf", "high") == "high"


def test_p9_apply_rejects_syntax_error_and_caption_word_bounds():
    from coworld.v5.p9.versions import Edit, apply

    ir = fixture["_ir"]()
    plan = fixture["_plan"]()
    with pytest.raises(ValueError, match="hero_beacon"):
        apply(
            ir,
            {"hero_beacon": fixture["HERO_V1"]},
            Edit(sources={"hero_beacon": "def broken(:\n    pass"}, rationale="syntax"),
            plan,
        )
    # 250-word caption is now accepted (within 220..600), while 50-word still fails.
    mid = "[Shot 1] " + "Weathered limestone walls reflect warm sunlight along the water. " * 30
    assert Caption(**dict(caption(), detailed_description=mid)).detailed_description == mid
    short = "[Shot 1] " + "Short shot. " * 20
    with pytest.raises(ValueError, match="220–600"):
        Caption(**dict(caption(), detailed_description=short))


@pytest.mark.skipif(
    not all(shutil.which(k) for k in ("blender", "ffmpeg", "ffprobe")),
    reason="needs Blender & ffmpeg",
)
def test_p9_geometry_only_edit_skips_render_and_invalid_edit_replays(tmp_path):
    cfg = V5Config(
        arm="Q3",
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
        if stage == "p9_concepts":
            obj = schema(direction="neutral", adopt={"main": "proportions"}, exclusions=[])
        elif stage == "p9_gaps":
            obj = schema(
                priorities=[
                    {
                        "owner": "courtyard",
                        "evidence": "overview",
                        "correction": "adjust geometry then finish",
                        "verification": "rear",
                    }
                ],
                ignored_reference_changes=[],
            )
        elif stage == "p9_leaf":
            obj = schema(source=fixture["HERO_V1"], interfaces="ground")
        elif stage == "p9_assemble":
            # Bottom-up assembly must run geometry-only without Cycles render images (only concepts).
            assert data["evidence_count"] == 0
            obj = schema(interfaces="fits")
        elif stage == "p9_qwen":
            obj = schema(prompt="Add soft limestone grain.", preserve=["beacon"])
        elif stage == "p9_pick":
            obj = schema(selected=0, feedback="aligned")
        elif stage == "p9_action":
            n = calls.count("p9_action")
            if n == 1:
                obj = schema(
                    action="edit",
                    targets=["hero_beacon"],
                    goal="first geometry staging edit without rendering",
                    render_review=False,
                    memory="stage geom",
                    unresolved=["finish"],
                )
            elif n == 2:
                obj = schema(
                    action="edit",
                    targets=["hero_beacon"],
                    goal="trigger cached invalid_response then crash on next action",
                    render_review=True,
                    memory="retry",
                    unresolved=["finish"],
                )
            else:
                if n == 3 and not (tmp_path / "crashed_once").exists():
                    (tmp_path / "crashed_once").write_text("1")
                    raise Failure("blocked_live", "crash after invalid_response edit")
                obj = schema(
                    action="edit",
                    targets=["hero_beacon"],
                    goal="visually review staged geometry",
                    render_review=True,
                    memory="finalize",
                    unresolved=[],
                )
        elif stage == "p9_edit":
            n = calls.count("p9_edit")
            if n == 1:
                obj = schema(
                    rationale="geometry tweak only",
                    sources={"hero_beacon": fixture["HERO_V1"].replace("0.45,", "0.52,")},
                )
            elif n == 2:
                raise Failure("invalid_response", "synthetic bad edit payload")
            else:
                assert "0.52," in data["current_sources"]["hero_beacon"]
                obj = schema(
                    rationale="final polish",
                    sources={"hero_beacon": fixture["HERO_V1"].replace("0.45,", "0.60,")},
                )
        elif stage == "p9_review":
            obj = schema(decision="COMPLETE", evidence="clean", next_step="roam", unresolved=[])
        elif stage == "p9_tour":
            obj = schema(
                rationale="rear",
                cameras=[{"name": "rear", "position": [2, 3, -7], "target": [0, 1, 0]}],
            )
        elif stage == "p9_signoff":
            obj = schema(complete=True, evidence="checked", unresolved=[])
        else:
            raise AssertionError(f"unexpected stage {stage}")
        return check(obj) if check else obj

    drivers = V5Drivers(
        plan_fn=lambda *_: (fixture["_plan"](), fixture["_ir"](), fixture["_style"]()),
        wm0_plan_fn=concepts,
        observation_fn=observe,
        independent_judge_fn=fixture["_ok_judge"],
        requirements_fn=lambda ctx: {"requirements": [{"index": 0, "rules": []}]},
        backend_cfg={"sandbox": "landlock", "timeout_s": 90},
    )
    with pytest.raises(Failure, match="crash after invalid_response edit"):
        run_v5(tmp_path, fixture["PROMPT"], cfg, drivers)
    # On resume, action 1's invalid_response must replay deterministically without re-calling p9_edit!
    edit_calls_before_resume = calls.count("p9_edit")
    assert edit_calls_before_resume == 2
    state = run_v5(tmp_path, None, cfg, drivers, resume=True)
    assert state["status"] == "scored", state["error"]
    assert calls.count("p9_edit") == 3
    assert calls.count("p9_review") == 1
    history = read(tmp_path / "p9/action-history.json")
    assert history[0].get("skipped_render") is True
    assert state["refinement_outcomes"][0]["status"] == "staged_geometry"
    assert state["refinement_outcomes"][1]["status"] == "reverted_invalid_response"
    assert state["refinement_outcomes"][2]["accepted"] is True


@pytest.mark.skipif(not shutil.which("blender"), reason="needs Blender")
def test_blender_opt_in_gpu_capture_uses_lock_and_falls_back_cleanly(tmp_path, monkeypatch):
    import ctypes
    from coworld.backends import BlenderNativeBackend, CameraSpec
    from coworld.guidance.qwen_daemon import QwenDaemonClient
    from coworld.workspace import lock

    monkeypatch.setenv("COWORLD_BLENDER_GPU", "1")
    lock_file = tmp_path / "gpu.lock"
    backend = BlenderNativeBackend(dict(sandbox="landlock", samples=1))
    backend.gpu_lock_path = lock_file
    ws = tmp_path / "scene"
    ir = fixture["_ir"]()
    plan = fixture["_plan"]()
    backend.assemble(ir, plan, ws, custom_sources={"hero_beacon": fixture["HERO_V1"]})
    # build must NEVER touch the GPU lock.
    assert not lock_file.exists()

    # 1. Active Qwen daemon holding gpu_lock_path must be proactively evicted before Cycles GPU capture (no deadlock!).
    daemon = QwenDaemonClient(mock=True, gpu_lock_path=lock_file)
    daemon.start()
    assert daemon._proc is not None and daemon._gpu_lock_cm is not None
    cap = backend.capture_views_and_masks(
        ws,
        tmp_path / "gpu-cap",
        ir=ir,
        cameras=[CameraSpec(name="main", position=[0, 2, 6], target=[0, 1, 0], fov=50)],
        width=96,
        height=64,
        samples=1,
        denoise=True,
    )
    assert daemon._proc is None and daemon._gpu_lock_cm is None
    assert lock_file.exists()
    assert read(tmp_path / "gpu-cap/capture-request.json").get("use_gpu") is True
    assert "main" in cap.rgb_paths and "main" in cap.mask_paths
    cap_report = read(tmp_path / "gpu-cap/blender-capture.json")
    # If this host has a working CUDA GPU, verify real hardware GPU capture succeeded inside Landlock!
    host_has_cuda = False
    try:
        lib = ctypes.CDLL("libcuda.so.1")
        if lib.cuInit(0) == 0:
            cnt = ctypes.c_int(0)
            if lib.cuDeviceGetCount(ctypes.byref(cnt)) == 0 and cnt.value > 0:
                host_has_cuda = True
    except Exception:
        pass
    if host_has_cuda:
        assert cap_report.get("cycles_device") in ("OPTIX", "CUDA"), cap_report
        assert len(cap_report.get("cycles_gpu_names") or []) >= 1, cap_report

    # 2. External GPU lock contention must time out cleanly and fall back to CPU without blocking.
    backend_short = BlenderNativeBackend(dict(sandbox="landlock", samples=1, gpu_lock_timeout_s=0.25))
    backend_short.gpu_lock_path = lock_file
    with lock(lock_file):
        cap_cpu = backend_short.capture_views_and_masks(
            ws,
            tmp_path / "gpu-fallback",
            ir=ir,
            cameras=[CameraSpec(name="main", position=[0, 2, 6], target=[0, 1, 0], fov=50)],
            width=96,
            height=64,
            samples=1,
            denoise=True,
        )
    assert "main" in cap_cpu.rgb_paths
    assert "falling back to CPU" in (tmp_path / "gpu-fallback/capture.log").read_text()
    assert read(tmp_path / "gpu-fallback/blender-capture.json").get("cycles_device") == "CPU"


@pytest.mark.skipif(not shutil.which("blender"), reason="needs Blender")
def test_p9_revision_bound_images_review_action_and_tiered_capture(tmp_path):
    """Verify:
    - geometry-only edit stages pending while marking attached renders stale (images_revision != revision)
    - qwen after unstaged render forces fresh full-tier render of the NEW revision (not stale image)
    - inspect captures at draft tier (<=512x288, samples<=4)
    - independent review action commits multi-step geometry edits in one visual pass
    """
    cfg = V5Config(
        arm="Q3",
        p9=True,
        p9_actions=5,
        flux_mock=True,
        qwen_mock=True,
        blender_capture_size=[640, 360],
        blender_capture_samples=6,
        max_capture_attempts=1,
    )
    action_contexts = []
    review_calls = 0

    def observe(stage, data, schema, images, check=None):
        nonlocal review_calls
        if stage == "p9_action":
            action_contexts.append(
                {
                    "revision": data["revision"],
                    "images_revision": data["images_revision"],
                    "images_tier": data["images_tier"],
                    "images_stale": data["images_stale"],
                    "has_warning": "images_warning" in data,
                }
            )
            step = len(action_contexts) - 1
            if step == 0:
                ans = {
                    "action": "edit",
                    "goal": "Geometry-only tweak 1",
                    "targets": ["hero_beacon"],
                    "render_review": False,
                    "memory": "stage draft 1",
                    "unresolved": [],
                }
            elif step == 1:
                ans = {
                    "action": "qwen",
                    "goal": "Study new revision without explicit cameras",
                    "memory": "refresh ref on new draft",
                    "unresolved": [],
                }
            elif step == 2:
                ans = {
                    "action": "inspect",
                    "goal": "Fast draft-tier check",
                    "cameras": [
                        {"name": "draft_cam", "position": [0, 2, 7], "target": [0, 1, 0], "fov": 50}
                    ],
                    "memory": "inspect draft",
                    "unresolved": [],
                }
            elif step == 3:
                ans = {
                    "action": "review",
                    "goal": "Formally review and commit staged draft",
                    "memory": "review pending",
                    "unresolved": [],
                }
            else:
                ans = {
                    "action": "complete",
                    "goal": "Done",
                    "memory": "done",
                    "unresolved": [],
                }
        elif stage == "p9_edit":
            ans = {
                "rationale": "Slightly widen shaft",
                "sources": {"hero_beacon": fixture["HERO_V1"].replace("0.45,", "0.55,")},
            }
        elif stage == "p9_review":
            review_calls += 1
            ans = {
                "decision": "KEEP",
                "evidence": "Staged draft looks clean",
                "next_step": "Complete",
                "unresolved": [],
            }
        else:
            answers = {
                "p9_concepts": {"direction": "neutral", "adopt": {"main": "proportions"}, "exclusions": []},
                "p9_leaf": {"source": fixture["HERO_V1"], "interfaces": "base"},
                "p9_assemble": {"translations": {}, "interfaces": "grounded", "issues": []},
                "p9_qwen": {"prompt": "Keep structure", "preserve": ["beacon"]},
                "p9_pick": {"selected": 0, "feedback": "Acceptable"},
                "p9_gaps": {"priorities": [], "ignored_reference_changes": []},
                "p9_tour": {
                    "cameras": [{"name": "end", "position": [0, 2, 7], "target": [0, 1, 0], "fov": 50}],
                    "rationale": "Final check",
                },
                "p9_signoff": {"complete": True, "evidence": "Passed", "unresolved": []},
            }
            ans = answers[stage]
        parsed = schema.model_validate(ans)
        return check(parsed) if check else parsed

    drivers = V5Drivers(
        plan_fn=lambda *_: (fixture["_plan"](), fixture["_ir"](), fixture["_style"]()),
        wm0_plan_fn=concepts,
        observation_fn=observe,
        independent_judge_fn=fixture["_ok_judge"],
        requirements_fn=lambda ctx: {"requirements": [{"index": 0, "rules": []}]},
        backend_cfg={"sandbox": "landlock", "timeout_s": 90},
    )
    state = run_v5(tmp_path, fixture["PROMPT"], cfg, drivers)
    assert state["status"] == "scored", state["error"]
    assert review_calls == 1
    # Action 0 started on initial revision with fresh full renders.
    assert action_contexts[0]["images_stale"] is False
    # Action 1 saw the unstaged geometry revision B, with images_revision still A and images_stale=True!
    assert action_contexts[1]["revision"] != action_contexts[0]["revision"]
    assert action_contexts[1]["images_revision"] == action_contexts[0]["revision"]
    assert action_contexts[1]["images_stale"] is True
    assert action_contexts[1]["has_warning"] is True
    # Action 1 ran qwen on revision B -> global and local-1 must have different revisions AND different source PNGs!
    global_ref = read(tmp_path / "p9/reference/global/reference.json")
    local_ref = read(tmp_path / "p9/reference/local-1/reference.json")
    assert global_ref["revision"] != local_ref["revision"]
    assert global_ref["source"] != local_ref["source"]
    # Action 2 ran inspect -> Action 3 saw draft tier (512x288, samples=4)!
    assert action_contexts[3]["images_tier"] == "draft"
    draft_reqs = [
        read(p)
        for p in (tmp_path / "p9/views").glob("*/capture-request.json")
        if any(c.get("name") == "draft_cam" for c in read(p).get("cameras", []))
    ]
    assert draft_reqs and draft_reqs[0]["width"] == 512 and draft_reqs[0]["height"] == 288
    assert draft_reqs[0]["samples"] == 4
    # Action 3 ran independent review -> KEEP committed the draft!
    assert any(o.get("status") == "keep" and o.get("accepted") for o in state["refinement_outcomes"])


@pytest.mark.skipif(not shutil.which("blender"), reason="needs Blender")
def test_p9_review_invalid_response_replays_deterministically_on_resume(tmp_path):
    """If p9_review fails with invalid_response and the run later crashes, resume must replay
    reverted_invalid_response without re-calling p9_review or changing the verdict."""
    cfg = V5Config(
        arm="Q3",
        p9=True,
        p9_actions=2,
        flux_mock=True,
        qwen_mock=True,
        blender_capture_size=[128, 96],
        blender_capture_samples=1,
        max_capture_attempts=1,
    )
    calls = []
    crashed = {"done": False}

    def observe(stage, data, schema, images, check=None):
        calls.append(stage)
        if stage == "p9_action":
            n = calls.count("p9_action")
            if n == 2 and not crashed["done"]:
                crashed["done"] = True
                raise Failure("blocked_live", "simulated crash after p9_review failure")
            ans = (
                {
                    "action": "edit",
                    "goal": "Visual edit whose review fails",
                    "targets": ["hero_beacon"],
                    "render_review": True,
                    "memory": "try edit",
                    "unresolved": [],
                }
                if n == 1
                else {
                    "action": "complete",
                    "goal": "Finish after failed review",
                    "memory": "done",
                    "unresolved": [],
                }
            )
        elif stage == "p9_edit":
            ans = {"rationale": "Tweak", "sources": {"hero_beacon": fixture["HERO_V1"].replace("0.45,", "0.55,")}}
        elif stage == "p9_review":
            if calls.count("p9_review") == 1:
                raise Failure("invalid_response", "malformed review payload")
            ans = {
                "decision": "COMPLETE",
                "evidence": "Should never be reached on resume",
                "next_step": "Done",
                "unresolved": [],
            }
        else:
            answers = {
                "p9_concepts": {"direction": "neutral", "adopt": {"main": "proportions"}, "exclusions": []},
                "p9_leaf": {"source": fixture["HERO_V1"], "interfaces": "base"},
                "p9_assemble": {"translations": {}, "interfaces": "grounded", "issues": []},
                "p9_qwen": {"prompt": "Keep structure", "preserve": ["beacon"]},
                "p9_pick": {"selected": 0, "feedback": "Acceptable"},
                "p9_gaps": {"priorities": [], "ignored_reference_changes": []},
                "p9_tour": {
                    "cameras": [{"name": "end", "position": [0, 2, 7], "target": [0, 1, 0], "fov": 50}],
                    "rationale": "Final check",
                },
                "p9_signoff": {"complete": True, "evidence": "Passed", "unresolved": []},
            }
            ans = answers[stage]
        parsed = schema.model_validate(ans)
        return check(parsed) if check else parsed

    drivers = V5Drivers(
        plan_fn=lambda *_: (fixture["_plan"](), fixture["_ir"](), fixture["_style"]()),
        wm0_plan_fn=concepts,
        observation_fn=observe,
        independent_judge_fn=fixture["_ok_judge"],
        requirements_fn=lambda ctx: {"requirements": [{"index": 0, "rules": []}]},
        backend_cfg={"sandbox": "landlock", "timeout_s": 90},
    )
    with pytest.raises(Failure, match="simulated crash after p9_review failure"):
        run_v5(tmp_path, fixture["PROMPT"], cfg, drivers)
    assert calls.count("p9_review") == 1
    state = run_v5(tmp_path, None, cfg, drivers, resume=True)
    assert state["status"] == "scored", state["error"]
    # p9_review must NEVER be called a second time on resume, and verdict stays reverted_invalid_response!
    assert calls.count("p9_review") == 1
    assert state["refinement_outcomes"][0]["status"] == "reverted_invalid_response"
    assert state["refinement_outcomes"][0]["accepted"] is False


def test_p9_solar_short_draft_triggers_text_only_revision(tmp_path):
    """A 270-word Solar draft triggers one text-only p9_solar_revise call (0 images) into 350-500 words."""
    from PIL import Image
    from coworld.backends import CameraSpec, CaptureBundle
    from coworld.guidance import SingleGPUVideoAdapter, SingleGPUVideoConfig
    from coworld.v5.p9.media import reference
    from coworld.v5.p9.versions import Versions

    ir = fixture["_ir"]()
    plan = fixture["_plan"]()
    cfg = V5Config(arm="E3", p9=True, flux_mock=True, qwen_mock=True, video_mock=True, video_backend="solar_single_gpu")
    rev_img = tmp_path / "view.png"
    Image.new("RGB", (64, 64), (120, 120, 120)).save(rev_img)
    ws = tmp_path / "ws"
    ws.mkdir()

    class DummyDaemon:
        def edit(self, *, image, prompt, out, seed=0):
            Image.new("RGB", (64, 64), (140, 120, 100)).save(out)

        def close(self):
            pass

    class DummyVersions:
        def __init__(self):
            self.cfg = cfg
            self.plan = plan
            self.backend = None
            self.revisions = {"rev1": (ir, {}, ws)}
            self._store = {}

        def receipt(self, key, fn):
            if key not in self._store:
                self._store[key] = fn()
            return self._store[key]

    seen_revise = []
    short_desc = "A limestone courtyard under soft daylight. [Shot 1] " + "The camera glides forward past weathered stone walls. " * 32  # ~264 words
    fixed_desc = "A limestone courtyard under soft daylight. [Shot 1] " + "The camera glides forward past weathered stone walls and warm paving. " * 36  # ~404 words

    def ask(stage, ctx, schema, files=(), *, check=None, concepts=True):
        if stage == "p9_qwen":
            ans = {"prompt": "Keep structure", "preserve": ["beacon"]}
        elif stage == "p9_pick":
            ans = {"selected": 0, "feedback": "Good"}
        elif stage == "p9_solar":
            ans = {"summary": "Push in.", "detailed_description": short_desc, "overall_soundscape": "Soft wind."}
        elif stage == "p9_solar_revise":
            seen_revise.append({"files": list(files), "word_count": ctx["word_count"]})
            ans = {"summary": "Push in.", "detailed_description": fixed_desc, "overall_soundscape": "Soft wind."}
        else:
            raise AssertionError(stage)
        parsed = schema.model_validate(ans)
        return check(parsed) if check else parsed

    import coworld.v5.pipeline as v5_pipe

    mp4 = tmp_path / "struct.mp4"
    mp4.write_bytes(b"fake")
    orig_render = v5_pipe._render_and_encode_structure_video
    orig_decode = None
    import coworld.v5.p9.media as p9_media

    orig_decode = p9_media.decode_video_keyframes
    try:
        v5_pipe._render_and_encode_structure_video = lambda **kw: (mp4, [str(rev_img)], {"sha256": fixture["filehash"](mp4) if "filehash" in fixture else __import__("coworld.workspace", fromlist=["filehash"]).filehash(mp4)})
        p9_media.decode_video_keyframes = lambda *a, **kw: [str(rev_img)]
        adapter = SingleGPUVideoAdapter(SingleGPUVideoConfig(mock=True, gpu_lock_path=str(tmp_path / "gpu.lock")))
        cap = CaptureBundle(
            backend="blender",
            capture_mode="exterior",
            out_dir=str(tmp_path),
            cameras=[CameraSpec(name="main", position=[0, 2, 6], target=[0, 1, 0], fov=50)],
            rgb_paths={"main": str(rev_img)},
            mask_paths={},
            coverage={},
        )
        drivers = V5Drivers(plan_fn=lambda *_: None)
        rec = reference(tmp_path / "p9", "global", DummyVersions(), "rev1", cap, ask, DummyDaemon(), adapter, drivers, "Test", True)
    finally:
        v5_pipe._render_and_encode_structure_video = orig_render
        p9_media.decode_video_keyframes = orig_decode

    assert len(seen_revise) == 1
    assert seen_revise[0]["files"] == []  # Strictly text-only, zero images re-sent!
    final_body = rec["solar"]["caption"].split("detailed_description:\n", 1)[1].split("\n\noverall_soundscape:", 1)[0]
    assert 350 <= len(final_body.split()) <= 500


def test_p9_legacy_serial_json_expires_after_cooldown(tmp_path):
    import os, time
    from coworld.v5.p9.holons import _serial_active
    from coworld.workspace import write

    sf = tmp_path / "p9/serial.json"
    write(sf, {"stage": "p9_leaf", "reason": "rate_limit_or_5xx"})
    # Fresh legacy file without `until` is active during the 10-min cooldown.
    assert _serial_active(tmp_path) is True
    # Once mtime is > 10 minutes old, legacy file must expire instead of trapping the run forever.
    old = time.time() - 700.0
    os.utime(sf, (old, old))
    assert _serial_active(tmp_path) is False


def test_expand_layout_deduplicates_duplicate_array_relations_and_respects_id_limit():
    from coworld.v5.layout import Array, Layout, expand
    from coworld.world.spatial import SpatialRelation

    ir = fixture["_ir"]()
    bank = ir.nodes[0].model_copy(
        update={
            "id": "north_bank",
            "base": [0.0, 0.0, 0.0],
            "size": [20.0, 0.5, 4.0],
            "volumes": [],
        }
    )
    house = ir.nodes[0].model_copy(
        update={
            "id": "north_red",
            "base": [-6.0, 0.5, 0.0],
            "size": [3.0, 4.0, 3.0],
            "support": "north_bank",
            "volumes": [],
        }
    )
    rel = SpatialRelation(subject="north_red", relation="supported_by", target="north_bank")
    clr_small = SpatialRelation(
        subject="north_red",
        relation="clearance_from",
        target="north_bank",
        min_clearance_m=0.1,
    )
    clr_large = SpatialRelation(
        subject="north_red",
        relation="clearance_from",
        target="north_bank",
        min_clearance_m=0.9,
    )
    long_rel = SpatialRelation(
        id="x" * 62,
        subject="north_red",
        relation="adjacent_to",
        target="north_bank",
    )
    long_rel_2 = SpatialRelation(
        id="x" * 62,
        subject="north_red",
        relation="attached_to",
        target="north_bank",
    )
    ir = ir.model_copy(
        update={
            "nodes": [bank, house],
            "motion_graph": [],
            "spatial_relations": [
                rel,
                rel.model_copy(deep=True),
                clr_small,
                clr_small.model_copy(deep=True),
                clr_large,
                long_rel,
                long_rel_2,
            ],
        }
    )
    expanded, _ = expand(
        ir,
        Layout(arrays=[Array(members=["north_red"], count_x=3, count_z=1, gap_x=1.0)]),
    )
    ids = [r.id for r in expanded.spatial_relations]
    assert all(len(rid) <= 64 for rid in ids)
    assert len(set(ids[7:])) == len(ids[7:])
    expanded_supported = [
        (r.subject, r.target)
        for r in expanded.spatial_relations
        if r.relation == "supported_by"
    ]
    assert ("north_red_1_0", "north_bank") in expanded_supported
    assert ("north_red_2_0", "north_bank") in expanded_supported
    assert expanded_supported.count(("north_red_1_0", "north_bank")) == 1
    # Distinct geometric constraints (0.1m vs 0.9m clearance) must BOTH be preserved on every copy!
    for copy_id in ("north_red_1_0", "north_red_2_0"):
        clearances = sorted(
            r.min_clearance_m
            for r in expanded.spatial_relations
            if r.subject == copy_id and r.relation == "clearance_from"
        )
        assert clearances == [0.1, 0.9], (copy_id, clearances)
