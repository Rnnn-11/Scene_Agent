"""P7 execution, evidence, resource limits and fail-closed retry controls."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from coworld import performance as perf
from coworld.backends.blender import PARAMETRIC_KIT_PY
from coworld.backends.render_cache import RenderCache
from coworld.optimization.quality_map import QualityEntry, QualityMap
from coworld.v5 import V5Config, p7
from coworld.workspace import canonical, read, write
from coworld.world.ir import RecursiveNode


def test_p7_flags_and_legacy_fingerprint():
    assert not {"perf", "fast", "p7"}.intersection(
        V5Config(arm="E3", p6=True).model_dump()
    )
    cfg = V5Config(arm="E3", p7=True)
    assert cfg.fast and cfg.perf and cfg.p6 and cfg.p5 and cfg.p4 == "D" and cfg.p3
    assert V5Config.model_validate(cfg.model_dump()) == cfg
    assert not V5Config(arm="E2", fast=True).p6
    assert not V5Config(arm="E3", perf=True).fast
    with pytest.raises(ValueError):
        V5Config(arm="E2", p7=True)


def test_resource_limits(tmp_path, monkeypatch):
    for var in ("COWORLD_BLENDER_THREADS", "COWORLD_BLENDER_WORKERS"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(perf.os, "sched_getaffinity", lambda _: set(range(192)))
    (tmp_path / "cpu.max").write_text("320000 100000")
    (tmp_path / "memory.max").write_text(str(3 << 30))
    (tmp_path / "memory.current").write_text(str(2 << 30))
    cpus, free = perf.resources(tmp_path)
    assert cpus == 3 and free <= 1 << 30
    assert perf.schedule(cpus, free)["workers"] == 1
    (tmp_path / "cpu.max").unlink()
    (tmp_path / "cpu").mkdir()
    (tmp_path / "cpu/cpu.cfs_quota_us").write_text("100000")
    (tmp_path / "cpu/cpu.cfs_period_us").write_text("100000")
    assert perf.resources(tmp_path)[0] == 1
    big = perf.schedule(192, 128 << 30)
    assert (big["workers"], big["threads"]) == (8, 12)
    assert perf.schedule(192, 16 << 30, scene_bytes=1 << 30)["workers"] == 1
    monkeypatch.setenv("COWORLD_BLENDER_WORKERS", "2")
    assert perf.schedule(192, 128 << 30)["workers"] == 2
    assert perf.schedule(1, 0, threads=16)["threads"] == 1


def test_perf_resume_and_launcher(tmp_path, monkeypatch, capsys):
    run = tmp_path / "runs/example"
    with perf.tracking(run, False):
        assert not run.exists()
    with perf.tracking(run, True) as trace:
        trace.switch("stage1_plan")
        trace.event("schedule", **perf.schedule(16, 12 << 30))
        trace.event("edit", 4, accepted=False, status="reverted_ab")
        with perf.invocation("plan", run, False, 2, 42):
            write(
                run / "invocation.json",
                {"usage": {"total_tokens": 17}, "prompt": "secret"},
            )
        with perf.invocation("plan", run, False, 2, 42):
            pass
    with (
        perf.tracking(run, True),
        pytest.raises(TimeoutError),
        perf.invocation("build", tmp_path, True, 1, 18),
    ):
        raise TimeoutError()
    data = read(run / "performance/bottlenecks.json")
    assert data["usage"] == {"total_tokens": 17, "unknown_usage": 1}
    assert data["counters"]["model_retries"] == data["counters"]["failed_model"] == 1
    assert (
        data["cpu_plan"]["cpus"] == 16 and data["edit_s_by_status"]["reverted_ab"] == 4
    )
    assert "secret" not in "".join(
        f.read_text() for f in (run / "performance").glob("*")
    )
    with (run / "performance/timeline.jsonl").open("a") as f:
        f.write('{"incomplete"')
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[3] / "experiments/v5-xiaomi")
    )
    import launcher

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["launcher.py", "perf", "--run", "example"])
    launcher.main()
    assert json.loads(capsys.readouterr().out) == data
    with perf.tracking(run, True) as resumed:
        resumed.event("cache", hits=3, misses=2)
    assert perf.summary(run)["counters"]["hits"] == 3


def test_cache_key_invalidation_and_lru(tmp_path):
    cache = RenderCache(1 << 16)
    calls = []
    for f in ("scene.blend", "world-ir-meta.json"):
        (tmp_path / f).write_bytes(b"original")

    def render(req):
        calls.append(req)
        path = tmp_path / "mock.png"
        path.write_bytes(b"pixels")
        return {
            "temporal": {"v": {"position": [1]}},
            "id_palette": {},
            "owners": {},
            "rgb_paths": {"v": str(path)},
            "mask_paths": {} if req["skip_masks"] else {"v": str(path)},
        }

    def capture(identity="binary", frame=1, **options):
        request = dict(
            {"skip_masks": True, "samples": 4},
            cameras=[{"name": "v", "subframe": frame}],
            **options,
        )
        return cache.capture(tmp_path, tmp_path, request, identity, render, None)

    capture()["temporal"]["v"]["position"][0] = 5
    assert capture()["temporal"]["v"]["position"] == [1]
    capture("other")
    capture(frame=0.5)
    capture(skip_masks=False)
    capture(samples=6)
    for f in ("scene.blend", "world-ir-meta.json"):
        (tmp_path / f).write_bytes(b"changed")
        capture()
    assert len(calls) == 7
    cache = RenderCache(45)
    capture()
    capture(samples=2)
    capture()
    assert len(calls) == 10 and cache.size <= 45 and len(cache.entries) == 1


def test_context_keeps_contracts_and_arbitrary_specs():
    row = {
        "id": "stand",
        "schema_version": 1,
        "support": None,
        "checks": ["required"],
        "size": [1, 2, 3],
    }
    context = {
        "instances": [row],
        "source_ref": "part",
        "current_source": "author",
        "sources": {"part": "author"},
        "constraints": [{"target": "remote"}],
        "scene": {"nodes": [row], "material": {"param": None}},
    }
    packet = p7.build_context(context, PARAMETRIC_KIT_PY)
    assert len(canonical(packet["kit_api"])) < len(PARAMETRIC_KIT_PY)
    assert any("build_parametric(" in f for f in packet["kit_api"])
    assert "current_source" not in packet and packet["sources"] == context["sources"]
    assert (
        packet["scene"]["material"] == {"param": None}
        and packet["constraints"] == context["constraints"]
    )
    assert packet["instances"][0]["checks"] == ["required"] and "support" in row
    assert (
        p7.build_context(dict(context, current_source="draft"), "")["current_source"]
        == "draft"
    )


def test_near_and_explicit_neighbors():
    def node(i, x):
        return RecursiveNode(
            id=i,
            parent="gallery",
            region="gallery",
            depth=1,
            layer="core",
            accessible=False,
            authoring_mode="hero_code",
            prototype_id="stand",
            base=[x, 0, 0],
            size=[1, 2, 1],
            yaw=45,
            brief="display",
            checks=["visible"],
        )

    nodes = [
        node("focus", 0),
        node("near", 1),
        node("far", 20),
        node("linked", 30),
        node("moving", 40),
    ]
    ir = SimpleNamespace(
        nodes=nodes,
        motion_graph=[{"node_id": "moving"}],
        spatial_relations=[SimpleNamespace(subject="focus", target="linked")],
    )
    assert [n["id"] for n in p7.neighbors(ir, [nodes[0].model_dump()])] == [
        "near",
        "linked",
        "moving",
    ]


def test_inspection_preserves_motion_and_requires_verified_components():
    names = ["overview", "shot_0_1", "tracked", "close", "other"]
    cap = {
        "rgb_paths": dict.fromkeys(names),
        "cameras": [{"name": n, "track": 0 if n == "tracked" else None} for n in names],
        "coverage": {
            "target": {
                "per_view": {"close": 64, "other": 63},
                "verified_views": 2,
                "components": {"handle": {"status": "unverified"}},
            }
        },
    }
    assert p7.inspection_views(cap, None) == names
    assert p7.inspection_views(cap, {"target"}) == names[:-1]
    assert not p7.covered_by_regression(SimpleNamespace(**cap), ["target"])
    cap["coverage"]["target"]["components"]["handle"]["status"] = "verified"
    assert p7.covered_by_regression(SimpleNamespace(**cap), ["target"])
    assert not p7.covered_by_regression(SimpleNamespace(**cap), ["target", "absent"])


def test_stop_loss_is_local_and_protects_required_targets():
    qm = QualityMap(max_failed_repairs=4)
    qm.upsert(QualityEntry(target_id="art"))
    entry = qm.record_evidence(
        "art",
        view_count=2,
        evidence_coverage=1,
        geometry=0.5,
        spatial=0.5,
        material=0.5,
    )
    failure = {
        "target_id": "art",
        "feedback": {"parent": "base"},
        "ab_verdict": {"winner": "tie"},
        "evidence_key": p7.evidence_key(entry),
    }
    history = [failure] * 2
    selection, paused, probe = p7.schedule_repairs(qm, history, "base", set())
    assert not selection.entries and paused == {"art": "tie"} and not probe
    assert "art" in qm.entries
    assert not p7.schedule_repairs(qm, history, "new", set())[1]
    assert not p7.schedule_repairs(qm, history, "base", {"art"})[1]
    failure["gate_errors"] = ["lost visibility", "sibling"]
    assert (
        p7.schedule_repairs(qm, history, "base", set())[2].kind == "capture_more_views"
    )
    entry.unresolved_issues = ["new evidence"]
    assert p7.schedule_repairs(qm, history, "base", set())[1:] == ({}, None)
    assert p7.candidate_key({"x": "v1"}, ["x"]) != p7.candidate_key({"x": "v2"}, ["x"])


@pytest.mark.parametrize("repeat", [True, False])
def test_retry_uses_previous_rejection_only_for_exact_replay(tmp_path, repeat):
    from coworld.optimization.hero_refine import transact
    from coworld.v5.p4_review import EditReview

    ws = tmp_path / "parent"
    path = "assets/stand.py"
    (ws / "assets").mkdir(parents=True)
    (ws / path).write_text("base")
    ir = SimpleNamespace(
        prototypes=[SimpleNamespace(id="stand")], nodes=[], spatial_relations=[]
    )
    calls = []
    validations = []

    def gates(folder, *args, **kwargs):
        value = (folder / path).read_text()
        if value != "base":
            validations.append(value)
        return SimpleNamespace(passed=value == "base", errors=["invalid geometry"])

    def edit(packet, folder):
        calls.append(packet)
        (folder / path).write_text("first" if repeat or len(calls) == 1 else "second")

    review = EditReview(V5Config(arm="Q3", p7=True), None, {}, None, {})
    review.ready = True
    result = transact(
        ir=ir,
        plan=None,
        backend=SimpleNamespace(validate_gates=gates),
        ws=ws,
        wd=tmp_path / "edit",
        packet={},
        allowed={path},
        author=edit,
        judge=None,
        before=None,
        stage="hero_refine",
        target="stand",
        qm=None,
        max_repairs=2,
        p4=review,
    )
    assert len(calls) == 2 and (ws / path).read_text() == "base"
    assert validations == (["first"] if repeat else ["first", "second"])
    assert result.status == "reverted_gate" and result.gate_errors == [
        "invalid geometry"
    ]
    assert result.decision_reasons == [
        "duplicate_candidate" if repeat else "repeated_gate"
    ]
    assert p7.repeated_failure(review.rejected_candidates.values(), result.model_dump())


def test_required_counterpart_and_its_region_remain_eligible():
    from coworld.v5.requirements import Inventory

    inventory = Inventory(
        requirements=[
            {
                "index": 0,
                "rules": [
                    {
                        "subject": "fixture",
                        "minimum": 1,
                        "instances": [{"subject_id": "lamp", "counterpart_id": "post"}],
                    }
                ],
            }
        ]
    )
    ir = SimpleNamespace(
        nodes=[
            SimpleNamespace(id="lamp", prototype_id="glass", region="inside"),
            SimpleNamespace(id="post", prototype_id="stem", region="outside"),
        ]
    )
    assert p7.protected_targets(ir, inventory, {}, set(), {}) == {
        "lamp",
        "post",
        "glass",
        "stem",
        "region/inside",
        "region/outside",
    }


@pytest.mark.parametrize("profile", ["p7", "p8"])
def test_live_build_mock_compresses_kit_preserves_constraints(tmp_path, monkeypatch, profile):
    from coworld.adapters.codex import CodexAgent
    from coworld.v5.live_drivers import make_live_drivers

    settings = {"model": "mock", "effort": "medium", "timeout_s": 1}
    path = "assets/display.py"
    source = "from assets.parametric_kit import instance_seed"
    seen = []

    def invoke(self, stage, root, log, payload, **kwargs):
        assert stage == "v5_build"
        seen.append(payload["input"])
        write(log / "invocation.json", {"usage": {"total_tokens": 42}})
        return {"files": {path: source}}

    monkeypatch.setattr(CodexAgent, "invoke", invoke)
    for active in [False, True]:
        run = tmp_path / str(active)
        (run / "assets").mkdir(parents=True)
        (run / path).write_text(source)
        write(run / "case.json", {"must_have": ["two fixtures"]})
        cfg = V5Config(
            arm="Q3",
            p6=True,
            **{profile: active},
            model_config_frozen={"judge": settings, "author": settings},
        )
        driver = make_live_drivers(run, cfg)
        with perf.tracking(run, cfg.perf):
            driver.author_hero_fn(
                {
                    "allowed_paths": [path],
                    "real_views": {},
                    "constraints": [{"target": "support"}],
                },
                run,
            )
    old, new = seen
    assert new["brief"] == old["brief"] and new["constraints"] == old["constraints"]
    assert new["sources"] == old["sources"] == {path: source}
    assert "kit" in old and "kit" not in new and "kit_api" in new
    assert len(canonical(new)) < len(canonical(old))
    assert perf.summary(run)["usage"]["total_tokens"] == 42
