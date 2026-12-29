"""Budgeted asset review and integrity tests, independent of any particular scene."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image
from pydantic import ValidationError

from coworld.backends import CameraSpec, CaptureBundle
from coworld.guidance.reference_router import (
    PhaseReadiness,
    ReferenceRequest,
    ReferenceRouter,
)
from coworld.optimization.hero_refine import BlindABVerdict, _blind
from coworld.v5 import V5Config, p6, p8
from coworld.v5.live_drivers import _effective_effort
from coworld.v5.paired_q import policy_for_arm
from coworld.v5.pipeline import V5Drivers, _resolve_paired_limits, run_v5
from coworld.v5.requirements import Inventory
from coworld.workspace import Failure, read
from coworld.world.ir import ParametricStyle, Prototype, RecursiveNode, WorldIR


def test_opt_in_frozen_limits():
    old = V5Config(arm="E3", p6=True)
    assert "p8" not in old.model_dump()
    assert _resolve_paired_limits(old).max_repair_rounds == 18
    cfg = V5Config(arm="Q3", p8=True)
    assert cfg.p7 and cfg.fast and cfg.perf
    assert cfg.p6 and cfg.p5 and cfg.p4 == "D" and cfg.p3
    assert V5Config.model_validate(cfg.model_dump()) == cfg
    limits = _resolve_paired_limits(cfg)
    assert (
        limits.profile_name,
        limits.max_repair_rounds,
        limits.max_inspection_rounds,
    ) == ("p8", 12, 3)
    with pytest.raises(ValidationError):
        V5Config(arm="E2", p8=True)
    assert _effective_effort("p6_audit", "high", critical_audit=True) == "medium"
    assert _effective_effort("p6_audit", "low", critical_audit=True) == "low"


def test_stall_and_attempt_limits():
    fail = {"status": "reverted_ab", "accepted": False}
    win = {"status": "accepted", "accepted": True}
    assert p8.stalled([win, fail, fail, fail])
    assert not p8.stalled([fail, fail, win, fail])
    rows = [
        dict(fail, asset_batch=["a", "b"]),
        dict(fail, stage="hero_refine", target_id="c"),
    ]
    batches = [
        [SimpleNamespace(prototype=p, grade="S" if p == "b" else "B")]
        for p in "abcdefgh"
    ]
    assert p8.repair_plan(batches, rows) == [["b"], ["d"], ["e"]]
    assert not p8.repair_plan(batches, rows * 4)


@pytest.mark.parametrize("crowded", [False, True])
def test_review_covers_unseen_and_uncertain_families(tmp_path, monkeypatch, crowded):
    path = tmp_path / "frame.png"
    Image.new("RGB", (150, 100), (100, 110, 123)).save(path)
    ir = WorldIR(
        style="test",
        prototypes=[
            Prototype(
                id=f"art_{i}",
                authoring_mode="parametric",
                category="furniture",
                brief="Carved stool",
                checks=["grounded"],
                parametric=ParametricStyle(archetype="furniture_set"),
            )
            for i in range(11)
        ],
        nodes=[
            RecursiveNode(
                id=f"n{i}",
                parent="room",
                region="room",
                depth=1,
                layer="core",
                accessible=False,
                authoring_mode="parametric",
                prototype_id=f"art_{i}",
                base=[2 * i, 0, 0],
                size=[1, 2, 1],
                brief="display",
                checks=["visible"],
            )
            for i in range(11)
        ],
    )
    cap = SimpleNamespace(
        rgb_paths={"main": str(path)},
        cameras=[],
        coverage={
            n.id: {"per_view": {"main": 0 if n.id == "n10" else 800}} for n in ir.nodes
        },
    )
    pages = []
    seen = set()
    if crowded:
        initial = {n.id: [f"{n.id}_{i}" for i in range(3)] for n in ir.nodes}
        for nid, views in initial.items():
            for view in views:
                cap.rgb_paths[view] = str(path)
                cap.coverage[nid]["per_view"][view] = 1000
        monkeypatch.setattr(p8, "initial_views", lambda *args: initial)
        monkeypatch.setattr(p6, "wm0_shot_entries", lambda _: [{"path": str(path)}] * 4)

        def reshoot(shots, *args):
            views = {s.subject: f"retry_{s.subject}" for s in shots}
            for nid, view in views.items():
                cap.rgb_paths[view] = str(path)
                cap.coverage[nid]["per_view"][view] = 1500
            return views

        monkeypatch.setattr(p6, "_capture", reshoot)

    def observe(stage, data, schema, images, **kwargs):
        assert len(images) <= 12
        assert all(x["view"] in data["views"] for x in data["reshoots"].values())
        if not data["attempt"]:
            pages.append(len(data["families"]))
            seen.update(data["families"])
            if crowded:
                assert len(data["views"]) == 3 * len(data["families"])
        return schema(
            findings=[
                {
                    "prototype": p,
                    "instance": f["best"],
                    "status": "need_view",
                    "evidence": "hidden",
                    "shot": {
                        "subject": f["best"],
                        "position": [4, 1, 3],
                        "target": [1, 1, 0],
                        "fov": 42,
                        "purpose": "geometry",
                        "reason": "rear",
                    },
                }
                for p, f in data["families"].items()
            ]
        )

    args = (
        ir,
        cap,
        Inventory(requirements=[]),
        {},
        observe,
        tmp_path,
        "pre_anchor",
        None,
        {},
        None,
        None,
        None,
    )
    report = p6.review(*args, revision="abc", bounded=True)
    assert pages == ([2, 2, 2, 2, 2, 1] if crowded else [5, 5, 1])
    assert len(seen) == len(report["unverified"]) == 11
    sign = p6.sign_off(report, "abc", "final", tmp_path / "signoff.json", strict=False)
    assert not sign["passed"] and len(sign["unverified"]) == 11
    with pytest.raises(Failure, match="differs from delivery"):
        p6.sign_off(report, "def", "final", tmp_path / "signoff.json", strict=False)


def test_video_degrades_only_when_enabled(tmp_path):
    frame = tmp_path / "first.png"
    Image.new("RGB", (32, 32), (90, 120, 150)).save(frame)
    req = ReferenceRequest(
        request_id="rq-wm1-global-video",
        task="all",
        world_revision="rev",
        stage="S5",
        purpose="WM1",
        trigger_kind="scheduled",
        scheduled_slot_id="sched_wm1_global_video",
        question="Are surface tones stable?",
        unknown=["parallax"],
        requested_modality="video",
        requested_views=["primary"],
        decision_if_useful="align illumination",
        fallback="retain render",
        first_frame_ref=str(frame),
    )
    limits = _resolve_paired_limits(V5Config(arm="E3", p8=True))
    ready = PhaseReadiness(current_world_revision="rev", coarse_whitebox_passed=True)

    def router(key, bounded):
        return ReferenceRouter(
            run_dir=tmp_path / key,
            policy=policy_for_arm("E3", limits=limits, allow_video=True),
            scheduled_manifest=limits.scheduled_manifest,
            allow_degraded=bounded,
        )

    calls = []

    def broken(_):
        calls.append(1)
        raise RuntimeError("backend offline")

    with pytest.raises(Failure, match="backend offline"):
        router("classic", False).request_design_reference(
            req, readiness=ready, video_executor=broken
        )
    calls.clear()
    rec = router("p8", True).request_design_reference(
        req, readiness=ready, video_executor=broken
    )
    assert rec.outcome == "backend_failed" and len(calls) == 2
    assert "missing_wm1_video" in p8.guidance_gaps("E3", [rec])

    def stale(_):
        raise Failure("stale_revision", "bad checksum")

    with pytest.raises(Failure, match="bad checksum"):
        router("integrity", True).request_design_reference(
            req, readiness=ready, video_executor=stale
        )


def test_targeted_ab_keeps_tiny_changes(tmp_path):
    cams = [
        CameraSpec(
            name=f"cam_{i}", frame=1, position=[i, 2, 4], target=[0, 1, 0], fov=50
        )
        for i in range(10)
    ]

    def capture(after):
        paths = {}
        for i, cam in enumerate(cams):
            im = Image.new("RGB", (128, 96), (110, 115, 120))
            im.paste((90, 130, 110), (0, 0, 64, 96))
            if after and i < 8:
                im.paste((220, 30, 95), (20, 20, 65, 70))
            if after and i == 9:
                im.putpixel((16, 24), (250, 250, 250))
            path = tmp_path / f"{after}_{i}.png"
            im.save(path)
            paths[cam.name] = str(path)
        return CaptureBundle(
            backend="blender",
            capture_mode="exterior",
            out_dir=str(tmp_path),
            cameras=cams,
            rgb_paths=paths,
            mask_paths={},
            coverage={},
            temporal={},
        )

    def judge(left, right, meta):
        assert len(left) == len(right) == 9 and meta["checks"] == ["trim"]
        return BlindABVerdict(
            winner="A", accepted=False, gain=0, geometry=0.8, material=0.8, spatial=0.8
        )

    _blind(
        capture(False),
        capture(True),
        judge,
        tmp_path,
        precise=True,
        objectives=["trim"],
    )
    assert read(tmp_path / "ab-decision.json")["unchanged_views_skipped"] == ["cam_8"]


def test_exterior_coverage_requires_render_and_mask(tmp_path, monkeypatch):
    node = SimpleNamespace(
        id="unit",
        authoring_mode="hero_code",
        base=[0, 0, 0],
        yaw=45,
        effective_size=lambda: [4, 5, 3],
    )
    ir = SimpleNamespace(nodes=[node], interior=False)
    families = {
        "studio": {"mode": "hero_code", "template": None, "grade": "C", "best": "unit"}
    }

    def precheck(*_, camera_specs, **kwargs):
        return {
            "results": [
                {"name": spec["name"], "status": "valid"} for spec in camera_specs
            ]
        }

    def capture(*_, cameras, **kwargs):
        front, reverse, top = cameras
        assert front.position[0] * reverse.position[0] < 0
        assert top.position[1] > reverse.position[1]
        return SimpleNamespace(
            rgb_paths={c.name: "test" for c in cameras},
            cameras=cameras,
            coverage={
                "unit": {"per_view": {front.name: 200, reverse.name: 63, top.name: 500}}
            },
        )

    monkeypatch.setattr(
        p8, "_apply_post_render_gate", lambda extra, **kw: {extra.cameras[2].name}
    )
    appended = []
    monkeypatch.setattr(
        p8.p4_views, "append_views", lambda cap, extra, names: appended.extend(names)
    )
    backend = SimpleNamespace(
        precheck_cameras=precheck, capture_views_and_masks=capture
    )
    visible = p8.initial_views(
        ir, families, None, backend, tmp_path, tmp_path, "final_review", {}
    )
    assert visible == {"unit": ["p8_final_review_0_0_0"]}
    assert appended == visible["unit"]
    assert read(tmp_path / "coverage.json")["captured"] == 3


@pytest.mark.parametrize("profile", ["p6", "p7", "p8"])
def test_prepare_resume_preserves_profile_and_budget(tmp_path, profile):
    run = tmp_path / profile
    cfg = V5Config(arm="E3", **{profile: True})
    drivers = V5Drivers(plan_fn=None)
    initial = run_v5(
        run, "An indoor library with a balcony", cfg, drivers, prepare_only=True
    )
    raw = read(run / "v5-config.json")
    assert bool(raw.get("p8")) == (profile == "p8")
    assert bool(raw.get("p7")) == (profile in ("p7", "p8"))
    assert bool(raw.get("fast")) == bool(raw.get("perf")) == bool(raw.get("p7"))
    saved = V5Config.model_validate(raw)
    assert _resolve_paired_limits(saved).max_repair_rounds == (
        12 if profile == "p8" else 18
    )
    again = run_v5(run, None, saved, drivers, resume=True, prepare_only=True)
    assert initial["fingerprint"] == again["fingerprint"]
    if profile != "p8":
        with pytest.raises(Failure, match="configuration or backend changed"):
            run_v5(
                run,
                None,
                V5Config(arm="E3", p8=True),
                drivers,
                resume=True,
                prepare_only=True,
            )
    assert read(run / "v5-config.json") == raw


def test_launcher_p8_is_sufficient(tmp_path, monkeypatch):
    from coworld import case_import

    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[3] / "experiments/v5-xiaomi")
    )
    import launcher

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys, "argv", ["launcher.py", "start", "--arm", "E3", "--p8", "--run", "new-run"]
    )
    monkeypatch.setattr(
        case_import, "load_case", lambda *_: {"case_id": "demo", "must_have": []}
    )
    monkeypatch.setattr(launcher, "guidance", lambda *_: [])
    monkeypatch.setenv("PATH", "/usr/bin")
    monkeypatch.setattr(launcher, "environment", lambda: {"PATH": "/usr/bin"})
    seen = []

    def prepare(cmd, **kwargs):
        seen.extend(cmd)
        raise SystemExit("Intercepted preparation")

    monkeypatch.setattr(launcher.subprocess, "run", prepare)
    with pytest.raises(SystemExit, match="Intercepted preparation"):
        launcher.main()
    assert "--prepare-only" in seen and "--p8" in seen
    assert not {"--fast", "--perf", "--p7", "--p6", "--live"}.intersection(seen)
