import shutil

import pytest
from PIL import Image

from continue_v3 import freeze, calls
from coworld.evaluate import score_workspace
from coworld.ledger import Ledger
from coworld.workspace import Failure, copy_source, read, write
from coworld.world.local_judge import prepare, source_id


def make_pack(ws):
    dest = ws / "judge/r00"
    dest.mkdir(parents=True)
    (dest / "brief.md").write_text(f"judge {dest} in {ws}")
    im = dest / "img_01_montage.png"
    Image.new("RGB", (8, 8)).save(im)
    write(dest / "pack.json", dict(round=0, rubric="scene", src_hash=source_id(ws),
                                  renders=dict(views=[{}]), images=[dict(path=str(im))]))
    return dict(ok=True, failed=False, numbers=dict(dir=str(dest), n_views=1))


@pytest.fixture
def scene(tmp_path):
    work = tmp_path / "workspace"
    write(work / "plan.json", {})
    write(work / "spec.json", {})
    write(work / "src/scene.js", {})
    local = tmp_path / "local"
    copy_source(work, local / "workspace")
    write(local / "judge-retry.json", make_pack(local / "workspace"))
    return work, tmp_path / "rating", local


def test_import_reuse_and_tamper(scene):
    ws, rating, local = scene
    write(rating / "judge.json", {"exit": 2})
    receipt = prepare(ws, rating, {}, imported=local)
    shutil.rmtree(local)
    assert prepare(ws, rating, {}) == receipt
    assert read(rating / "judge.json") == {"exit": 2}
    (ws / "judge/r00/brief.md").write_text("changed")
    with pytest.raises(Failure, match="r00"):
        prepare(ws, rating, {})


def test_reject_unrelated(scene):
    ws, rating, local = scene
    write(ws / "plan.json", {"changed": True})
    with pytest.raises(Failure, match="does not match"):
        prepare(ws, rating, {}, imported=local)
    assert not (ws / "judge/r00").exists()


def test_local_judge_and_packet(scene, monkeypatch):
    ws, rating, local = scene
    events = []

    def tool(self, name, workspace, *args, **kwargs):
        events.append(name)
        if name == "judge":
            assert workspace != ws and not (workspace / ".git").exists()
            return {"observation": make_pack(workspace)}
        assert name == "score" and workspace == ws
        write(ws / "judge/r00/score.json", {"overall": 0.5})
        return {"status": "negative"}

    def model(self, name, root, log, payload, images):
        events.append("agent")
        assert [p.name for p in images] == ["img_01_montage.png", "timing_00.png"]
        assert "judge . in ." in payload["brief"]
        assert "cw3-judge-" not in payload["brief"]
        return "{}"

    monkeypatch.setattr("coworld.harness.Harness.run", tool)
    monkeypatch.setattr("coworld.adapters.codex.CodexAgent.invoke", model)
    cfg = dict(verse="vendor/3dcodeverse", diagnostic_local_judge=True, budgets={}, codex={})
    timing = dict(report={}, frames=[local / "workspace/judge/r00/img_01_montage.png"])
    assert score_workspace(cfg, ws, rating, 0, {}, True, temporal=timing)["overall"] == 0.5
    assert events == ["judge", "agent", "score"]


def test_shared_cap_and_frozen_recovery(tmp_path):
    cfg = dict(budgets=dict(model_calls=20, tokens=1000000), independent_judge=dict(timeout_s=360))
    opt = freeze(tmp_path, cfg, 60, "abc", dict(hashes={}), {})
    assert cfg["budgets"]["model_calls"] == 20
    ledger = Ledger(tmp_path / "ledger.sqlite")
    for i in range(59):
        ledger.reserve_agent(str(i), 1, opt["budgets"])
        ledger.settle_agent(str(i), 1, "succeeded" if i else "uncertain")
    with pytest.raises(Failure):
        ledger.reserve_agent("extra", 1, opt["budgets"])
    ledger.reserve_agent("final", 1, dict(opt["budgets"], model_calls=60))
    assert sum(calls(tmp_path).values()) == 60
    with pytest.raises(Failure):
        freeze(tmp_path, cfg, 60, "other", dict(hashes={}), {})


def test_diagnostic_continuation_with_original_budget_and_reserved_final(scene, monkeypatch):
    import continue_v3
    from coworld.scene_records import artifact
    from coworld.workspace import snapshot, canonical, digest

    ws, _, local = scene
    run = ws.parent / "diagnostic"
    base = run / "completion"
    review = base / "assess-blockout-0/review"
    copy_source(ws, review / "workspace")
    cfg = dict(verse="vendor/3dcodeverse", world3=True, budgets=dict(model_calls=20, tokens=10000),
               independent_judge=dict(timeout_s=360))
    write(run / "case.json", dict(case_id="scn_hard_canal_town", must_have=["item"]*12))
    write(run / "diagnostic-fork.json", dict(scope="diagnostic_only"))
    write(run / "generation-config.json", cfg)
    write(run / "generation-state.json", dict(status="delivered", config_sha256=digest(canonical(cfg))))
    (run / ".shared-model-budget").touch()
    ledger = Ledger(run / "ledger.sqlite")
    ledger.reserve_agent("prior", 5, cfg["budgets"])
    ledger.settle_agent("prior", 5, "succeeded")
    snap = snapshot(run, ws, "scn_hard_canal_town")
    write(run / "head.json", snap)
    write(run / "blockout-evidence.json", {snap["revision"]: {
        "snapshot": artifact(run, run / "head.json").model_dump()}})
    write(base / "blockout-0/review.json", {})
    timing = review / "timing"
    frames = [f"route-{i:04}.png" for i in (0, 30, 60, 90)]
    write(timing / "trajectory.json", dict(frames=frames, trajectory=[{}]*91))
    write(timing / "probe.json", {})
    for name in frames:
        Image.new("RGB", (2, 2)).save(timing / name)
    score = dict(overall=.75, raw='{"caps":{"overall":0.75}}', passed=False,
                 acceptance_results={f"must{i}": i < 11 for i in range(1, 13)})

    def complete(root, opt, blockout_cfg):
        assert blockout_cfg == cfg and opt["budgets"]["model_calls"] == 59
        assert read(review / "workspace/judge/r00/local-evidence.json")["imported"]
        write(review / "fixture.json", score)
        write(review / "score-ref.json", artifact(run, review / "fixture.json").model_dump())
        selected = dict(snapshot=snap, score="0.75")
        write(base / "delivery.json", selected)
        return selected

    def reopen(self, source, dest):
        copy_source(source, dest / "workspace")
        write(dest / "reopen.json", dict(status="pass"))

    def final(root, source, snapshot, out, conf, case):
        assert conf["budgets"]["model_calls"] == 60 and out == run / "diagnostic-final/review"
        write(out / "score-ref.json", {})
        return score

    monkeypatch.setattr(continue_v3, "complete_scene", complete)
    monkeypatch.setattr(continue_v3.ThreeSceneAdapter, "reopen", reopen)
    monkeypatch.setattr(continue_v3, "score_revision", final)
    continue_v3.resume(run, local, 60, False)
    assert not (base / "delivery.json").exists()
    shutil.rmtree(local)
    continue_v3.resume(run, local, 60, True)
    result = read(run / "diagnostic-final/report.json")
    assert result["independent_score"] == "0.75" and not result["must"]["must12"]
    assert read(run / "generation-config.json") == cfg
    assert calls(run) == {"succeeded": 1}
