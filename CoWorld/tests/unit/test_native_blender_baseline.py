"""Native Xiaomi host transport tests. No provider or generated Blender code."""

import json
import subprocess
from pathlib import Path

import pytest


@pytest.fixture
def host(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "experiments/v5-xiaomi"))
    import baseline

    return baseline


def test_native_spec_normalization_and_drift(host, tmp_path):
    case = {
        "track": "scene",
        "language": "scene_threejs",
        "dimensions_m": {},
        "prompt": "A snowy hill\n",
        "must_have": ["A blue observatory"],
    }

    def init(rt, ws, action, *args):
        assert args[args.index("--language") + 1] == "scene_blender"
        assert args[args.index("--prompt") + 1] == case["prompt"]
        host.write(
            ws / "spec.json",
            {
                "track": "scene",
                "language": "scene_blender",
                "prompt": "A snowy hill",
                "constraints": {"must_have": list(case["must_have"]), "dimensions_m": None},
            },
        )

    host.instrument, saved = init, host.instrument
    try:
        host.initialize(None, tmp_path, case)
        case["must_have"].append("A red dome")
        with pytest.raises(RuntimeError, match="differs"):
            host.initialize(None, tmp_path, case)
    finally:
        host.instrument = saved


def test_module_scope(host, tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src/scene.py").write_text('ZONES={"field":"Field"}\nASSETS={}\nHEROES={}\n')
    allowed = host.source_paths(tmp_path)
    host.save_modules(tmp_path, {"src/zones/field.py": "pass"}, allowed)
    for key in ("src/scene.py", "../outside.py", "judge/r00/judgment.json"):
        with pytest.raises(ValueError):
            host.save_modules(tmp_path, {key: "pass"}, allowed)
    (tmp_path / "src/env.py").symlink_to(tmp_path / "unrelated")
    with pytest.raises(ValueError):
        host.save_modules(tmp_path, {"src/env.py": "pass"}, allowed)
    assert not (tmp_path / "unrelated").exists()


def test_no_duplicate_calls_or_stale_reuse(host, tmp_path, monkeypatch):
    seen = []

    def invoke(cmd, **kwargs):
        seen.append(cmd)
        assert "shell_tool" in cmd and "read-only" in cmd
        Path(cmd[cmd.index("-o") + 1]).write_text("{}")
        print(
            json.dumps({"type": "turn.completed", "usage": {"input_tokens": 3, "output_tokens": 4}}),
            file=kwargs["stdout"],
        )
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(host.subprocess, "run", invoke)
    for _ in range(2):
        assert host.request(tmp_path, {}, "judge", "test", judge=True) == "{}"
    assert len(seen) == 1
    assert host.read(tmp_path / "calls/judge/invocation.json")["usage"]["total_tokens"] == 7
    with pytest.raises(RuntimeError, match="Stale"):
        host.request(tmp_path, {}, "judge", "changed", judge=True)
    (tmp_path / "calls/judge/receipt.json").unlink()
    with pytest.raises(RuntimeError, match="Unsettled"):
        host.request(tmp_path, {}, "judge", "test", judge=True)
    assert len(seen) == 1


def test_resume_score_does_not_repeat_judge(host, tmp_path, monkeypatch):
    ws = tmp_path / "work"
    monkeypatch.setattr(host, "H", tmp_path)
    for rel in (
        "3dcodeverse/SKILL.md",
        "3d-lang-scene-blender/SKILL.md",
        "3dcodeverse/references/plan-scene.md",
        "3d-lang-scene-blender/references/interface.md",
    ):
        file = tmp_path / "skills" / rel
        file.parent.mkdir(exist_ok=True, parents=True)
        file.write_text("test")
    host.write(ws / "spec.json", {})
    host.write(ws / "plan.json", {})
    (ws / "src").mkdir()
    (ws / "src/scene.py").write_text("ZONES={}\nASSETS={}\nHEROES={}\n")
    monkeypatch.setattr(host, "request", lambda *a, **kw: pytest.fail("Unexpected call"))

    def score(rt, workspace, name):
        assert workspace == ws and name == "score"
        return {"numbers": {}, "ok": False, "text": "No score available"}

    monkeypatch.setattr(host, "instrument", score)
    state = {"stage": "score"}
    with pytest.raises(RuntimeError, match="No score available"):
        host.execute(tmp_path, None, {}, state)
    assert state["stage"] == "score"
    data = {"passed": False, "overall": 0.3, "scores": {"animation_life": 0.3}}
    host.write(ws / "judge/r00/score.json", data)
    host.execute(tmp_path, None, {}, state)
    assert host.read(tmp_path / "score.json") == data
    assert state["status"] == "scored" and not state["passed"]
