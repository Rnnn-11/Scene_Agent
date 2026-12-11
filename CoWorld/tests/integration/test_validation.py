from coworld.loop import stage
from coworld.validate import Validator
from coworld.workspace import read


def test_geometry_and_negative(garden, cfg, tmp_path):
    r, s, c = garden
    plan, ev = stage(r, cfg, "fixture", False, s, c, [], tmp_path, ["geometry"])
    v = Validator(cfg).check(
        r, s, tmp_path / "workspace", plan, ev, tmp_path / "validation", 1
    )
    assert v.verdict == "accept"
    assert min(v.measurements["geometry"]["changed_pixels"]) > 8
    (tmp_path / "workspace/src/env.js").write_text("throw Error('changed')")
    rejected = Validator(cfg).check(
        r, s, tmp_path / "workspace", plan, ev, tmp_path / "reject", 1
    )
    assert rejected.verdict == "reject" and "scope_violation" in rejected.findings[0]
    assert read(r / "head.json") == s
