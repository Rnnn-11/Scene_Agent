from pathlib import Path

import pytest

from coworld.baseline import baseline
from coworld.workspace import read, verified, describe


@pytest.mark.parametrize("name", ["smoke", "coastal-base"])
def test_rebuild(tmp_path, name, cfg):
    source = Path("tests/fixtures/scenes") / ("garden" if name == "smoke" else "coast")
    base = read(source / "base.json")
    dst = tmp_path / name
    baseline(dst, base["case_id"], cfg, False, "loop")
    rebuilt = read(dst / "base.json")
    assert rebuilt["revision"] == base["revision"]
    assert describe(verified(dst, rebuilt)) == {
        k: base[k] for k in ("tree_sha256", "plan_sha256", "spec_sha256")
    }
    record = read(dst / read(dst / "run.json")["judge_ref"])
    assert all(
        v for k, v in record["acceptance_results"].items() if k.startswith("must")
    )
