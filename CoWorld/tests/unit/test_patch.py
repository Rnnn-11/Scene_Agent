import pytest

from coworld.evidence import collect
from coworld.patch import fixture_plan, scope, check_diff
from coworld.workspace import Failure, contained, copy_source, read, verified


@pytest.mark.parametrize(
    "mutation", ["old", "protected", "traversal", "one_view", "outside"]
)
def test_scoped_patch(garden, tmp_path, mutation):
    r, s, c = garden
    registry = read(c / "registry.json")["registry"]
    ev = collect(c, [])
    p = fixture_plan(s, registry, ev, ["geometry"])
    ws = verified(r, s)
    if mutation == "old":
        p.base_revision = "old"
    if mutation == "protected":
        p.protected_ids.append("bridge")
    if mutation == "traversal":
        p.edits[0].allowed_paths = ["../spec.json"]
    if mutation == "one_view":
        p.edits[0].evidence_ids = p.edits[0].evidence_ids[:1]
    if mutation == "outside":
        copy_source(ws, tmp_path)
        (tmp_path / "plan.json").write_text("{}")
        with pytest.raises(Failure):
            check_diff(ws, tmp_path, {"src/bridge.js"})
    else:
        with pytest.raises(Failure):
            scope(s, p, registry, ev, ws)


def test_symlink(tmp_path):
    (tmp_path / "alias").symlink_to("/tmp")
    with pytest.raises(Failure):
        contained(tmp_path, "alias/file")
