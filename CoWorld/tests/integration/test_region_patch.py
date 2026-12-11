import pytest

from coworld.contracts import PatchPlan
from coworld.loop import fork, stage
from coworld.validate import Validator
from coworld.workspace import Failure, contained, read, verified, write


def test_region_compiles_two_moves_and_rejects_tampering(garden, cfg, tmp_path):
    parent, base, _ = garden
    run = tmp_path / "region"
    fork(parent, run)
    cap = run / "baseline-capture"
    registry = read(cap / "registry.json")["registry"]
    zone = next(row["zone_id"] for row in registry if row["object_id"] == "bridge")
    path = "src/zones/pond_court.js"
    permission = {
        "region_id": zone,
        "sites": [
            {
                "object_id": object_id,
                "path": path,
                "template": line,
                "max_distance_m": 0.25,
            }
            for object_id, line in (
                (
                    "bridge",
                    "  buildBridge(object(g,'bridge','TimberBridge',{x},{z},'src/bridge.js'));",
                ),
                ("maple", "  const tree=object(g,'maple','JapaneseMaple',{x},{z});"),
            )
        ],
    }
    cfg["region_permissions"] = [permission]
    folder = run / "rounds/r01/attempt-0"
    edits = [
        {
            "object_id": object_id,
            "intent": "layout",
            "translation_xz_m": [dx, 0.0],
            "expected_change": "Improve grouping around the footbridge.",
            "evidence_ids": ["local-0-geometry"],
            "allowed_paths": [path],
            "geometry_check": None,
        }
        for object_id, dx in (("bridge", 0.12), ("maple", -0.15))
    ]
    raw = dict(
        base_revision=base["revision"],
        edits=edits,
        protected_ids=["koi-0"],
        stop_reason=None,
        permission=permission,
    )
    write(folder / "patch/plan.json", raw)
    plan, evidence = stage(run, cfg, "fixture", False, base, cap, [], folder, [])
    ws = folder / "workspace"
    result = Validator(cfg).check(
        run, base, ws, plan, evidence, folder / "validation", 1
    )
    assert result.verdict == "accept", result.findings
    assert set(result.measurements["layout"]) == {"bridge", "maple"}

    source = contained(ws, path)
    source.write_text(source.read_text() + "\n// additional source change\n")
    tampered = Validator(cfg).check(
        run, base, ws, plan, evidence, folder / "tampered", 1
    )
    assert tampered.verdict == "reject"
    assert tampered.findings[0].startswith("scope_violation")
    assert read(run / "head.json") == base
    verified(run, base)

    edits[0]["translation_xz_m"] = [0.3, 0.0]
    far = PatchPlan.model_validate(raw)
    result = Validator(cfg).check(run, base, ws, far, evidence, folder / "far", 1)
    assert result.findings[0].startswith("transform_limit")
    raw["edits"][0]["translation_xz_m"] = [0.1, 0.0]
    unauthorized = Validator({**cfg, "region_permissions": []}).check(
        run,
        base,
        ws,
        PatchPlan.model_validate(raw),
        evidence,
        folder / "unauthorized",
        1,
    )
    assert unauthorized.findings[0].startswith("scope_violation")
