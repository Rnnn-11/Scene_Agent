from pathlib import Path

import pytest
import yaml

from coworld.case_import import git, init_args, load_case
from coworld.contracts import CaseSpec
from coworld.workspace import Failure, config


@pytest.mark.parametrize("case", list(config("configs/cases.yaml")))
def test_exact_original(case):
    obj = load_case(case)
    CaseSpec.model_validate(obj)
    data = yaml.safe_load(
        (
            Path("tests/fixtures/upstream") / Path(obj["provenance"]["path"]).name
        ).read_text()
    )
    row = next(x for x in data["prompts"] if x["id"] == case)
    assert [row[k] for k in ("prompt", "must_have", "tier", "category")] == [
        obj[k] for k in ("prompt", "must_have", "tier", "category")
    ]
    args = init_args(obj)
    assert [args[i + 1] for i, x in enumerate(args) if x == "--must-have"] == row[
        "must_have"
    ]


def test_missing_id_and_history(tmp_path):
    with pytest.raises(Failure, match="absent"):
        load_case("absent")
    with pytest.raises(Failure):
        git(tmp_path, "show", "unresolved")
