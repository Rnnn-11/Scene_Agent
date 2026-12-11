import json

import pytest

from coworld.harness import Harness


@pytest.mark.parametrize(
    "output,code,expected",
    [
        ({"ok": False, "failed": False}, 0, "negative"),
        ({"ok": True, "failed": False}, 0, "pass"),
        ({"ok": False, "failed": True}, 0, "tool_error"),
        ({"ok": True, "failed": False}, 1, "tool_error"),
        ("bad json", 0, "tool_error"),
        ({}, 0, "tool_error"),
    ],
)
def test_observations(tmp_path, output, code, expected):
    h = Harness()
    h.bin = tmp_path / "instrument"
    h.bin.write_text(
        "#!/usr/bin/env python3\nprint("
        + repr(json.dumps(output) if isinstance(output, dict) else output)
        + ")\nraise SystemExit("
        + str(code)
        + ")"
    )
    h.bin.chmod(0o700)
    assert h.run("check", tmp_path, require=False)["status"] == expected
