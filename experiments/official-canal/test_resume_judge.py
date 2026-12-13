"""Offline tests with a synthetic timed-out call. No provider access."""
import json
from pathlib import Path
from unittest.mock import patch

import pytest

import resume_judge as recovery
from coworld.workspace import digest, filehash, write


def test_completed_turn_is_not_replayed(tmp_path):
    raw = tmp_path / "events.raw.jsonl"
    raw.write_text('{"type":"turn.started"}\n')
    assert recovery.saved_answer(tmp_path) is None
    raw.write_text('{"type":"turn.completed"}\n')
    with pytest.raises(RuntimeError, match="completed"):
        recovery.saved_answer(tmp_path)
    raw.write_text('{"type":"item.completed","item":{"type":"agent_message","text":"saved"}}\n'
                   '{"type":"turn.completed"}\n')
    assert recovery.saved_answer(tmp_path) == "saved"
    (tmp_path / "out.json").write_text("official")
    assert recovery.saved_answer(tmp_path) == "official"


@pytest.fixture
def original(tmp_path):
    packet = tmp_path / "rating/packet"
    call = tmp_path / "rating/call"
    packet.mkdir(parents=True)
    call.mkdir()
    img = packet / "timing_00.png"
    img.write_bytes(b"fixture")
    brief = json.dumps({"samples": 91})
    (packet / "brief.md").write_text(brief)
    prompt = Path("src/coworld/prompts/judge.md").read_text() + "\n" + json.dumps({"brief": brief})
    (call / "prompt.txt").write_text(prompt)
    write(tmp_path / "timing/evidence.json", dict(version="canal-v2", sources={},
          attachments=[dict(sha256=filehash(img))], report=json.loads(brief)))
    judge = dict(model="fixture", effort="medium")
    write(call / "invocation.json", dict(stage="judge", status="uncertain", error_type="TimeoutExpired",
          shell_tool=False, prompt_sha256=digest(prompt.encode()), images=[img.name],
          image_sha256=[filehash(img)], **judge))
    return tmp_path, judge


@pytest.mark.parametrize("file", ["rating/packet/brief.md", "rating/packet/timing_00.png", "rating/call/prompt.txt"])
def test_packet_tampering(original, file):
    assert recovery.packet_inputs(*original)[1] is None
    (original[0] / file).write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="changed"):
        recovery.packet_inputs(*original)


def test_no_retry_when_scored(original):
    write(original[0] / recovery.SCORE, {})
    with pytest.raises(RuntimeError, match="unscored"):
        recovery.packet_inputs(*original)


def test_completed_side_skips_model_and_scorer(tmp_path):
    write(tmp_path / recovery.SCORE, {})
    with patch.object(recovery, "check_evidence", return_value="ok"), patch.object(recovery, "CodexAgent") as agent:
        assert recovery.score_native(None, tmp_path, None, {}, {}, None) == "ok"
        agent.assert_not_called()
