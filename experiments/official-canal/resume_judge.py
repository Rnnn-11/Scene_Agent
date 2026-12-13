"""Recover only the independent canal-v2 verdict after the clean native judge timed out."""
import argparse
from contextlib import ExitStack
from decimal import Decimal
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from clean_native import SOURCE, TARGET, check_evidence, freeze
from followup import REC, REV, SCORE
from coworld.adapters.codex import CodexAgent
from coworld.case_import import load_case
from coworld.contracts import SceneSnapshot
from coworld.harness import Harness
from coworld.scene_adapter import ThreeSceneAdapter
from coworld.scene_completion import score_revision
from coworld.workspace import (copy_source, describe, digest, filehash, lock, read, runpath,
                               snapshot, verified, write)

DEST = TARGET + "-judge-resume"
TIMEOUT = 1200


def saved_answer(call):
    """Prefer an existing final response. Never send another request after a completed turn."""
    output = call / "out.json"
    if output.exists() and output.stat().st_size:
        return output.read_text()
    message = None
    events = call / "events.raw.jsonl"
    if events.exists():
        for line in events.read_text(errors="replace").splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            item = event.get("item") or {}
            if event.get("type") == "item.completed" and item.get("type") == "agent_message":
                message = item.get("text")
            if event.get("type") == "turn.completed":
                if not message:
                    raise RuntimeError("Turn completed without recoverable output. Check the original log.")
                return message
    return None


def packet_inputs(folder, judge):
    packet, call = folder / "rating/packet", folder / "rating/call"
    inv = read(call / "invocation.json")
    if (inv.get("stage") != "judge" or inv.get("status") != "uncertain"
            or inv.get("error_type") != "TimeoutExpired" or inv.get("shell_tool") is not False
            or any(inv.get(k) != judge[k] for k in ("model", "effort"))
            or (folder / SCORE).exists() or (call / "receipt.json").exists()):
        raise RuntimeError("Only an unscored timed-out independent judge can be recovered")
    brief = (packet / "brief.md").read_text()
    prompt = Path("src/coworld/prompts/judge.md").read_text() + "\n" + json.dumps({"brief": brief}, ensure_ascii=False)
    images = sorted(packet.glob("*.png"))
    if (digest(prompt.encode()) != inv["prompt_sha256"] or filehash(call / "prompt.txt") != inv["prompt_sha256"]
            or not images or [i.name for i in images] != inv["images"]
            or [filehash(i) for i in images] != inv["image_sha256"]):
        raise RuntimeError("Original prompt or attachments changed")
    evidence = read(folder / "timing/evidence.json")
    timing = [filehash(i) for i in images if i.name.startswith("timing_")]
    if (evidence["version"] != "canal-v2" or not timing
            or timing != [i["sha256"] for i in evidence["attachments"]]
            or json.dumps(evidence["report"], ensure_ascii=False) not in brief):
        raise RuntimeError("Original timing evidence differs from judge packet")
    for name, sha in evidence["sources"].items():
        if Path(name).name != name or filehash(folder / "timing" / name) != sha:
            raise RuntimeError("Timing capture changed")
    return inv, saved_answer(call)


def score_native(original, dest, work, cfg, inv, answer):
    """Feed the exact archived evidence to the pinned judge, then use the upstream score tool."""
    rating = dest / "rating"
    packet = rating / "packet"
    call = rating / "call"
    ws = dest / "workspace"
    score = ws / "judge/r00"
    if not (dest / SCORE).exists():
        copy_source(work, ws)
        score.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original / "workspace/judge/r00/pack.json", score / "pack.json")
        shutil.copytree(original / "timing", dest / "timing", dirs_exist_ok=True)
        shutil.copytree(original / "rating/packet", packet, dirs_exist_ok=True)
        if answer is None:
            print("Native independent judge, original packet,", len(inv["images"]), "attachments")
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                shutil.copytree(packet, root, dirs_exist_ok=True)
                images = sorted(root.glob("*.png"))
                if ([filehash(i) for i in images] != inv["image_sha256"] or
                        filehash(root / "brief.md") != filehash(original / "rating/packet/brief.md")):
                    raise RuntimeError("Packet copy mismatch")
                answer = CodexAgent(cfg, True).invoke("judge", root, call,
                    {"brief": (root / "brief.md").read_text()}, images=images)
        else:
            print("Using archived Native output, no second Native call")
            write(call / "invocation.json", inv)
        current = read(call / "invocation.json")
        for k in ("prompt_sha256", "images", "image_sha256", "model", "effort", "shell_tool", "version"):
            if current[k] != inv[k]:
                raise RuntimeError(f"Unexpected judge input change: {k}")
        write(score / "judgment.json", json.loads(answer.strip().removeprefix("```json").removesuffix("```").strip()))
        obs = Harness(cfg["verse"]).run("score", ws, log=rating / "score-observation.json", require=False)
        if obs["status"] == "tool_error" or not (dest / SCORE).is_file():
            raise RuntimeError(f"Native score failed, inspect {rating}")
    return check_evidence(dest)


def resume(live):
    base, dest = runpath(TARGET), runpath(DEST)
    original = base / "group-01/native/independent"
    protocol = freeze(runpath(SOURCE))
    if (read(base / "frozen.json") != protocol or read(base / "protocol.json") != protocol
            or (base / "diagnostic.json").exists() or runpath(TARGET + "-evidence-v2").exists()
            or read(original / "native-reopen/reopen.json")["status"] != "pass"):
        raise RuntimeError("Expected the original incomplete canal-v2 comparison with successful reopen")
    cfg = protocol["configuration"]
    head = subprocess.check_output(["git", "-C", cfg["verse"], "rev-parse", "HEAD"], text=True).strip()
    if (head != protocol["scoring"]["renderer_commit"] or
            os.environ["MIFY_RESPONSES_BASE_URL"].rstrip("/") != protocol["runtime"]["gateway_base_url"]):
        raise RuntimeError("Renderer commit or Mify endpoint changed")
    case = load_case(protocol["case"]["id"])
    chosen = read(runpath(REC) / "completion/delivery.json")["snapshot"]
    if chosen["revision"] != REV or chosen["case_id"] != case["case_id"]:
        raise RuntimeError("Unexpected CoWorld submission")
    cw = verified(runpath(REC), chosen)
    manifest = read(original / "scene.json")
    native = verified(original, {k: manifest[k] for k in SceneSnapshot.model_fields})
    if (manifest["case_id"] != case["case_id"] or describe(native) != describe(original / "workspace")
            or read(original / "timing/probe.json")["source"] != describe(native)):
        raise RuntimeError("Native submission changed")
    judge = cfg["independent_judge"]
    inv, answer = packet_inputs(original, judge)
    print("Verified frozen sources, successful reopen and", len(inv["images"]), "original images")
    if not live:
        print("Preflight only. Archived Native response available:", answer is not None)
        return
    inputs = dict(scope="diagnostic_only", protocol_sha256=filehash(base / "frozen.json"),
                  native_revision=manifest["revision"], coworld_revision=REV,
                  original_invocation=filehash(original / "rating/call/invocation.json"),
                  pack_sha256=filehash(original / "workspace/judge/r00/pack.json"),
                  previous_timeout_s=judge["timeout_s"], timeout_s=TIMEOUT,
                  native_answer_reused=answer is not None, original_charge="unknown",
                  recovery_sha256=filehash(Path(__file__)), max_new_calls_per_side=1)
    dest.mkdir(exist_ok=True)
    record = dest / "inputs.json"
    if record.exists() and read(record) != inputs:
        raise RuntimeError("Recovery inputs changed")
    if not record.exists():
        write(record, inputs)
    if (dest / "diagnostic.json").exists():
        print("Existing results retained", dest / "diagnostic.json")
        return
    cfg = {**cfg, "independent_judge": {**judge, "timeout_s": TIMEOUT},
           "budgets": {**cfg["budgets"], "model_calls": 1}}
    for side in ("native", "coworld"):
        folder = dest / side
        write(folder / "case.json", case)
        (folder / ".shared-model-budget").touch()
    report = dict(scope="diagnostic_only", inputs_sha256=filehash(record))
    report["native"] = score_native(original, dest / "native", native,
                                     {**cfg, "codex": cfg["independent_judge"]}, inv, answer)
    print("Native independent score saved. Preparing CoWorld canal-v2 review")
    folder = dest / "coworld"
    snap = snapshot(folder, cw, case["case_id"])
    write(folder / "snapshot.json", snap)
    source = verified(folder, snap)
    reopen = folder / "native-reopen/reopen.json"
    gate = read(reopen) if reopen.exists() else ThreeSceneAdapter(cfg).reopen(source, reopen.parent)
    if gate["status"] != "pass":
        raise RuntimeError("CoWorld reopen failed")
    score_revision(folder, source, snap, folder, cfg, case)
    report["coworld"] = check_evidence(folder)
    report["delta_coworld_minus_native"] = str(Decimal(report["coworld"]["score"]) - Decimal(report["native"]["score"]))
    report["must_have"] = [
        {"id": f"must{i}", "requirement": text,
         **{s: report[s]["must"][f"must{i}"] for s in ("coworld", "native")}}
        for i, text in enumerate(case["must_have"], 1)]
    write(dest / "diagnostic.json", report)
    print("Independent scores", report["coworld"]["score"], report["native"]["score"], dest / "diagnostic.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    with ExitStack() as stack:
        for name in ("canal-serial-v2", "canal-followup-001750", "canal-native180-repair-20261213-001750"):
            stack.enter_context(lock(Path("runs").resolve() / f".{name}.lock"))
        resume(args.live)
