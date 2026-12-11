"""Keep a revision-addressed best checkpoint under a frozen scoring protocol."""

import statistics
from pathlib import Path

from .optimization_policy import costs
from .workspace import (
    Failure,
    canonical,
    copy_source,
    digest,
    filehash,
    lock,
    read,
    snapshot,
    verified,
    write,
)


def summarize(records):
    scores = [r["overall"] for r in records]
    return {
        "count": len(scores),
        "mean": statistics.mean(scores) if scores else None,
        "median": statistics.median(scores) if scores else None,
        "stdev": statistics.stdev(scores) if len(scores) > 1 else None,
    }


def eligible(candidate, incumbent, aa, settings):
    if (
        candidate["count"] < settings["repeats"]
        or incumbent["count"] < settings["repeats"]
        or aa is None
    ):
        return "provisional"
    threshold = max(settings["min_gain"], aa)
    # Require both location estimates to clear the pre-registered noise floor.
    if all(candidate[key] - incumbent[key] > threshold for key in ("mean", "median")):
        return "promoted"
    return "below_noise_floor"


class GlobalBest:
    def __init__(self, run, cfg, live):
        self.run = run
        self.cfg = cfg
        self.live = live
        self.root = run / "checkpoints"
        self.settings = cfg["checkpoint"]
        if self.settings["repeats"] < 2 or not 0 <= self.settings["min_gain"] <= 1:
            raise Failure("invalid_protocol", "checkpoint repeats or minimum gain")
        rubric = Path(cfg["verse"]) / "harness/codeverse3d/judges/rubrics/scene.yaml"
        prompt = Path(__file__).with_name("prompts") / "judge.md"
        self.protocol = digest(
            canonical(
                [
                    self.settings,
                    cfg["codex"],
                    live,
                    filehash(rubric),
                    filehash(prompt),
                ]
            )
        )

    def scores(self, revision, out, n):
        from .evaluate import score_workspace

        source = verified(self.run, revision)
        records = []
        for rep in range(self.settings["repeats"]):
            dest = out / f"rep-{rep}"
            receipt = dest / "record.json"
            workspace = dest / "workspace"
            if receipt.exists():
                rec = read(receipt)
                if (
                    rec["revision"] != revision["revision"]
                    or rec["protocol"] != self.protocol
                ):
                    raise Failure("protocol_drift", str(receipt))
                score = workspace / f"judge/r{n:02}/score.json"
                if filehash(score) != rec["score_sha256"]:
                    raise Failure("corrupt_artifact", str(score))
                records.append(read(score))
                continue
            copy_source(source, workspace)
            try:
                score = score_workspace(
                    self.cfg, workspace, dest, n, revision, self.live, rep
                )
            except Failure as exc:
                if self.live or exc.code != "missing_review":
                    raise
                continue
            write(
                receipt,
                {
                    "revision": revision["revision"],
                    "protocol": self.protocol,
                    "score_sha256": filehash(workspace / f"judge/r{n:02}/score.json"),
                },
            )
            records.append(score)
        return records

    def start(self):
        pointer = self.root / "best.json"
        with lock(self.root / ".lock"):
            if pointer.exists():
                current = read(pointer)
                if current["protocol"] != self.protocol:
                    raise Failure("protocol_drift", str(pointer))
                verified(self.run, current["snapshot"])
                return current
            base = read(self.run / "base.json")
            scores = self.scores(base, self.root / "baseline", 0)
            values = [r["overall"] for r in scores]
            result = {
                "snapshot": base,
                "protocol": self.protocol,
                "summary": summarize(scores),
                "scores": scores,
                "aa_range": max(values) - min(values) if len(values) >= 2 else None,
                "provisional": len(values) < self.settings["repeats"],
            }
            write(self.root / "baseline.json", result)
            write(pointer, result)
            return result

    def consider(self, base, folder, n, report):
        pointer = self.root / "best.json"
        source = folder / "workspace"
        entry = folder / "checkpoint.json"
        if report.verdict != "accept":
            if not entry.exists():
                write(
                    entry,
                    {
                        "decision": "engineering_reject",
                        "attempted_revision": report.candidate_revision,
                        "parent_revision": base["revision"],
                        "validation": report.model_dump(),
                        "plan": read(folder / "patch/plan.json"),
                        "reference_assets": read(folder / "reference-inputs.json"),
                        "source_ref": str(source.relative_to(self.run)),
                        "cost": costs(folder.parent),
                    },
                )
            return report
        candidate = snapshot(
            self.run,
            source,
            base["case_id"],
            base["revision"],
            read(folder / "validation/candidate/registry.json"),
        )
        if report.candidate_revision != candidate["revision"]:
            raise Failure("unverified_candidate", candidate["revision"])
        with lock(self.root / ".lock"):
            best = read(pointer)
            records = self.scores(candidate, folder / "checkpoint-judges", n)
            summary = summarize(records)
            if entry.exists():
                existing = read(entry)
                if (
                    existing["snapshot"] != candidate
                    or existing["protocol"] != self.protocol
                    or existing["scores"] != records
                ):
                    raise Failure("protocol_drift", str(entry))
                decision = existing["decision"]
            else:
                decision = eligible(
                    summary, best["summary"], best["aa_range"], self.settings
                )
                if any(
                    not all(
                        v
                        for k, v in r["acceptance_results"].items()
                        if k.startswith("must")
                    )
                    for r in records
                ):
                    decision = "required_item_regression"
                plan = read(folder / "patch/plan.json")
                write(
                    entry,
                    {
                        "snapshot": candidate,
                        "parent_revision": base["revision"],
                        "compared_to": best["snapshot"]["revision"],
                        "protocol": self.protocol,
                        "decision": decision,
                        "scores": records,
                        "summary": summary,
                        "validation": report.model_dump(),
                        "plan": plan,
                        "reference_assets": read(folder / "reference-inputs.json"),
                        "cost": costs(folder.parent),
                        "change_summary": [
                            edit["expected_change"] for edit in plan["edits"]
                        ],
                    },
                )
            if decision == "promoted":
                if best["snapshot"]["revision"] != candidate["revision"]:
                    if best["snapshot"]["revision"] != read(entry)["compared_to"]:
                        raise Failure("stale_revision", candidate["revision"])
                    write(
                        pointer,
                        {
                            **best,
                            "snapshot": candidate,
                            "scores": records,
                            "summary": summary,
                            "provisional": False,
                            "candidate_ref": str(entry.relative_to(self.run)),
                        },
                    )
            elif self.live:
                report.verdict = "reject"
                report.findings.append(decision)
        if records and (folder / "checkpoint-judges/rep-0/record.json").is_file():
            report.score_ref = (
                f"../checkpoint-judges/rep-0/workspace/judge/r{n:02}/score.json"
            )
        report.measurements["checkpoint"] = {"decision": decision, **summary}
        write(folder / "validation/report.json", report.model_dump())
        return report
