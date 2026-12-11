import subprocess
from pathlib import Path

import yaml

from .workspace import Failure, canonical, config, digest


def git(repo, *args):
    proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True)
    if proc.returncode:
        raise Failure("missing_git_object", proc.stderr.decode().strip())
    return proc.stdout


def load_case(
    case_id, catalog="configs/cases.yaml", repo=Path("vendor/3dcodeverse"), verify=True
):
    rows = config(catalog)
    if case_id not in rows:
        raise Failure("unknown_case", case_id)
    item = rows[case_id]
    lock = config("configs/upstreams.lock.yaml")["history"]
    obj = lock["commit"] + ":" + item["path"]
    raw = git(repo, "show", obj)
    data = yaml.safe_load(raw)
    row = next((r for r in data["prompts"] if r["id"] == case_id), None)
    if not row:
        raise Failure("unknown_case", case_id)
    case = {k: row[k] for k in ("prompt", "tier", "category", "must_have")}
    case.update(
        schema_version=1,
        case_id=case_id,
        track=data["track"],
        language=data["language"],
        dimensions_m=row.get("dimensions_m", {}),
        constraints={
            k: v for k, v in row.items() if k not in {*case, "id", "dimensions_m"}
        },
        provenance={
            **lock,
            "path": item["path"],
            "blob_sha": git(repo, "rev-parse", obj).decode().strip(),
        },
    )
    case["content_sha256"] = digest(canonical(case))
    if verify and item["content_sha256"] != case["content_sha256"]:
        raise Failure("content_mismatch", case_id)
    return case


def init_args(case):
    args = [
        "--track",
        case["track"],
        "--language",
        case["language"],
        "--prompt",
        case["prompt"],
    ]
    for text in case["must_have"]:
        args.extend(["--must-have", text])
    for k, v in case["dimensions_m"].items():
        args.extend(["--dims", f"{k}={v}"])
    return args
