"""Bound and checkpoint large camera prechecks without changing camera order."""

from ..workspace import Failure, canonical, digest, read, write

BATCH_SIZE = 32
MAX_SPLITS = 3


def precheck_batches(out, request, revision, execute, *, initial_timeout=False):
    cameras = request["cameras"]
    if not cameras:
        return execute(out, request)
    options = {k: v for k, v in request.items() if k != "cameras"}
    key = digest(canonical([revision, request]))
    root = out / "precheck-batches" / key

    def part(start, stop, depth=0):
        folder = root / f"{start}-{stop}"
        receipt = folder / "receipt.json"
        subset = cameras[start:stop]
        chunk = {**options, "cameras": subset}
        report = None
        if receipt.is_file():
            saved = read(receipt)
            report = saved.get("report")
            if saved.get("digest") != digest(canonical([key, start, stop, report])):
                raise Failure("stale_revision", "precheck batch receipt changed")
        split = folder / "split.json"
        if initial_timeout and depth == 0 and not split.exists():
            write(split, {"reason": "blender_timeout"})
        if not report and not split.exists():
            try:
                report = execute(folder, chunk)
            except Failure as exc:
                if (
                    exc.code != "blender_timeout"
                    or depth >= MAX_SPLITS
                    or len(subset) <= 1
                ):
                    raise
                write(split, {"reason": exc.code})
        if report is None and split.exists() and depth < MAX_SPLITS and len(subset) > 1:
            mid = (start + stop) // 2
            yield from part(start, mid, depth + 1)
            yield from part(mid, stop, depth + 1)
            return
        if not report or [r["name"] for r in report["results"]] != [
            c["name"] for c in subset
        ]:
            raise Failure("invalid_capture", "incomplete or reordered precheck batch")
        if not receipt.exists():
            write(
                receipt,
                {
                    "report": report,
                    "digest": digest(canonical([key, start, stop, report])),
                },
            )
        yield report

    reports = [
        report
        for start in range(0, len(cameras), BATCH_SIZE)
        for report in part(start, min(len(cameras), start + BATCH_SIZE))
    ]
    rows = [row for report in reports for row in report["results"]]
    times = {
        name: round(sum(r["timings_ms"][name] for r in reports), 3)
        for name in ("eval_ms", "bvh_build_ms", "total_ms")
    }
    times["per_camera_avg_ms"] = round(
        sum(r["timings_ms"]["per_camera_avg_ms"] * len(r["results"]) for r in reports)
        / len(rows),
        3,
    )
    result = {"results": rows, "timings_ms": times}
    write(out / "blender-precheck.json", result)
    return result
