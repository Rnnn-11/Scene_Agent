"""Opt-in run timings and resource-aware Blender limits. No scene or prompt contents."""

import json
import os
import threading
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from itertools import chain
from pathlib import Path

from .workspace import read, write

_active = ContextVar("coworld_performance", default=None)


def _number(path):
    try:
        return int(Path(path).read_text())
    except (OSError, ValueError):
        return None


def _v1_pressure(folder, used):
    """Discount only clean backed pages, using counters from the same hierarchy."""
    try:
        stats = dict(
            line.split() for line in (folder / "memory.stat").read_text().splitlines()
        )
        prefix = "total_" if any(k.startswith("total_") for k in stats) else ""

        def value(k):
            return max(0, int(stats[prefix + k]))

        files = value("active_file") + value("inactive_file")
        backed = value("cache") - value("shmem")
        clean = max(0, min(files, backed) - value("dirty") - value("writeback"))
        return min(used, max(value("rss"), used - clean))
    except (OSError, ValueError, KeyError):
        return used


def resources(root=Path("/sys/fs/cgroup")):
    cpus = (
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else os.cpu_count() or 1
    )
    try:
        quota, period = map(int, (root / "cpu.max").read_text().split())
    except (OSError, ValueError):
        quota = _number(root / "cpu/cpu.cfs_quota_us")
        period = _number(root / "cpu/cpu.cfs_period_us")
    if quota and quota > 0 and period and period > 0:
        cpus = min(cpus, max(1, quota // period))
    try:
        free = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_AVPHYS_PAGES")
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                free = int(line.split()[1]) * 1024
    except (OSError, ValueError, AttributeError):
        free = 4 << 30
    for limit, current in [
        ("memory.max", "memory.current"),
        ("memory/memory.limit_in_bytes", "memory/memory.usage_in_bytes"),
    ]:
        cap, used = _number(root / limit), _number(root / current)
        if cap and cap > 0 and used is not None:
            if current == "memory/memory.usage_in_bytes":
                used = _v1_pressure(root / "memory", used)
            free = min(free, max(0, cap - used))
    return cpus, free


def bounded(value, default, ceiling):
    try:
        return max(1, min(ceiling, int(value)))
    except (ValueError, TypeError):
        return default


def schedule(cpus, free, *, scene_bytes=0, threads=None):
    # Keep room for the host and concurrent model services. A blend can expand substantially.
    budget = max(1, cpus * 3 // 4)
    per_worker = max(2 << 30, 12 * scene_bytes)
    memory_limit = max(1, (free * 3 // 4) // per_worker)
    requested = threads or os.getenv("COWORLD_BLENDER_THREADS")
    width = bounded(requested, 4, 16) if requested else min(4, budget)
    workers = min(
        bounded(os.getenv("COWORLD_BLENDER_WORKERS"), 8, 8),
        memory_limit,
        max(1, budget // width),
    )
    threads = min(budget, width) if requested else min(12, budget // workers)
    return {
        "workers": workers,
        "threads": threads,
        "cpus": cpus,
        "available_bytes": free,
    }


def worker_limit(backend, ws=None):
    if getattr(backend, "fast", False):
        size = 0
        if ws:
            try:
                size = (Path(ws) / "scene.blend").stat().st_size
            except OSError:
                pass
        plan = schedule(
            *resources(), scene_bytes=size, threads=backend.cfg.get("threads")
        )
        return min(backend.parallelism["workers"], plan["workers"])
    return bounded(os.getenv("COWORLD_BLENDER_WORKERS"), 4, 8)


def _events(path):
    if path.exists():
        with path.open() as stream:
            for line in stream:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue  # A reader may race a write, or a previous session was interrupted.


def summary(run):
    root = Path(run) / "performance"
    stages, models, renders, counts = Counter(), Counter(), Counter(), Counter()
    intervals = defaultdict(list)
    cpu_plan = None
    edits = Counter()
    retry_s = 0.0
    for e in _events(root / "timeline.jsonl"):
        kind, elapsed = e["kind"], e["elapsed_s"]
        counts[kind] += 1
        if kind == "stage":
            stages[e["stage"]] += elapsed
        elif kind == "schedule":
            cpu_plan = {
                k: e[k] for k in ("workers", "threads", "cpus", "available_bytes")
            }
        elif kind == "edit":
            edits[e["status"]] += elapsed
        elif kind == "model":
            models[e["task"]] += elapsed
            counts["model_retries"] += int(e["retry"])
            counts["model_images"] += e["images"]
            counts["payload_bytes"] += e.get("input_bytes", 0)
            if e["retry"]:
                retry_s += elapsed
        elif kind.startswith("blender."):
            renders[kind] += elapsed
            counts["rendered_views"] += e.get("views", 0)
            if e.get("masks"):
                counts["mask_views"] += e["views"]
        elif kind == "cache":
            counts["hits"] += e["hits"]
            counts["misses"] += e["misses"]
        if kind != "stage" and elapsed > 0:
            intervals[kind].append((e["start"], e["start"] + elapsed))
        if e.get("failed"):
            counts["failed_" + kind] += 1

    def union(rows):
        end = total = 0
        for a, b in sorted(rows):
            total += max(0, b - max(a, end))
            end = max(end, b)
        return round(total, 3)

    wall = {k: union(v) for k, v in intervals.items()}
    calls = Counter()
    for row in _events(root / "usage.jsonl"):
        for k in ("input_tokens", "output_tokens", "total_tokens"):
            if type(row.get(k)) is int:
                calls[k] += row[k]
        calls["unknown_usage"] += int(type(row.get("total_tokens")) is not int)
    count = counts["hits"] + counts["misses"]
    result = {
        "stage_s": dict(stages),
        "model_s": dict(models),
        "worker_s": dict(renders),
        "wall_s_by_operation": wall,
        "measured_wall_s": union(chain.from_iterable(intervals.values())),
        "cpu_plan": cpu_plan,
        "edit_s_by_status": dict(edits),
        "model_retry_s": retry_s,
        "counters": dict(counts),
        "usage": dict(calls),
        "cache_hit_rate": round(counts["hits"] / count, 4) if count else None,
    }
    state = Path(run) / "v5-state.json"
    if state.exists():
        d = read(state)
        outcomes = d.get("refinement_outcomes", [])
        result.update(
            stage=d.get("current_stage"),
            status=d.get("status"),
            elapsed_s=d.get("elapsed_s"),
            edits=len(outcomes),
            rollbacks=sum(not x["accepted"] for x in outcomes),
            media=d.get("telemetry", {}),
        )
    return result


class Trace:
    def __init__(self, run):
        self.root = Path(run) / "performance"
        self.lock = threading.Lock()
        self.opened = set()
        self.stage = "startup"
        self.start = time.monotonic()

    def append(self, name, row):
        with self.lock, (self.root / name).open("ab+") as f:
            # An interrupted last line must not swallow the first record of a resumed run.
            if name not in self.opened:
                if f.tell():
                    f.seek(-1, os.SEEK_END)
                    if f.read(1) != b"\n":
                        f.write(b"\n")
                self.opened.add(name)
            f.write((json.dumps(row, separators=(",", ":")) + "\n").encode())

    def event(self, kind, elapsed=0.0, **details):
        self.append(
            "timeline.jsonl",
            dict(
                kind=kind,
                stage=self.stage,
                start=time.time() - elapsed,
                elapsed_s=elapsed,
                **details,
            ),
        )

    def switch(self, name):
        self.event("stage", time.monotonic() - self.start)
        self.stage, self.start = name, time.monotonic()
        cpus, free = resources()
        self.append(
            "resource-usage.jsonl",
            {"at": time.time(), "stage": name, "cpus": cpus, "available_bytes": free},
        )

    def finish(self):
        self.event("stage", time.monotonic() - self.start)
        data = summary(self.root.parent)
        for name, value in [
            ("stage-summary", data["stage_s"]),
            (
                "render-summary",
                {
                    "seconds": data["worker_s"],
                    "cpu_plan": data["cpu_plan"],
                    "counters": data["counters"],
                    "cache_hit_rate": data["cache_hit_rate"],
                },
            ),
            ("model-summary", {"seconds": data["model_s"], "usage": data["usage"]}),
            ("bottlenecks", data),
        ]:
            write(self.root / (name + ".json"), value)


@contextmanager
def tracking(run, enabled):
    trace = Trace(run) if enabled else None
    token = _active.set(trace)
    try:
        if trace:
            trace.root.mkdir(parents=True, exist_ok=True)
        yield trace
    finally:
        _active.reset(token)
        if trace:
            trace.finish()


@contextmanager
def timing(kind, *, trace=None, **fields):
    trace = trace or _active.get()
    if not trace:
        yield
        return
    start = time.monotonic()
    failed = True
    try:
        yield
        failed = False
    finally:
        trace.event(kind, time.monotonic() - start, failed=failed, **fields)


@contextmanager
def invocation(stage, dest, retry, images, input_bytes):
    trace = _active.get()
    log = dest / "invocation.json"
    if not trace or log.exists():
        yield
        return
    try:
        with timing(
            "model", task=stage, retry=retry, images=images, input_bytes=input_bytes
        ):
            yield
    finally:
        try:
            usage = read(log).get("usage") or {}
        except (OSError, ValueError):
            usage = {}
        trace.append(
            "usage.jsonl",
            dict(
                task=stage,
                **{
                    k: usage.get(k)
                    for k in ("input_tokens", "output_tokens", "total_tokens")
                },
            ),
        )


@contextmanager
def wait_for(guard, name):
    start = time.monotonic()
    with guard:
        trace = _active.get()
        if trace:
            trace.event(name, time.monotonic() - start)
        yield
