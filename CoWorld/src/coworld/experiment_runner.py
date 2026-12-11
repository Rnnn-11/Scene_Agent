"""Summarize complete randomized blocks and report missing pair counts."""

import itertools
import random
import statistics


def paired(values):
    if not values:
        return {"n": 0, "mean": None, "bootstrap_95": None, "p_two_sided": None}
    count = len(values)
    mean = statistics.mean(values)
    if count < 2:
        return {"n": count, "mean": mean, "bootstrap_95": None, "p_two_sided": None}
    rng = random.Random(20261207)
    boot = sorted(statistics.mean(rng.choices(values, k=count)) for _ in range(4000))
    signs = (
        itertools.product((-1, 1), repeat=count)
        if count <= 16
        else (rng.choices((-1, 1), k=count) for _ in range(10000))
    )
    extreme = total = 0
    for assignment in signs:
        total += 1
        extreme += (
            abs(sum(x * s for x, s in zip(values, assignment)))
            >= abs(sum(values)) - 1e-12
        )
    p = extreme / total if count <= 16 else (extreme + 1) / (total + 1)
    return {
        "n": count,
        "mean": mean,
        "bootstrap_95": [boot[99], boot[3899]],
        "p_two_sided": p,
    }


def experiment_summary(rows):
    groups = {}
    blocks = {}
    for row in rows:
        groups.setdefault(row["arm"], []).append(row)
        blocks.setdefault((row["case_id"], row["block"]), {})[row["arm"]] = row
    arms = {}
    for arm, group in groups.items():
        scored = [row["score"] for row in group if row["score"] is not None]
        costs = [
            row["usd"]
            for row in group
            if row.get("usd") is not None and row.get("runnable")
        ]
        dims = {}
        for row in group:
            for name in sorted(
                {k for s in row.get("scores", []) for k in s.get("scores", {})}
            ):
                dims.setdefault(name, []).append(
                    statistics.mean(
                        s["scores"][name]
                        for s in row.get("scores", [])
                        if name in s.get("scores", {})
                    )
                )
        arms[arm] = {
            "cells": len(group),
            "n": len(scored),
            "mean": statistics.mean(scored) if scored else None,
            "stdev": statistics.stdev(scored) if len(scored) > 1 else None,
            "dimensions": {
                key: statistics.mean(values) for key, values in dims.items()
            },
            "success_rate": len(scored) / len(group),
            "engineering_failure_rate": sum(
                row.get("status")
                in {"negative", "tool_error", "invalid_plan", "scope_violation"}
                or (
                    row.get("attempts")
                    and all(
                        a["verdict"] == "reject"
                        and "checkpoint" not in a.get("measurements", {})
                        for a in row["attempts"]
                    )
                )
                for row in group
                if row.get("attempts")
                or row.get("status")
                in {"negative", "tool_error", "invalid_plan", "scope_violation"}
            )
            / len(group),
            "usd_mean_known": statistics.mean(costs) if costs else None,
            "usd_known_n": len(costs),
            "wall_s_mean": statistics.mean(row["wall_s"] for row in group),
            "tokens_mean": statistics.mean(
                row["tokens"] for row in group if row.get("tokens") is not None
            )
            if any(row.get("tokens") is not None for row in group)
            else None,
            "gpu_seconds_mean": statistics.mean(
                row.get("gpu_seconds", 0) for row in group
            ),
            "rounds_mean": statistics.mean(
                row["rounds"] for row in group if "rounds" in row
            )
            if any("rounds" in row for row in group)
            else None,
        }
    contrasts = {
        "image_vs_A": {"image": 1, "code-only": -1},
        "video_vs_A": {"video": 1, "code-only": -1},
        "both_vs_A": {"both": 1, "code-only": -1},
        "interaction": {"both": 1, "image": -1, "video": -1, "code-only": 1},
        "adaptive_vs_both": {"adaptive": 1, "both": -1},
    }
    results = {
        name: paired(
            [
                sum(weights[key] * block[key]["score"] for key in weights)
                for block in blocks.values()
                if all(
                    key in block and block[key]["score"] is not None for key in weights
                )
                and len({block[key].get("baseline_revision") for key in weights}) == 1
                and len({block[key].get("score_source") for key in weights}) == 1
            ]
        )
        for name, weights in contrasts.items()
    }
    aa = [
        max(score) - min(score)
        for block in blocks.values()
        if (
            score := next(
                (
                    r["aa_scores"]
                    for r in block.values()
                    if len(r.get("aa_scores", [])) > 1
                ),
                None,
            )
        )
    ]
    return {
        "arms": arms,
        "contrasts": results,
        "aa_ranges": aa,
        "cases": len({row["case_id"] for row in rows}),
        "blocks": len(blocks),
        "sources": sorted({row.get("score_source", "unrecorded") for row in rows}),
    }
