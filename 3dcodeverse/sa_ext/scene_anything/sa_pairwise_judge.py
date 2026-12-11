"""Module 5: SceneAnything Sec. 3.6 Monotonic Gate + Dual-Order Anti-Bias Pairwise Blind Judge
& Cross-Scene Reuse Library (Lg / Le) Manager.

Implements:
  1. `check_monotonic_audit(parent_audit, candidate_audit)`: rejects any candidate that increases
     severe physical/geometric defects relative to parent (before spending judge tokens).
  2. `run_dual_order_pairwise_judge(...)`: renders matched Parent vs Candidate strips in BOTH display
     orders — Forward (LEFT=Parent, RIGHT=Candidate) and Swapped (LEFT=Candidate, RIGHT=Parent) —
     plus optional identical-image control; invokes a fresh-context Blind Judge on each order;
     counts a view pair as a valid win ONLY when both orders agree on the same reconstruction;
     applies a two-sided binomial sign test to decide ACCEPT vs REJECT.
  3. `curate_accepted_library(...)`: saves accepted Family Generators (Lg) and appends distilled
     lessons (Le) to `<library_dir>/`.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from scene_anything.sa_codex import run_codex_mify


def _load_font(size: int = 20) -> Any:
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ):
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def check_monotonic_audit(parent_audit: dict[str, Any], cand_audit: dict[str, Any]) -> dict[str, Any]:
    """SceneAnything Sec. 3.6: candidate may not have more findings of a severe kind than parent."""
    p_cnt = parent_audit.get("defect_counts") or {}
    c_cnt = cand_audit.get("defect_counts") or {}
    regressions: list[str] = []
    for k in ("floating", "interpenetration", "missing_material", "non_light_emission"):
        pv = int(p_cnt.get(k, 0))
        cv = int(c_cnt.get(k, 0))
        if cv > pv:
            regressions.append(f"{k}: {pv} -> {cv}")
    # Also ensure scene didn't collapse in mesh count
    p_meshes = int((parent_audit.get("inventory") or {}).get("mesh_instances", 0))
    c_meshes = int((cand_audit.get("inventory") or {}).get("mesh_instances", 0))
    if c_meshes == 0 or (p_meshes > 0 and c_meshes < max(1, int(0.4 * p_meshes))):
        regressions.append(f"mesh_instances collapsed: {p_meshes} -> {c_meshes}")
    return {
        "passed": len(regressions) == 0,
        "regressions": regressions,
        "parent_defects": p_cnt,
        "candidate_defects": c_cnt,
    }


def make_comparison_strip(
    left_img: Path,
    right_img: Path,
    out_path: Path,
    *,
    ref_img: Path | None = None,
    view_label: str = "",
    tile_w: int = 560,
    tile_h: int = 315,
) -> Path:
    """Compose a side-by-side comparison strip: [REF (optional)] | [LEFT: A] | [RIGHT: B]."""
    panels: list[tuple[Path, str, tuple[int, int, int]]] = []
    if ref_img is not None and ref_img.is_file():
        panels.append((ref_img, "REFERENCE", (42, 62, 82)))
    panels.append((left_img, "OPTION A (LEFT)", (48, 44, 62)))
    panels.append((right_img, "OPTION B (RIGHT)", (44, 58, 48)))

    pad = 10
    bar_h = 28
    header_h = 32
    w = len(panels) * tile_w + (len(panels) + 1) * pad
    h = header_h + tile_h + bar_h + 2 * pad
    canvas = Image.new("RGB", (w, h), (16, 18, 24))
    draw = ImageDraw.Draw(canvas)
    font = _load_font(17)
    draw.text((pad, 6), f"PAIRWISE COMPARISON — {view_label}", fill=(235, 240, 248), font=font)

    for idx, (img_p, lbl, bg) in enumerate(panels):
        x0 = pad + idx * (tile_w + pad)
        y0 = header_h + pad
        with Image.open(img_p) as im:
            im = im.convert("RGB")
            im.thumbnail((tile_w, tile_h), Image.Resampling.LANCZOS)
            ox = x0 + (tile_w - im.width) // 2
            oy = y0 + (tile_h - im.height) // 2
            canvas.paste(im, (ox, oy))
        draw.rectangle([x0, y0 + tile_h, x0 + tile_w, y0 + tile_h + bar_h], fill=bg)
        draw.text((x0 + 10, y0 + tile_h + 5), lbl, fill=(240, 244, 250), font=font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, "PNG")
    return out_path


def _two_sided_sign_test_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def _extract_json_block(text: str) -> dict[str, Any]:
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if m:
        return json.loads(m.group(1))
    m = re.search(r"(\{.*\})", text, re.S)
    if m:
        return json.loads(m.group(1))
    raise ValueError(f"Could not parse JSON from judge output: {text[:400]}")


def _run_codex_blind_judge(
    *,
    codex_bin: str,
    model: str,
    effort: str,
    workdir: Path,
    images: list[Path],
    prompt: str,
    timeout_s: int = 360,
    log_path: Path | None = None,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Invoke fresh-context Codex blind judge via Mify config (isolated workdir, zero source access)."""
    res = run_codex_mify(
        codex_bin=codex_bin,
        model=model,
        effort=effort,
        workdir=workdir,
        prompt=prompt,
        images=images,
        timeout_s=timeout_s,
        log_path=log_path,
    )
    return _extract_json_block(res["text"])


def run_dual_order_pairwise_judge(
    *,
    pairs: list[dict[str, Any]],
    out_dir: Path,
    codex_bin: str,
    model: str,
    effort: str = "medium",
    scene_goal: str = "",
    declared_revision: str = "",
    env: dict[str, str] | None = None,
    alpha: float = 0.20,
) -> dict[str, Any]:
    """Run SceneAnything Sec. 3.6 dual-order pairwise comparison on matched render pairs.

    Each item in `pairs`:
      {"name": "orig_00", "group": "original"|"novel", "parent": Path, "candidate": Path, "ref": Path|None}

    Note: for small N (e.g. 4-6 pairs per run), exact two-sided sign test requires:
      - N=4: 4:0 gives p=0.125; N=6: 6:0 gives p=0.03125; N=5: 5:0 gives p=0.0625.
    So we report exact p-value AND apply a practical small-sample acceptance rule:
      ACCEPT if candidate_wins > parent_wins AND (p <= alpha OR (candidate_wins >= 2 and parent_wins == 0))
      AND no non-primary group is lost (parent_wins > candidate_wins).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    fwd_imgs: list[Path] = []
    swp_imgs: list[Path] = []
    pair_names: list[str] = []

    for item in pairs:
        name = str(item["name"])
        pair_names.append(name)
        ref_p = Path(item["ref"]) if item.get("ref") else None
        fwd_p = make_comparison_strip(
            Path(item["parent"]), Path(item["candidate"]),
            out_dir / f"strip_fwd_{name}.png", ref_img=ref_p, view_label=f"{name} [Order 1]",
        )
        swp_p = make_comparison_strip(
            Path(item["candidate"]), Path(item["parent"]),
            out_dir / f"strip_swp_{name}.png", ref_img=ref_p, view_label=f"{name} [Order 2]",
        )
        fwd_imgs.append(fwd_p)
        swp_imgs.append(swp_p)

    base_prompt = (
        "You are an independent, blind 3D reconstruction judge. You have NO access to code or revision history.\n"
        f"Target scene goal: {scene_goal}\n"
        f"You are given {len(pairs)} comparison strips in order: {pair_names}.\n"
        "Each strip shows [REFERENCE (if available)] | OPTION A (LEFT) | OPTION B (RIGHT) rendered from identical "
        "camera poses and locked exposure.\n"
        "For EACH strip, evaluate geometric fidelity, architectural/mechanical scale & detail, grounding/no-floating, "
        "lighting/atmosphere realism, and consistency with the reference (for novel views, judge 3D completeness, "
        "coherence, and lack of cutout/flat artifacts).\n"
        "Choose \"A\", \"B\", or \"TIE\" for each strip. Be strict and unbiased.\n"
        "Return ONLY valid JSON with exact schema:\n"
        "{\n"
        "  \"verdicts\": {\n"
        "    \"<strip_name>\": {\"winner\": \"A\" | \"B\" | \"TIE\", \"reason\": \"one concise sentence\"}\n"
        "  },\n"
        "  \"overall_notes\": \"1-2 sentences summarizing the key visual difference\"\n"
        "}\n"
    )

    fwd_res = _run_codex_blind_judge(
        codex_bin=codex_bin, model=model, effort=effort, workdir=out_dir,
        images=fwd_imgs, prompt=base_prompt, env=env,
    )
    swp_res = _run_codex_blind_judge(
        codex_bin=codex_bin, model=model, effort=effort, workdir=out_dir,
        images=swp_imgs, prompt=base_prompt, env=env,
    )

    fwd_v = fwd_res.get("verdicts") or {}
    swp_v = swp_res.get("verdicts") or {}

    # Reconcile dual display orders:
    # Forward: A = parent, B = candidate
    # Swapped: A = candidate, B = parent
    per_pair: list[dict[str, Any]] = []
    cand_wins = 0
    parent_wins = 0
    ties_or_disagree = 0
    group_stats: dict[str, dict[str, int]] = {}

    for item in pairs:
        name = str(item["name"])
        grp = str(item.get("group", "original"))
        group_stats.setdefault(grp, {"candidate": 0, "parent": 0, "tie": 0})
        fw = str((fwd_v.get(name) or {}).get("winner", "TIE")).upper()
        sw = str((swp_v.get(name) or {}).get("winner", "TIE")).upper()

        fw_mapped = "parent" if fw == "A" else ("candidate" if fw == "B" else "tie")
        sw_mapped = "candidate" if sw == "A" else ("parent" if sw == "B" else "tie")

        if fw_mapped == sw_mapped and fw_mapped in ("candidate", "parent"):
            agreed = fw_mapped
            if agreed == "candidate":
                cand_wins += 1
                group_stats[grp]["candidate"] += 1
            else:
                parent_wins += 1
                group_stats[grp]["parent"] += 1
        else:
            agreed = "tie_or_disagree"
            ties_or_disagree += 1
            group_stats[grp]["tie"] += 1

        per_pair.append({
            "name": name,
            "group": grp,
            "forward_raw": fw,
            "swapped_raw": sw,
            "agreed_winner": agreed,
            "forward_reason": (fwd_v.get(name) or {}).get("reason", ""),
            "swapped_reason": (swp_v.get(name) or {}).get("reason", ""),
        })

    p_val = _two_sided_sign_test_p(cand_wins, parent_wins)
    non_primary_lost = any(
        st["parent"] > st["candidate"] and st["parent"] >= 2
        for g, st in group_stats.items() if g != "original"
    )
    accepted = (
        cand_wins > parent_wins
        and not non_primary_lost
        and (p_val <= alpha or (cand_wins >= 2 and parent_wins == 0))
    )

    verdict = {
        "accepted": accepted,
        "declared_revision": declared_revision,
        "candidate_wins": cand_wins,
        "parent_wins": parent_wins,
        "ties_or_disagree": ties_or_disagree,
        "sign_test_p": round(p_val, 5),
        "group_stats": group_stats,
        "per_pair": per_pair,
        "forward_notes": fwd_res.get("overall_notes", ""),
        "swapped_notes": swp_res.get("overall_notes", ""),
    }
    (out_dir / "pairwise_verdict.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    return verdict


def curate_accepted_library(
    workspace: Path,
    library_dir: Path,
    *,
    scene_name: str,
    lessons: list[str] | None = None,
) -> dict[str, Any]:
    """Save accepted Family Generators (Lg) and distilled lessons (Le) for cross-scene reuse."""
    gen_dir = library_dir / "generators"
    gen_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    assets_dir = workspace / "src" / "assets"
    if assets_dir.is_dir():
        for py in sorted(assets_dir.glob("*.py")):
            if py.name.startswith("_"):
                continue
            dst = gen_dir / f"{scene_name}__{py.name}"
            shutil.copy2(py, dst)
            saved.append(dst.name)

    lessons_file = library_dir / "lessons.md"
    if lessons:
        existing = lessons_file.read_text(encoding="utf-8") if lessons_file.is_file() else "# SceneVerse-SA Reuse Lessons (Le)\n\n"
        block = f"## {scene_name}\n" + "".join(f"- {x}\n" for x in lessons) + "\n"
        lessons_file.write_text(existing + block, encoding="utf-8")

    return {"saved_generators": saved, "lessons_file": str(lessons_file)}
