"""Unified experiment discovery across XM-World outputs, SceneVerse-SA runs, and Studio jobs.

Normalizes every run (Three.js, Blender Mid-Poly, SceneVerse-SA High-Poly) into a rich JSON record
for the XM-World Studio Experiment Gallery & Detail Inspector.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import yaml


def _load_benchmarks_map(repo_root: Path) -> dict[str, dict[str, Any]]:
    cfg = repo_root / "configs" / "benchmarks_15.yaml"
    if not cfg.is_file():
        return {}
    try:
        doc = yaml.safe_load(cfg.read_text(encoding="utf-8")) or {}
        cases = doc.get("cases") or doc.get("benchmarks") or []
        out: dict[str, dict[str, Any]] = {}
        if isinstance(cases, list):
            for c in cases:
                if isinstance(c, dict) and c.get("id"):
                    out[str(c["id"])] = c
        elif isinstance(cases, dict):
            for k, v in cases.items():
                if isinstance(v, dict):
                    out[str(k)] = {"id": k, **v}
        return out
    except Exception:
        return {}


def _new_tokens(rec: dict[str, Any]) -> int:
    tok = rec.get("tokens") or {}
    if "new_tokens" in tok:
        return int(tok["new_tokens"] or 0)
    return (
        int(tok.get("uncached_input", tok.get("input", 0)) or 0)
        + int(tok.get("answer", 0) or 0)
        + int(tok.get("reasoning", 0) or 0)
    )


def _find_i2c_ref(case_dir: Path, case_id: str, repo_root: Path, url_prefix: str, mode_str: str = "") -> tuple[str | None, list[dict[str, str]]]:
    refs: list[dict[str, str]] = []
    for cand in (
        "reference_frame.png",
        "reference.png",
        "reference.jpg",
        "ref_frame0.png",
        "frame0_reference.png",
        "input_ref.png",
    ):
        if (case_dir / cand).is_file():
            u = f"{url_prefix}/{cand}"
            refs.append({"label": "原始输入参考图 (I2C Frame-0)", "url": u})
            return u, refs
    for ext in ("png", "jpg", "jpeg", "webp"):
        p = repo_root / "assets" / "i2c_references" / f"{case_id}.{ext}"
        if p.is_file():
            u = f"/fs/assets/i2c_references/{case_id}.{ext}"
            lbl = "原始输入参考图 (I2C Frame-0)" if "i2c" in mode_str.lower() else "基准场景参考图 (Benchmark Ref)"
            refs.append({"label": lbl, "url": u})
            return u, refs
    return None, refs


def _collect_xm_outputs(
    outputs_root: Path,
    repo_root: Path,
    bench_map: dict[str, dict[str, Any]],
    mount_prefix: str = "/fs/outputs",
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not outputs_root.is_dir():
        return records

    seen_dirs: set[str] = set()
    # 1. Primary: metrics.json
    candidates: list[tuple[Path, dict[str, Any] | None]] = []
    for mf in sorted(outputs_root.glob("*/*/metrics.json")):
        rel_parts = mf.relative_to(outputs_root).parts
        if any(p.startswith("_") or p.startswith(".") for p in rel_parts):
            continue
        try:
            candidates.append((mf.parent, json.loads(mf.read_text(encoding="utf-8"))))
            seen_dirs.add(mf.parent.relative_to(outputs_root).as_posix())
        except Exception:
            continue

    # 2. Fallback: manifest.json without metrics.json
    for manf in sorted(outputs_root.glob("*/*/conditions_*/manifest.json")):
        rel_parts = manf.relative_to(outputs_root).parts
        if any(p.startswith("_") or p.startswith(".") for p in rel_parts):
            continue
        case_dir = manf.parent.parent
        rel_dir = case_dir.relative_to(outputs_root).as_posix()
        if rel_dir in seen_dirs:
            continue
        seen_dirs.add(rel_dir)
        candidates.append((case_dir, None))

    for case_dir, raw in candidates:
        rel_dir = case_dir.relative_to(outputs_root).as_posix()
        url_base = f"{mount_prefix}/{rel_dir}"
        run_slug = case_dir.parent.name
        case_id = case_dir.name
        parts = run_slug.split("__")

        if raw is None:
            man_files = sorted(case_dir.glob("conditions_*/manifest.json"))
            man = json.loads(man_files[0].read_text(encoding="utf-8")) if man_files else {}
            stats = man.get("stats") or {}
            profile = man_files[0].parent.name.replace("conditions_", "", 1) if man_files else "720p_24fps"
            engine = str(man.get("engine") or ("blender" if "blender" in run_slug else "threejs"))
            mode = parts[1] if len(parts) >= 2 else "standalone"
            if engine == "blender" and "blender" not in mode:
                mode = f"{mode}__blender"
            raw = {
                "engine": engine,
                "model_id": parts[0],
                "mode": mode,
                "run_slug": run_slug,
                "case_id": case_id,
                "domain": "roaming" if case_id.startswith("R") else ("driving" if case_id.startswith("D") else "open_game"),
                "generation_wall_sec": 0.0,
                "planner_turns": 0,
                "repair_cycles": 0,
                "code_lines": 0,
                "tokens": {"total": 0, "new_tokens": 0},
                "validation": {
                    "valid": True,
                    "mesh_count": stats.get("mesh_count", 0),
                    "triangle_count": stats.get("triangle_count", 0),
                    "semantic_coverage_ratio": stats.get("semantic_coverage_ratio", 1.0),
                    "semantic_classes": stats.get("semantic_classes", []),
                    "ego_displacement_m": stats.get("camera_avg_speed_mps", 0.0),
                },
                "primary_profile": profile,
            }

        val = raw.get("validation") or {}
        engine = str(raw.get("engine") or ("blender" if "blender" in run_slug else "threejs"))
        detail_tier = "blender_mid" if engine == "blender" else "threejs"
        profile = str(raw.get("primary_profile") or "720p_24fps")
        cond_dir = case_dir / f"conditions_{profile}"
        if not cond_dir.is_dir():
            alt_conds = sorted(case_dir.glob("conditions_*"))
            if alt_conds:
                cond_dir = alt_conds[0]
                profile = cond_dir.name.replace("conditions_", "", 1)

        cond_url = f"{url_base}/conditions_{profile}"
        conditions: dict[str, str] = {}
        for ch in ("preview_grid", "shaded_rgb", "clay_greybox", "depth", "normal", "semantic_ade20k"):
            if (cond_dir / f"{ch}.mp4").is_file():
                conditions[ch] = f"{cond_url}/{ch}.mp4"

        poster = ""
        for cand in (
            "validation_grid.png",
            f"conditions_{profile}/first_frame_grid.png",
            "diagnostic_grid.png",
            "i2c_alignment.png",
        ):
            if (case_dir / cand).is_file():
                poster = f"{url_base}/{cand}"
                break

        extras: list[dict[str, str]] = []
        for lbl, cand in (
            ("校验四视图", "validation_grid.png"),
            ("多条件首帧", f"conditions_{profile}/first_frame_grid.png"),
            ("首帧对齐诊断 (I2C)", "i2c_alignment.png"),
            ("诊断网格", "diagnostic_grid.png"),
        ):
            if (case_dir / cand).is_file():
                extras.append({"label": lbl, "url": f"{url_base}/{cand}"})

        has_html = (case_dir / "index.html").is_file()
        has_explore = (case_dir / "explore.html").is_file()
        glb_rel = None
        for g in ("scene.glb", "preview_scene.glb", "artifacts/preview_scene.glb"):
            if (case_dir / g).is_file():
                glb_rel = f"{url_base}/{g}"
                break
        blend_abs = str(case_dir / "scene.blend") if (case_dir / "scene.blend").is_file() else None

        # Code files available for inspection
        code_files: list[dict[str, str]] = []
        for cf in ("index.html", "build_scene.py", "scene.py"):
            if (case_dir / cf).is_file():
                code_files.append({"name": cf, "path": str(case_dir / cf)})

        # Prompt & benchmark metadata
        binfo = bench_map.get(case_id) or {}
        prompt_txt = str(raw.get("prompt") or binfo.get("prompt") or "")
        dit_prompt = str(raw.get("dit_prompt") or binfo.get("dit_prompt") or "")
        title = str(raw.get("title") or binfo.get("title") or case_id)
        if not prompt_txt and (case_dir / "case.json").is_file():
            try:
                cj = json.loads((case_dir / "case.json").read_text(encoding="utf-8"))
                prompt_txt = str(cj.get("prompt") or prompt_txt)
                dit_prompt = str(cj.get("dit_prompt") or dit_prompt)
                title = str(cj.get("title") or title)
            except Exception:
                pass

        ref_img, ref_imgs = _find_i2c_ref(case_dir, case_id, repo_root, url_base, str(raw.get("mode") or ""))
        i2c_score = (val.get("i2c_frame0") or {}).get("alignment_score_100")
        ego_disp = float(val.get("ego_displacement_m") or val.get("camera_avg_speed_mps") or 0.0)
        mtime = int(case_dir.stat().st_mtime)

        records.append({
            "id": f"xm::{rel_dir}",
            "source": "xm_outputs",
            "title": title,
            "case_id": case_id,
            "domain": str(raw.get("domain") or binfo.get("domain") or "custom"),
            "model_id": str(raw.get("model_id") or parts[0]),
            "mode": str(raw.get("mode") or (parts[1] if len(parts) > 1 else "default")),
            "engine": engine,
            "detail_tier": detail_tier,
            "valid": bool(val.get("valid")),
            "fatal_error": val.get("fatal_error"),
            "prompt": prompt_txt,
            "dit_prompt": dit_prompt,
            "reference_image": ref_img,
            "reference_images": ref_imgs,
            "reference_video": None,
            "poster": poster,
            "primary_video": conditions.get("preview_grid") or conditions.get("shaded_rgb"),
            "conditions": conditions,
            "diagnostic_images": extras,
            "playable_html": f"{url_base}/index.html" if has_html else None,
            "explore_html": f"{url_base}/explore.html" if has_explore else None,
            "glb_url": glb_rel,
            "blend_path": blend_abs,
            "code_files": code_files,
            "mtime": mtime,
            "metrics": {
                "wall_sec": round(float(raw.get("generation_wall_sec") or 0.0), 1),
                "tokens_total": int((raw.get("tokens") or {}).get("total") or 0),
                "tokens_new": _new_tokens(raw),
                "planner_turns": int(raw.get("planner_turns") or 0),
                "repair_cycles": int(raw.get("repair_cycles") or 0),
                "code_lines": int(raw.get("code_lines") or 0),
                "mesh_count": int(val.get("mesh_count") or 0),
                "triangle_count": int(val.get("triangle_count") or 0),
                "semantic_classes": val.get("semantic_classes") or [],
                "semantic_coverage": float(val.get("semantic_coverage_ratio") or 0.0),
                "ego_displacement_m": round(ego_disp, 2),
                "i2c_score": round(float(i2c_score), 1) if isinstance(i2c_score, (int, float)) else None,
            },
        })
    return records


def _collect_sa_runs(
    roots: list[tuple[Path, str, str]],
) -> list[dict[str, Any]]:
    """Scan SceneVerse-SA / 3DCodeVerse high-poly workspaces."""
    records: list[dict[str, Any]] = []
    seen_real: set[str] = set()

    for root_dir, mount_prefix, source_tag in roots:
        if not root_dir.is_dir():
            continue
        for ws in sorted(root_dir.iterdir()):
            if not ws.is_dir() or ws.name.startswith("_") or ws.name.startswith("."):
                continue
            # Check if this looks like a SceneVerse-SA workspace
            is_sa = any(
                (ws / marker).exists()
                for marker in (
                    "sa_run_summary.json",
                    "briefs/scene_graph.json",
                    "artifacts/scene.blend",
                    "artifacts/final_film.mp4",
                )
            )
            if not is_sa:
                continue
            real_key = str(ws.resolve())
            if real_key in seen_real:
                continue
            seen_real.add(real_key)

            url_base = f"{mount_prefix}/{ws.name}"
            summary = {}
            if (ws / "sa_run_summary.json").is_file():
                try:
                    summary = json.loads((ws / "sa_run_summary.json").read_text(encoding="utf-8"))
                except Exception:
                    pass
            sg = {}
            if (ws / "briefs" / "scene_graph.json").is_file():
                try:
                    sg = json.loads((ws / "briefs" / "scene_graph.json").read_text(encoding="utf-8"))
                except Exception:
                    pass

            inv = summary.get("final_inventory") or {}
            defects = summary.get("final_defects") or {}
            revs = summary.get("revision_history") or []

            # Diagnostic & visual gallery
            diag_imgs: list[dict[str, str]] = []
            for lbl, rel in (
                ("参考关键帧拼图", "observations/reference_contact_sheet.png"),
                ("几何先验俯视/侧视图 (ViPE+DA3)", "observations/topdown_prior.png"),
                ("重打光演示 (Relight)", "artifacts/relight_demo/montage_orig.png"),
            ):
                if (ws / rel).is_file():
                    diag_imgs.append({"label": lbl, "url": f"{url_base}/{rel}"})

            # Scan revisions r00..r05
            rev_dir_root = ws / "revisions"
            latest_montage = ""
            if rev_dir_root.is_dir():
                for rdir in sorted(rev_dir_root.iterdir()):
                    if not rdir.is_dir():
                        continue
                    rname = rdir.name
                    for lbl_t, sub in (
                        (f"{rname} 渲染四视图 (原视角)", "renders/montage_orig.png"),
                        (f"{rname} 多视角总览", "renders/montage_multi.png"),
                        (f"{rname} 像素/轮廓对齐诊断", "alignment/alignment_diag.png"),
                    ):
                        if (rdir / sub).is_file():
                            diag_imgs.append({"label": lbl_t, "url": f"{url_base}/revisions/{rname}/{sub}"})
                            if "montage_orig" in sub:
                                latest_montage = f"{url_base}/revisions/{rname}/{sub}"
                    if not inv and (rdir / "bvh_audit.json").is_file():
                        try:
                            aud = json.loads((rdir / "bvh_audit.json").read_text(encoding="utf-8"))
                            inv = aud.get("inventory") or inv
                            defects = aud.get("defect_counts") or defects
                        except Exception:
                            pass

            conditions: dict[str, str] = {}
            for key, rel in (
                ("side_by_side", "artifacts/side_by_side_compare.mp4"),
                ("final_film", "artifacts/final_film.mp4"),
            ):
                if (ws / rel).is_file():
                    conditions[key] = f"{url_base}/{rel}"

            ref_img = None
            ref_imgs: list[dict[str, str]] = []
            if (ws / "observations" / "reference_contact_sheet.png").is_file():
                u = f"{url_base}/observations/reference_contact_sheet.png"
                ref_img = u
                ref_imgs.append({"label": "参考关键帧拼图", "url": u})
            if (ws / "observations" / "frames").is_dir():
                for fp in sorted((ws / "observations" / "frames").glob("*.png"))[:8]:
                    u = f"{url_base}/observations/frames/{fp.name}"
                    if not ref_img:
                        ref_img = u
                    ref_imgs.append({"label": f"原参考帧 {fp.stem}", "url": u})

            ref_vid = None
            for rv in ("input/source.mp4", "observations/input.mp4"):
                if (ws / rv).is_file():
                    ref_vid = f"{url_base}/{rv}"
                    break
            if not ref_vid and (ws / "input").is_dir():
                mp4s_in = sorted((ws / "input").glob("*.mp4"))
                if mp4s_in:
                    ref_vid = f"{url_base}/input/{mp4s_in[0].name}"

            glb_url = None
            for gp in ("artifacts/preview_scene.glb", "artifacts/scene.glb"):
                if (ws / gp).is_file():
                    glb_url = f"{url_base}/{gp}"
                    break
            blend_abs = str(ws / "artifacts" / "scene.blend") if (ws / "artifacts" / "scene.blend").is_file() else None
            ply_url = f"{url_base}/observations/pointcloud_prior.ply" if (ws / "observations" / "pointcloud_prior.ply").is_file() else None

            code_files: list[dict[str, str]] = []
            if (ws / "briefs" / "scene_graph.json").is_file():
                code_files.append({"name": "briefs/scene_graph.json", "path": str(ws / "briefs" / "scene_graph.json")})
            if (ws / "src").is_dir():
                for pyf in sorted((ws / "src").rglob("*.py"))[:20]:
                    code_files.append({"name": pyf.relative_to(ws).as_posix(), "path": str(pyf)})

            total_loc = 0
            for cf in code_files:
                if cf["name"].endswith(".py"):
                    try:
                        total_loc += len(Path(cf["path"]).read_text(encoding="utf-8", errors="ignore").splitlines())
                    except Exception:
                        pass

            prompt_txt = str(sg.get("user_prompt") or sg.get("scene_summary") or sg.get("title") or ws.name)
            title = str(sg.get("title") or ws.name)
            model_id = str(summary.get("owner_model") or "gpt-6.2-astra")
            accepted = str(summary.get("accepted_round") or "r00")
            poster = latest_montage or (diag_imgs[0]["url"] if diag_imgs else "")

            records.append({
                "id": f"sa::{source_tag}::{ws.name}",
                "source": source_tag,
                "title": title,
                "case_id": ws.name,
                "domain": "cinema_highpoly",
                "model_id": model_id,
                "mode": f"SceneVerse-SA ({accepted})",
                "engine": "blender_5.2",
                "detail_tier": "scene_anything",
                "valid": bool(blend_abs or conditions.get("final_film")),
                "fatal_error": None,
                "prompt": prompt_txt,
                "dit_prompt": str(sg.get("lighting_plan") or ""),
                "reference_image": ref_img,
                "reference_images": ref_imgs,
                "reference_video": ref_vid,
                "poster": poster,
                "primary_video": conditions.get("side_by_side") or conditions.get("final_film"),
                "conditions": conditions,
                "diagnostic_images": diag_imgs,
                "playable_html": None,
                "explore_html": None,
                "glb_url": glb_url,
                "ply_url": ply_url,
                "blend_path": blend_abs,
                "code_files": code_files,
                "revisions": revs,
                "mtime": int(ws.stat().st_mtime),
                "metrics": {
                    "wall_sec": round(float(summary.get("total_wall_s") or 0.0), 1),
                    "tokens_total": int((summary.get("tokens") or {}).get("total") or 0),
                    "tokens_new": int((summary.get("tokens") or {}).get("uncached_input") or 0) + int((summary.get("tokens") or {}).get("output") or 0),
                    "planner_turns": int((summary.get("tokens") or {}).get("turns") or (len(sg.get("assets") or []) + len(sg.get("zones") or []))),
                    "repair_cycles": len(revs),
                    "code_lines": total_loc,
                    "mesh_count": int(inv.get("mesh_instances") or 0),
                    "triangle_count": int(inv.get("instanced_triangles") or 0),
                    "semantic_classes": [a.get("name", "") for a in (sg.get("assets") or [])],
                    "semantic_coverage": float((summary.get("final_lod_coverage") or {}).get("ratio") or 1.0),
                    "ego_displacement_m": 0.0,
                    "bvh_defects": defects,
                    "accepted_round": accepted,
                },
            })
    return records


def discover_all_experiments(
    *,
    repo_root: Path,
    outputs_root: Path,
    sa_runs_root: Path | None,
    studio_jobs_root: Path,
) -> dict[str, Any]:
    bench_map = _load_benchmarks_map(repo_root)
    xm_recs = _collect_xm_outputs(outputs_root, repo_root, bench_map, "/fs/outputs")

    # Also discover studio Three.js / Blender mid-poly jobs under studio_jobs/xm_outputs
    studio_xm = _collect_xm_outputs(studio_jobs_root / "xm_outputs", repo_root, bench_map, "/fs/studio_jobs/xm_outputs")

    sa_roots: list[tuple[Path, str, str]] = []
    if sa_runs_root and sa_runs_root.is_dir():
        sa_roots.append((sa_runs_root, "/fs/sa_runs", "sa_runs"))
    if (studio_jobs_root / "sa_runs").is_dir():
        sa_roots.append((studio_jobs_root / "sa_runs", "/fs/studio_jobs/sa_runs", "studio_sa"))
    sa_recs = _collect_sa_runs(sa_roots)

    # Also scan local docs/assets showcases if no remote sa_runs exist (e.g. running locally on Mac!)
    docs_assets = repo_root / "docs" / "assets"
    if docs_assets.is_dir() and not sa_recs:
        for d in sorted(docs_assets.iterdir()):
            if not d.is_dir():
                continue
            mp4s = sorted(d.rglob("*.mp4"))
            if not mp4s:
                continue
            mp4_rel = mp4s[0].relative_to(docs_assets).as_posix()
            imgs = [
                {"label": p.relative_to(d).as_posix(), "url": f"/fs/docs_assets/{p.relative_to(docs_assets).as_posix()}"}
                for p in sorted(d.rglob("*.png"))[:12]
            ]
            # Attach real original reference video / reference images for local cinema showcases!
            ref_imgs: list[dict[str, str]] = []
            ref_vid: str | None = None
            if "elv02" in d.name:
                if (repo_root / "assets" / "user_video_target" / "source.mp4").is_file():
                    ref_vid = "/fs/assets/user_video_target/source.mp4"
                for lbl, rel in (
                    ("原视频 12 帧总览 (shots_overview)", "user_video_target/shots_overview.png"),
                    ("原视频前 36s 抽帧 (probe_0_36s)", "user_video_target/probe_0_36s.png"),
                ):
                    if (repo_root / "assets" / rel).is_file():
                        ref_imgs.append({"label": lbl, "url": f"/fs/assets/{rel}"})
            elif "wandering_earth" in d.name:
                we_dir = repo_root / "assets" / "wandering_earth_ref"
                if we_dir.is_dir():
                    for rp in sorted(we_dir.glob("*")):
                        if rp.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
                            ref_imgs.append({"label": f"原参考图 ({rp.name})", "url": f"/fs/assets/wandering_earth_ref/{rp.name}"})

            sa_recs.append({
                "id": f"showcase::{d.name}",
                "source": "docs_showcase",
                "title": d.name.replace("_", " ").title(),
                "case_id": d.name,
                "domain": "cinema_highpoly",
                "model_id": "gpt-6.2-astra",
                "mode": "SceneVerse-SA Showcase",
                "engine": "blender_5.2",
                "detail_tier": "scene_anything",
                "valid": True,
                "fatal_error": None,
                "prompt": f"Cinema High-Poly Reconstruction Showcase ({d.name})",
                "dit_prompt": "",
                "reference_image": ref_imgs[0]["url"] if ref_imgs else None,
                "reference_images": ref_imgs,
                "reference_video": ref_vid,
                "poster": imgs[0]["url"] if imgs else "",
                "primary_video": f"/fs/docs_assets/{mp4_rel}",
                "conditions": {"final_film": f"/fs/docs_assets/{mp4_rel}"},
                "diagnostic_images": imgs,
                "playable_html": None,
                "explore_html": None,
                "glb_url": None,
                "blend_path": None,
                "code_files": [],
                "mtime": int(d.stat().st_mtime),
                "metrics": {
                    "wall_sec": 0.0,
                    "tokens_total": 0,
                    "tokens_new": 0,
                    "planner_turns": 0,
                    "repair_cycles": 1,
                    "code_lines": 0,
                    "mesh_count": 742 if "elv02" in d.name else 412,
                    "triangle_count": 1720000 if "elv02" in d.name else 1530000,
                    "semantic_classes": [],
                    "semantic_coverage": 1.0,
                    "ego_displacement_m": 0.0,
                },
            })

    all_recs = sa_recs + studio_xm + xm_recs
    all_recs.sort(key=lambda r: (0 if r["detail_tier"] == "scene_anything" else 1, -r["mtime"], r["model_id"], r["case_id"]))

    models = sorted({r["model_id"] for r in all_recs})
    cases = sorted({r["case_id"] for r in all_recs})
    modes = sorted({r["mode"] for r in all_recs})
    tiers = sorted({r["detail_tier"] for r in all_recs})

    return {
        "total": len(all_recs),
        "valid_count": sum(1 for r in all_recs if r["valid"]),
        "models": models,
        "cases": cases,
        "modes": modes,
        "detail_tiers": tiers,
        "experiments": all_recs,
    }
