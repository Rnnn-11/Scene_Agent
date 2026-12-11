"""Async Live Job Manager for XM-World Studio.

Supports launching, monitoring, streaming logs, live artifact discovery, automatic live .blend -> .glb
preview export, and cancelling jobs across all 3 generation modes:
  - threejs:        XM-World pure procedural Three.js (fast interactive WASD world)
  - blender_mid:    XM-World Blender mid-poly procedural world + 5-channel DiT conditions
  - scene_anything: SceneVerse-SA Blender 5.2 multi-agent cinema high-poly reconstruction
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

STUDIO_DIR = Path(__file__).resolve().parent
EXPORT_GLB_SCRIPT = STUDIO_DIR / "export_glb_preview.py"


def _slugify(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", text or "scene").strip("_").lower()[:28]
    return s or "scene"


def detect_host_capabilities(
    *,
    repo_root: Path,
    c3d_root: Path | None,
) -> dict[str, Any]:
    """Auto-detect available runtimes (Python, Blender 4.5/5.2, Codex, ViPE+DA3 venv)."""
    def _first_exec(cands: list[Path | str | None]) -> str | None:
        for c in cands:
            if not c:
                continue
            p = Path(str(c))
            if p.is_file() and os.access(p, os.X_OK):
                return str(p)
        return None

    xm_py = _first_exec([
        repo_root / ".venv" / "bin" / "python",
        sys.executable,
    ])
    c3d_py = _first_exec([
        (c3d_root / ".venv" / "bin" / "python") if c3d_root else None,
        xm_py,
    ])
    geom_py = _first_exec([
        (c3d_root / ".venv_geom" / "bin" / "python") if c3d_root else None,
    ])
    blender_mid = _first_exec([
        os.environ.get("XM_BLENDER_BIN"),
        repo_root / ".bin" / "blender" / "blender",
        repo_root / ".bin" / "Blender.app" / "Contents" / "MacOS" / "Blender",
        (c3d_root / ".bin" / "blender52" / "blender") if c3d_root else None,
        shutil.which("blender"),
    ])
    blender_52 = _first_exec([
        os.environ.get("SA_BLENDER_BIN"),
        (c3d_root / ".bin" / "blender52" / "blender") if c3d_root else None,
        blender_mid,
    ])
    codex_bin = _first_exec([
        os.environ.get("SA_CODEX_BIN"),
        repo_root / ".bin" / "node" / "bin" / "codex",
        shutil.which("codex"),
    ])
    vipe_bin = _first_exec([
        (c3d_root / ".venv_geom" / "bin" / "vipe") if c3d_root else None,
        shutil.which("vipe"),
    ])
    sa_ext_dir = (c3d_root / "sa_ext") if (c3d_root and (c3d_root / "sa_ext" / "scene_anything").is_dir()) else repo_root

    return {
        "xm_python": xm_py,
        "c3d_python": c3d_py,
        "geom_python": geom_py,
        "blender_mid": blender_mid,
        "blender_52": blender_52,
        "codex_bin": codex_bin,
        "vipe_bin": vipe_bin,
        "c3d_root": str(c3d_root) if c3d_root and c3d_root.is_dir() else None,
        "sa_ext_dir": str(sa_ext_dir),
        "has_scene_anything": bool(blender_52 and codex_bin and c3d_root and c3d_root.is_dir()),
        "has_blender_mid": bool(blender_mid),
        "has_geom_venv": bool(geom_py),
    }


def export_blend_to_glb(
    blender_bin: str,
    blend_path: Path,
    out_glb: Path,
    *,
    max_tris: int = 350000,
    timeout_s: int = 180,
) -> dict[str, Any]:
    cmd = [
        blender_bin,
        "--background",
        "--factory-startup",
        str(blend_path),
        "--python-exit-code",
        "1",
        "--python",
        str(EXPORT_GLB_SCRIPT),
        "--",
        "--out",
        str(out_glb),
        "--max-tris",
        str(max_tris),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    if proc.returncode != 0 or not out_glb.is_file():
        return {
            "ok": False,
            "error": (proc.stderr or proc.stdout or f"exit {proc.returncode}")[-1000:],
        }
    for line in reversed((proc.stdout or "").splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                return json.loads(line)
            except Exception:
                pass
    return {"ok": True, "out": str(out_glb), "size_mb": round(out_glb.stat().st_size / (1024 * 1024), 2)}


@dataclass
class StudioJob:
    job_id: str
    mode: str  # threejs | blender_mid | scene_anything
    model_id: str
    title: str
    prompt: str
    params: dict[str, Any]
    job_dir: Path
    workspace_dir: Path
    log_path: Path
    status: str = "queued"  # queued | running | completed | failed | cancelled
    stage: str = "Initializing"
    stage_idx: int = 0
    stage_total: int = 4
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    exit_code: int | None = None
    error: str | None = None
    live_preview: dict[str, Any] = field(default_factory=dict)
    _proc: subprocess.Popen[str] | None = field(default=None, repr=False)
    _exported_blend_mtime: float = field(default=0.0, repr=False)
    _export_inflight: bool = field(default=False, repr=False)

    def to_meta_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "mode": self.mode,
            "model_id": self.model_id,
            "title": self.title,
            "prompt": self.prompt,
            "params": self.params,
            "job_dir": str(self.job_dir),
            "workspace_dir": str(self.workspace_dir),
            "log_path": str(self.log_path),
            "status": self.status,
            "stage": self.stage,
            "stage_idx": self.stage_idx,
            "stage_total": self.stage_total,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "exit_code": self.exit_code,
            "error": self.error,
            "live_preview": self.live_preview,
        }


class JobManager:
    def __init__(
        self,
        *,
        repo_root: Path,
        c3d_root: Path | None,
        studio_jobs_root: Path,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.c3d_root = c3d_root.resolve() if c3d_root else None
        self.studio_jobs_root = studio_jobs_root.resolve()
        self.studio_jobs_root.mkdir(parents=True, exist_ok=True)
        self.caps = detect_host_capabilities(repo_root=self.repo_root, c3d_root=self.c3d_root)
        self._lock = threading.Lock()
        self._jobs: dict[str, StudioJob] = {}
        self._load_existing_jobs()

    def _load_existing_jobs(self) -> None:
        meta_root = self.studio_jobs_root / "_meta"
        if not meta_root.is_dir():
            return
        for jf in sorted(meta_root.glob("*.json")):
            try:
                d = json.loads(jf.read_text(encoding="utf-8"))
                st = d.get("status", "failed")
                if st in ("running", "queued"):
                    st = "failed"
                    d["error"] = d.get("error") or "Server restarted while job was running"
                job = StudioJob(
                    job_id=d["job_id"],
                    mode=d["mode"],
                    model_id=d["model_id"],
                    title=d.get("title", d["job_id"]),
                    prompt=d.get("prompt", ""),
                    params=d.get("params") or {},
                    job_dir=Path(d["job_dir"]),
                    workspace_dir=Path(d["workspace_dir"]),
                    log_path=Path(d["log_path"]),
                    status=st,
                    stage=d.get("stage", ""),
                    stage_idx=int(d.get("stage_idx", 0)),
                    stage_total=int(d.get("stage_total", 4)),
                    created_at=float(d.get("created_at", 0.0)),
                    started_at=d.get("started_at"),
                    finished_at=d.get("finished_at"),
                    exit_code=d.get("exit_code"),
                    error=d.get("error"),
                    live_preview=d.get("live_preview") or {},
                )
                self._jobs[job.job_id] = job
            except Exception:
                continue

    def _save_meta(self, job: StudioJob) -> None:
        meta_root = self.studio_jobs_root / "_meta"
        meta_root.mkdir(parents=True, exist_ok=True)
        (meta_root / f"{job.job_id}.json").write_text(
            json.dumps(job.to_meta_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def _rel_studio_url(self, p: Path) -> str | None:
        try:
            rel = p.resolve().relative_to(self.studio_jobs_root).as_posix()
            return f"/fs/studio_jobs/{rel}"
        except Exception:
            return None

    def _prepare_xm_job_cmd(self, job: StudioJob) -> tuple[list[str], dict[str, str], Path]:
        p = job.params
        engine = "blender" if job.mode == "blender_mid" else "threejs"
        harness_mode = str(p.get("harness_mode") or "stirrup_fast")
        case_id = f"job_{job.job_id}"
        ego = str(p.get("ego") or "person")
        camera = str(p.get("camera") or "first_person")
        profile = str(p.get("profile") or "720p_24fps")
        skip_capture = bool(p.get("skip_capture", False))
        ref_img_path = p.get("reference_image_path")

        # Write 1-case benchmark YAML inside job_dir
        bench_yaml = job.job_dir / "bench_single.yaml"
        bench_doc = {
            "cases": [
                {
                    "id": case_id,
                    "domain": "custom",
                    "setting": "studio",
                    "title": job.title,
                    "ego_type": ego,
                    "camera_mode": camera,
                    "dit_prompt": str(p.get("dit_prompt") or job.prompt),
                    "prompt": job.prompt,
                }
            ]
        }
        bench_yaml.write_text(yaml.safe_dump(bench_doc, allow_unicode=True, sort_keys=False), encoding="utf-8")

        # Ensure chosen model is enabled in a job-local models.yaml copy
        models_src = self.repo_root / "configs" / "models.yaml"
        models_doc = yaml.safe_load(models_src.read_text(encoding="utf-8"))
        matched = False
        for m in models_doc.get("models", []):
            if m.get("id") == job.model_id or m.get("model_slug") == job.model_id:
                m["enabled"] = True
                job.model_id = m["id"]
                matched = True
        if not matched:
            models_doc.setdefault("models", []).append({
                "id": _slugify(job.model_id),
                "model_slug": job.model_id,
                "protocol": "openai" if "gpt" in job.model_id.lower() else "anthropic",
                "family": "custom",
                "tier": "custom",
                "max_tokens": 64000,
                "context_window_tokens": 200000,
                "enabled": True,
            })
            job.model_id = _slugify(job.model_id)
        models_yaml = job.job_dir / "models_single.yaml"
        models_yaml.write_text(yaml.safe_dump(models_doc, allow_unicode=True, sort_keys=False), encoding="utf-8")

        input_mode = "t2c"
        ref_dir = job.job_dir / "ref_images"
        if ref_img_path and Path(ref_img_path).is_file():
            input_mode = "i2c"
            ref_dir.mkdir(parents=True, exist_ok=True)
            dst_ref = ref_dir / f"{case_id}.png"
            shutil.copy2(ref_img_path, dst_ref)

        xm_out = self.studio_jobs_root / "xm_outputs"
        xm_out.mkdir(parents=True, exist_ok=True)
        run_slug_parts = [job.model_id, f"i2c_{harness_mode}" if input_mode == "i2c" else harness_mode]
        if engine == "blender":
            run_slug_parts.append("blender")
        expected_case_dir = xm_out / "__".join(run_slug_parts) / case_id
        job.workspace_dir = expected_case_dir

        py_bin = self.caps["xm_python"] or sys.executable
        cmd = [
            py_bin, "-u", "-m", "harness.run_batch",
            "--engine", engine,
            "--input-mode", input_mode,
            "--mode", harness_mode,
            "--models", job.model_id,
            "--cases", case_id,
            "--profiles", profile,
            "--concurrency", "1",
            "--overwrite",
            "--models-config", str(models_yaml),
            "--benchmarks-config", str(bench_yaml),
            "--outputs-dir", str(xm_out),
        ]
        if input_mode == "i2c":
            cmd += ["--ref-images-dir", str(ref_dir)]
        if skip_capture:
            cmd.append("--skip-capture")

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        if self.caps["blender_mid"]:
            env["XM_BLENDER_BIN"] = self.caps["blender_mid"]
        return cmd, env, self.repo_root

    def _prepare_sa_job_cmd(self, job: StudioJob) -> tuple[list[str], dict[str, str], Path]:
        p = job.params
        if not self.caps["has_scene_anything"]:
            raise RuntimeError(
                "SceneVerse-SA 高模模式需要 Blender 5.2 + Codex CLI + 3dcodeverse 目录（请确认在 80G GPU 节点启动）。"
            )
        ws = self.studio_jobs_root / "sa_runs" / job.job_id
        ws.mkdir(parents=True, exist_ok=True)
        job.workspace_dir = ws

        # Map model_id from models.yaml to slug if needed
        owner_slug = job.model_id
        try:
            mdoc = yaml.safe_load((self.repo_root / "configs" / "models.yaml").read_text(encoding="utf-8"))
            for m in mdoc.get("models", []):
                if m.get("id") == job.model_id:
                    owner_slug = str(m.get("model_slug") or job.model_id)
                    break
        except Exception:
            pass

        author_slug = str(p.get("author_model") or owner_slug)
        owner_effort = str(p.get("owner_effort") or "high")
        author_effort = str(p.get("author_effort") or "medium")
        refine_rounds = int(p.get("refine_rounds", 3))
        geom_backend = str(p.get("geom_backend") or "none")
        eval_preset = str(p.get("eval_preset") or "draft")
        final_preset = str(p.get("final_preset") or "judge")
        final_seq_frames = int(p.get("final_seq_frames", 24))
        seq_stride = int(p.get("seq_stride", 1))
        max_workers = int(p.get("max_workers", 2))

        video_path = p.get("reference_video_path")
        start_s = p.get("video_start_s")
        end_s = p.get("video_end_s")
        # If user specified start_s/end_s on a video, slice it synchronously or via wrapper
        if video_path and Path(video_path).is_file() and start_s is not None and end_s is not None:
            try:
                s0, s1 = float(start_s), float(end_s)
                if s1 > s0 + 0.2:
                    sliced_mp4 = ws / "input" / f"shot_{s0:.1f}_{s1:.1f}.mp4"
                    sliced_mp4.parent.mkdir(parents=True, exist_ok=True)
                    subprocess.run(
                        [
                            "ffmpeg", "-y", "-ss", f"{s0:.3f}", "-i", str(video_path),
                            "-t", f"{s1 - s0:.3f}", "-an",
                            "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
                            str(sliced_mp4),
                        ],
                        capture_output=True, text=True, check=True,
                    )
                    video_path = str(sliced_mp4)
            except Exception:
                pass

        c3d_py = self.caps["c3d_python"] or sys.executable
        cmd = [
            c3d_py, "-u", "-m", "scene_anything.sa_orchestrator",
            "--workspace", str(ws),
            "--prompt", job.prompt,
            "--c3d-root", str(self.caps["c3d_root"]),
            "--blender-bin", str(self.caps["blender_52"]),
            "--codex-bin", str(self.caps["codex_bin"]),
            "--owner-model", owner_slug,
            "--owner-effort", owner_effort,
            "--author-model", author_slug,
            "--author-effort", author_effort,
            "--max-workers", str(max_workers),
            "--refine-rounds", str(refine_rounds),
            "--geom-backend", geom_backend,
            "--eval-preset", eval_preset,
            "--final-preset", final_preset,
            "--final-seq-frames", str(final_seq_frames),
            "--seq-stride", str(seq_stride),
        ]
        if p.get("relight_demo"):
            cmd.append("--relight-demo")
        if video_path and Path(video_path).is_file():
            cmd += ["--video", str(Path(video_path).resolve())]
        ref_img = p.get("reference_image_path")
        if ref_img and Path(ref_img).is_file():
            cmd += ["--references", str(Path(ref_img).resolve())]
        if p.get("da3_weights"):
            cmd += ["--da3-weights", str(p["da3_weights"])]
        if p.get("vipe_dir"):
            cmd += ["--vipe-dir", str(p["vipe_dir"])]
        if self.caps["geom_python"]:
            cmd += ["--geom-python", str(self.caps["geom_python"])]
        if self.caps["vipe_bin"]:
            cmd += ["--vipe-bin", str(self.caps["vipe_bin"])]

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        sa_ext = str(self.caps["sa_ext_dir"])
        env["PYTHONPATH"] = f"{sa_ext}:{env.get('PYTHONPATH', '')}".rstrip(":")
        # Ensure node/codex bin is on PATH
        if self.caps["codex_bin"]:
            cbin_dir = str(Path(self.caps["codex_bin"]).parent)
            env["PATH"] = f"{cbin_dir}:{env.get('PATH', '')}"
        return cmd, env, Path(self.caps["c3d_root"])

    def submit_job(self, payload: dict[str, Any]) -> StudioJob:
        mode = str(payload.get("mode") or "threejs")
        if mode not in ("threejs", "blender_mid", "scene_anything"):
            raise ValueError(f"Unsupported mode: {mode}")
        prompt = str(payload.get("prompt") or "").strip()
        if not prompt:
            raise ValueError("Prompt 不能为空")
        model_id = str(payload.get("model_id") or "gpt-6.2-astra-high").strip()
        title = str(payload.get("title") or prompt[:48]).strip()
        ts = time.strftime("%Y%m%d_%H%M%S")
        job_id = f"{ts}_{mode}_{_slugify(title)[:18]}"
        job_dir = self.studio_jobs_root / "_runs" / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        log_path = job_dir / "runner.log"

        job = StudioJob(
            job_id=job_id,
            mode=mode,
            model_id=model_id,
            title=title,
            prompt=prompt,
            params=payload,
            job_dir=job_dir,
            workspace_dir=job_dir,
            log_path=log_path,
            stage_total=6 if mode == "scene_anything" else 4,
        )
        with self._lock:
            self._jobs[job_id] = job
        self._save_meta(job)

        t = threading.Thread(target=self._run_job_thread, args=(job,), daemon=True)
        t.start()
        return job

    def _run_job_thread(self, job: StudioJob) -> None:
        try:
            if job.mode in ("threejs", "blender_mid"):
                cmd, env, cwd = self._prepare_xm_job_cmd(job)
            else:
                cmd, env, cwd = self._prepare_sa_job_cmd(job)
        except Exception as exc:
            job.status = "failed"
            job.error = str(exc)
            job.finished_at = time.time()
            self._save_meta(job)
            return

        job.status = "running"
        job.started_at = time.time()
        job.stage = "Stage 0: 启动引擎与准备输入"
        self._save_meta(job)

        with open(job.log_path, "w", encoding="utf-8") as lf:
            lf.write(f"$ {' '.join(cmd)}\n\n")
            lf.flush()
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(cwd),
                    env=env,
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                    text=True,
                    start_new_session=True,
                )
                job._proc = proc
            except Exception as exc:
                job.status = "failed"
                job.error = f"Launch failed: {exc}"
                job.finished_at = time.time()
                self._save_meta(job)
                return

            while proc.poll() is None:
                self._refresh_live_progress(job)
                time.sleep(2.0)

            job.exit_code = proc.returncode
            self._refresh_live_progress(job, final_pass=True)
            if job.status != "cancelled":
                job.status = "completed" if proc.returncode == 0 else "failed"
                if proc.returncode != 0 and not job.error:
                    job.error = f"Process exited with code {proc.returncode}"
            job.finished_at = time.time()
            self._save_meta(job)

    def _trigger_live_glb_export(self, job: StudioJob, blend_path: Path, out_glb: Path) -> None:
        if job._export_inflight:
            return
        blender_bin = self.caps["blender_52"] if job.mode == "scene_anything" else self.caps["blender_mid"]
        if not blender_bin:
            return
        job._export_inflight = True
        mtime = blend_path.stat().st_mtime

        def _worker() -> None:
            try:
                res = export_blend_to_glb(blender_bin, blend_path, out_glb, max_tris=320000, timeout_s=150)
                if res.get("ok"):
                    job._exported_blend_mtime = mtime
                    url = self._rel_studio_url(out_glb)
                    if url:
                        job.live_preview["glb_url"] = f"{url}?v={int(time.time())}"
                        job.live_preview["glb_size_mb"] = res.get("size_mb")
                        self._save_meta(job)
            except Exception:
                pass
            finally:
                job._export_inflight = False

        threading.Thread(target=_worker, daemon=True).start()

    def _refresh_live_progress(self, job: StudioJob, final_pass: bool = False) -> None:
        # 1. Read log tail to infer stage
        log_tail = ""
        if job.log_path.is_file():
            try:
                txt = job.log_path.read_text(encoding="utf-8", errors="ignore")
                log_tail = txt[-12000:]
            except Exception:
                pass

        if job.mode == "scene_anything":
            if "[SA-ORCH] Stage 5" in log_tail or "Final film stitched" in log_tail:
                job.stage, job.stage_idx = "Stage 5: 原帧率成片与对比视频渲染", 5
            elif "[PAIRWISE:" in log_tail or "Stage 4" in log_tail or "Revision round" in log_tail:
                job.stage, job.stage_idx = "Stage 4: 多轮定量视觉重检与精修", 4
            elif "[SESSION:r00" in log_tail or "[BVH:r00" in log_tail:
                job.stage, job.stage_idx = "Stage 3: Blender 组装、BVH 物理审计与 r00 渲染", 3
            elif "Stage 2" in log_tail or "[AUTHOR]" in log_tail:
                job.stage, job.stage_idx = "Stage 2: 多 Agent 并行编写环境/资产/分区代码", 2
            elif "Stage 1" in log_tail or "Scene-Owner" in log_tail:
                job.stage, job.stage_idx = "Stage 1: Scene-Owner 全局规划与模块拆解", 1
            elif "[SA-PRIOR]" in log_tail or "Stage 0" in log_tail:
                job.stage, job.stage_idx = "Stage 0: 镜头解析与几何先验反演 (ViPE+DA3)", 0
            if final_pass and job.exit_code == 0:
                job.stage, job.stage_idx = "已完成 (SceneVerse-SA 高模重建)", 6
        else:
            if "capture_conditions" in log_tail or "preview_grid.mp4" in log_tail or "capture_blender" in log_tail:
                job.stage, job.stage_idx = "Stage 3: 多条件视频流与位姿录制", 3
            elif "verify_scene" in log_tail or "repair" in log_tail or "validation" in log_tail:
                job.stage, job.stage_idx = "Stage 2: 渲染校验与视觉自修复", 2
            elif "turn" in log_tail.lower() or "generating" in log_tail.lower() or "stirrup" in log_tail.lower():
                job.stage, job.stage_idx = "Stage 1: Coding Agent 生成 3D 程序化代码", 1
            if final_pass and job.exit_code == 0:
                job.stage, job.stage_idx = "已完成", 4

        # 2. Scan workspace artifacts for LIVE preview & exploration!
        ws = job.workspace_dir
        prev = dict(job.live_preview)
        images: list[dict[str, str]] = []
        videos: list[dict[str, str]] = []
        files: list[dict[str, Any]] = []

        if ws.is_dir():
            if job.mode == "scene_anything":
                # Live authored python files
                if (ws / "src").is_dir():
                    for pyf in sorted((ws / "src").rglob("*.py")):
                        try:
                            loc = len(pyf.read_text(encoding="utf-8", errors="ignore").splitlines())
                        except Exception:
                            loc = 0
                        files.append({"name": pyf.relative_to(ws).as_posix(), "lines": loc, "path": str(pyf)})
                # Key visual milestones
                for lbl, rel in (
                    ("参考关键帧", "observations/reference_contact_sheet.png"),
                    ("几何先验图 (ViPE+DA3)", "observations/topdown_prior.png"),
                ):
                    if (ws / rel).is_file():
                        u = self._rel_studio_url(ws / rel)
                        if u:
                            images.append({"label": lbl, "url": u})
                # Revision renders & alignment diffs
                latest_blend: Path | None = None
                if (ws / "revisions").is_dir():
                    for rdir in sorted((ws / "revisions").iterdir()):
                        if not rdir.is_dir():
                            continue
                        rn = rdir.name
                        for lbl, sub in (
                            (f"{rn} 原视角渲染", "renders/montage_orig.png"),
                            (f"{rn} 视觉对齐诊断", "alignment/alignment_diag.png"),
                        ):
                            if (rdir / sub).is_file():
                                u = self._rel_studio_url(rdir / sub)
                                if u:
                                    images.append({"label": lbl, "url": f"{u}?v={int((rdir / sub).stat().st_mtime)}"})
                        if (rdir / "scene.blend").is_file():
                            latest_blend = rdir / "scene.blend"
                if (ws / "artifacts" / "scene.blend").is_file():
                    art_b = ws / "artifacts" / "scene.blend"
                    if not latest_blend or art_b.stat().st_mtime >= latest_blend.stat().st_mtime:
                        latest_blend = art_b
                if latest_blend and latest_blend.stat().st_mtime > job._exported_blend_mtime + 1.0:
                    out_glb = ws / "artifacts" / "preview_scene.glb"
                    self._trigger_live_glb_export(job, latest_blend, out_glb)
                if (ws / "artifacts" / "preview_scene.glb").is_file():
                    u = self._rel_studio_url(ws / "artifacts" / "preview_scene.glb")
                    if u:
                        prev["glb_url"] = f"{u}?v={int((ws / 'artifacts' / 'preview_scene.glb').stat().st_mtime)}"
                for lbl, rel in (
                    ("左右对比视频", "artifacts/side_by_side_compare.mp4"),
                    ("最终成片", "artifacts/final_film.mp4"),
                ):
                    if (ws / rel).is_file():
                        u = self._rel_studio_url(ws / rel)
                        if u:
                            videos.append({"label": lbl, "url": u})
            else:
                # Three.js / Blender Mid-Poly live artifacts
                for cf in ("index.html", "build_scene.py", "metrics.json"):
                    if (ws / cf).is_file():
                        try:
                            loc = len((ws / cf).read_text(encoding="utf-8", errors="ignore").splitlines())
                        except Exception:
                            loc = 0
                        files.append({"name": cf, "lines": loc, "path": str(ws / cf)})
                if (ws / "index.html").is_file() and (ws / "index.html").stat().st_size > 200:
                    u = self._rel_studio_url(ws / "index.html")
                    if u:
                        prev["playable_html"] = f"{u}?v={int((ws / 'index.html').stat().st_mtime)}"
                if (ws / "explore.html").is_file():
                    u = self._rel_studio_url(ws / "explore.html")
                    if u:
                        prev["explore_html"] = f"{u}?v={int((ws / 'explore.html').stat().st_mtime)}"
                if (ws / "scene.glb").is_file():
                    u = self._rel_studio_url(ws / "scene.glb")
                    if u:
                        prev["glb_url"] = f"{u}?v={int((ws / 'scene.glb').stat().st_mtime)}"
                elif (ws / "scene.blend").is_file() and (ws / "scene.blend").stat().st_mtime > job._exported_blend_mtime + 1.0:
                    self._trigger_live_glb_export(job, ws / "scene.blend", ws / "preview_scene.glb")
                if (ws / "preview_scene.glb").is_file() and not prev.get("glb_url"):
                    u = self._rel_studio_url(ws / "preview_scene.glb")
                    if u:
                        prev["glb_url"] = f"{u}?v={int((ws / 'preview_scene.glb').stat().st_mtime)}"
                for lbl, rel in (
                    ("实时校验四视图", "validation_grid.png"),
                    ("首帧对齐诊断", "i2c_alignment.png"),
                ):
                    if (ws / rel).is_file():
                        u = self._rel_studio_url(ws / rel)
                        if u:
                            images.append({"label": lbl, "url": f"{u}?v={int((ws / rel).stat().st_mtime)}"})
                for mp4 in sorted(ws.glob("conditions_*/*.mp4")):
                    u = self._rel_studio_url(mp4)
                    if u:
                        videos.append({"label": mp4.stem, "url": u})

        prev["images"] = images
        prev["videos"] = videos
        prev["files"] = files
        job.live_preview = prev
        self._save_meta(job)

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda j: -j.created_at)
        return [j.to_meta_dict() for j in jobs]

    def get_job(self, job_id: str, tail_chars: int = 16000) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
        if not job:
            return None
        d = job.to_meta_dict()
        log_txt = ""
        if job.log_path.is_file():
            try:
                raw = job.log_path.read_text(encoding="utf-8", errors="ignore")
                log_txt = raw[-tail_chars:]
            except Exception:
                pass
        d["log_tail"] = log_txt
        return d

    def cancel_job(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
        if not job:
            return False
        proc = job._proc
        if proc and proc.poll() is None:
            job.status = "cancelled"
            job.stage = "已手动终止"
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except Exception:
                try:
                    proc.terminate()
                except Exception:
                    pass
            self._save_meta(job)
            return True
        return False
