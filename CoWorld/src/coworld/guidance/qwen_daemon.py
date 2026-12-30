"""Client managing a persistent Qwen-Image-Edit daemon process (single GPU load, multi-edit reuse)."""
import json
import os
import select
import subprocess
import sys
import threading
import time
from pathlib import Path

from ..performance import timing
from ..workspace import Failure


DEFAULT_WORKER = Path(__file__).resolve().parents[3] / "runtime/image/qwen_daemon_worker.py"


class QwenDaemonClient:
    """Persistent IPC client over stdin/stdout JSON-lines for local Qwen-Image-Edit."""

    def __init__(
        self,
        *,
        weights: Path | str | None = None,
        python_bin: Path | str | None = None,
        worker: Path | str | None = None,
        device: str = "auto",
        steps: int = 28,
        ready_timeout_s: float = 600.0,
        request_timeout_s: float = 300.0,
        mock: bool = False,
        lazy: bool = False,
        idle_release_s: float = 0,
        log_path: Path | str | None = None,
        gpu_lock_path: Path | str | None = None,
    ):
        self.weights = Path(weights).resolve() if weights is not None else None
        self.python_bin = Path(python_bin).absolute() if python_bin is not None else Path(sys.executable)
        self.worker = Path(worker).resolve() if worker is not None else DEFAULT_WORKER
        self.device = device
        self.default_steps = int(steps)
        self.ready_timeout_s = float(ready_timeout_s)
        self.request_timeout_s = float(request_timeout_s)
        self.mock = bool(mock)
        self.lazy = lazy
        self._idle_timer = None
        self._idle_seconds = idle_release_s
        self.log_path = Path(log_path) if log_path is not None else None
        self.gpu_lock_path = Path(gpu_lock_path).resolve() if gpu_lock_path is not None else None
        self._gpu_lock_cm = None

        self._proc: subprocess.Popen | None = None
        self._started_once = False
        self._stderr_handle = None
        self._lock = threading.Lock()
        self._seq = 0
        self.ready_info: dict = {}
        self.telemetry: dict = {
            "backend": "qwen-image-edit-mock" if self.mock else "qwen-image-edit-daemon",
            "restarts": 0,
            "requests": 0,
            "load_s": 0.0,
            "total_inference_s": 0.0,
            "peak_allocated_mib": 0.0,
        }

    def __enter__(self) -> "QwenDaemonClient":
        if not self.lazy:
            self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _read_json_line(self, timeout_s: float) -> dict:
        assert self._proc is not None and self._proc.stdout is not None
        fd = self._proc.stdout.fileno()
        deadline = time.monotonic() + timeout_s
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise Failure("qwen_daemon_timeout", f"Qwen daemon timed out after {timeout_s}s")
            ready, _, _ = select.select([fd], [], [], min(remaining, 1.0))
            if ready:
                line = self._proc.stdout.readline()
                if not line:
                    rc = self._proc.poll()
                    raise Failure("qwen_daemon_exited", f"Qwen daemon exited unexpectedly (rc={rc})")
                try:
                    return json.loads(line)
                except ValueError as exc:
                    raise Failure("qwen_daemon_protocol", f"Invalid JSON from daemon: {line[:200]}") from exc
            if self._proc.poll() is not None:
                raise Failure("qwen_daemon_exited", f"Qwen daemon terminated (rc={self._proc.returncode})")

    def start(self) -> dict:
        with self._lock:
            return self._start_unlocked()

    @timing('media.qwen_load')
    def _start_unlocked(self) -> dict:
        if self._proc is not None and self._proc.poll() is None:
            return self.ready_info
        if not self.worker.is_file():
            raise Failure("blocked_live", f"Missing Qwen daemon worker: {self.worker}")
        if not self.mock and (self.weights is None or not (self.weights / "model_index.json").is_file()):
            raise Failure("blocked_live", f"Missing Qwen-Image-Edit weights: {self.weights}")

        argv = [str(self.python_bin), "-u", str(self.worker), "--device", self.device]
        if self.mock:
            argv.append("--mock")
        else:
            argv.extend(["--weights", str(self.weights)])

        env = {
            **{k:v for k,v in os.environ.items() if k in (
                "HOME","PATH","LANG","LD_LIBRARY_PATH","CUDA_VISIBLE_DEVICES","CUDA_HOME",
                "HF_HOME","TMPDIR","PYTORCH_CUDA_ALLOC_CONF","XDG_CACHE_HOME")},
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "OMP_NUM_THREADS": "4",
        }
        # Ensure libz.so.1 is discoverable by Pillow in portable venvs without slow directory walks.
        for lib_dir in (
            "/lib/x86_64-linux-gnu",
            "/usr/lib/x86_64-linux-gnu",
            "/lib64",
            "/usr/lib64",
            "/usr/lib",
            "/lib",
        ):
            if Path(lib_dir, "libz.so.1").is_file():
                parts = [p for p in env.get("LD_LIBRARY_PATH", "").split(os.pathsep) if p]
                if lib_dir not in parts:
                    env["LD_LIBRARY_PATH"] = os.pathsep.join([lib_dir, *parts])
                break
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._stderr_handle = self.log_path.open("a", encoding="utf-8")
            stderr_target = self._stderr_handle
        else:
            stderr_target = subprocess.DEVNULL

        if self.gpu_lock_path is not None and self._gpu_lock_cm is None:
            from .single_gpu_media import shared_gpu_device_lock

            cm = shared_gpu_device_lock(
                self.gpu_lock_path,
                owner=f"qwen:{id(self)}",
                release_cb=self.close,
            )
            cm.__enter__()
            self._gpu_lock_cm = cm

        try:
            self._proc = subprocess.Popen(
                argv,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=stderr_target,
                text=True,
                bufsize=1,
                env=env,
            )
            handshake = self._read_json_line(self.ready_timeout_s)
        except Exception:
            self._close_unlocked()
            raise
        if handshake.get("event") != "ready":
            self._close_unlocked()
            raise Failure("qwen_daemon_protocol", f"Unexpected daemon handshake: {handshake}")
        self.ready_info = handshake
        if self._started_once:
            self.telemetry["restarts"] += 1
        self._started_once = True
        self.telemetry["load_s"] = round(self.telemetry["load_s"] + float(handshake.get("load_s", 0.0)), 3)
        return handshake

    def _arm_idle_timer_unlocked(self) -> None:
        if not self._idle_seconds or self._proc is None or self._proc.poll() is not None:
            return
        if self._idle_timer:
            self._idle_timer.cancel()
        self._idle_timer = threading.Timer(self._idle_seconds, self._expire_idle)
        self._idle_timer.daemon = True
        self._idle_timer.start()

    def _expire_idle(self):
        with self._lock:
            if self._idle_timer is threading.current_thread():
                self._close_unlocked()

    @timing('media.qwen_edit')
    def edit(
        self,
        *,
        image: Path | str,
        prompt: str,
        out: Path | str,
        steps: int | None = None,
        seed: int = 0,
        negative_prompt: str = " ",
        true_cfg_scale: float = 4.0,
        extra_images: list[Path | str] | tuple[Path | str, ...] = (),
    ) -> dict:
        """Send one image-edit request to the persistent daemon, restarting once on crash."""
        src = Path(image).resolve()
        dst = Path(out).resolve()
        if not src.is_file():
            raise Failure("missing_input", f"Source image does not exist: {src}")
        with self._lock:
            if self._idle_timer:
                self._idle_timer.cancel()
                self._idle_timer = None
            last_exc = None
            try:
                for attempt in range(2):
                    if self._proc is None or self._proc.poll() is not None:
                        self._start_unlocked()
                    self._seq += 1
                    req_id = f"req-{self._seq:04d}"
                    payload = {
                        "id": req_id,
                        "image": str(src),
                        "extra_images": [str(Path(p).resolve()) for p in extra_images],
                        "prompt": prompt,
                        "negative_prompt": negative_prompt,
                        "out": str(dst),
                        "steps": int(self.default_steps if steps is None else steps),
                        "seed": int(seed),
                        "true_cfg_scale": float(true_cfg_scale),
                    }
                    try:
                        assert self._proc is not None and self._proc.stdin is not None
                        self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
                        self._proc.stdin.flush()
                        resp = self._read_json_line(self.request_timeout_s)
                    except (BrokenPipeError, Failure) as exc:
                        last_exc = exc
                        self._close_unlocked()
                        if attempt == 0:
                            continue
                        raise
                    if resp.get("id") != req_id:
                        self._close_unlocked()
                        raise Failure("qwen_daemon_protocol", f"Mismatched response id: {resp.get('id')} != {req_id}")
                    if resp.get("status") != "ok":
                        raise Failure("qwen_image_process_failed", str(resp.get("error", "unknown error")))
                    self.telemetry["requests"] += 1
                    self.telemetry["total_inference_s"] = round(
                        self.telemetry["total_inference_s"] + float(resp.get("inference_s", 0.0)), 3
                    )
                    self.telemetry["peak_allocated_mib"] = max(
                        self.telemetry["peak_allocated_mib"],
                        float(resp.get("peak_allocated_mib", 0.0)),
                    )
                    return {
                        **resp,
                        "backend": self.telemetry["backend"],
                        "device": self.ready_info.get("device"),
                        "class_name": self.ready_info.get("class_name"),
                        "charged_usd": "not_obtained",
                        "llm_tokens": 0,
                        "geometry_eligible": False,
                    }
                raise last_exc or Failure("qwen_daemon_exited", "Qwen daemon request failed")
            finally:
                self._arm_idle_timer_unlocked()

    def close(self) -> None:
        with self._lock:
            self._close_unlocked()

    def _close_unlocked(self) -> None:
        if self._idle_timer:
            self._idle_timer.cancel()
            self._idle_timer = None
        if self._proc is not None:
            try:
                if self._proc.poll() is None and self._proc.stdin is not None:
                    self._proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                    self._proc.stdin.flush()
                    self._proc.wait(timeout=5)
            except Exception:
                try:
                    self._proc.kill()
                    self._proc.wait(timeout=5)
                except Exception:
                    pass
            finally:
                for stream in (self._proc.stdin, self._proc.stdout):
                    try:
                        if stream is not None:
                            stream.close()
                    except Exception:
                        pass
                self._proc = None
        if self._stderr_handle is not None:
            try:
                self._stderr_handle.close()
            except Exception:
                pass
            self._stderr_handle = None
        if self._gpu_lock_cm is not None:
            try:
                self._gpu_lock_cm.__exit__(None, None, None)
            except Exception:
                pass
            self._gpu_lock_cm = None
