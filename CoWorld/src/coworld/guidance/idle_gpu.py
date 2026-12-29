"""Run one operator-supplied, interruptible GPU job in gaps between media requests."""

import fcntl
import json
import os
import select
import signal
import subprocess
import sys
import time
from contextlib import contextmanager, suppress
from pathlib import Path


def demand_file(lock):
    return lock.with_name(lock.name + ".demand")


def _try_lock(stream):
    try:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


def _yield_group(proc):
    # Signal only the process group created for this invocation.
    with suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGTERM)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            proc.poll()
            os.killpg(proc.pid, 0)
            time.sleep(0.1)
        os.killpg(proc.pid, signal.SIGKILL)
    proc.wait()
    # Wait briefly for any non-exec child in the process group to finish tearing down.
    with suppress(ProcessLookupError):
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            os.killpg(proc.pid, 0)
            time.sleep(0.05)


def _supervise(lock, executable, delay):
    # EOF on stdin also wakes the supervisor if the launcher dies unexpectedly.
    def closing(seconds):
        return bool(select.select([sys.stdin], [], [], seconds)[0])

    def event(kind, **data):
        print(json.dumps(dict(event=kind, time=time.time(), **data)), flush=True)

    def stop(*_):
        raise SystemExit

    signal.signal(signal.SIGTERM, stop)
    with demand_file(lock).open("a+") as demand, lock.open("a+") as device:

        def requested():
            if not _try_lock(demand):
                return True
            fcntl.flock(demand, fcntl.LOCK_UN)
            return False

        since = time.monotonic()
        while not closing(0.25):
            if requested():
                since = time.monotonic()
                continue
            if time.monotonic() - since < delay or not _try_lock(device):
                continue
            try:
                if requested():
                    continue
                proc = subprocess.Popen(
                    [str(executable)],
                    cwd=executable.parent,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
                try:
                    event("started", pid=proc.pid)
                    while proc.poll() is None:
                        if closing(0.25):
                            return
                        if requested():
                            event("yield", pid=proc.pid)
                            break
                    else:
                        event("finished", returncode=proc.returncode)
                        return
                finally:
                    _yield_group(proc)
                    event("released", pid=proc.pid)
            finally:
                fcntl.flock(device, fcntl.LOCK_UN)
            since = time.monotonic()


def idle_executable():
    path = os.environ.get("COWORLD_IDLE_GPU_JOB")
    if not path:
        return None
    executable = Path(path)
    if (
        not executable.is_absolute()
        or not executable.is_file()
        or not os.access(executable, os.X_OK)
    ):
        from ..workspace import Failure

        raise Failure(
            "invalid_config", "COWORLD_IDLE_GPU_JOB must be an absolute executable path"
        )
    return executable


@contextmanager
def idle_gpu_job(run, lock, *, delay=90):
    executable = idle_executable()
    if executable is None:
        yield
        return
    lock = Path(lock).resolve()
    lock.parent.mkdir(parents=True, exist_ok=True)
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        in {
            "HOME",
            "PATH",
            "LANG",
            "TMPDIR",
            "CUDA_VISIBLE_DEVICES",
            "LD_LIBRARY_PATH",
            "CUDA_HOME",
        }
    }
    log = Path(run) / "performance/idle-gpu.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as output:
        supervisor = subprocess.Popen(
            [
                sys.executable,
                "-I",
                str(Path(__file__).resolve()),
                str(lock),
                str(executable),
                str(delay),
            ],
            stdin=subprocess.PIPE,
            stdout=output,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        try:
            yield
        finally:
            with suppress(OSError):
                supervisor.stdin.close()
            try:
                supervisor.wait(timeout=12)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(supervisor.pid, signal.SIGKILL)
                supervisor.wait()


if __name__ == "__main__":
    _supervise(Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]))
