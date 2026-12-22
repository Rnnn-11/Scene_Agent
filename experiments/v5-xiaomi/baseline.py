"""One native 3DCodeVerse scene_blender r00 with a separate Mify judge."""

import argparse
import ast
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from coworld.case_import import init_args, load_case
from coworld.ledger import extract_codex_usage
from coworld.workspace import canonical, config, digest, filehash, read, write
from launcher import CONFIG, LEGACY, ROOT, TOOLS, environment, launcher_active

HERE = Path(__file__).resolve().parent
UP = (ROOT / "vendor/3dcodeverse").resolve()
H = UP / "harness"
LOCK = config(ROOT / "configs/upstreams.lock.yaml")["verse"]["commit"]
RUBRIC = H / "codeverse3d/judges/rubrics/scene.yaml"
MODELS = config(CONFIG)


def native_python():
    candidates = [
        os.getenv("NATIVE_PYTHON"),
        H / ".venv/bin/python",
        UP / ".venv/bin/python",
        LEGACY / "3dcodeverse/.venv/bin/python",
        sys.executable,
    ]
    for path in candidates:
        if path and os.access(path, os.X_OK):
            probe = "import sys, pydantic_settings, trimesh, fcl, PIL, yaml; assert sys.version_info[:2]==(3,13)"
            p = subprocess.run([path, "-c", probe], capture_output=True, check=False)
            if not p.returncode:
                return os.path.abspath(path)
    raise RuntimeError("Set NATIVE_PYTHON to a Python 3.13 with the pinned harness dependencies")


def runtime(blender, path, scratch):
    def git(*args):
        return subprocess.check_output(["git", "-C", UP, *args], text=True).strip()

    if not os.access(HERE / "native_blender.py", os.X_OK):
        raise RuntimeError("native_blender.py is not executable")
    if git("rev-parse", "HEAD") != LOCK or git(
        "status", "--porcelain", "--untracked-files=no", "--", "harness"
    ):
        raise RuntimeError(f"Expected clean vendor/3dcodeverse/harness at {LOCK}")
    if config(RUBRIC)["version"] != 2:
        raise RuntimeError("Unexpected scene rubric")
    python = native_python()
    node = shutil.which("node", path=path)
    if not node:
        raise RuntimeError("Missing Node for native geometry probes")
    js = H / "runtime_js"
    for directory in (os.getenv("C3D_RUNTIME_JS"), js, "/tmp/coworld-render.RK9u3Q/harness/runtime_js"):
        if directory and (Path(directory) / "node_modules/three").is_dir():
            js = Path(directory).resolve()
            break
    for file in git("ls-files", "harness/runtime_js").splitlines():
        if file.endswith((".js", ".mjs", ".cjs", ".json")) and filehash(UP / file) != filehash(
            js / Path(file).relative_to("harness/runtime_js")
        ):
            raise RuntimeError("Mismatched upstream JS probe: " + file)
    subprocess.run([node, "-e", 'require("three");require.resolve("puppeteer")'], cwd=js, check=True)
    version = subprocess.check_output([blender, "--version"], text=True).splitlines()[0]
    if not version.startswith("Blender 5.2."):
        raise RuntimeError(f"Expected Blender 5.2 LTS, found {version}")
    print("Native", LOCK[:8], python, version, node, flush=True)
    env = {
        "PATH": path,
        "HOME": str(scratch),
        "PYTHONPATH": str(H),
        "LANG": "C.UTF-8",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "C3D_RAY_ENGINE": "numpy",
        "C3D_BINARIES__NODE": node,
        "C3D_RENDER__BLENDER_DEVICE": "cpu",
        "C3D_RENDER__GPU": "off",
        "C3D_BINARIES__BLENDER": str(HERE / "native_blender.py"),
        "BASELINE_BLENDER": str(blender),
        "BASELINE_SCRATCH": str(scratch),
        "BASELINE_WORKERS": str(H / "codeverse3d/languages/wrappers"),
    }
    legacy = LEGACY / "3dcodeverse"
    env.update(
        C3D_RUNTIME_JS=str(js),
        C3D_BROWSER_REUSE="off",
        PUPPETEER_CACHE_DIR=os.getenv("PUPPETEER_CACHE_DIR", str(legacy / ".cache/puppeteer")),
    )
    chrome = os.getenv("PUPPETEER_EXECUTABLE_PATH") or shutil.which("google-chrome")
    if chrome:
        env["PUPPETEER_EXECUTABLE_PATH"] = chrome
    libs = legacy / ".bin/chrome_libs"
    if libs.is_dir():
        env["LD_LIBRARY_PATH"] = str(libs)
    return python, env, version


def instrument(runtime_info, ws, name, *args):
    python, env, _ = runtime_info
    cmd = [python, "-P", "-m", "codeverse3d.cli", name, "--workspace", ws, "--json", *args]
    result = subprocess.run(
        cmd,
        env=dict(env, BASELINE_WS=str(ws)),
        cwd=ws.parent,
        capture_output=True,
        text=True,
        timeout=1500,
        check=False,
    )
    try:
        obs = json.loads(result.stdout)
    except ValueError as e:
        raise RuntimeError(f"{name}: {result.stderr[-2000:]} {result.stdout[-800:]}") from e
    print(name, obs["text"].splitlines()[0], flush=True)
    if result.returncode or obs["failed"]:
        raise RuntimeError(obs["text"] + result.stderr[-500:])
    return obs


def initialize(rt, ws, case):
    args = init_args(case)
    args[args.index("--language") + 1] = "scene_blender"
    if case["track"] != "scene":
        raise ValueError("This baseline supports the scene track only")
    if not (ws / "spec.json").exists():
        instrument(rt, ws, "init", *args)
    spec = read(ws / "spec.json")
    if (
        spec["language"] != "scene_blender"
        or spec["track"] != "scene"
        or spec["constraints"].get("must_not")
        or spec.get("references")
        or (spec["constraints"]["dimensions_m"] or {}) != case["dimensions_m"]
        or spec["prompt"] != case["prompt"].strip()
        or spec["constraints"]["must_have"] != case["must_have"]
    ):
        raise RuntimeError("Native spec differs from case")
    return spec


def source_paths(ws):
    """Use the upstream assembler's normalized tables, never execute the proposed source."""
    files = ["src/env.py"]
    tables = {}
    for stmt in ast.parse((ws / "src/scene.py").read_text()).body:
        if isinstance(stmt, ast.Assign) and isinstance(stmt.targets[0], ast.Name):
            name = stmt.targets[0].id
            if name in {"ZONES", "ASSETS", "HEROES"}:
                tables[name] = ast.literal_eval(stmt.value)
    if tables["HEROES"]:
        raise ValueError("This run uses bpy modules only. Set asset kind to bpy.")
    for group in ("ASSETS", "ZONES"):
        for key in tables[group]:
            if not re.fullmatch("[a-z][a-z0-9_]*", key):
                raise ValueError("Use PascalCase names starting with a letter")
            files.append(f"src/{group.lower()}/{key}.py")
    return files


def save_modules(ws, files, allowed, required=()):
    if (
        not isinstance(files, dict)
        or not set(required) <= files.keys() <= set(allowed)
        or not all(isinstance(v, str) and v.strip() for v in files.values())
    ):
        raise ValueError(
            f"Expected a map of paths to complete source. Required {required}, allowed {allowed}"
        )
    for name, source in files.items():
        target = ws / name
        if target.resolve() != target or not target.is_relative_to(ws / "src"):
            raise ValueError("Unexpected module destination")
        target.parent.mkdir(exist_ok=True, parents=True)
        target.write_text(source)


def request(run, env, label, prompt, images=(), judge=False):
    """A fresh, read-only Codex process. All file publication is handled by the host."""
    cfg = MODELS["independent_judge" if judge else "codex"]
    image_hashes = [filehash(p) for p in images]
    fingerprint = digest(canonical([cfg, prompt, image_hashes]))
    folder = run / "calls" / label
    receipt = folder / "receipt.json"
    out = folder / "answer.txt"
    if receipt.exists():
        record = read(receipt)
        if record["input"] != fingerprint or filehash(out) != record["answer"]:
            raise RuntimeError(f"Stale invocation: {label}")
        return out.read_text()
    if folder.exists():
        raise RuntimeError(f"Unsettled invocation, inspect before any retry: {folder}")
    if len(prompt) >= 1048576:
        raise RuntimeError("CLI input too large before launch")
    folder.mkdir(parents=True)
    (folder / "prompt.txt").write_text(prompt)
    print("Mify", label, cfg["model"], cfg["effort"], len(images), "images", flush=True)
    argv = [
        TOOLS / "serial/codex",
        "exec",
        "--ignore-user-config",
        "--skip-git-repo-check",
        "--ephemeral",
        "--json",
        "-s",
        "read-only",
        "--disable",
        "shell_tool",
        "-m",
        cfg["model"],
        "-c",
        "model_reasoning_effort=" + json.dumps(cfg["effort"]),
    ]
    for path in images:
        argv.extend(["--image", path])
    start = time.monotonic()
    events = folder / "events.jsonl"
    with (
        tempfile.TemporaryDirectory() as clean,
        events.open("w") as log,
        (folder / "stderr.txt").open("w") as err,
    ):
        p = subprocess.run(
            [*argv, "-o", out, "-"],
            input=prompt,
            cwd=clean,
            env=env,
            stdout=log,
            stderr=err,
            text=True,
            timeout=cfg["timeout_s"],
            check=False,
        )
    usage = extract_codex_usage(events.read_text().splitlines())
    details = {
        "model_requested": cfg,
        "input": fingerprint,
        "images": image_hashes,
        "usage": usage,
        "elapsed_s": round(time.monotonic() - start, 2),
        "exit": p.returncode,
    }
    write(folder / "invocation.json", details)
    if p.returncode or not out.is_file() or not out.read_text().strip():
        raise RuntimeError(f"Codex failed: {folder}")
    write(receipt, {"input": fingerprint, "answer": filehash(out)})
    return out.read_text()


def parse_reply(text):
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.split("\n", 1)[1][:-3]
    value = json.loads(text)
    if not isinstance(value, dict):
        raise json.JSONDecodeError("Expected one JSON object", text, 0)
    return value


def execute(run, rt, env, state):
    ws = run / "work"
    spec = read(ws / "spec.json")
    pack_dir = ws / "judge/r00"
    skills = H / "skills"
    rules = "\n".join(
        (skills / rel).read_text()
        for rel in [
            "3dcodeverse/SKILL.md",
            "3d-lang-scene-blender/SKILL.md",
            "3dcodeverse/references/plan-scene.md",
            "3d-lang-scene-blender/references/interface.md",
        ]
    )
    rules += (
        "\nHost transport: this is one scored native r00 with no post-score refinements. "
        "The host runs the instruments and writes your returned files. Use only Blender bpy "
        "assets (kind bpy). No external assets. Return only the requested JSON object.\n"
        + json.dumps(spec, ensure_ascii=False)
    )

    def advance(stage, **changes):
        state.update(stage=stage, **changes)
        write(run / "state.json", state)
        print("Stage", stage, flush=True)

    def author(label, task, images=()):
        text = rules + "\n" + task
        for attempt in range(3):
            raw = request(run, env, f"{label}-{attempt}", text, images)
            try:
                return parse_reply(raw)
            except ValueError as e:
                if attempt == 2:
                    raise
                text = rules + "\n" + task + f"\nResend as valid JSON. Last format error: {e}"

    while state["stage"] == "plan":
        n = state.get("plans", 0)
        if n >= 3:
            raise RuntimeError("Plan repair limit reached")
        candidate = author(f"plan-{n}", "Return plan.json itself.\n" + state.get("feedback", ""))
        write(ws / "plan.json", candidate)
        check = instrument(rt, ws, "validate-plan")
        error = check["text"] if not check["ok"] else ""
        if not error:
            try:
                source_paths(ws)
            except ValueError as exc:
                error = str(exc)
        if error:
            advance("plan", plans=n + 1, feedback=error + "\n" + json.dumps(candidate))
        else:
            advance("modules", feedback="", batch=0)

    files = source_paths(ws)
    plan = (ws / "plan.json").read_text()
    context = "\nValidated plan:\n" + plan + "\nAssembler:\n" + (ws / "src/scene.py").read_text()
    groups = [
        [p for p in files if p.startswith(prefix)]
        for prefix in ("src/env.", "src/assets/", "src/zones/")
    ]
    groups = [g for g in groups if g]
    fmt = (
        "\nReturn a JSON object mapping relative file paths to full Python source strings. "
        "Use the exact paths. No wrapper keys. Keep these modules compatible with one another.\n"
    )

    def modules(names):
        return json.dumps({p: (ws / p).read_text() for p in names}, ensure_ascii=False)

    while state["stage"] == "modules":
        i = state["batch"]
        prior = [p for g in groups[:i] for p in g]
        group = groups[i]
        task = context + "\nExisting modules: " + modules(prior) + fmt + "Write all of " + str(group)
        for attempt in range(3):
            try:
                answer = author(f"write-{i}-{attempt}", task)
                save_modules(ws, answer, group, group)
                break
            except ValueError as exc:
                if attempt == 2:
                    raise
                task += "\n" + str(exc)
        advance("modules" if i + 1 < len(groups) else "check", batch=i + 1)

    while state["stage"] in ("check", "look", "repair"):
        n = state.get("repairs", 0)
        if state["stage"] == "check":
            check = instrument(rt, ws, "check")
            write(run / f"check-{n}.json", check)
            if check["ok"] or (n >= 2 and check["numbers"].get("build_ok")):
                # Keep all unresolved findings for the native score caps.
                advance("judge" if state.get("looked") else "look", gates_passed=check["ok"])
            elif n >= 2:
                raise RuntimeError(f"Native build failed. See check-{n}.json")
            else:
                advance("repair", feedback=check["text"])
            continue
        look = state["stage"] == "look"
        images = []
        if look:
            if not (run / "views.json").exists():
                write(run / "views.json", instrument(rt, ws, "scene-views"))
            views = read(run / "views.json")
            if not views["ok"] or not views["images"]:
                raise RuntimeError("No valid native scene sheet")
            images = [Path(views["images"][0])]
            advice = (
                "Perform the single r00 look per the skill. Return {} if no correction is needed.\n"
                + views["text"]
            )
        else:
            advice = "Fix these native check errors.\n" + state["feedback"]
        task = (
            context + "\nModules:\n" + modules(files) + fmt + "Return only changed modules.\n" + advice
        )
        for attempt in range(3):
            try:
                answer = author(f"{state['stage']}-{n}-{attempt}", task, images)
                if not look and not answer:
                    raise ValueError("Unresolved check errors require changes")
                save_modules(ws, answer, files)
                break
            except ValueError as exc:
                if attempt == 2:
                    raise
                task += "\n" + str(exc)
        advance(
            "check" if answer else "judge",
            repairs=n + int(not look),
            looked=look or state.get("looked", False),
        )

    if state["stage"] == "judge":
        obs = instrument(rt, ws, "judge")
        if not obs["ok"]:
            raise RuntimeError(obs["text"])
        write(run / "judge-pack.json", obs)
        advance("verdict")

    if state["stage"] == "verdict":
        pack = read(pack_dir / "pack.json")
        images = [Path(item["path"]).resolve() for item in pack["images"]]
        if pack["rubric"] != "scene" or not images or any(p.parent != pack_dir for p in images):
            raise RuntimeError("Invalid native judge pack")
        prompt = "\n".join(
            [
                (H / "agents/3d-judge.md").read_text(),
                read(run / "judge-pack.json")["numbers"]["instruction"],
                (pack_dir / "brief.md").read_text(),
                (
                    "Read-only host transport: all files above and images attached in order. "
                    "Return judgment.json contents only. The host writes the file for you."
                ),
            ]
        )
        answer = request(run, env, "independent-judge", prompt, images, judge=True)
        write(pack_dir / "judgment.json", parse_reply(answer))
        advance("score")

    if state["stage"] == "score":
        result = instrument(rt, ws, "score")
        score_file = pack_dir / "score.json"
        if not score_file.is_file() or result["numbers"].get("missing"):
            raise RuntimeError(result["text"])
        score = read(score_file)
        write(run / "score.json", score)
        advance(
            "done",
            status="scored",
            overall=score["overall"],
            passed=score["passed"],
            scores=score["scores"],
            scene=str(ws / "artifacts/scene.blend"),
        )


def status(run):
    state = read(run / "state.json") if (run / "state.json").is_file() else {"status": "not_started"}
    state["launcher_active"] = launcher_active(run)
    if state["launcher_active"] and state["status"] == "not_started":
        state["status"] = "preflight"
    if not state["launcher_active"] and state["status"] == "running":
        state["status"] = "interrupted"
    calls = sorted((run / "calls").glob("*"), key=lambda p: p.stat().st_mtime)
    usage = [read(p)["usage"]["total_tokens"] for p in (run / "calls").glob("*/invocation.json")]
    state = {k: v for k, v in state.items() if k != "feedback"}
    state.update(
        calls=len(calls),
        last_call=calls[-1].name if calls else None,
        known_tokens=sum(t or 0 for t in usage),
        unknown_or_pending=len(calls) - sum(t is not None for t in usage),
    )
    print(json.dumps(state, indent=2, ensure_ascii=False), flush=True)
    return state["status"]


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "start", "resume", "status", "watch"])
    parser.add_argument("--run", default="native-blender-canal-01")
    parser.add_argument("--case", default="scn_hard_canal_town")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run):
        parser.error("Invalid run name")
    run = ROOT / "runs" / args.run
    if args.action in ("status", "watch"):
        while True:
            active = launcher_active(run)
            result = status(run)
            if args.action == "status" or not active or result == "scored":
                return
            time.sleep(15)
    run.parent.mkdir(exist_ok=True)
    guard = (run.parent / f".{run.name}.launcher.lock").open("a")
    try:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error("Run already active")
    if run.is_symlink() or (args.action == "start" and run.exists()):
        parser.error("Run already exists. Check status before resume.")
    if args.action == "resume":
        if not (run / "state.json").is_file():
            parser.error("Missing native state")
        if read(run / "state.json")["stage"] == "done":
            parser.error("Already scored")
    case = load_case(args.case, repo=UP)
    print("Case", args.case, case["content_sha256"], len(case["must_have"]), "requirements")
    if args.action == "check":
        env = dict(os.environ)
        blender = env.get("BLENDER_BIN", str(LEGACY / "3dcodeverse/.bin/blender52/blender"))
        from local_blender import stage_blender

        if blender.startswith("/mnt/"):
            blender = stage_blender(Path(blender), Path(f"/tmp/coworld-v5-blender-{os.getuid()}"))
        cli = env.get("MIFY_CODEX_BIN", str(LEGACY / "Xiaomi-World/.bin/node/bin/codex"))
        env["PATH"] = str(Path(cli).parent) + ":" + env["PATH"]
    else:
        env = environment()
        blender = shutil.which("blender", path=env["PATH"])
    # Run the real upstream implementation in a disposable scene before any network request.
    from native_probe import smoke

    with tempfile.TemporaryDirectory() as tmp:
        rt = runtime(blender, env["PATH"], Path(tmp))
        smoke(rt, instrument)
        if args.action == "check":
            with tempfile.TemporaryDirectory() as directory:
                initialize(rt, Path(directory) / "work", case)
            return
    version = subprocess.check_output([TOOLS / "serial/codex", "--version"], env=env, text=True).strip()
    manifest = {
        "case": case["content_sha256"],
        "upstream": LOCK,
        "language": "scene_blender",
        "rubric_sha256": filehash(RUBRIC),
        "models": MODELS,
        "codex": version,
        "blender": rt[2],
        "host": "serial Mify JSON file transport",
        "round": "r00",
        "max_gate_repairs": 2,
        "budget_mode": "track_only",
        "runner": filehash(Path(__file__)),
        "isolation": filehash(HERE / "native_blender.py"),
    }
    if args.action == "start":
        run.mkdir(mode=0o700)
        write(run / "manifest.json", manifest)
        write(run / "case.json", case)
        state = {"stage": "plan", "started": time.time()}
    else:
        state = read(run / "state.json")
        if manifest != read(run / "manifest.json") or read(run / "case.json") != case:
            parser.error("Frozen protocol mismatch")
    state.update(status="running", error=None, pid=os.getpid())
    write(run / "state.json", state)
    print("Starting", run, version, MODELS, flush=True)
    try:
        with tempfile.TemporaryDirectory() as scratch:
            rt[1].update(HOME=scratch, BASELINE_SCRATCH=scratch)
            initialize(rt, run / "work", case)
            execute(run, rt, env, state)
    except (Exception, KeyboardInterrupt) as exc:
        state.update(status="blocked", error=str(exc)[-1800:])
        write(run / "state.json", state)
        raise
    finally:
        fcntl.flock(guard, fcntl.LOCK_UN)
        status(run)


if __name__ == "__main__":
    main()
