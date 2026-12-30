"""Launch and monitor a single Blender V5 experiment from a Xiaomi checkout."""

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from local_blender import stage_blender

ROOT = Path(__file__).resolve().parents[2] / 'CoWorld'
CONFIG = Path(os.environ['COWORLD_CONFIG']).resolve() if os.environ.get('COWORLD_CONFIG') else ROOT / 'configs/v5-xiaomi.yaml'
TOOLS = ROOT.parent / 'experiments/official-canal'
LEGACY = ROOT.parent.parent / 'Agent_tryout'
CLI = [sys.executable, '-u', '-m', 'coworld.cli', '--config', str(CONFIG)]


def smoke(sandbox, tmp, *, return_scene=False):
    """Exercise the actual build, reopen, BVH, motion, RGB and mask paths without a model."""
    from coworld.backends import BlenderNativeBackend
    from coworld.scene_records import ScenePlan
    from coworld.world.ir import WorldIR

    plan = ScenePlan(
        intent_sha256='preflight',
        capabilities=[],
        assumptions=[],
        spatial_relations=[],
        edit_granularity='object',
        regions=[
            dict(
                id='room',
                zone='test',
                center=[0, 2, 0],
                extents=[12, 6, 12],
                editable_paths=[],
                neighbors=[],
                shared_resources=[],
            )
        ],
        acceptance=[
            dict(id='open', text='reopen', intent_ids=[], method='native_reopen', hard=True)
        ],
    )
    ir = WorldIR(
        style='neutral',
        prototypes=[
            dict(
                id='block',
                authoring_mode='parametric',
                category='prop',
                brief='block',
                checks=['solid'],
                parametric=dict(archetype='prop_solid'),
            )
        ],
        nodes=[
            dict(
                id='obj',
                parent='room',
                region='room',
                depth=1,
                layer='core',
                accessible=True,
                authoring_mode='parametric',
                prototype_id='block',
                base=[0, 0, 0],
                size=[1, 1, 1],
                brief='block',
                checks=['solid'],
            )
        ],
        motion_graph=[dict(node_id='obj', points=[[0, 0, 0], [1, 0, 0]], frames=[1, 9])],
    )
    backend = BlenderNativeBackend(dict(sandbox=sandbox, samples=1))
    ws = tmp / 'scene'
    print('Blender preflight: build', ws / 'build.log', flush=True)
    backend.assemble(ir, plan, ws)
    print('Blender preflight: reopen and validate', flush=True)
    gate = backend.validate_gates(ws, tmp / 'gate', ir=ir)
    if not gate.passed:
        raise RuntimeError(gate.errors)
    print('Blender preflight: render and measure', flush=True)
    cap = backend.capture_views_and_masks(ws, tmp / 'views', ir=ir)
    if cap.coverage['obj']['status'] != 'verified':
        raise RuntimeError('Blender mask verification failed')
    print('Blender ' + sandbox + ' build / reopen / motion / RGB / mask OK')
    if return_scene:
        return backend, ws, ir
    return next(iter(cap.rgb_paths.values()))


def _ensure_libz_ld_path(env):
    """Add libz.so.1 directory via O(1) standard paths or ldconfig (never walk large trees)."""
    for candidate in (
        '/lib/x86_64-linux-gnu',
        '/usr/lib/x86_64-linux-gnu',
        '/lib64',
        '/usr/lib64',
        '/usr/lib',
        '/lib',
        '/usr/local/lib',
    ):
        if Path(candidate, 'libz.so.1').is_file():
            existing = env.get('LD_LIBRARY_PATH', '')
            parts = [p for p in existing.split(os.pathsep) if p]
            if candidate not in parts:
                env['LD_LIBRARY_PATH'] = os.pathsep.join([candidate, *parts])
            return
    if shutil.which('ldconfig'):
        try:
            out = subprocess.check_output(['ldconfig', '-p'], text=True, timeout=5, stderr=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError):
            return
        for line in out.splitlines():
            if 'libz.so.1' in line and '=>' in line:
                lib_dir = str(Path(line.split('=>', 1)[1].strip()).parent)
                existing = env.get('LD_LIBRARY_PATH', '')
                parts = [p for p in existing.split(os.pathsep) if p]
                if lib_dir and lib_dir not in parts:
                    env['LD_LIBRARY_PATH'] = os.pathsep.join([lib_dir, *parts])
                return


def environment():
    env = os.environ.copy()
    _ensure_libz_ld_path(env)
    real = Path(env.get('MIFY_CODEX_BIN', LEGACY / 'Xiaomi-World/.bin/node/bin/codex')).absolute()
    blender = Path(env.get('BLENDER_BIN', LEGACY / '3dcodeverse/.bin/blender52/blender')).absolute()
    for path in (real, blender, TOOLS / 'serial/codex', TOOLS / 'bin/codex'):
        if not path.is_file() or not os.access(path, os.X_OK):
            raise SystemExit(f'Missing executable {path}')
    if real.resolve() in {(TOOLS / 'serial/codex').resolve(), (TOOLS / 'bin/codex').resolve()}:
        raise SystemExit('MIFY_CODEX_BIN must point to the installed CLI')
    if blender.is_relative_to('/mnt'):
        blender = stage_blender(blender, Path(f'/tmp/coworld-v5-blender-{os.getuid()}'))
    print('Blender executable', blender, flush=True)
    try:
        llm_conc = max(1, min(8, int(env.get('COWORLD_LLM_CONCURRENCY', '1'))))
    except (TypeError, ValueError):
        llm_conc = 1
    codex_dir = TOOLS / ('bin' if llm_conc > 1 else 'serial')
    env.update(
        MIFY_CODEX_BIN=str(real),
        MIFY_RESPONSES_BASE_URL='http://model.mify.ai.srv/v1',
        PATH=os.pathsep.join(
            [str(codex_dir), str(real.parent), str(blender.parent), env['PATH']]
        ),
    )
    if Path(shutil.which('blender', path=env['PATH']) or '').resolve() != blender.resolve():
        raise SystemExit('Set BLENDER_BIN to a Blender executable named blender')
    if not env.get('XM_API_KEY', '').strip():
        for base in (ROOT.parent, LEGACY):
            key = base / 'Xiaomi-World/api/api_key.txt'
            if key.is_file() and key.stat().st_size:
                env['XM_API_KEY'] = key.read_text().strip()
                break
    if not env.get('XM_API_KEY', '').strip():
        raise SystemExit('Missing XM_API_KEY or private Xiaomi credential file')
    return env


def check_solar(env):
    """Verify the same local paths and interpreter used by the real Solar worker."""
    from coworld.guidance import SingleGPUVideoConfig

    cfg = SingleGPUVideoConfig(**SingleGPUVideoConfig.solar_paths())
    root, h3 = Path(cfg.repo_dir), Path(cfg.h3_dir)
    if not os.access(cfg.python_bin, os.X_OK):
        raise SystemExit(f'Missing H3_PYTHON: {cfg.python_bin}. Use the Solar host or set H3_PYTHON.')
    for path in (
        h3 / 'modular_model_index.json', root / 'scripts/render.py',
        root / 'weights/solarrenderer_control_lora.safetensors',
        root / 'weights/solarrenderer_4step_lora.safetensors',
    ):
        if not path.is_file() or not path.stat().st_size:
            raise SystemExit(f'Missing Solar input: {path}')
    for name in ('ffmpeg', 'ffprobe', 'nvidia-smi'):
        if not shutil.which(name, path=env['PATH']):
            raise SystemExit(f'Missing executable: {name}')
    subprocess.run(
        [cfg.python_bin, '-c',
         'import accelerate, av, imageio, safetensors, torch; '
         'from diffusers.modular_pipelines.minimax_h3 import encoders; '
         'print("Solar H3 CUDA", torch.cuda.get_device_name(0))'],
        env=dict(env, CUDA_VISIBLE_DEVICES='0'), check=True, timeout=300,
    )
    free = int(subprocess.check_output(
        ['nvidia-smi', '-i', '0', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
        env=env, text=True, timeout=30,
    ).strip())
    if free < 80000:
        raise SystemExit(f'Solar needs 80000 MiB free on GPU 0, found {free} MiB')
    print('SolarRenderer ready', root, h3, 'free MiB', free, flush=True)


def guidance(arm, frozen):
    if arm == 'C':
        return []
    video = []
    if arm in ('E2', 'E3'):
        if frozen.get('video_mock') or frozen.get('video_backend') not in (None, 'solar_single_gpu'):
            raise SystemExit(f'Expected a real SolarRenderer {arm} run')
        video = ['--video-backend', 'solar_single_gpu']
        if arm == 'E2':
            return video
    # The Solar host can use the same Python as the offline Qwen acceptance check.
    default_python = '/tmp/coworld-media/bin/python'
    if arm == 'E3' and not os.access(default_python, os.X_OK):
        default_python = os.environ.get('H3_PYTHON') or '/tmp/h3-env/bin/python'
    python = Path(frozen.get('qwen_python') or os.environ.get('QWEN_PYTHON') or default_python)
    weights = frozen.get('qwen_weights') or os.environ.get('QWEN_WEIGHTS')
    if not weights:
        weights = '/dev/shm/Qwen-Image-Edit'
        if not (Path(weights) / 'model_index.json').is_file():
            weights = '/mnt/images-ks3-hd/models/lmm/Qwen-Image-Edit'
    if not (Path(weights) / 'model_index.json').is_file() or not python.is_file() or not os.access(python, os.X_OK):
        raise SystemExit(f'Check QWEN_PYTHON={python} and QWEN_WEIGHTS={weights}')
    return ['--qwen-python', str(python.absolute()), '--qwen-weights', str(Path(weights).resolve()), *video]


def launcher_active(run):
    """The detached process inherits the exclusive launcher lock before publishing its state."""
    try:
        with (run.parent / f'.{run.name}.launcher.lock').open('r') as guard:
            fcntl.flock(guard, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except FileNotFoundError:
        return False
    except BlockingIOError:
        return True
    return False


def report(run):
    active = launcher_active(run)
    state_file = run / 'v5-state.json'
    if not state_file.exists():
        print(f'{run.name}  no checkpoint yet')
        return
    state = json.loads(state_file.read_text())
    checkpoint = state['status']
    status = 'starting' if active and checkpoint in ('blocked', 'prepared') else checkpoint
    edits = state['refinement_outcomes']
    checkpoints = state.get('checkpoints', {})
    repair = run / 'optimization' / 'plan-repair.json'
    p9_progress = run / 'p9' / 'progress.json'
    summary = run / 'usage_summary.json'
    usage = json.loads(summary.read_text())['overall'] if summary.exists() else {}
    print(
        json.dumps(
            dict(
                run=run.name,
                status=status,
                launcher_active=active,
                checkpoint_status=checkpoint,
                stage=state['current_stage'],
                completed=state['completed_stages'],
                elapsed_s=round(state['elapsed_s'], 1),
                **(dict(p9=json.loads(p9_progress.read_text())) if p9_progress.is_file() else {}),
                plan_repair=json.loads(repair.read_text()) if repair.is_file() else None,
                coarse_repairs=sum(k.startswith('coarse-repair-') for k in checkpoints),
                contact_repairs=sum(k.startswith('coarse-contact-') for k in checkpoints),
                gate_retries=sum(e.get('gate_retries', 0) for e in edits),
                edits=len(edits),
                accepted=sum(bool(e['accepted']) for e in edits),
                stop=(state.get('stop_decision') or {}).get('reason'),
                calls=usage.get('calls'),
                known_tokens=usage.get('total_tokens'),
                unknown_usage=usage.get('unknown_usage_calls'),
                error=state.get('error') if status != 'starting' else None,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )
    return status


def main():
    from coworld.case_import import load_case
    from coworld.workspace import Failure, config, read, runpath

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        'action', choices=['check', 'check-qwen', 'check-coarse', 'start', 'status', 'watch', 'resume', 'perf']
    )
    parser.add_argument('--run', default='v5-canal-g-01')
    parser.add_argument('--case')
    parser.add_argument('--arm', choices=[*'CDEFG', 'Q3', 'E2', 'E3'])
    parser.add_argument('--baseline-run', help='Reuse the verified neutral S3 whitebox of this run')
    parser.add_argument('--perf', action='store_true', help='Record stage, render and model timings')
    parser.add_argument('--fast', action='store_true', help='Auto-size CPU workers and cache identical captures')
    parser.add_argument('--p7', action='store_true', help='P6 plus compressed contexts, focused inspection and retry scheduling')
    parser.add_argument('--p9', action='store_true', help='Autonomous holon workflow with WM0, Qwen and optional E3 Solar')
    parser.add_argument('--p9-actions', type=int, help='P9 discretionary action budget (default 32)')
    parser.add_argument('--p8', action='store_true', help='P7 acceleration plus bounded full-asset design and review for Q3/E3')
    parser.add_argument('--p6', action='store_true', help='P6 designed builds, environment and asset audits')
    parser.add_argument('--p5', action='store_true', help='P5 directed generation and scene review')
    parser.add_argument('--p4', choices=list('ABCD'), nargs='?', const='D',
                      help='P4 A active views, B graded review, C both, D both with incremental review')
    parser.add_argument('--p3', action='store_true', help='Enable P3 feedback and count evidence')
    parser.add_argument('--wm0', '--enable-wm0', action='store_true', help='Enable dynamic multi-shot FLUX.1-dev WM0 concept ideation before planning')
    args = parser.parse_args()
    run = runpath(args.run)
    if args.action == 'perf':
        from coworld.performance import summary
        if not (run / 'performance/timeline.jsonl').is_file():
            raise SystemExit('No timings recorded. Use --perf, --fast, --p7 or --p8 on a new run.')
        print(json.dumps(summary(run), indent=2))
        return
    if args.action == 'check-coarse':
        from coworld.v5.coarse_replay import replay_coarse

        binary = Path(os.environ.get('BLENDER_BIN', LEGACY / '3dcodeverse/.bin/blender52/blender')).absolute()
        if binary.is_relative_to('/mnt'):
            binary = stage_blender(binary, Path(f'/tmp/coworld-v5-blender-{os.getuid()}'))
        try:
            replay_coarse(run, binary, config(CONFIG)['blender_sandbox'])
        except Failure as exc:
            raise SystemExit(f'{exc.code}: {exc}') from exc
        return
    if args.action in ('status', 'watch'):
        while True:
            status = report(run)
            if args.action != 'watch' or status in ('blocked', 'scored', 'submitted'):
                return
            time.sleep(10)
    resume = args.action == 'resume'
    # Hold the lock across preparation and hand it to the detached CLI process.
    if resume or args.action == 'start':
        run.parent.mkdir(parents=True, exist_ok=True)
        guard = (run.parent / f'.{run.name}.launcher.lock').open('a+')
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f'{run.name} is active. Use status or watch.') from None
    if resume and not (run / 'v5-state.json').exists():
        raise SystemExit('No V5 checkpoint for this run')
    if args.action == 'start' and run.exists():
        raise SystemExit('Run exists. Use resume or a fresh --run')
    frozen = read(run / 'v5-config.json') if resume else {}
    arm = frozen.get('arm', args.arm or 'G')
    if frozen.get('qwen_mock') or args.arm and args.arm != arm:
        raise SystemExit('Run configuration mismatch')
    config_data = config(CONFIG)
    case = frozen.get('case') or load_case(args.case or 'scn_hard_canal_town')
    if args.case and args.case != case['case_id']:
        raise SystemExit('Cannot change the case on resume')
    if args.baseline_run and (arm not in ('Q3', 'E2', 'E3') or args.action not in ('start', 'check')):
        raise SystemExit('--baseline-run is for Q3, E2 or E3 start/check only. Resume uses the frozen baseline.')
    if arm == 'E2' and args.action == 'check-qwen':
        raise SystemExit('E2 uses SolarRenderer only. Use check --arm E2.')
    if resume and args.p9 and not frozen.get('p9'):
        raise SystemExit('Cannot enable P9 on resume')
    if args.p9 or frozen.get('p9'):
        if (arm not in ('Q3', 'E3') or args.baseline_run or args.p4 or args.p5 or args.p6 or args.p7 or args.p8):
            raise SystemExit('P9 requires a fresh Q3 or E3 without other presets')
        if args.p9_actions is not None and (not 1 <= args.p9_actions <= 256
                or (resume and args.p9_actions != frozen.get('p9_actions', 32))):
            raise SystemExit('P9 action budget must be 1..256 and cannot change on resume')
        args.wm0 = True
    elif args.p9_actions is not None:
        raise SystemExit('--p9-actions requires P9')
    if resume and ((args.p3 and not frozen.get('p3')) or (args.wm0 and not frozen.get('enable_wm0'))):
        raise SystemExit('Cannot enable P3 or WM0 on resume')
    if resume and args.p8 and not frozen.get('p8'):
        raise SystemExit('Cannot enable P8 on resume')
    if args.p8:
        args.p6 = True
    if resume and args.p6 and not frozen.get('p6'):
        raise SystemExit('Cannot enable P6 on resume')
    for flag in ('perf', 'fast', 'p7'):
        if resume and getattr(args, flag) and not frozen.get(flag):
            raise SystemExit(f'Cannot enable {flag} on resume')
    if (args.p6 or args.p7) and (arm not in ('Q3', 'E3') or args.p4 not in (None, 'D')):
        raise SystemExit('P6 requires Q3 or E3 and includes P4 D')
    if resume and args.p5 and not frozen.get('p5'):
        raise SystemExit('Cannot enable P5 on resume')
    if args.p5 and (arm not in ('Q3', 'E3') or args.p4 not in (None, 'D')):
        raise SystemExit('P5 requires Q3 or E3 and includes P4 D')
    if resume and args.p4 and args.p4 != frozen.get('p4'):
        raise SystemExit('Cannot change P4 on resume')
    if args.p4 and arm not in ('Q3', 'E3'):
        raise SystemExit('--p4 requires Q3 or E3')
    if args.p3 and arm not in ('Q3', 'E3'):
        raise SystemExit('--p3 requires Q3 or E3')
    if args.wm0 and (args.baseline_run or arm not in ('Q3', 'G', 'E3')):
        raise SystemExit('--wm0 requires fresh Q3, G or E3 planning')
    opts = guidance(arm, frozen)
    for flag in ('perf', 'fast', 'p7'):
        if getattr(args, flag) or frozen.get(flag):
            opts.append('--' + flag)
    if args.p8 or frozen.get('p8') or args.p9 or frozen.get('p9'):
        from coworld.guidance.idle_gpu import idle_executable
        try:
            job = idle_executable()
        except Failure as exc:
            raise SystemExit(str(exc)) from exc
        p9 = args.p9 or frozen.get('p9')
        print('P9 idle GPU job' if p9 else 'P8 idle GPU job', job or 'disabled (COWORLD_IDLE_GPU_JOB unset)', flush=True)
        opts.append('--p9' if p9 else '--p8')
        if args.p9_actions is not None:
            opts.extend(['--p9-actions', str(args.p9_actions)])
    elif args.p6 or frozen.get('p6'):
        opts.append('--p6')
    elif args.p5 or frozen.get('p5'):
        opts.append('--p5')
    elif args.p4 or frozen.get('p4'):
        opts.extend(['--p4', args.p4 or frozen['p4']])
    elif args.p3 or frozen.get('p3'):
        opts.append('--p3')
    if args.wm0 or frozen.get('enable_wm0'):
        flux_weights = os.environ.get('FLUX_WEIGHTS', '/mnt/images-ks3-hd/models/vae/FLUX_1-dev')
        flux_python = os.environ.get('FLUX_PYTHON') or opts[1]
        if not args.wm0 or args.action == 'resume':
            flux_weights = frozen.get('flux_weights') or flux_weights
            flux_python = frozen.get('flux_python') or flux_python
        if not Path(flux_weights, 'model_index.json').is_file():
            raise SystemExit(f'Missing FLUX_1-dev weights: {flux_weights}')
        if not Path(flux_python).is_file():
            raise SystemExit(f'Missing FLUX_PYTHON: {flux_python}')
        opts.extend(['--enable-wm0', '--flux-weights', flux_weights, '--flux-python', flux_python])
    if args.baseline_run:
        from coworld.v5.paired_q import load_and_verify_shared_s3_baseline

        baseline_dir = runpath(args.baseline_run) / 's3-baseline'
        try:
            baseline, *_ = load_and_verify_shared_s3_baseline(baseline_dir)
        except (Failure, OSError, ValueError) as exc:
            raise SystemExit(f'Invalid S3 baseline {baseline_dir}: {exc}') from exc
        if baseline.case_id != case['case_id'] or baseline.prompt != case['prompt']:
            raise SystemExit('S3 case or prompt mismatch')
        opts.extend(['--shared-s3-baseline', str(baseline_dir)])
        print('Verified neutral S3', baseline.s3_baseline_hash, flush=True)
    print('Case', case['case_id'], 'requirements', len(case['must_have']), 'arm', arm)
    print('Author', config_data['codex'], 'judge', config_data['independent_judge'])
    env = environment()
    os.environ['PATH'] = env['PATH']
    public = {
        k: v
        for k, v in env.items()
        if k
        in (
            'HOME',
            'PATH',
            'LANG',
            'LD_LIBRARY_PATH',
            'CUDA_VISIBLE_DEVICES',
            'TMPDIR',
            'MIFY_CODEX_BIN',
        )
    }
    public.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    if args.action.startswith('check'):
        subprocess.run(['codex', '--version'], env=public, check=True, timeout=90)
        if arm in ('E2', 'E3') and args.action != 'check-qwen':
            check_solar(public)
        with tempfile.TemporaryDirectory() as folder:
            try:
                image = smoke(config_data['blender_sandbox'], Path(folder))
            except (Failure, RuntimeError, OSError) as exc:
                run.parent.mkdir(parents=True, exist_ok=True)
                path = run.parent / f'{run.name}.blender-check.log'
                reason = getattr(exc, 'code', type(exc).__name__)
                with path.open('w') as log:
                    for entry in ('scene/build.log', 'gate/validate.log', 'views/capture.log'):
                        source = Path(folder) / entry
                        if source.is_file():
                            log.write(f'=== {entry} ===\n')
                            with source.open(errors='replace') as stream:
                                shutil.copyfileobj(stream, log)
                    log.write(f'\n{reason}: {exc}\n')
                raise SystemExit(
                    f'Isolated Blender preflight failed before any Mify call [{reason}]: {exc}\n'
                    f'Blender diagnostics: {path}'
                ) from exc
            if '--enable-wm0' in opts:
                subprocess.run(
                    [flux_python, '-c', 'import torch; from diffusers import FluxPipeline; '
                     'print("FLUX CUDA", torch.cuda.get_device_name(0))'],
                    env=public, check=True, timeout=180,
                )
            if opts and arm != 'E2':
                subprocess.run(
                    [
                        opts[1],
                        '-c',
                        'import torch; from diffusers import QwenImageEditPipeline; '
                        'print("CUDA",torch.cuda.get_device_name(0))',
                    ],
                    env=public,
                    check=True,
                    timeout=300,
                )
            if args.action == 'check-qwen':
                from coworld.guidance import QwenDaemonClient

                if not opts:
                    raise SystemExit('Arm C has no Qwen guidance')
                log = run.parent / f'{run.name}.qwen-check.log'
                print('Local Qwen diagnostics', log)
                with QwenDaemonClient(weights=opts[3], python_bin=opts[1], log_path=log) as daemon:
                    daemon.edit(
                        image=image,
                        prompt='Use a warm ochre material',
                        out=Path(folder) / 'edited.png',
                        steps=4,
                    )
                    print(daemon.telemetry)
        print('Offline preflight passed. No Mify calls.')
        return
    cmd = CLI + ['generate', '--v5', '--backend', 'blender', '--run', args.run]
    prepare = ['--resume'] if resume else ['--case', case['case_id'], '--ablation', arm, *opts]
    subprocess.run(
        [*cmd, *prepare, '--prepare-only'], env=env, check=True, stdout=subprocess.DEVNULL
    )
    if read(run / 'v5-state.json')['current_stage'] == 'done':
        report(run)
        return
    log = run / 'console.log'
    with log.open('ab') as output:
        process = subprocess.Popen(
            [*cmd, '--resume', '--live'],
            env=env,
            start_new_session=True,
            pass_fds=(guard.fileno(),),
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
        )
    (run / 'launcher.pid').write_text(str(process.pid))
    print('Started', process.pid, 'log', log)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
