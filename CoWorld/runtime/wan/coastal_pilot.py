"""Reproduce the fixed-reference coastal pilot with the existing Co-World loop."""

import argparse
import random
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from coworld.evaluate import score_workspace
from coworld.loop import Loop, fork
from coworld.reference import sample_video
from coworld.workspace import config, copy_source, filehash, read, verified, write


RUNS = Path('runs').resolve()
PILOT = RUNS / 'coastal-wan-paired'
SOURCE = RUNS / 'coastal-base'
ARMS = ('code-only', 'image', 'video', 'both')
PROTOCOL = Path('configs/experiment.yaml')
SETTINGS = Path('configs/mvp.yaml')
OBJECTIVE = (
    'Improve the craftsmanship and material readability of the central timber cottage '
    '(cottage-1) in this dusk fishing harbour. The current cottage has flat exterior finishes '
    'and little readable trim in the authored close view. Inspect the local frames and propose '
    'a concrete improvement for the current revision using the evidence supplied. Local images '
    'are sufficient to justify an appearance improvement. Any generated frame may guide '
    'appearance only. Geometry edits require two measured local views; preserve the planned '
    'footprint, openings, emissive glazing, composition and all other objects. Use the next '
    'scoped improvement if the current revision already addressed the initial finish.'
)


def save_protocol():
    base = read(SOURCE / 'base.json')
    image = RUNS / 'coastal-klein/reference.png'
    video_input = RUNS / 'coastal-vace/condition.mp4'
    with_image = RUNS / 'coastal-vace/reference.mp4'
    cfg = config(SETTINGS)
    cfg['editing_objective'] = OBJECTIVE
    rubric = Path(cfg['verse']) / 'harness/codeverse3d/judges/rubrics/scene.yaml'
    frozen = PILOT / 'protocol.json'
    record = {
        'base': base,
        'target': 'cottage-1',
        'editing_objective': OBJECTIVE,
        'reference_policy': 'fixed per arm, from shared r00, appearance evidence only',
        'arms': list(ARMS),
        'experiment_sha256': filehash(PROTOCOL),
        'config_sha256': filehash(SETTINGS),
        'rubric_sha256': filehash(rubric),
        'rounds': cfg['rounds'],
        'repairs_per_round': cfg['max_repairs'],
        'judge_repeats': config(PROTOCOL)['judge_repeats'],
        'codex': cfg['codex'],
        'fixed_media': {str(p.relative_to(RUNS)): filehash(p) for p in (image, video_input, with_image)},
        'wan_weights': read(RUNS / 'coastal-vace/verified-weights.json'),
    }
    if frozen.exists():
        if read(frozen) != record:
            raise ValueError('The frozen pilot protocol or source media changed')
    else:
        write(frozen, record)
    return cfg


def artifact(cell, path, mime, metadata):
    return {
        'path': str(path.relative_to(cell)),
        'bytes': path.stat().st_size,
        'sha256': filehash(path),
        'mime': mime,
        'metadata': metadata,
    }


def image_result(cell):
    image_run = RUNS / 'coastal-klein-study'
    original = read(image_run / 'queries/request-0000/result.json')['children'][0]
    entry = original['artifacts'][0]
    target = cell / 'media/reference.png'
    source = image_run / entry['path']
    if filehash(source) != entry['sha256'] or filehash(RUNS / 'coastal-klein/reference.png') != entry['sha256']:
        raise ValueError('The FLUX reference differs from the recorded input for Wan')
    shutil.copyfile(source, target)
    return {**original, 'artifacts': [artifact(cell, target, 'image/png', entry['metadata'])]}


def video_result(cell, arm):
    joint = arm == 'both'
    source = RUNS / ('coastal-vace' if joint else 'coastal-vace-noimage')
    if read(SOURCE / 'base.json') != read(PILOT / 'protocol.json')['base']:
        raise ValueError('The common starting scene changed')
    if (source / 'inference.exit').read_text().strip() != '0':
        raise ValueError(f'Wan generation failed for {arm}')
    metrics = read(source / 'metrics.json')
    if not joint and metrics['reference_image'] is not None:
        raise ValueError('The video-only arm used an image input')
    clip = cell / 'media/reference.mp4'
    shutil.copyfile(source / 'reference.mp4', clip)
    actual = (metrics['size'], metrics['fps'], metrics['frames'])
    if actual != ([832, 480], 16, 49):
        raise ValueError(f'Unexpected Wan output profile {actual}')
    subprocess.run(['ffmpeg', '-v', 'error', '-xerror', '-threads', '2', '-i', str(clip), '-f', 'null', '-'], check=True, timeout=45)
    frames = sample_video(clip, clip.parent, metrics['frames'])
    profile = 'wan21-vace-1.3b-image-conditioned' if joint else 'wan21-vace-1.3b-structure-only'
    inputs = [filehash(RUNS / 'coastal-vace/condition.mp4')]
    if joint:
        inputs.append(filehash(RUNS / 'coastal-klein/reference.png'))
    return {
        'mode': 'video', 'status': 'succeeded', 'actual_profile': profile,
        'model_revision': read(PILOT / 'protocol.json')['wan_weights']['revision'],
        'seed_used': metrics['seed'], 'input_sha256': inputs,
        'usage': {**metrics, 'elapsed_s': metrics['wall_s'], 'charged_usd': 0},
        'artifacts': [artifact(cell, clip, 'video/mp4', {'geometry_eligible': False})] + [
            artifact(cell, path, 'image/png', {'geometry_eligible': False, 'reference_frame': frame})
            for path, frame in zip(frames, (0, 24, 48), strict=True)
        ],
    }


def run_arm(cfg, arm):
    cell = PILOT / 'cells' / arm
    if not (cell / 'run.json').exists():
        fork(SOURCE, cell)
        state = read(cell / 'run.json')
        state['baseline_score'] = read(SOURCE / 'independent-gpt6-astra/workspace/judge/r00/score.json')['overall']
        write(cell / 'run.json', state)
    if read(cell / 'base.json') != read(PILOT / 'protocol.json')['base']:
        raise ValueError('Pairing failed because the frozen baseline differs')
    initial = cell / 'rounds/r01/attempt-0/refs/result.json'
    if initial.exists():
        result = read(initial)
    else:
        (cell / 'media').mkdir(exist_ok=True)
        children = []
        if arm in ('image', 'both'):
            children.append(image_result(cell))
        if arm in ('video', 'both'):
            children.append(video_result(cell, arm))
        result = {'mode': arm, 'status': 'succeeded', 'backend': 'fixed-local', 'children': children}
    for n in range(1, cfg['rounds'] + 1):
        write(cell / f'rounds/r{n:02}/attempt-0/refs/result.json', result)
    state = Loop(cfg).run(cell, arm, 'fixed-local', resume=True, live=True)
    print(arm, state['status'], state['revision'], flush=True)


def evaluate_cell(cfg, arm, identifier, repeat):
    cell = SOURCE if arm == 'starting-scene' else PILOT / 'cells' / arm
    state = read(cell / 'run.json')
    if arm != 'starting-scene' and state['status'] != 'complete':
        raise ValueError(f'{arm} has not completed its editing rounds')
    head = read(cell / 'head.json')
    folder = PILOT / 'blind' / identifier
    ws = folder / 'workspace'
    out = folder / 'result.json'
    if out.exists():
        if read(out)['revision'] != head['revision']:
            raise ValueError(f'{identifier}: scored revision changed')
        return
    copy_source(verified(cell, head), ws)
    result = score_workspace(cfg, ws, folder, 0, head, True, repeat)
    write(out, {'repeat': repeat, 'revision': head['revision'], 'score': result})
    print(identifier, result['overall'], flush=True)


def judge_all(cfg):
    protocol = config(PROTOCOL)
    rng = random.Random(protocol['order_seed'])
    entries = []
    for repeat in range(protocol['judge_repeats']):
        arms = ['starting-scene', *ARMS]
        rng.shuffle(arms)
        entries.extend({
            'repeat': repeat, 'arm': arm, 'id': f'{rng.getrandbits(56):014x}',
        } for arm in arms)
    write(PILOT / 'blind-order.json', entries)

    def judge(entry):
        arm = entry['arm']
        identifier = entry['id']
        try:
            evaluate_cell(cfg, arm, identifier, entry['repeat'])
        except Exception as exc:
            write(PILOT / 'blind' / identifier / 'failure.json', {'error': str(exc)})
            print(identifier, type(exc).__name__, str(exc), flush=True)
            return False
        return True

    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(judge, entries))
    if not all(results):
        raise RuntimeError('One or more blind judgments require a retry')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('freeze', 'edit', 'judge', 'judge-all'))
    parser.add_argument('arm', nargs='?', choices=(*ARMS, 'starting-scene'))
    parser.add_argument('--blind-id')
    parser.add_argument('--repeat', type=int, default=0)
    args = parser.parse_args()
    cfg = save_protocol()
    if args.action == 'edit' and args.arm in ARMS:
        run_arm(cfg, args.arm)
    elif args.action == 'judge-all':
        judge_all(cfg)
    elif args.action == 'judge' and args.arm and args.blind_id:
        evaluate_cell(cfg, args.arm, args.blind_id, args.repeat)
    elif args.action != 'freeze':
        parser.error('Supply an arm and, for a blind judgment, a packet identifier.')


if __name__ == '__main__':
    main()
