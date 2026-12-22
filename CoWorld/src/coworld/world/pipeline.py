"""V4 lifecycle. Only the outermost runner may request a final judgment."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import sqlite3
from typing import Literal

from ..contracts import Strict
from ..evaluate import native_unrounded_score
from ..generation import generate_scene
from ..ledger import is_track_only
from ..scene_adapter import BlenderSceneAdapter
from ..scene_completion import complete_scene, score_revision
from ..scene_records import Artifact, artifact, verify_artifact
from ..workspace import Failure, canonical, digest, filehash, lock, read, verified, write
from .atlas import delivery_atlas
from .scheduler import configure
from .compiler import FACADES, SPECIALISTS


class Progress(Strict):
    fingerprint: str
    status: Literal['prepared', 'running', 'blocked', 'submitted', 'scored'] = 'prepared'
    stage: Literal['generation', 'selection', 'survey', 'blender', 'independent', 'done'] = 'generation'
    outputs: dict[str, Artifact] = {}
    revision: str | None = None
    error: str | None = None
    score: str | None = None
    passed: bool | None = None


def settings(base, *, backend='threejs', max_calls=None, external=False, specialists=False, track_only=False):
    cfg = configure(deepcopy(base))
    track = track_only or is_track_only(cfg.get('budgets', {}))
    if track:
        cfg['budgets']['mode'] = 'track_only'
        cfg['budgets']['track_only'] = True
    else:
        total = cfg['budgets'].get('model_calls', 20) if max_calls is None else max_calls
        reserve = cfg['codex'].get('token_reserve', 32000)
        judge_reserve = cfg.get('independent_judge', cfg['codex']).get('token_reserve', 32000)
        if type(total) is not int or total < 8 or cfg['budgets']['tokens'] < reserve + judge_reserve:
            raise Failure('invalid_config', 'V4 needs at least 8 call slots and two token reservations')
        cfg['budgets']['model_calls'] = total
    cfg.update(world4=True, facades_sha256=filehash(FACADES), delivery_backend=backend, external_final=external,
               canal_evidence='canal-v2', local_judge=True)
    if specialists:
        cfg['specialists'] = filehash(SPECIALISTS)
    cfg.setdefault('independent_judge', deepcopy(cfg['codex']))
    cfg['independent_judge']['shell_tool'] = False
    return cfg


def limits(cfg, stage):
    if is_track_only(cfg.get('budgets', {})):
        return deepcopy(cfg)
    # One final judge. Leave two blockout observations and one score for selection.
    remaining = {'generation': 4, 'selection': 1, 'independent': 0}[stage]
    budget = dict(cfg['budgets'])
    budget['model_calls'] -= remaining
    if remaining:
        budget['tokens'] -= cfg['independent_judge'].get('token_reserve', 32000)
    return {**cfg, 'budgets': budget}


def status(run):
    run = Path(run).resolve()
    if (run / 'v5-state.json').is_file():
        res = dict(version='v5', state=read(run / 'v5-state.json'))
        if (run / 'usage_summary.json').is_file():
            res['usage_summary'] = read(run / 'usage_summary.json')
        if (run / 'experiment-report.json').is_file():
            res['experiment_report'] = read(run / 'experiment-report.json')
        return res
    if (run / 'frozen.json').is_file():
        protocol = read(run / 'frozen.json')
        cells = []
        for number in range(1, protocol['groups'] + 1):
            for side in ('native', 'coworld'):
                cell = run / f'group-{number:02}' / side
                entry = dict(group=number, side=side, status='pending')
                if (cell / 'start.json').exists():
                    entry['status'] = 'started'
                if (cell / 'status.json').exists():
                    entry.update(read(cell / 'status.json'))
                if (cell / 'engine/pipeline.json').exists():
                    entry['search'] = read(cell / 'engine/pipeline.json')
                cells.append(entry)
        return dict(scope=protocol['scope'], cells=cells)
    if not (run / 'generation-state.json').is_file():
        raise Failure('missing_run', str(run))
    generation = read(run / 'generation-state.json')
    state = read(run / 'pipeline.json') if (run / 'pipeline.json').is_file() else {}
    result = dict(pipeline=state, generation=generation,
                  tasks=dict(Counter(read(p)['status'] for p in run.glob('world/tasks/*/state.json'))))
    ledger = run / 'ledger.sqlite'
    if ledger.exists():
        with sqlite3.connect(ledger.as_uri() + '?mode=ro', uri=True) as db:
            if db.execute("SELECT 1 FROM sqlite_master WHERE name='agent_calls'").fetchone():
                result['calls'] = dict(db.execute('SELECT status, COUNT(*) FROM agent_calls GROUP BY status'))
                result['recorded_tokens'] = db.execute('SELECT SUM(tokens) FROM agent_calls').fetchone()[0]
    usage_summary = run / 'usage_summary.json'
    if usage_summary.is_file():
        result['usage_summary'] = read(usage_summary)
    return result


def execute(run, prompt, cfg, *, resume=False, live=False, prepare_only=False, case_id=None):
    run = Path(run).resolve()
    if not live and not prepare_only:
        raise Failure('live_required', 'V4 requires --live or --prepare-only')
    with lock(run.parent / ('.' + run.name + '.pipeline.lock')):
        generation = limits(cfg, 'generation')
        path = run / 'pipeline.json'
        identity = digest(canonical(cfg))
        state = Progress.model_validate(read(path)) if path.exists() else Progress(fingerprint=identity)
        if state.fingerprint != identity:
            raise Failure('stale_revision', 'V4 configuration changed')
        for ref in state.outputs.values():
            verify_artifact(run, ref)
        # Initialize using the existing empty-directory contract before creating any markers.
        generate_scene(run, prompt, generation, case_id=case_id, resume=resume, prepare_only=True)
        if path.exists() and state.status in ('scored', 'submitted'):
            selected = read(verify_artifact(run, state.outputs['selection']))
            if selected['snapshot']['revision'] != state.revision:
                raise Failure('stale_revision', 'selected scene changed')
            verified(run, selected['snapshot'])
            for ref in selected['evidence']:
                verify_artifact(run, ref)
            atlas = read(verify_artifact(run, state.outputs['coverage']))
            for ref in [*atlas['evidence'], atlas['gallery']]:
                verify_artifact(run, ref)
            if 'blender' in state.outputs:
                manifest = verify_artifact(run, state.outputs['blender'])
                for ref in read(manifest)['artifacts']:
                    verify_artifact(manifest.parent, ref)
            if state.status == 'scored':
                score = read(verify_artifact(run, state.outputs['independent']))
                if state.score != str(native_unrounded_score(score)) or state.passed != score['passed']:
                    raise Failure('invalid_score', 'Final verdict and pipeline disagree')
            return state.model_dump()

        def checkpoint(stage, name=None, file=None):
            if name:
                state.outputs[name] = artifact(run, file)
            state.stage = stage
            state.error = None
            write(path, state.model_dump())

        if prepare_only:
            if not path.exists():
                checkpoint('generation')
            return state.model_dump()
        (run / '.shared-model-budget').touch()
        state.status = 'running'
        try:
            checkpoint('generation')
            generate_scene(run, None, generation, resume=True, live=True)
            checkpoint('selection', 'generation', run / 'delivery.json')
            selected = complete_scene(run, limits(cfg, 'selection'))
            snap = selected['snapshot']
            source = verified(run, snap)
            state.revision = snap['revision']
            checkpoint('survey', 'selection', run / 'completion/delivery.json')
            state.outputs['coverage'] = delivery_atlas(run, source, selected, cfg)
            if cfg['delivery_backend'] in ('blender', 'both'):
                checkpoint('blender')
                dest = run / 'blender' / state.revision
                BlenderSceneAdapter().export(source, dest, cfg)
                state.outputs['blender'] = artifact(run, dest / 'manifest.json')
            if cfg['external_final']:
                state.status = 'submitted'
            else:
                checkpoint('independent')
                out = run / 'independent'
                verdict = score_revision(run, source, snap, out, cfg, read(run / 'case.json'))
                state.score = str(native_unrounded_score(verdict))
                state.passed = verdict['passed']
                state.outputs['independent'] = artifact(run, verify_artifact(run, read(out / 'score-ref.json')))
                state.status = 'scored'
            checkpoint('done')
            return state.model_dump()
        except (Exception, KeyboardInterrupt) as exc:
            state.status = 'blocked'
            state.error = getattr(exc, 'code', type(exc).__name__)
            write(path, state.model_dump())
            raise
