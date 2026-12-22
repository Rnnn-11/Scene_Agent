"""Validate saved coarse modules in isolation without author or judge calls."""

import tempfile
from pathlib import Path

from ..backends.blender import BlenderNativeBackend
from ..scene_records import ScenePlan
from ..workspace import Failure, lock, read
from ..world.ir import WorldIR
from .pipeline import _load
from .state import V5Config, V5State


def replay_coarse(run, binary, sandbox):
    run = Path(run).resolve()
    with lock(run.parent / f'.{run.name}.v5.lock'):
        state = V5State.model_validate(read(run / 'v5-state.json'))
        if state.current_stage != 'stage2_coarse' or state.workspace or not state.snapshot:
            raise Failure('invalid_stage', 'Expected an unbuilt stage2_coarse checkpoint')
        cfg = V5Config.model_validate(read(run / 'v5-config.json'))
        snapshot = _load(run, state.snapshot)
        plan = ScenePlan.model_validate(snapshot['plan'])
        ir = WorldIR.model_validate(snapshot['ir'])
        backend = BlenderNativeBackend({'blender_binary': str(binary), 'sandbox': sandbox})
        names = ['coarse-sources'] + [f'coarse-repair-{i}' for i in range(cfg.max_failed_repairs)]
        names.extend(f'coarse-contact-{i}' for i in range(cfg.max_failed_repairs))
        saved = [name for name in names if name in state.checkpoints]
        if not saved:
            raise Failure('missing_cache', 'No saved coarse modules. No model call made.')
        for name in reversed(saved):
            sources = _load(run, state.checkpoints[name])
            print('Checking', name, 'modules', len(sources), flush=True)
            with tempfile.TemporaryDirectory() as tmp:
                ws = Path(tmp) / 'scene'
                try:
                    backend.assemble(ir, plan, ws, custom_sources=sources)
                except Failure as exc:
                    if exc.code not in ('blender_failed', 'missing_source'):
                        raise
                    print(exc.code, str(exc)[-500:])
                    continue
                gate = backend.validate_gates(ws, Path(tmp) / 'gate', ir=ir)
                if gate.passed:
                    print('Coarse replay passed', name, 'nodes', len(ir.nodes))
                    return
                conflicts = gate.l4_mesh_check['conflicts']
                print('Rejected', name, 'mesh conflicts', len(conflicts) if conflicts else 'unverified')
                if not conflicts:
                    print(str(gate.errors)[:1000])
                nodes = {n.id: n for n in ir.nodes}
                seen = set()
                for error in conflicts:
                    ids = error.get('ids', [])
                    key = (error['kind'], error.get('void'), *(nodes[i].prototype_id for i in ids if i in nodes))
                    if key in seen:
                        continue
                    seen.add(key)
                    print('Conflict', error)
                    for i in ids:
                        if i in nodes:
                            n = nodes[i]
                            print(
                                i,
                                n.prototype_id,
                                'base',
                                n.base,
                                'size',
                                n.effective_size(),
                                'support',
                                n.support,
                                'support_y',
                                n.support_y,
                                'grounded',
                                n.grounded,
                            )
                    for r in ir.spatial_relations:
                        if r.subject in ids and (len(ids) < 2 or r.target in ids):
                            print(
                                r.relation,
                                r.subject,
                                r.target,
                                r.tolerance_m,
                                r.allowed_immersion_m,
                            )
        raise Failure('coarse_gate_failed', 'No cached candidate passed. No model call made.')
