"""Bounded horizontal alignment of static leaf attachments, plus offline plan replay."""

import math
from pathlib import Path

from ..workspace import Failure, read
from ..world.massing import _box_separation_3d, corners, ir_conflicts


def closest_offset(a, b):
    """Shortest vector from the first footprint to the second, for disjoint boxes."""

    def offsets(points, polygon, sign):
        for x, z in points:
            for (u, v), (s, t) in zip(polygon, polygon[1:] + polygon[:1], strict=True):
                dx, dz = s - u, t - v
                length2 = dx * dx + dz * dz
                if length2:
                    k = min(1, max(0, ((x - u) * dx + (z - v) * dz) / length2))
                    yield sign * (u + dx * k - x), sign * (v + dz * k - z)

    left, right = corners(a), corners(b)
    return min(
        (*offsets(left, right, 1), *offsets(right, left, -1)),
        key=lambda p: math.hypot(*p),
    )


def align(scene, plan, errors):
    if not 1 <= len(errors) <= 8:
        return None
    fixed = {n.parent for n in scene.nodes} | {n.support for n in scene.nodes}
    fixed.update(t['node_id'] for t in scene.motion_graph)
    fixed.update(n.id for n in scene.nodes if n.authoring_mode in ('group', 'motion_code'))
    pairs = {(r.subject, r.target) for r in scene.spatial_relations if r.relation == 'attached_to'}
    trial = scene.model_copy(deep=True)
    nodes = {n.id: n for n in trial.nodes}
    remaining = errors
    for error in errors:
        if error['kind'] != 'adjacency_gap' or tuple(error['ids']) not in pairs:
            return None
        a, b = (nodes[i] for i in error['ids'])
        va, vb = min(
            (
                (x, y)
                for x in a.effective_volumes()
                for y in b.effective_volumes()
                if x.kind == y.kind == 'solid'
            ),
            key=lambda pair: _box_separation_3d(*pair),
        )
        dx, dz = closest_offset(va, vb)
        distance = math.hypot(dx, dz)
        if not 0 < distance <= 1 or abs(distance - error['measured_m']) > 0.0001:
            return None
        # Leave a small positive margin so exempt attachment pairs do not interpenetrate.
        factor = 1 - min(0.005, error['tolerance_m'] / 2) / distance
        for share in (1, 0, 0.5, 0.75, 0.25):
            if (share and a.id in fixed) or (share < 1 and b.id in fixed):
                continue
            moves = [(a, share), (b, share - 1)]
            saved = [(v, v.base, w) for n, w in moves if w for v in (n, *n.volumes)]
            for v, (x, y, z), w in saved:
                v.base = [x + dx * factor * w, y, z + dz * factor * w]
            after = ir_conflicts(trial, plan, cameras=trial.camera_graph)
            if after == remaining[1:]:
                remaining = after
                fixed.update((a.id, b.id))
                break
            for v, base, _ in saved:
                v.base = base
        else:
            return None
    return trial


def replay(run):
    from .live_drivers import make_live_drivers
    from .pipeline import _brief, _load
    from .state import V5Config, V5State

    run = Path(run)
    cfg = V5Config.model_validate(read(run / 'v5-config.json'))
    state = V5State.model_validate(read(run / 'v5-state.json'))
    prompt = (run / 'prompt.txt').read_text()
    context = dict(
        state.backend_choice,
        brief=_brief(cfg, prompt),
        intent=_load(run, state.checkpoints['intent']),
    )
    drivers = make_live_drivers(run, cfg, cached_only=True)
    _, scene, _ = drivers.plan_fn(prompt, context, run, None)
    print(
        'Plan replay passed, nodes',
        len(scene.nodes),
        'prototypes',
        len(scene.prototypes),
    )


if __name__ == '__main__':
    import sys

    try:
        replay(sys.argv[1])
    except Failure as exc:
        raise SystemExit(f'{exc.code}: {exc}') from exc
