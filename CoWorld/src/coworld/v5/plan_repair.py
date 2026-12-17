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


def tree_issues(scene):
    from ..world.spatial import MEDIA_TARGETS

    supports = {n.id for n in scene.nodes} | MEDIA_TARGETS
    for n in scene.nodes:
        if n.support and n.support not in supports:
            yield f'Unknown support {n.id} {n.support!r} region {n.region}'
        if n.authoring_mode != 'group' and not any(
            v.kind == 'solid' for v in n.effective_volumes()
        ):
            voids = [(v.id, v.role) for v in n.volumes]
            yield f'Missing solid {n.id} {n.prototype_id} voids {voids}'


def diagnose_tree(scene):
    for issue in tree_issues(scene):
        print(issue)


def align(scene, plan, errors, *, debug=False):
    if not 1 <= len(errors) <= 8:
        return None
    fixed = {n.parent for n in scene.nodes} | {n.support for n in scene.nodes}
    fixed.update(t['node_id'] for t in scene.motion_graph)
    fixed.update(
        n.id for n in scene.nodes if not n.editable or n.authoring_mode in ('group', 'motion_code')
    )
    fixed.update(r.target for r in scene.spatial_relations if r.relation == 'supported_by')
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
        vertical = max(
            0, va.base[1] - vb.base[1] - vb.size[1], vb.base[1] - va.base[1] - va.size[1]
        )
        tolerance = error['tolerance_m']
        if debug:
            print(
                'Attachment',
                a.id,
                b.id,
                'horizontal',
                round(distance, 5),
                'vertical',
                round(vertical, 5),
            )
            for n, v in ((a, va), (b, vb)):
                print(
                    n.id,
                    n.region,
                    n.authoring_mode,
                    'fixed',
                    n.id in fixed,
                    'support',
                    n.support,
                    'box',
                    v.base,
                    v.size,
                    'yaw',
                    v.yaw,
                )
        if (
            not 0 < distance <= 1
            or vertical > tolerance
            or abs(math.hypot(distance, vertical) - error['measured_m']) > 0.0001
        ):
            if debug:
                print('No feasible horizontal alignment within tolerance and movement limit')
            return None
        # Try near contact first, then use the available horizontal clearance.
        slack = math.sqrt(max(0, tolerance**2 - vertical**2))
        failures = {}
        resolved = False
        for gap in dict.fromkeys((min(0.005, slack / 2), slack * 0.99)):
            factor = 1 - gap / distance
            for share in dict.fromkeys((1, 0, 0.5, 0.75, 0.25, *(i / 20 for i in range(1, 20)))):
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
                    resolved = True
                    break
                if debug:
                    for conflict in after:
                        if conflict not in remaining[1:]:
                            key = (conflict['kind'], tuple(conflict.get('ids', [])))
                            failures.setdefault(key, (share, conflict))
                for v, base, _ in saved:
                    v.base = base
            if resolved:
                break
        if not resolved:
            if debug:
                print('Alignment blocked', list(failures.values())[:8] or 'both endpoints fixed')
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
