"""Lower compact physical link paths to ordinary, fully checked local connections."""

import math
from typing import Annotated

from pydantic import Field, FiniteFloat

from ..contracts import Strict
from ..world.ir import Prototype, RecursiveNode, Volume
from ..world.massing import _to_local, segment_hits_volume
from .local_patch import Connection, PlanPatch


class LinkPath(Strict):
    relation_id: str
    id: str = Field(pattern=r'^[a-z][a-z0-9_]{0,39}$')
    brief: str = Field(min_length=1)
    diameter_m: FiniteFloat = Field(gt=0, le=0.25)
    points: list[Annotated[list[FiniteFloat], Field(min_length=3, max_length=3)]] = Field(
        min_length=2, max_length=16
    )


class PathPatch(PlanPatch):
    model_config = {'title': 'PlanPatch'}
    paths: list[LinkPath] = Field(default_factory=list, max_length=32)


INSTRUCTIONS = (
    'For slender indirect attached_to links prefer paths INSTEAD of connections. '
    'Supply one path per relation, a fresh lowercase id, brief with material, diameter_m '
    'and 2-16 world XYZ centerline points from the subject solid surface to the target '
    'solid surface. Keep endpoints fixed. Route clear of all other solids and voids. '
    'Add waypoints before crossing an obstacle so each segment box clears it. '
    'Host derives separate editable prototypes, bounds and endpoint contacts.'
)


def _surface_distance(point, volume):
    x, y, z = _to_local(point, volume)
    w, h, d = volume.size
    gaps = [abs(x) - w / 2, abs(y - h / 2) - h / 2, abs(z) - d / 2]
    return -max(gaps) if max(gaps) <= 0 else math.hypot(*(max(0, g) for g in gaps))


def _bounds(points, diameter):
    lo = [min(axis) - diameter / 2 for axis in zip(*points)]
    hi = [max(axis) + diameter / 2 for axis in zip(*points)]
    return dict(
        base=[(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2], size=[b - a for a, b in zip(lo, hi)]
    )


def compile_paths(proposal, patch):
    """Endpoint permissions, continuity and all scene gates still run in apply_patch."""
    if not isinstance(patch, PathPatch) or not patch.paths:
        return patch
    scene = proposal.ir
    nodes = {n.id: n for n in scene.nodes}
    links = list(patch.connections)
    for path in patch.paths:
        matches = [r for r in scene.spatial_relations if r.id == path.relation_id]
        if len(matches) != 1 or matches[0].relation != 'attached_to':
            raise ValueError(f'expected one attachment for {path.id}')
        rel = matches[0]
        for k, point in [(rel.subject, path.points[0]), (rel.target, path.points[-1])]:
            if k not in nodes or k in patch.translations:
                raise ValueError(f'path requires stationary node endpoint {k}')
            solids = [v for v in nodes[k].effective_volumes() if v.kind == 'solid']
            if (
                not solids
                or min(_surface_distance(point, v) for v in solids) > path.diameter_m / 2 + 0.001
            ):
                raise ValueError(f'path {path.id} misses {k} surface')
            # attached_to permits contact in the IR. Do not use that exemption
            # to route the centerline through the interior of either endpoint.
            for v in solids:
                inset = min(path.diameter_m / 2 + 0.002, min(v.size) / 4)
                if any(
                    segment_hits_volume(a, b, v, -inset)
                    for a, b in zip(path.points, path.points[1:])
                ):
                    raise ValueError(f'path {path.id} crosses {k} interior')
        volumes = []
        samples = [path.points[0]]
        for a, b in zip(path.points, path.points[1:]):
            length = math.dist(a, b)
            if not math.isfinite(length) or length < 0.001:
                raise ValueError(f'degenerate path segment on {path.id}')
            # Split sloped segments so a single tall box does not occupy empty space below.
            count = min(8, math.ceil(min(length, 2) / 0.25))
            prev = a
            for i in range(1, count + 1):
                end = [u + (v - u) * i / count for u, v in zip(a, b)]
                volumes.append(
                    Volume(
                        id=f'{path.id}/part{len(volumes)}',
                        kind='solid',
                        grounded=False,
                        **_bounds([prev, end], path.diameter_m),
                    )
                )
                samples.append(end)
                prev = end
        checks = [
            'Create mesh rings at every centerline sample so each segment has vertices.',
            'Seat end faces against both endpoints without penetrating their surfaces.',
        ]
        proto = Prototype(
            id=path.id + '_asset',
            authoring_mode='hero_code',
            category='physical link',
            brief=path.brief,
            checks=checks,
            interface_spec=dict(
                world_centerline=samples,
                diameter_m=path.diameter_m,
                endpoints=[rel.subject, rel.target],
            ),
        )
        region = nodes[rel.subject].region
        instance = RecursiveNode(
            id=path.id,
            region=region,
            parent=region,
            depth=1,
            layer='secondary',
            accessible=False,
            grounded=False,
            authoring_mode='hero_code',
            prototype_id=proto.id,
            brief=path.brief,
            checks=checks,
            volumes=volumes,
            **_bounds(path.points, path.diameter_m),
        )
        links.append(Connection(relation_id=rel.id, prototype=proto, instance=instance))
    return PlanPatch(translations=patch.translations, connections=links)
