"""Constrained, serial regional design and batched building / environment decisions."""
from typing import Annotated, Literal

from pydantic import Field

from ..contracts import Strict
from ..workspace import Failure, write
from .atlas import LayerPart
from .graph import Part, World
from .massing import conflicts, planned_cameras, save_whitebox
from .media import references


Color = Annotated[str, Field(pattern=r'^#[a-fA-F0-9]{6}$')]


class Placement(Strict):
    id: str
    x: float
    z: float
    yaw: float = Field(ge=-360, le=360)


class District(Strict):
    placements: list[Placement]
    additions: list[LayerPart] = Field(max_length=16)
    rationale: str = Field(min_length=1)


class House(Strict):
    id: str
    trim: Color
    roof: Color
    accent: Color
    detail: Literal['shutters', 'planters', 'plain']
    checks: list[str] = Field(min_length=1)


class Row(Strict):
    houses: list[House] = Field(min_length=1, max_length=12)


class Atmosphere(Strict):
    sky: Color
    ground: Color
    key: Color
    fill_strength: float = Field(ge=0, le=4)
    key_strength: float = Field(gt=0, le=8)
    azimuth_deg: float = Field(ge=-360, le=360)
    elevation_deg: float = Field(ge=1, le=90)
    terrain_and_horizon: str = Field(min_length=1)
    checks: list[str] = Field(min_length=1)


def apply_district(world, plan, region, design, accepted, cameras=()):
    edits = {p.id: p for p in design.placements}
    allowed = {n.id for n in world.nodes if n.region == region and n.kind != 'group'}
    if len(edits) != len(design.placements) or not edits.keys() <= allowed:
        raise Failure('invalid_district', 'unknown, duplicate or foreign placement')
    nodes = []
    for node in world.nodes:
        if pos := edits.get(node.id):
            node = node.model_copy(update={'base': [pos.x, node.base[1], pos.z], 'yaw': pos.yaw})
        nodes.append(node)
    for part in design.additions:
        if part.region != region or part.kind in ('custom', 'motion'):
            raise Failure('invalid_district', 'add only local SDK parts or logical groups')
        nodes.append(Part.model_validate(part.model_dump(exclude={'layer'})))
    if len(nodes) > 512:
        raise Failure('invalid_district', 'world capacity exceeded')
    revised = World(style=world.style, nodes=nodes)
    revised.order(plan)
    errors = conflicts(revised, plan, accepted | {region}, cameras=cameras)
    if errors:
        raise Failure('invalid_district', str(errors[:12]))
    return revised


def check_row(nodes, row):
    if sorted(n.id for n in nodes) != sorted(h.id for h in row.houses):
        raise Failure('invalid_row', 'return exactly one design per assigned house')
    if any(not check.strip() for h in row.houses for check in h.checks):
        raise Failure('invalid_row', 'empty building check')
    return {h.id: h.model_dump() for h in row.houses}


def design_world(run, plan, case, world, layers, images, call):
    world.order(plan)
    accepted = set()
    base = run / 'world'
    cameras = planned_cameras(run)
    common = dict(style=world.style, prompt=case['prompt'], requirements=case['must_have'],
                  relations=plan.spatial_relations)
    decisions = []
    for i, region in enumerate(plan.regions):
        local, labels = references(run, images, region.id)
        context = dict(**common, region=region.model_dump(), reference_roles=labels,
                       assigned=[n.model_dump() for n in world.nodes if n.region == region.id],
                       fixed_buildings=[n.model_dump() for n in world.nodes
                                        if n.region in accepted and n.kind == 'building'],
                       layers={n.id: layers[n.id] for n in world.nodes if n.region == region.id},
                       planned_cameras=cameras,
                       conflicts=conflicts(world, plan, accepted | {region.id}, cameras=cameras)[:12])
        name = f'district-{i:03}'
        draft, world = call(name, 'world_district', context, local, District,
                            validate=lambda d: apply_district(world, plan, region.id, d, accepted, cameras=cameras))
        layers.update({n.id: n.layer for n in draft.additions})
        decisions.append(dict(region=region.id, task=name, design=draft.model_dump()))
        accepted.add(region.id)

    files = save_whitebox(run, world, plan, cameras=cameras)
    all_images, labels = references(run, images)
    context = dict(**common, reference_roles=labels, regions=[r.model_dump() for r in plan.regions],
                   occupants=[dict(id=n.id, region=n.region, kind=n.kind, brief=n.brief)
                              for n in world.nodes if n.kind != 'group'])
    climate = call('environment', 'world_environment', context, all_images, Atmosphere)
    houses = {}
    for i, region in enumerate(plan.regions):
        local, labels = references(run, images, region.id)
        row = [n for n in world.nodes if n.region == region.id and n.kind == 'building']
        for start in range(0, len(row), 12):
            batch = row[start:start+12]
            context = dict(**common, reference_roles=labels, lighting=climate.model_dump(),
                           buildings=[dict(**n.model_dump(), layer=layers[n.id]) for n in batch],
                           neighbors=[dict(id=n.id, base=n.base, size=n.size, color=n.color)
                                      for n in row if n not in batch])
            _, designs = call(f'buildings-{i:03}-{start:03}', 'world_buildings', context, local, Row,
                              validate=lambda d: check_row(batch, d))
            houses.update(designs)
    path = base / 'specialists.json'
    result = dict(districts=decisions, environment=climate.model_dump(), buildings=houses)
    write(path, result)
    return world, result, [path, *files]
