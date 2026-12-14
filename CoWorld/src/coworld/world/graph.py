"""Stable world-space tasks below the native zone contract."""
from typing import Literal
from pydantic import Field, model_validator

from ..contracts import Strict
from ..workspace import Failure, canonical, digest


class Part(Strict):
    id: str = Field(pattern=r'^[a-z][a-z0-9_]{0,47}$')
    parent: str
    region: str
    kind: Literal['group', 'building', 'tree', 'path', 'prop', 'custom', 'motion']
    # Origin at the base, in world metres. A group is a logical partition.
    base: list[float] = Field(min_length=3, max_length=3)
    size: list[float] = Field(min_length=3, max_length=3)
    yaw: float = Field(ge=-360, le=360)
    variant: int = Field(ge=0, le=99999)
    color: str = Field(pattern=r'^#[0-9a-fA-F]{6}$')
    accessible: bool
    brief: str = Field(min_length=1)
    checks: list[str] = Field(min_length=1)

    @property
    def path(self):
        return f'src/assets/cw3_{self.id}.js'

    @property
    def oid(self):
        return 'cw3/' + self.id

    @model_validator(mode='after')
    def dimensions(self):
        if min(self.size) <= 0 or any(not c.strip() for c in self.checks):
            raise ValueError('positive dimensions and explicit checks required')
        return self


class World(Strict):
    style: str = Field(min_length=1)
    nodes: list[Part] = Field(min_length=1, max_length=512)

    def order(self, plan):
        """Children are built before their parent. Roots bind to existing regions."""
        regions = {r.id: r for r in plan.regions}
        pending = {n.id: n for n in self.nodes}
        reserved = {p for r in plan.regions for p in r.editable_paths + r.shared_resources}
        if len(pending) != len(self.nodes) or set(pending) & set(regions):
            raise Failure('invalid_graph', 'ambiguous node ID')
        if {n.region for n in self.nodes} != set(regions):
            raise Failure('invalid_graph', 'every region needs assigned work')
        children = {n.id: set() for n in self.nodes}
        for n in self.nodes:
            if n.path in reserved or n.id in ('assembly', 'sdk'):
                raise Failure('invalid_graph', 'reserved module ' + n.id)
            if n.parent != n.region:
                parent = pending.get(n.parent)
                if not parent or parent.region != n.region or parent.kind != 'group':
                    raise Failure('invalid_graph', 'invalid task parent ' + n.id)
                children[n.parent].add(n.id)
            r = regions[n.region]
            if any(abs(n.base[i] - r.center[i]) > r.extents[i] / 2 + .001 for i in (0, 2)):
                raise Failure('invalid_graph', 'origin outside region ' + n.id)
        if any(n.kind == 'group' and not children[n.id] for n in self.nodes):
            raise Failure('invalid_graph', 'empty group')
        ordered = []
        while pending:
            ready = sorted(k for k in pending if not children[k] & pending.keys())
            if not ready:
                raise Failure('invalid_graph', 'cyclic ownership')
            ordered.extend(pending.pop(k) for k in ready)
        return ordered

    def permissions(self, plan):
        self.order(plan)
        result = plan.model_copy(deep=True)
        for region in result.regions:
            region.editable_paths.extend(n.path for n in self.nodes
                                         if n.kind != 'group' and n.region == region.id)
        return result

    def fingerprint(self):
        return digest(canonical(self.model_dump()))
