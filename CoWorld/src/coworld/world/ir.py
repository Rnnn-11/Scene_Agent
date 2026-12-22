"""Engine-agnostic hierarchical World IR, prototype registry, terrain profile and backend routing."""
import math
import re
from typing import Annotated, Literal

from pydantic import Field, model_validator

from ..contracts import Strict
from ..workspace import Failure, canonical, digest
from .prototype import InstanceVariation, PrototypeFamily, diagnose_repetition as diagnose_repetition
from .spatial import MEDIA_TARGETS, SpatialRelation, valid_subject, boundary_region_pairs as boundary_region_pairs
from .style import StyleBible

MAX_DEPTH = 3
HexColor = Annotated[str, Field(pattern=r'^#[0-9a-fA-F]{6}$')]


class TerrainProfile(Strict):
    """Deterministic scene-wide ground elevation model shared across planning, whitebox and authoring."""
    kind: Literal['flat', 'slope', 'terrace', 'valley', 'zone_levels'] = 'flat'
    base_y: float = 0.0
    slope_x: float = 0.0
    slope_z: float = 0.0
    step_height: float = 0.0
    step_run: float = Field(default=1.0, gt=0.0)
    step_axis: Literal['x', 'z'] = 'z'
    valley_axis: Literal['x', 'z'] = 'x'
    valley_half_width: float = Field(default=4.0, gt=0.0)
    valley_depth: float = 0.0
    valley_bank_slope: float = Field(default=0.2, ge=0.0)
    zone_levels: dict[str, float] = Field(default_factory=dict)

    def elevation(self, x: float, z: float, region: str | None = None) -> float:
        if region is not None and region in self.zone_levels:
            return float(self.zone_levels[region])
        if self.kind == 'flat' or self.kind == 'zone_levels':
            return float(self.base_y)
        if self.kind == 'slope':
            return float(self.base_y + self.slope_x * x + self.slope_z * z)
        if self.kind == 'terrace':
            coord = x if self.step_axis == 'x' else z
            return float(self.base_y + math.floor(coord / self.step_run) * self.step_height)
        if self.kind == 'valley':
            coord = abs(x if self.valley_axis == 'x' else z)
            if coord <= self.valley_half_width:
                return float(self.base_y - self.valley_depth)
            rise = min(self.valley_depth, (coord - self.valley_half_width) * self.valley_bank_slope)
            return float(self.base_y - self.valley_depth + rise)
        return float(self.base_y)


class Volume(Strict):
    """Oriented 3D bounding proxy: solid occupancy or void/clearance reservation."""
    id: str = Field(pattern=r'^[a-z][a-z0-9_/-]{0,63}$')
    kind: Literal['solid', 'void']
    role: str = Field(default='structure', min_length=1)
    base: list[float] = Field(min_length=3, max_length=3)
    size: list[float] = Field(min_length=3, max_length=3)
    yaw: float = Field(default=0.0, ge=-360, le=360)
    grounded: bool = True

    @model_validator(mode='after')
    def positive_size(self):
        if min(self.size) <= 0:
            raise ValueError('volume dimensions must be positive')
        return self


class ParametricStyle(Strict):
    """General multi-style parametric attributes across architectural, interior and landscape archetypes."""
    archetype: Literal[
        'pitched_building', 'flat_building', 'hip_building', 'pavilion',
        'wall_segment', 'furniture_set', 'lamp_fixture', 'tree_foliage',
        'surface_patch', 'prop_solid',
    ] = 'pitched_building'
    material_family: Literal[
        'masonry', 'plaster', 'timber', 'stone', 'glass_curtain',
        'metal', 'fabric', 'foliage',
    ] = 'masonry'
    facade_detail: Literal[
        'plain', 'shutters', 'planters', 'balconies', 'mullions',
        'colonnade', 'awning', 'paneling',
    ] = 'plain'
    primary_color: HexColor = '#b89f87'
    trim_color: HexColor = '#e6dfd3'
    accent_color: HexColor = '#4a5c68'


class Prototype(Strict):
    """Reusable asset archetype shared by one or more spatial instances.

    Native Blender Python source files live in the backend workspace;
    the IR tracks semantics, constraints, interface contract, source reference and sha256.
    """
    id: str = Field(pattern=r'^[a-z][a-z0-9_]{0,47}$')
    family_id: str | None = Field(default=None, pattern=r'^[a-z][a-z0-9_]{0,47}$')
    authoring_mode: Literal['parametric', 'hero_code', 'motion_code']
    category: str = Field(min_length=1)
    brief: str = Field(min_length=1)
    checks: list[str] = Field(min_length=1)
    parametric: ParametricStyle | None = None
    priority: int = Field(default=50, ge=0, le=100)
    needs_visual_guide: bool = False
    interface_spec: dict = Field(default_factory=dict)
    source_ref: str | None = None
    source_sha256: str | None = None

    @model_validator(mode='after')
    def check_contract(self):
        if any(not c.strip() for c in self.checks):
            raise ValueError('explicit non-empty checks required')
        if self.authoring_mode == 'parametric' and self.parametric is None:
            self.parametric = ParametricStyle()
        if self.authoring_mode in ('hero_code', 'motion_code'):
            self.needs_visual_guide = True
        return self


class RecursiveNode(Strict):
    """One node in an adaptive L0-L3 world hierarchy."""
    id: str = Field(pattern=r'^[a-z][a-z0-9_]{0,47}$')
    parent: str = Field(min_length=1)
    region: str = Field(min_length=1)
    depth: int = Field(ge=1, le=MAX_DEPTH)
    layer: Literal['core', 'secondary', 'boundary', 'background']
    accessible: bool
    interior: bool = False
    authoring_mode: Literal['group', 'parametric', 'hero_code', 'motion_code']
    prototype_id: str | None = None
    base: list[float] = Field(min_length=3, max_length=3)
    size: list[float] = Field(min_length=3, max_length=3)
    yaw: float = Field(default=0.0, ge=-360, le=360)
    scale: list[float] = Field(default_factory=lambda: [1.0, 1.0, 1.0], min_length=3, max_length=3)
    support_y: float | None = None
    support: str | None = None
    grounded: bool = True
    material_variant: str | None = None
    editable: bool = True
    variation: InstanceVariation | None = None
    volumes: list[Volume] = Field(default_factory=list)
    needs_subdivision: bool = False
    brief: str = Field(min_length=1)
    checks: list[str] = Field(min_length=1)

    @model_validator(mode='after')
    def validate_node(self):
        if min(self.size) <= 0 or min(self.scale) <= 0:
            raise ValueError('size and scale must be positive')
        if any(not c.strip() for c in self.checks):
            raise ValueError('non-empty checks required')
        if self.accessible and self.layer == 'background':
            raise ValueError('accessible objects cannot be marked background')
        if self.authoring_mode == 'group':
            if self.prototype_id is not None:
                raise ValueError('group nodes cannot bind a prototype_id')
        else:
            if not self.prototype_id:
                raise ValueError('leaf nodes require a prototype_id')
            if self.needs_subdivision:
                raise ValueError('only group nodes can request subdivision')
        if self.needs_subdivision and self.depth >= MAX_DEPTH:
            raise ValueError(f'cannot subdivide beyond max_depth={MAX_DEPTH}')
        return self

    def effective_size(self):
        size = [a*b for a,b in zip(self.size, self.scale)]
        if self.variation:
            size[0] *= self.variation.width_scale
            size[1] *= self.variation.height_scale
        return size

    def effective_volumes(self) -> list[Volume]:
        """Return explicit solid/void volumes, or a single default solid matching base/size/yaw for leaves."""
        if self.volumes:
            return list(self.volumes)
        if self.authoring_mode == 'group':
            return []
        scaled = self.effective_size()
        return [Volume(
            id=f'{self.id}/solid',
            kind='solid',
            role='structure',
            base=list(self.base),
            size=scaled,
            yaw=self.yaw,
            grounded=self.grounded,
        )]


class WorldIR(Strict):
    """Complete scene IR for native Blender."""
    style: str = Field(min_length=1)
    interior: bool = False
    coordinate_system: dict = Field(
        default_factory=lambda: {'up': '+Y', 'units': 'meters', 'handedness': 'right'}
    )
    terrain: TerrainProfile = Field(default_factory=TerrainProfile)
    environment: dict = Field(default_factory=dict)
    style_bible: StyleBible | None = None
    prototype_families: list[PrototypeFamily] = Field(default_factory=list)
    prototypes: list[Prototype] = Field(default_factory=list)
    nodes: list[RecursiveNode] = Field(min_length=1, max_length=512)
    materials: dict[str, dict] = Field(default_factory=dict)
    spatial_relations: list[SpatialRelation] = Field(default_factory=list)
    motion_graph: list[dict] = Field(default_factory=list)
    camera_graph: list[dict] = Field(default_factory=list)
    acceptance_criteria: list[dict] = Field(default_factory=list)
    provenance: dict = Field(default_factory=dict)

    def prototype_map(self) -> dict[str, Prototype]:
        by_id = {}
        for proto in self.prototypes:
            if proto.id in by_id:
                raise Failure('invalid_ir', f'duplicate prototype id: {proto.id}')
            by_id[proto.id] = proto
        return by_id

    def validate_tree(self, plan, *, allow_pending_groups: bool = False) -> list[RecursiveNode]:
        """Validate parent-child depth, region ownership, prototype bindings and return bottom-up order."""
        regions = {r.id: r for r in plan.regions}
        protos = self.prototype_map()
        by_id = {}
        for node in self.nodes:
            if node.id in by_id or node.id in regions:
                raise Failure('invalid_ir', f'ambiguous node id: {node.id}')
            if node.region not in regions:
                raise Failure('invalid_ir', f'unknown region {node.region} on {node.id}')
            by_id[node.id] = node
        for region in regions:
            if not re.fullmatch(r'[a-zA-Z0-9_-]+', region):
                raise Failure('invalid_ir', 'unsafe region identifier')
        for proto in protos:
            if proto in ('parametric_kit', '__init__'):
                raise Failure('invalid_ir', 'reserved prototype id')
        if not allow_pending_groups:
            for node in self.nodes:
                if node.authoring_mode != 'group' and not any(v.kind=='solid' for v in node.effective_volumes()):
                    raise Failure('invalid_ir', 'leaf requires a solid')
                if node.support and node.support not in by_id and node.support not in MEDIA_TARGETS:
                    raise Failure('invalid_ir','unknown support')
        seen = set()
        for motion, tracks in ((True,self.motion_graph),(False,self.camera_graph)):
            for track in tracks:
                points = track.get('points')
                if not isinstance(points,list) or len(points)<(2 if motion else 1):
                    raise Failure('invalid_ir','invalid trajectory length')
                for pt in points + ([] if motion else [track.get('target')]):
                    if not isinstance(pt,list) or len(pt)!=3 or not all(
                            type(v) in (float,int) and math.isfinite(v) for v in pt):
                        raise Failure('invalid_ir','invalid trajectory point')
                frames = track.get('frames',[1+24*i for i in range(len(points))])
                if not isinstance(frames,list) or len(frames)!=len(points) or any(
                        type(f)!=int or f<1 or f>100000 for f in frames) or frames!=sorted(set(frames)):
                    raise Failure('invalid_ir','invalid trajectory frames')
                if motion:
                    nid=track.get('node_id')
                    if not isinstance(nid,str) or nid in seen or len(set(map(tuple,points)))<2:
                        raise Failure('invalid_ir','invalid motion binding or stationary path')
                    if not allow_pending_groups and (nid not in by_id or by_id[nid].authoring_mode=='group'
                            or math.dist(points[0],by_id[nid].base)>.001):
                        raise Failure('invalid_ir','track must start at a leaf base')
                    seen.add(nid)
                else:
                    fov=track.get('fov',50)
                    if type(fov) not in (int,float) or not 10<fov<140 or track['target'] in points:
                        raise Failure('invalid_ir','invalid camera pose')
        children = {n.id: set() for n in self.nodes}
        for node in self.nodes:
            if node.parent == node.region:
                if node.depth != 1:
                    raise Failure('invalid_ir', f'region-root node {node.id} must have depth=1')
            else:
                parent = by_id.get(node.parent)
                if parent is None or parent.region != node.region or parent.authoring_mode != 'group':
                    raise Failure('invalid_ir', f'invalid parent {node.parent} for {node.id}')
                if node.depth != parent.depth + 1:
                    raise Failure('invalid_ir', f'depth mismatch on {node.id}: expected {parent.depth + 1}')
                children[parent.id].add(node.id)
            if node.authoring_mode != 'group':
                proto = protos.get(node.prototype_id)
                if proto is None:
                    raise Failure('invalid_ir', f'unknown prototype {node.prototype_id} on {node.id}')
                if proto.authoring_mode != node.authoring_mode:
                    raise Failure('invalid_ir', f'authoring_mode mismatch between {node.id} and {proto.id}')
        for node in self.nodes:
            if node.authoring_mode == 'group' and not children[node.id]:
                if not (allow_pending_groups and node.needs_subdivision):
                    raise Failure('invalid_ir', f'empty group node: {node.id}')
        family_ids = set()
        for fam in self.prototype_families:
            if fam.id in family_ids:
                raise Failure('invalid_ir', f'duplicate prototype family id: {fam.id}')
            family_ids.add(fam.id)
            for pid in fam.prototype_ids:
                if pid not in protos:
                    raise Failure('invalid_ir', f'family {fam.id} references unknown prototype {pid}')
        for rel in self.spatial_relations:
            if not valid_subject(rel, by_id, regions, self.camera_graph):
                raise Failure('invalid_ir', f'spatial relation {rel.id} references unknown subject {rel.subject}')
            if rel.target not in by_id and rel.target not in regions and rel.target not in MEDIA_TARGETS:
                raise Failure('invalid_ir', f'spatial relation {rel.id} references unknown target {rel.target}')
            for reg in rel.allowed_regions:
                if reg not in regions:
                    raise Failure('invalid_ir', f'spatial relation {rel.id} references unknown region {reg}')
        pending = dict(by_id)
        ordered = []
        while pending:
            ready = sorted(k for k in pending if not (children[k] & pending.keys()))
            if not ready:
                raise Failure('invalid_ir', 'cyclic parent ownership in WorldIR')
            ordered.extend(pending.pop(k) for k in ready)
        return ordered

    def enforce_hero_quota(self, max_heroes: int | None) -> tuple['WorldIR', list[str]]:
        """Optional hero_code cap; None disables capping and motion_code prototypes are never demoted."""
        if max_heroes is None:
            return self, []
        if max_heroes < 0:
            raise Failure('invalid_budget', 'max_heroes must be non-negative')
        motion = [p for p in self.prototypes if p.authoring_mode == 'motion_code']
        heroes = [p for p in self.prototypes if p.authoring_mode == 'hero_code']
        allowed_heroes = max(0, max_heroes - len(motion))
        if len(heroes) <= allowed_heroes:
            return self, []
        # Motion prototypes are strictly protected; only lowest-priority hero_code prototypes may be demoted.
        ranked = sorted(heroes, key=lambda p: (-p.priority, p.id))
        keep_ids = {p.id for p in motion} | {p.id for p in ranked[:allowed_heroes]}
        demoted = sorted(p.id for p in heroes if p.id not in keep_ids)
        new_protos = []
        for proto in self.prototypes:
            if proto.id in demoted:
                new_protos.append(proto.model_copy(update={
                    'authoring_mode': 'parametric',
                    'parametric': proto.parametric or ParametricStyle(),
                    'needs_visual_guide': False,
                }))
            else:
                new_protos.append(proto)
        new_nodes = []
        for node in self.nodes:
            if node.prototype_id in demoted:
                new_nodes.append(node.model_copy(update={'authoring_mode': 'parametric'}))
            else:
                new_nodes.append(node)
        return self.model_copy(update={'prototypes': new_protos, 'nodes': new_nodes}), demoted

    def fingerprint(self) -> str:
        return digest(canonical(self.model_dump()))


class BackendChoice(Strict):
    backend: Literal['blender']
    source: Literal['protocol', 'explicit', 'intent_route']
    rationale: str = Field(min_length=1)
    matched_cues: list[str] = Field(default_factory=list)


def choose_backend(prompt: str, intent=None, *, explicit=None, protocol_language=None) -> BackendChoice:
    """Keep legacy protocols distinct from native Blender runs."""
    if explicit not in (None, 'blender', 'auto') or protocol_language not in (None, 'scene_blender', 'blender_python'):
        raise Failure('incompatible_backend', 'V5 requires a native Blender protocol')
    return BackendChoice(backend='blender', source='protocol' if protocol_language else
                         'explicit' if explicit == 'blender' else 'intent_route',
                         rationale='V5 publishes editable native Blender scenes.')
