"""WorldState coarse-grained snapshot, 4-class dependency invalidation, and 3-state provenance.

Implements CoWorld V5.3.1 Sections 1.1-1.3 and 4.1-4.2:
- Four coarse dependency units only: object/prototype, interface, shared_material, environment.
- Explicit observation isolation across committed / candidate / proxy / diagnostic scenes.
- Three evidence provenance tiers (blender_measured, approved_constraint, unverified_hypothesis);
  author/model scripts can never mint blender_measured facts.
- Conservative invalidation: sky/exposure/primary-light changes invalidate renders & previews;
  unauthorized or unknown writes fail closed or escalate to full-scene re-verification.
"""

from typing import Literal

from pydantic import Field, model_validator

from ..contracts import Strict
from ..workspace import Failure, canonical, digest

SceneType = Literal['committed', 'candidate', 'proxy', 'diagnostic']
EvidenceSource = Literal['blender_measured', 'approved_constraint', 'unverified_hypothesis']
VariableLock = Literal['HARD_LOCKED', 'INTERFACE_LOCKED', 'BOUNDED', 'FREE']
GroundingScope = Literal['G2', 'G3']


class EvidenceRecord(Strict):
    """Typed evidence entry with strict provenance separation."""

    ref: str = Field(min_length=1)
    source: EvidenceSource
    scene_type: SceneType = 'committed'
    world_revision: str = Field(min_length=1)
    target_id: str = Field(min_length=1)
    metric: str = Field(min_length=1)
    value: object = None
    unit: str = ''
    signer: Literal['trusted_blender_worker', 'harness_contract', 'agent_proposal'] = 'agent_proposal'

    @model_validator(mode='after')
    def enforce_signer_authority(self):
        if self.source == 'blender_measured' and self.signer != 'trusted_blender_worker':
            raise ValueError('only trusted_blender_worker may sign blender_measured facts')
        if self.source == 'approved_constraint' and self.signer != 'harness_contract':
            raise ValueError('only harness_contract may sign approved_constraint entries')
        return self

    def can_certify_pass(self) -> bool:
        """Only committed trusted measurements may certify pass; diagnostic/hypotheses never can."""
        return self.source == 'blender_measured' and self.scene_type == 'committed'


class VariableLockSpec(Strict):
    """Per-variable lock entry (Section 2.1): lock variables rather than freezing whole assets."""

    name: str = Field(min_length=1)
    owner: str = Field(min_length=1)
    state: VariableLock
    unit: str = 'm'
    bounds: list[float] | None = Field(default=None, min_length=2, max_length=2)
    version: int = Field(default=1, ge=1)

    @model_validator(mode='after')
    def check_bounds(self):
        if self.bounds is not None and self.bounds[0] > self.bounds[1]:
            raise ValueError('variable bounds must satisfy min <= max')
        return self

    def allows_edit(self, actor: str, *, proposed_value: float | None = None, interface_approved: bool = False) -> bool:
        if self.state == 'HARD_LOCKED':
            return False
        if self.state == 'INTERFACE_LOCKED':
            return interface_approved and actor == self.owner
        if self.state == 'BOUNDED':
            if proposed_value is not None and self.bounds is not None:
                return self.bounds[0] <= proposed_value <= self.bounds[1]
            return True
        return True


class ObjectDesign(Strict):
    """Lightweight persistent design note (Section 4.3) supporting G2 object / G3 component scopes."""

    target: str = Field(min_length=1)
    scope: GroundingScope
    component: str | None = None
    decision: str = Field(min_length=1)
    evidence: list[EvidenceRecord] = Field(default_factory=list)
    protected_interfaces: list[str] = Field(default_factory=list)
    next_check: str = Field(min_length=1)
    source_anchor_id: str | None = None

    @model_validator(mode='after')
    def check_scope_component(self):
        if self.scope == 'G3' and not self.component:
            raise ValueError('G3 component-level design requires explicit component name')
        return self


class ObjectUnit(Strict):
    """Coarse dependency unit 1: object or prototype."""

    unit_id: str = Field(min_length=1)
    prototype_id: str | None = None
    source_hash: str = Field(min_length=1)
    instance_ids: list[str] = Field(default_factory=list)
    mesh_signatures: list[str] = Field(default_factory=list)
    bbox_min: list[float] = Field(min_length=3, max_length=3)
    bbox_max: list[float] = Field(min_length=3, max_length=3)
    material_families: list[str] = Field(default_factory=list)
    interfaces: list[str] = Field(default_factory=list)


class InterfaceUnit(Strict):
    """Coarse dependency unit 2: shared spatial/structural interface."""

    interface_id: str = Field(min_length=1)
    owner: str = Field(min_length=1)
    version: int = Field(default=1, ge=1)
    spec_hash: str = Field(min_length=1)
    connected_objects: list[str] = Field(default_factory=list)


class SharedMaterialUnit(Strict):
    """Coarse dependency unit 3: shared material family."""

    family_id: str = Field(min_length=1)
    material_hash: str = Field(min_length=1)
    uv_scale: float = Field(default=1.0, gt=0.0)
    bound_objects: list[str] = Field(default_factory=list)


class EnvironmentUnit(Strict):
    """Coarse dependency unit 4: frozen lookdev/sky/exposure/lighting."""

    lookdev_version: int = Field(default=1, ge=1)
    lookdev_hash: str = Field(min_length=1)
    sky_hash: str = Field(min_length=1)
    exposure: float = 0.0
    view_transform: str = 'Standard'
    frozen: bool = False


class WorldSnapshot(Strict):
    """Single versioned WorldState snapshot indexing the 4 coarse dependency classes."""

    revision: str = Field(min_length=1)
    scene_type: SceneType = 'committed'
    parent_revision: str | None = None
    objects: dict[str, ObjectUnit] = Field(default_factory=dict)
    interfaces: dict[str, InterfaceUnit] = Field(default_factory=dict)
    shared_materials: dict[str, SharedMaterialUnit] = Field(default_factory=dict)
    environment: EnvironmentUnit
    variable_locks: dict[str, VariableLockSpec] = Field(default_factory=dict)
    designs: dict[str, ObjectDesign] = Field(default_factory=dict)
    evidence: list[EvidenceRecord] = Field(default_factory=list)

    def snapshot_hash(self) -> str:
        payload = self.model_dump(exclude={'evidence'})
        return digest(canonical(payload))

    def attach_evidence(self, record: EvidenceRecord) -> 'WorldSnapshot':
        """Attach evidence strictly matching this snapshot's scene_type and revision."""
        if record.scene_type != self.scene_type:
            raise Failure(
                'evidence_isolation_violation',
                f'cannot mix {record.scene_type} evidence into {self.scene_type} snapshot',
            )
        if record.world_revision != self.revision:
            raise Failure(
                'stale_evidence',
                f'evidence revision {record.world_revision} != snapshot revision {self.revision}',
            )
        return self.model_copy(update={'evidence': [*self.evidence, record]})


class InvalidationPlan(Strict):
    """Minimal re-verification and cache invalidation derived from two WorldSnapshots."""

    before_revision: str
    after_revision: str
    changed_objects: list[str] = Field(default_factory=list)
    neighbor_recheck_objects: list[str] = Field(default_factory=list)
    changed_interfaces: list[str] = Field(default_factory=list)
    invalidated_material_previews: list[str] = Field(default_factory=list)
    invalidated_renders: Literal['none', 'local', 'full_scene'] = 'none'
    full_lighting_reverify: bool = False
    unauthorized_writes: list[str] = Field(default_factory=list)
    escalate_full_scene: bool = False
    reasons: list[str] = Field(default_factory=list)


def _bboxes_near(a_min, a_max, b_min, b_max, margin: float = 0.5) -> bool:
    return all(
        min(a_max[i], b_max[i]) - max(a_min[i], b_min[i]) >= -margin
        for i in range(3)
    )


def compute_invalidation(
    before: WorldSnapshot,
    after: WorldSnapshot,
    *,
    allowed_objects: set[str] | None = None,
    allowed_interfaces: set[str] | None = None,
    allowed_materials: set[str] | None = None,
    allow_environment_edit: bool = False,
    neighbor_margin_m: float = 0.5,
) -> InvalidationPlan:
    """Derive minimal affected scope across the 4 coarse dependency units.

    Conservatively escalates to full_scene whenever environment (sky, primary light,
    exposure, view transform) changes or unknown/unauthorized writes are detected.
    """
    reasons: list[str] = []
    unauthorized: list[str] = []

    changed_objs = sorted(
        uid
        for uid in set(before.objects) | set(after.objects)
        if before.objects.get(uid) != after.objects.get(uid)
    )
    if allowed_objects is not None:
        bad_objs = sorted(set(changed_objs) - allowed_objects)
        unauthorized.extend(f'object:{o}' for o in bad_objs)

    changed_ifaces = sorted(
        iid
        for iid in set(before.interfaces) | set(after.interfaces)
        if before.interfaces.get(iid) != after.interfaces.get(iid)
    )
    if allowed_interfaces is not None:
        bad_ifaces = sorted(set(changed_ifaces) - allowed_interfaces)
        unauthorized.extend(f'interface:{i}' for i in bad_ifaces)

    changed_mats = sorted(
        fid
        for fid in set(before.shared_materials) | set(after.shared_materials)
        if before.shared_materials.get(fid) != after.shared_materials.get(fid)
    )
    if allowed_materials is not None:
        bad_mats = sorted(set(changed_mats) - allowed_materials)
        unauthorized.extend(f'material:{m}' for m in bad_mats)

    env_changed = before.environment != after.environment
    if env_changed and not allow_environment_edit:
        unauthorized.append('environment:lookdev')

    # Neighbors: objects whose bbox is near changed objects (before OR after) or share changed interfaces
    neighbors: set[str] = set()
    for uid in changed_objs:
        for snap in (before, after):
            u = snap.objects.get(uid)
            if u is None:
                continue
            for other_id, other in after.objects.items():
                if other_id in changed_objs:
                    continue
                if _bboxes_near(u.bbox_min, u.bbox_max, other.bbox_min, other.bbox_max, neighbor_margin_m):
                    neighbors.add(other_id)
    for iid in changed_ifaces:
        for snap in (before, after):
            iface = snap.interfaces.get(iid)
            if iface:
                neighbors.update(o for o in iface.connected_objects if o not in changed_objs)

    inv_mats = set(changed_mats)
    for uid in changed_objs:
        u = after.objects.get(uid) or before.objects.get(uid)
        if u:
            inv_mats.update(u.material_families)
    if env_changed:
        # Sky, primary light, or exposure change invalidates ALL material previews and full-scene renders.
        inv_mats.update(after.shared_materials.keys())
        reasons.append('environment_or_exposure_changed')

    full_lighting = env_changed
    escalate = bool(env_changed or unauthorized)
    if unauthorized:
        reasons.append('unauthorized_writes_detected')
    if changed_objs:
        reasons.append(f'objects_changed:{len(changed_objs)}')
    if changed_ifaces:
        reasons.append(f'interfaces_changed:{len(changed_ifaces)}')
    if changed_mats:
        reasons.append(f'materials_changed:{len(changed_mats)}')

    if escalate:
        inv_renders: Literal['none', 'local', 'full_scene'] = 'full_scene'
    elif changed_objs or changed_ifaces or changed_mats:
        inv_renders = 'local'
    else:
        inv_renders = 'none'

    return InvalidationPlan(
        before_revision=before.revision,
        after_revision=after.revision,
        changed_objects=changed_objs,
        neighbor_recheck_objects=sorted(neighbors),
        changed_interfaces=changed_ifaces,
        invalidated_material_previews=sorted(inv_mats),
        invalidated_renders=inv_renders,
        full_lighting_reverify=full_lighting,
        unauthorized_writes=sorted(unauthorized),
        escalate_full_scene=escalate,
        reasons=reasons,
    )
