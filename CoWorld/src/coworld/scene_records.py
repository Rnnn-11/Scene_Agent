"""Versioned prompt-to-scene handoffs; facts and hypotheses stay distinct."""
from typing import Literal

from pydantic import Field, model_validator

from .contracts import Strict
from .workspace import Failure, contained, filehash, read, write


class SourceSpan(Strict):
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    quote: str = Field(min_length=1)


class IntentItem(Strict):
    id: str
    text: str
    kind: Literal['requirement', 'preference', 'purpose']
    source: SourceSpan


class SceneIntent(Strict):
    prompt: str = Field(min_length=1)
    items: list[IntentItem]
    unresolved: list[str]

    @model_validator(mode='after')
    def spans(self):
        ids = [i.id for i in self.items]
        if len(ids) != len(set(ids)):
            raise ValueError('duplicate intent IDs')
        for item in self.items:
            s = item.source
            if self.prompt[s.start:s.end] != s.quote:
                raise ValueError('intent source does not match prompt')
        return self


class Region(Strict):
    id: str
    zone: str
    center: list[float] = Field(min_length=3, max_length=3)
    extents: list[float] = Field(min_length=3, max_length=3)
    editable_paths: list[str]
    neighbors: list[str]
    shared_resources: list[str]

    @model_validator(mode='after')
    def bounds(self):
        if any(x <= 0 for x in self.extents):
            raise ValueError('region extents must be positive')
        for path in self.editable_paths:
            if not path.startswith('src/') or '..' in path.split('/'):
                raise ValueError('edits must be workspace src paths')
        return self


class Acceptance(Strict):
    id: str
    text: str
    intent_ids: list[str]
    method: Literal['probe', 'visual', 'temporal', 'native_reopen']
    hard: bool
    phase: Literal['blockout', 'delivery', 'both'] = 'both'


class ScenePlan(Strict):
    intent_sha256: str
    regions: list[Region] = Field(min_length=1)
    spatial_relations: list[str]
    capabilities: list[str]
    edit_granularity: str
    assumptions: list[str]
    acceptance: list[Acceptance] = Field(min_length=1)

    @model_validator(mode='after')
    def unique(self):
        for ids in ([r.id for r in self.regions], [a.id for a in self.acceptance]):
            if len(ids) != len(set(ids)):
                raise ValueError('duplicate IDs')
        ids = {r.id for r in self.regions}
        if any(n not in ids for r in self.regions for n in r.neighbors):
            raise ValueError('unknown neighbor')
        return self


class Artifact(Strict):
    path: str
    sha256: str = Field(pattern='^[a-f0-9]{64}$')


class LayoutProposal(Strict):
    source: Literal['program', 'image', 'world_model']
    status: Literal['succeeded', 'failed', 'unavailable', 'unverified']
    artifacts: list[Artifact]
    intended_uses: list[str]
    unverified_relations: list[str]
    source_snapshot: str | None
    metadata: dict = Field(default_factory=dict)


class Finding(Strict):
    id: str
    status: Literal['pass', 'fail', 'unverified']
    evidence: list[Artifact]
    reason: str


class BlockoutReview(Strict):
    candidate_revision: str
    findings: list[Finding]
    stable: bool
    retained_candidates: list[str]
    local_trial_questions: list[str]


class RegionTask(Strict):
    plan_sha256: str
    accepted_blockout_revision: str
    target_regions: list[str]
    allowed_operations: list[str]
    protected_relations: list[str]
    completion: list[str]


class SceneCandidate(Strict):
    revision: str
    parent_revision: str | None
    task_sha256: str | None
    scope_proposals: list[str]
    status: Literal['staged', 'rejected', 'eligible', 'published']


class SceneValidationReport(Strict):
    revision: str
    findings: list[Finding]
    tradeoffs: list[str]
    selection_reason: str


class RunState(Strict):
    prompt_sha256: str
    config_sha256: str
    status: Literal['prepared', 'running', 'blocked', 'delivered']
    stage: str
    completed: list[str]
    candidates: list[str]
    verified_revision: str | None
    error: str | None


class DeliveryManifest(Strict):
    revision: str
    backend: Literal['threejs', 'blender']
    artifacts: list[Artifact]
    reopen_report: Artifact
    validation_report: Artifact
    capabilities: list[str]
    unverified: list[str]


RECORDS = {c.__name__: c for c in (SceneIntent, ScenePlan, LayoutProposal,
    BlockoutReview, RegionTask, SceneCandidate, SceneValidationReport, RunState,
    DeliveryManifest)}


def artifact(root, path):
    path = path.resolve()
    ref = str(path.relative_to(root.resolve()))
    contained(root, ref)
    return Artifact(path=ref, sha256=filehash(path))


def verify_artifact(root, ref):
    ref = Artifact.model_validate(ref) if isinstance(ref, dict) else ref
    path = contained(root, ref.path)
    if not path.is_file() or filehash(path) != ref.sha256:
        raise Failure('corrupt_artifact', ref.path)
    return path


def handoff(root, name, record, inputs=()):
    """Append an immutable typed handoff after all outputs are durable."""
    payload = {'type': type(record).__name__, 'record': record.model_dump(),
               'inputs': [x.model_dump() for x in inputs]}
    path = root / 'handoffs' / (name + '.json')
    if path.exists() and read(path) != payload:
        raise Failure('immutable_handoff', str(path))
    write(path, payload)
    return artifact(root, path)


def verify_handoffs(root):
    for path in sorted((root / 'handoffs').glob('*.json')):
        data = read(path)
        RECORDS[data['type']].model_validate(data['record'])
        def verify_refs(value):
            if isinstance(value, dict):
                if 'path' in value and 'sha256' in value:
                    verify_artifact(root, value)
                else:
                    for child in value.values():
                        verify_refs(child)
            elif isinstance(value, list):
                for child in value:
                    verify_refs(child)

        verify_refs(data)
