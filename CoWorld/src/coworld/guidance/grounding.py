"""G2/G3 grounding validation, 3-state provenance enforcement, and reference-to-3D adoption traceability.

Implements CoWorld V5.3.1 Sections 4.1-4.3 and Wave 2 acceptance:
- G2 (object-level) requires verified correspondence to an existing node in WorldIR.
- G3 (component-level) requires verified correspondence to an existing node AND explicit component.
- Author/model proposals may ONLY submit `unverified_hypothesis` entries; attempts to forge
  `blender_measured` or `approved_constraint` are strictly rejected.
- Stale references (from an older world_revision or invalidated Lookdev hash) are rejected.
- Every adopted reference traces cleanly from request_id -> receipt -> G2/G3 design -> tx_id ->
  actual 3D source diff -> Blender gate re-verification -> retention in committed scene.
"""

from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from ..contracts import Strict
from ..workspace import Failure, write
from ..world.ir import WorldIR
from ..world.snapshot import EvidenceRecord, GroundingScope, ObjectDesign
from .reference_router import ReferenceReceipt


class ProposedDesignDelta(Strict):
    """Raw model/synthesizer proposal BEFORE Harness grounding & provenance verification."""

    design_id: str = Field(min_length=1)
    request_id: str = Field(min_length=1)
    source_world_revision: str = Field(min_length=1)
    source_lookdev_hash: str | None = None
    target_node_id: str = Field(min_length=1)
    scope: GroundingScope
    component: str | None = None
    decision: str = Field(min_length=1)
    proposed_variables: dict[str, Any] = Field(default_factory=dict)
    protected_interfaces: list[str] = Field(default_factory=list)
    next_check: str = Field(min_length=1)
    submitted_evidence: list[dict[str, Any]] = Field(default_factory=list)


class ReferenceAdoptionTrace(Strict):
    """End-to-end audit record proving how one design reference produced a verified 3D edit."""

    trace_id: str = Field(min_length=1)
    request_id: str = Field(min_length=1)
    receipt_dedup_key: str = Field(min_length=1)
    design_id: str = Field(min_length=1)
    target_node_id: str = Field(min_length=1)
    scope: GroundingScope
    component: str | None = None
    world_revision_before: str = Field(min_length=1)
    world_revision_after: str | None = None
    tx_id: str = Field(min_length=1)
    changed_files: list[str] = Field(default_factory=list)
    reverify_gate_passed: bool = False
    retained_in_committed: bool = False
    status: Literal['adopted_and_retained', 'reverted_after_check', 'rejected_grounding'] = 'adopted_and_retained'
    reason: str = ''


def ground_design_proposal(
    proposal: ProposedDesignDelta,
    *,
    ir: WorldIR,
    receipt: ReferenceReceipt,
    current_world_revision: str,
    current_lookdev_hash: str | None = None,
    trusted_measured_refs: dict[str, EvidenceRecord] | None = None,
    approved_constraint_refs: dict[str, EvidenceRecord] | None = None,
) -> ObjectDesign:
    """Validate G2/G3 target correspondence, freshness, and 3-state provenance rules.

    Raises Failure on:
    - stale_reference: proposal or receipt revision/lookdev no longer matches current scene.
    - forged_provenance: author/model tried to sign blender_measured or approved_constraint.
    - invalid_grounding: target_node_id absent in WorldIR, or G3 missing explicit component.
    """
    if not receipt.allowed or receipt.outcome not in ('adopted', 'partially_adopted', 'reused'):
        raise Failure('unadmitted_reference', f'receipt {receipt.request_id} not admitted ({receipt.outcome})')

    if (
        proposal.source_world_revision != current_world_revision
        or receipt.world_revision != current_world_revision
    ):
        raise Failure(
            'stale_reference',
            f'reference revision {proposal.source_world_revision}/{receipt.world_revision} != current {current_world_revision}',
        )

    if (
        current_lookdev_hash is not None
        and proposal.source_lookdev_hash is not None
        and proposal.source_lookdev_hash != current_lookdev_hash
    ):
        raise Failure('stale_reference', 'reference lookdev hash invalidated by newer S4 freeze')

    # G2/G3 correspondence check against real WorldIR leaf nodes.
    leaf_ids = {n.id for n in ir.nodes if n.authoring_mode != 'group'}
    if proposal.target_node_id not in leaf_ids:
        raise Failure(
            'invalid_grounding',
            f'target_node_id {proposal.target_node_id!r} does not exist in current WorldIR',
        )
    if proposal.scope == 'G3' and (not proposal.component or not proposal.component.strip()):
        raise Failure('invalid_grounding', 'G3 component grounding requires explicit non-empty component')

    # Strictly enforce 3-state provenance: models may ONLY author unverified_hypothesis, or cite
    # pre-existing trusted_measured_refs / approved_constraint_refs by ref ID!
    measured_map = trusted_measured_refs or {}
    constraint_map = approved_constraint_refs or {}
    verified_evidence: list[EvidenceRecord] = []

    for item in proposal.submitted_evidence:
        src = item.get('source', 'unverified_hypothesis')
        ref = str(item.get('ref', ''))
        if src == 'blender_measured':
            if ref in measured_map and item.get('signer', 'agent_proposal') != 'agent_proposal':
                verified_evidence.append(measured_map[ref])
            else:
                raise Failure(
                    'forged_provenance',
                    f'author/model cannot mint blender_measured fact ({ref!r}); cite trusted measurement ref only',
                )
        elif src == 'approved_constraint':
            if ref in constraint_map and item.get('signer', 'agent_proposal') != 'agent_proposal':
                verified_evidence.append(constraint_map[ref])
            else:
                raise Failure(
                    'forged_provenance',
                    f'author/model cannot mint approved_constraint ({ref!r}); cite harness constraint ref only',
                )
        elif src == 'unverified_hypothesis':
            verified_evidence.append(
                EvidenceRecord(
                    ref=ref or f'hyp:{proposal.design_id}:{len(verified_evidence)}',
                    source='unverified_hypothesis',
                    scene_type='committed',
                    world_revision=current_world_revision,
                    target_id=proposal.target_node_id,
                    metric=str(item.get('metric', 'design_proposal')),
                    value=item.get('value', proposal.proposed_variables),
                    signer='agent_proposal',
                )
            )
        else:
            raise Failure('forged_provenance', f'unknown evidence source {src!r}')

    if not verified_evidence:
        verified_evidence.append(
            EvidenceRecord(
                ref=f'ref:{receipt.request_id}',
                source='unverified_hypothesis',
                scene_type='committed',
                world_revision=current_world_revision,
                target_id=proposal.target_node_id,
                metric='visual_design_proposal',
                value=proposal.proposed_variables,
                signer='agent_proposal',
            )
        )

    return ObjectDesign(
        target=proposal.target_node_id,
        scope=proposal.scope,
        component=proposal.component if proposal.scope == 'G3' else None,
        decision=proposal.decision,
        evidence=verified_evidence,
        protected_interfaces=list(proposal.protected_interfaces),
        next_check=proposal.next_check,
        source_anchor_id=receipt.request_id,
    )


def record_adoption_trace(
    *,
    run_dir: Path,
    trace: ReferenceAdoptionTrace,
    ledger=None,
) -> Path:
    """Persist reference-to-3D trace both to v531/reference-traces.json and SQLite ledger (if provided)."""
    traces_path = Path(run_dir).resolve() / 'v531/reference-traces.json'
    existing: list[dict] = []
    if traces_path.is_file():
        import json

        data = json.loads(traces_path.read_text(encoding='utf-8'))
        existing = list(data.get('traces', []))
    existing = [t for t in existing if t.get('trace_id') != trace.trace_id]
    existing.append(trace.model_dump())
    write(traces_path, {'count': len(existing), 'traces': existing})
    if ledger is not None and hasattr(ledger, 'record_reference_trace'):
        ledger.record_reference_trace(trace.trace_id, trace.model_dump())
    return traces_path
