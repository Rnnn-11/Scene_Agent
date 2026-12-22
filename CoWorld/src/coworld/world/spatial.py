"""Typed spatial relations that govern legal geometric contact, immersion, crossing and clearance."""
import re
from typing import Literal

from pydantic import Field, model_validator

from ..contracts import Strict

RelationKind = Literal[
    'supported_by',
    'attached_to',
    'embedded_in',
    'contained_in',
    'crosses',
    'floats_on',
    'adjacent_to',
    'passes_through',
    'clearance_from',
]

CROSS_REGION_RELATIONS = frozenset({'crosses', 'adjacent_to', 'attached_to', 'floats_on', 'passes_through'})
MEDIA_TARGETS = frozenset({'terrain', 'ground', 'water'})


class SpatialRelation(Strict):
    """Explicit topological and physical relationship between two scene elements or a medium."""
    id: str = Field(default='', max_length=64)
    subject: str = Field(min_length=1, max_length=64)
    relation: RelationKind
    target: str = Field(min_length=1, max_length=64)
    allowed_immersion_m: list[float] | None = Field(default=None, min_length=2, max_length=2)
    min_clearance_m: float | None = Field(default=None, ge=0.0)
    allowed_regions: list[str] = Field(default_factory=list)
    tolerance_m: float = Field(default=0.1, ge=0.0)
    boundary_contract: bool = False
    note: str = ''

    @model_validator(mode='after')
    def check_relation_params(self):
        if self.subject == self.target:
            raise ValueError('spatial relation subject and target must differ')
        if self.allowed_immersion_m is not None:
            lo, hi = self.allowed_immersion_m
            if lo < 0 or hi < lo:
                raise ValueError('allowed_immersion_m must satisfy 0 <= min <= max')
        if self.relation == 'clearance_from' and self.min_clearance_m is None:
            self.min_clearance_m = 0.25
        if self.relation == 'floats_on' and self.allowed_immersion_m is None:
            self.allowed_immersion_m = [0.05, 0.5]
        if self.relation == 'embedded_in' and self.allowed_immersion_m is None:
            self.allowed_immersion_m = [0.0, 1.5]
        if not self.id:
            self.id = f'{self.subject}__{self.relation}__{self.target}'[:64]
        return self


def camera_for_reference(cameras, subject):
    """Only bind an explicit, unambiguous track identifier."""
    matches = [track for track in cameras
               if subject in (track.get('id'), track.get('name'), track.get('camera_id'))]
    return matches[0] if len(matches) == 1 else None


def valid_subject(rel, nodes, regions, cameras):
    if rel.subject in nodes:
        return True
    if rel.subject in regions:
        return rel.relation == 'contained_in' and rel.target in regions
    return (rel.relation == 'clearance_from' and rel.target in nodes
            and nodes[rel.target].authoring_mode != 'group'
            and camera_for_reference(cameras, rel.subject) is not None)


def attachment_regions(ir) -> dict[str, set[str]]:
    """Only the subject may extend into the explicitly authorized host region."""
    leaves = {n.id: n.region for n in ir.nodes if n.authoring_mode != 'group'}
    result: dict[str, set[str]] = {}
    for rel in ir.spatial_relations:
        if rel.relation != 'attached_to' or not rel.boundary_contract:
            continue
        owner, host = leaves.get(rel.subject), leaves.get(rel.target)
        if owner and host and owner != host and {owner, host} <= set(rel.allowed_regions):
            result.setdefault(rel.subject, set()).add(host)
    return result


def boundary_region_pairs(ir) -> list[dict]:
    """Return explicitly declared cross-region pairs eligible for Stage 5.5 joint boundary coordination."""
    by_id = {n.id: n for n in ir.nodes}
    known_regions = {n.region for n in ir.nodes}
    pairs: dict[tuple[str, str], list[str]] = {}
    for rel in ir.spatial_relations:
        if not (rel.boundary_contract or rel.relation in CROSS_REGION_RELATIONS):
            continue
        regions: set[str] = set()
        if rel.subject in by_id:
            regions.add(by_id[rel.subject].region)
        if rel.target in by_id:
            regions.add(by_id[rel.target].region)
        elif rel.target in known_regions:
            regions.add(rel.target)
        regions.update(rel.allowed_regions)
        if rel.subject in by_id:
            owner = by_id[rel.subject].region
        elif rel.relation == 'contained_in':
            owner = rel.subject
        else:
            continue  # Camera tracks have no owning region.
        for other in regions - {owner}:
            pair = tuple(sorted((owner,other)))
            pairs.setdefault(pair,[]).append(rel.id)
    return [
        {'regions': [a, b], 'relation_ids': sorted(set(rel_ids))}
        for (a, b), rel_ids in sorted(pairs.items())
    ]


def passage_role(role: str) -> bool:
    """Classify voids for both gates. Transit still requires a directed passes_through pair."""
    words = re.findall(r'[a-z]+', role.lower())
    tokens = set(words)
    if tokens & {
        'no', 'not', 'blocked', 'forbidden', 'prohibited', 'exclusion', 'reserved',
        'protected', 'keepout', 'closed', 'nonnavigable', 'unnavigable',
    } or re.search(r'\b(?:keep out|non navigable)\b', ' '.join(words)):
        return False
    return bool(tokens & {
        'portal', 'passage', 'opening', 'channel', 'passageway', 'tunnel', 'underpass',
        'corridor', 'navigation', 'navigable', 'through', 'transit', 'aperture',
    })
