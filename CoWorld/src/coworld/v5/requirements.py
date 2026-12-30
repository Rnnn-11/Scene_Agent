"""Private count diagnostics. Only rendered RGB enters the independent atlas."""

from __future__ import annotations

import math
from collections import defaultdict

from PIL import Image
from pydantic import Field

from ..backends.base import CameraSpec
from ..contracts import Strict
from ..workspace import Failure, write
from .inspector import DeterministicInspector


class Binding(Strict):
    subject_id: str
    counterpart_id: str | None = None
    relation_ids: list[str] = Field(default_factory=list, max_length=6)


class CountRule(Strict):
    subject: str = Field(min_length=1)
    minimum: int = Field(ge=1)
    exact: bool = False
    needs_contact: bool = False
    distinct_counterparts: bool = False
    instances: list[Binding]


class Requirement(Strict):
    index: int = Field(ge=0)
    rules: list[CountRule]


class Inventory(Strict):
    requirements: list[Requirement]

    def validate_ids(self, ctx):
        if sorted(r.index for r in self.requirements) != list(range(len(ctx['requirements']))):
            raise Failure('invalid_response', 'cover every requirement index exactly once')
        ids = {n['id'] for n in ctx['instances']}
        edges = {r['id'] for r in ctx['contacts']}
        for _, rule in self.rules():
            seen = set()
            for b in rule.instances:
                if (
                    b.subject_id not in ids
                    or b.subject_id in seen
                    or b.counterpart_id is not None
                    and b.counterpart_id not in ids
                    or set(b.relation_ids) - edges
                ):
                    raise Failure('invalid_response', 'unknown or duplicate count binding')
                seen.add(b.subject_id)
        return self

    def rules(self):
        for req in self.requirements:
            for rule in req.rules:
                yield req.index, rule


def mapping_context(ir, brief):
    categories = {p.id: p.category for p in ir.prototypes}
    leaves = [n for n in ir.nodes if n.authoring_mode != 'group']
    ids = {n.id for n in leaves}
    return dict(
        prompt=brief['prompt'],
        requirements=brief.get('must_have') or [brief['prompt']],
        instances=[
            dict(
                id=n.id,
                prototype=n.prototype_id,
                category=categories.get(n.prototype_id),
                region=n.region,
                base=n.base,
                brief=n.brief,
            )
            for n in leaves
        ],
        contacts=[
            r.model_dump()
            for r in ir.spatial_relations
            if r.subject in ids and r.target in ids and r.relation in ('attached_to', 'supported_by')
        ],
    )


def _contact(binding, edges, samples=None):
    path = [binding.subject_id]
    distances = {}
    for key in binding.relation_ids:
        edge = edges.get(key)
        if edge is None or edge.relation not in ('attached_to', 'supported_by'):
            return path, distances, False
        a, b = edge.subject, edge.target
        if path[-1] not in (a, b):
            return path, distances, False
        other = a if path[-1] == b else b
        if other in path:
            return path, distances, False
        path.append(other)
        if samples is None:  # Planning can verify topology only.
            continue
        values = [s.get('clearance', {}).get(key) for s in samples]
        if not values or any(d is None or not math.isfinite(d) for d in values):
            return path, distances, False
        distances[key] = max(values)
        if max(values) > min(edge.tolerance_m, 0.005) + 0.001:
            return path, distances, False
    return path, distances, len(path) > 1 and path[-1] == binding.counterpart_id


def plan_gaps(ir, inventory):
    """Count unmet obligations before freezing layout, without guessing contacts from prose."""
    edges = {r.id: r for r in ir.spatial_relations}
    gaps = []
    for index, rule in inventory.rules():
        valid = []
        endpoints = set()
        for binding in rule.instances:
            if rule.needs_contact and not _contact(binding, edges)[2]:
                continue
            if rule.distinct_counterparts:
                if not binding.counterpart_id or binding.counterpart_id in endpoints:
                    continue
                endpoints.add(binding.counterpart_id)
            valid.append(binding.subject_id)
        if len(valid) < rule.minimum or (rule.exact and len(rule.instances) != rule.minimum):
            gaps.append(
                dict(
                    index=index,
                    subject=rule.subject,
                    required=rule.minimum,
                    exact=rule.exact,
                    mapped=len(rule.instances),
                    bound=valid,
                    needs_contact=rule.needs_contact,
                )
            )
    return gaps


def preserves_contract(original, revised):
    def signature(inventory):
        return sorted(
            (
                i,
                r.subject.casefold().strip(),
                r.minimum,
                r.exact,
                r.needs_contact,
                r.distinct_counterparts,
            )
            for i, r in inventory.rules()
        )

    return signature(original) == signature(revised)


def measure(ir, inventory, coverage, samples):
    """Conservative diagnostic, never a substitute for judging the actual rendered objects."""
    nodes = {n.id: n for n in ir.nodes}
    edges = {r.id: r for r in ir.spatial_relations}
    results = []
    for index, rule in inventory.rules():
        seen, endpoints, evidence = set(), set(), []
        simultaneous = defaultdict(list)
        for item in rule.instances:
            nid = item.subject_id
            node = nodes[nid]
            path, distances, contact = _contact(item, edges, samples)
            key = tuple(round(c, 4) for c in node.base)
            issues = []
            if key in seen:
                issues.append('coincident_position')
            seen.add(key)
            if rule.needs_contact and not contact:
                issues.append('contact_unverified')
            if rule.distinct_counterparts and (
                not item.counterpart_id or item.counterpart_id in endpoints
            ):
                issues.append('counterpart_not_distinct')
            endpoints.add(item.counterpart_id)
            pixels = coverage.get(nid, {}).get('per_view', {})
            views = []
            for name, value in pixels.items():
                if value >= 128:
                    simultaneous[name].append(nid)
                if value >= 512 and all(
                    coverage.get(other, {}).get('per_view', {}).get(name, 0) >= 64 for other in path[1:]
                ):
                    views.append(name)
            if not views:
                issues.append('detail_unverified')
            evidence.append(
                dict(
                    id=nid,
                    prototype=node.prototype_id,
                    region=node.region,
                    path=path,
                    max_gap_m=distances,
                    views=views,
                    issues=issues,
                )
            )
        groups = {name: ids for name, ids in simultaneous.items() if len(ids) >= 2}
        if rule.minimum > 1:
            # Require a chain of shared views. Disjoint close-up groups alone cannot
            # establish uniqueness across the entire scene.
            grouped = set(max(groups.values(), key=len, default=[]))
            while True:
                merged = grouped.union(*(ids for ids in groups.values() if grouped.intersection(ids)))
                if merged == grouped:
                    break
                grouped = merged
            for row in evidence:
                if row['id'] not in grouped:
                    row['issues'].append('no_shared_view')
        observed = sum(not row['issues'] for row in evidence)
        sufficient = observed >= rule.minimum and (not rule.exact or len(evidence) == rule.minimum)
        results.append(
            dict(
                index=index,
                subject=rule.subject,
                required=rule.minimum,
                mapped=len(evidence),
                evidenced=observed,
                instances=evidence,
                shared_views=groups,
                status='evidence_available' if sufficient else 'unverified',
            )
        )
    return results


def cameras(ir, inventory, limit=16, *, gaps=None):
    """Alternate contextual and close views. Fit along the long axis of each cluster."""
    nodes = {n.id: n for n in ir.nodes}
    groups, details = [], []
    for _, rule in sorted(inventory.rules(), key=lambda pair: not pair[1].needs_contact):
        regions = defaultdict(list)
        for b in rule.instances:
            n = nodes[b.subject_id]
            regions[n.region].append(n)
            if rule.needs_contact:
                details.append([n])
        if len(regions) > 1:
            groups.append([nodes[b.subject_id] for b in rule.instances])
        for cluster in regions.values():
            if len(cluster) > 1:
                groups.append(cluster)
            if len(cluster) > 3:
                axis = max(
                    (0, 2),
                    key=lambda i: max(n.base[i] for n in cluster) - min(n.base[i] for n in cluster),
                )
                ordered = sorted(cluster, key=lambda n: n.base[axis])
                groups.extend(ordered[i : i + 3] for i in range(0, len(ordered) - 1, 2))
    clusters = groups[: limit // 2] + details + groups[limit // 2 :]
    if gaps is not None:
        # Fill missing links between groups, then acquire missing individual detail.
        # Never use the internal author's cameras, scores or text for final selection.
        pairs, individuals = [], []
        for row in gaps:
            if row['status'] != 'unverified':
                continue
            missing = [item for item in row['instances'] if 'no_shared_view' in item['issues']]
            connected = [nodes[item['id']] for item in row['instances'] if item not in missing]
            for item in missing:
                node = nodes[item['id']]
                if connected:
                    neighbor = min(connected, key=lambda n: math.dist(n.base, node.base))
                    pairs.append([neighbor, node])
                connected.append(node)
            individuals.extend([nodes[item['id']]] for item in row['instances']
                               if 'detail_unverified' in item['issues'])
        clusters = pairs[:limit//2] + individuals + pairs[limit//2:]
    seen = set()
    rigs = {}
    for cluster in clusters:
        key = tuple(sorted(n.id for n in cluster))
        if key in seen:
            continue
        seen.add(key)
        bounds = []
        for i in range(3):

            def center(n):
                return n.base[i] + (n.effective_size()[i] / 2 if i == 1 else 0)

            def radius(n):
                size = n.effective_size()
                return (size[1] if i == 1 else math.hypot(size[0], size[2])) / 2

            bounds.append(
                (
                    min(center(n) - radius(n) for n in cluster),
                    max(center(n) + radius(n) for n in cluster),
                )
            )
        target = [(a + b) / 2 for a, b in bounds]
        spans = [b - a for a, b in bounds]
        axis = 0 if spans[2] >= spans[0] else 2
        distance = max(0.4, 1.35 * max(spans), 2.1 * spans[1])
        anchor = min(cluster, key=lambda n: math.dist(n.base, target)).id
        rig = []
        poses = [(1, 0.55), (-1, 0.55), (1, 1.1), (-1, 1.1)]
        if len(cluster) > 1:
            poses.insert(0, (0.3, 1.25))
        for sign, elevation in poses:
            pos = target.copy()
            pos[axis] += sign * distance
            pos[1] += distance * elevation
            rig.append(
                CameraSpec(
                    name=f'focus_group_{len(seen)}_{len(rig)}',
                    position=pos,
                    target=target,
                    fov=51,
                    role='region',
                )
            )
        rigs[key] = (anchor, rig)
        if len(rigs) >= limit:
            break
    return list(rigs.values())


def supplement(backend, ws, out, ir, inventory, cap, *, gaps=None, denoise: bool = False, samples: int | None = None):
    import inspect as _inspect
    from .evidence import _apply_post_render_gate, _merge

    rigs = cameras(ir, inventory) if gaps is None else cameras(ir, inventory, 12, gaps=gaps)
    if gaps is not None:
        for _, rig in rigs:
            for cam in rig:
                cam.name = 'focus_count_' + cam.name
    if not rigs:
        return
    selected = []
    if hasattr(backend, 'precheck_cameras'):
        # Separate batches only when several different groups use the same anchor.
        batches = []
        for anchor, rig in rigs:
            if not any(anchor not in batch for batch in batches):
                batches.append({})
            next(b for b in batches if anchor not in b)[anchor] = rig
        for i, batch in enumerate(batches):
            picked, _, summary = DeterministicInspector(backend).precheck_and_select(
                workspace=ws,
                out_dir=out / f'check-{i}',
                ir=ir,
                auto_target_candidates=batch,
                width=960,
                height=640,
                clip_start=0.1,
                max_select_per_target=1,
            )
            write(out / f'precheck-{i}.json', summary.model_dump())
            selected.extend(picked)
    else:
        selected = [rig[0] for _, rig in rigs]
    if not selected:
        return
    cap_params = _inspect.signature(backend.capture_views_and_masks).parameters
    cap_kw = {}
    if denoise and 'denoise' in cap_params:
        cap_kw['denoise'] = True
    if samples is not None and 'samples' in cap_params:
        cap_kw['samples'] = int(samples)
    extra = backend.capture_views_and_masks(
        ws, out / 'views', ir=ir, cameras=selected, width=960, height=640, **cap_kw
    )
    checks = []
    invalid = _apply_post_render_gate(extra, post_checks=checks)
    write(out / 'checks.json', checks)
    keep = [c for c in extra.cameras if c.name not in invalid]
    if not keep:
        return
    total = len(keep) * 960 * 640
    for path in cap.mask_paths.values():
        with Image.open(path) as mask:
            total += mask.width * mask.height
    for camera in keep:
        name = camera.name
        cap.cameras.append(camera)
        cap.rgb_paths[name] = extra.rgb_paths[name]
        cap.mask_paths[name] = extra.mask_paths[name]
        if name in extra.temporal:
            cap.temporal[name] = extra.temporal[name]
    for nid, row in cap.coverage.items():
        more = extra.coverage[nid]
        for current, new, threshold in [(row, more, 512)] + [
            (part, more['components'][k], 64) for k, part in row['components'].items()
        ]:
            _merge(
                current,
                dict(per_view={c.name: new['per_view'].get(c.name, 0) for c in keep}),
                threshold,
            )
            current['coverage_ratio'] = current['pixels'] / total
