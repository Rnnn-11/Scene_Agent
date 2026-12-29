"""Opt-in production design and measured asset sign-off for fresh builds and S3 forks."""
import math
from typing import Literal

from pydantic import Field

from ..backends import CameraSpec, build_inspection_cameras
from ..contracts import Strict
from ..workspace import Failure, write
from ..world.prototype import ParametricControls
from . import p4_views, p5_art, p8
from .agent_decisions import LookdevAdjustment
from .evidence import _apply_post_render_gate
from .inspector import generate_focus_candidates
from .p5_scene import Layout
from .wm0_ideation import wm0_shot_entries


class Design(Strict):
    prototype: str
    controls: ParametricControls | None = None
    detail: Literal['hero', 'standard', 'economy']
    silhouette: str = Field(min_length=1, max_length=250)
    components: str = Field(min_length=1, max_length=420)
    materials: str = Field(min_length=1, max_length=250)
    variation: str = Field(min_length=1, max_length=250)


class DesignPage(Strict):
    designs: list[Design] = Field(min_length=1, max_length=12)


class Environment(Strict):
    assessment: str = Field(min_length=1, max_length=1000)
    layout: Layout | None = None
    lighting: LookdevAdjustment | None = None


class Finding(Strict):
    prototype: str
    status: Literal['verified','refine','placeholder','need_view']
    evidence: str = Field(min_length=1, max_length=400)
    instance: str
    view: str | None = None
    design: str | None = Field(default=None, min_length=1,max_length=700)
    shot: p4_views.Shot | None = None


class Audit(Strict):
    findings: list[Finding] = Field(min_length=1, max_length=8)


class Direction(p5_art.Direction):
    # Coverage is validated per page. Do not truncate the combined work list.
    treatments: list[p5_art.Treatment] = Field(default_factory=list)


def _exact(items, ids):
    if len(items) != len(ids) or {r.prototype for r in items} != set(ids):
        raise Failure('invalid_response', 'return one item for every requested prototype')


def design(ir, brief, wm0, call, *, bounded=False):
    import contextvars, os
    from concurrent.futures import ThreadPoolExecutor

    if not call:
        raise Failure('missing_driver', 'P6 design requires an observation driver')
    concepts = wm0_shot_entries(wm0)
    groups = [ir.prototypes[start:start+12] for start in range(0, len(ir.prototypes), 12)]

    def run_group(group):
        ids = {p.id for p in group}
        payload = dict(brief=brief, interior=ir.interior, prototypes=[p.model_dump() for p in group],
            style=ir.style_bible.model_dump() if ir.style_bible else None,
            geometry=p4_views.compact(ir,{n.id for n in ir.nodes if n.prototype_id in ids})['nodes'],
            concepts=[s['shot_id'] for s in concepts])
        if bounded:
            payload['exterior_design'] = p8.DESIGN
        def check(page):
            _exact(page.designs, ids)
            parametric = {p.id for p in group if p.authoring_mode == 'parametric'}
            if any(d.prototype in parametric and d.controls is None for d in page.designs):
                raise Failure('invalid_response', 'supply controls for every parametric prototype')
            return page
        page = call('p6_design',payload,DesignPage,[s['path'] for s in concepts],check=check)
        out = {}
        for item in check(DesignPage.model_validate(page)).designs:
            if bounded and item.detail == 'economy':
                item = item.model_copy(update={'detail': 'standard'})
            out[item.prototype] = item.model_dump()
        return out

    try:
        llm_conc = max(1, min(8, int(os.environ.get('COWORLD_LLM_CONCURRENCY', '1'))))
    except (TypeError, ValueError):
        llm_conc = 1
    if llm_conc > 1 and len(groups) > 1:
        with ThreadPoolExecutor(max_workers=min(len(groups), llm_conc)) as pool:
            futs = [pool.submit(contextvars.copy_context().run, run_group, g) for g in groups]
            parts = [f.result() for f in futs]
    else:
        parts = [run_group(g) for g in groups]
    result = {}
    for part in parts:
        result.update(part)
    return result


def environment(ir,plan,cap,brief,wm0,call,optional,lookdev,phase,*,revision=None):
    concepts = wm0_shot_entries(wm0)
    names = list(cap.rgb_paths)
    if not names:
        raise Failure('invalid_capture','no environment views')
    locked = list(lookdev.shared_state.get('declared_sun_angles') or {})
    if lookdev.color_management.protocol_locked:
        locked.append('exposure')
    data = dict(brief=brief,phase=phase,revision=revision,scene=p4_views.compact(ir),views=names,
        lookdev=lookdev.model_dump(),locked_fields=locked,optional=sorted(optional),
        regions=[r.model_dump() for r in plan.regions],
        supports={n.id:n.support for n in ir.nodes if n.support},
        contacts=[[r.subject,r.relation,r.target] for r in ir.spatial_relations])
    images=[cap.rgb_paths[name] for name in names]+[s['path'] for s in concepts]
    result = Environment.model_validate(call('p6_environment', data, Environment, images))
    if phase == 'delivery_review':
        return Environment(assessment=result.assessment)
    return result


def check_audit(page, ids, visible, members, last_frame, reshoots=None):
    _exact(page.findings,ids)
    for row in page.findings:
        if row.instance not in members[row.prototype]:
            raise Failure('invalid_response','wrong prototype membership')
        if reshoots:
            binding = reshoots[row.prototype]
            if (row.instance != binding['instance']
                    or (row.status != 'need_view' and row.view != binding['view'])):
                raise Failure('invalid_response', 'cite the requested instance and its assigned reshoot')
        if row.status=='need_view':
            s = row.shot
            if (not s or s.subject!=row.instance or s.frame>last_frame
                    or not .15 < math.dist(s.position,s.target) < 1e5):
                raise Failure('invalid_response','provide one valid camera for this instance')
        elif not visible.get(row.instance,{}).get(row.view):
            raise Failure('invalid_response','cite an attached view with measured target pixels')
        elif row.status in ('placeholder','refine') and not row.design:
            raise Failure('invalid_response','supply a concrete repair design')
    return page


def _capture(shots, cap, backend, ws, folder, ir, page):
    raw = [(CameraSpec(name=f'p6_detail_{page}_{i}',frame=s.frame,position=s.position,
                       target=s.target,fov=s.fov),s.subject) for i,s in enumerate(shots)]
    valid = p4_views.checked(backend,ws,folder/'precheck',ir,raw)
    covered = {nid for _, nid in valid}
    missing = [s for s in shots if s.subject not in covered]
    is_retry = isinstance(page, str) and '_r' in page
    dist_scales = (3.2, 4.2) if is_retry else (2.4, 3.2)

    def _fallback_candidates(target_id, prefix, frame):
        # Prefer pulled-back whole-object framing (2.4x–3.2x span) over tight crops so
        # slender/small assets (lanterns, bollards) show full silhouette + ground contact.
        cands = list(
            generate_focus_candidates(
                ir, target_id,
                azimuths_deg=(0.0, 90.0, 180.0, 270.0),
                elevation_scales=(0.45, 0.95),
                distance_scales=dist_scales,
            )
        )
        cands.extend(build_inspection_cameras(ir, hero_target=target_id)[1])
        return [
            (c.model_copy(update={'name': f'{prefix}_{j}', 'frame': frame}), target_id)
            for j, c in enumerate(cands)
        ]

    if missing:
        fallback_raw = []
        for i, s in enumerate(missing):
            fallback_raw.extend(_fallback_candidates(s.subject, f'p6_fallback_{page}_{i}', s.frame))
        for cam, nid in p4_views.checked(backend, ws, folder / 'precheck-fallback', ir, fallback_raw):
            if nid not in covered:
                valid.append((cam, nid))
                covered.add(nid)

    # If a specific instance is completely boxed in by neighbors, fall back to an unobstructed
    # sibling instance of the same prototype (highest existing visibility first).
    still_missing = [s for s in shots if s.subject not in covered]
    if still_missing:
        proto_by_node = {n.id: n.prototype_id for n in ir.nodes if n.prototype_id}
        sib_raw = []
        sib_to_proto = {}
        for i, s in enumerate(still_missing):
            pid = proto_by_node.get(s.subject)
            if not pid:
                continue
            sibs = [n.id for n in ir.nodes if n.prototype_id == pid and n.id != s.subject and n.id not in covered]
            sibs.sort(
                key=lambda nid: max(cap.coverage.get(nid, {}).get('per_view', {}).values(), default=0),
                reverse=True,
            )
            for k, sib in enumerate(sibs[:4]):
                sib_to_proto[sib] = pid
                sib_raw.extend(_fallback_candidates(sib, f'p6_sibling_{page}_{i}_{k}', s.frame))
        covered_protos = set()
        if sib_raw:
            for cam, nid in p4_views.checked(backend, ws, folder / 'precheck-sibling', ir, sib_raw):
                pid = sib_to_proto.get(nid)
                if pid and pid not in covered_protos and nid not in covered:
                    valid.append((cam, nid))
                    covered.add(nid)
                    covered_protos.add(pid)
    if not valid:
        return {}
    extra = backend.capture_views_and_masks(ws,folder/'views',ir=ir,
        cameras=[c for c,_ in valid],interior=ir.interior)
    bad = _apply_post_render_gate(extra,post_checks=[])
    used = {n: c.name for c,n in valid if c.name not in bad and c.name in extra.rgb_paths
            and extra.coverage.get(n, {}).get('per_view', {}).get(c.name, 0) >= 64}
    p4_views.append_views(cap, extra, list(used.values()))
    return used


def review(ir,cap,inventory,brief,call,folder,phase,prior,designs,backend,ws,wm0,*,revision=None,bounded=False):
    import contextvars, os
    from concurrent.futures import ThreadPoolExecutor

    families=p5_art.priorities(ir,cap,inventory)
    members={p:[n.id for n in ir.nodes if n.prototype_id==p] for p in families}
    required={i for _,r in inventory.rules() for b in r.instances for i in (b.subject_id,b.counterpart_id)}
    previous={t['prototype']:t for t in (prior or {}).get('treatments',[])}
    ids=sorted(families,key=lambda p:('SABCD'.index(families[p]['grade']),-families[p]['rank'],p))
    records={}
    pending=[]
    for p in ids:
        family=families[p]
        family['mandatory']=(family['grade'] in ('S','A') or bool(required.intersection(members[p]))
                            or bool(previous.get(p,{}).get('placeholder')))
        if not bounded and family['grade']=='D' and not family['mandatory']:
            records[p]=dict(status='offscreen')
        else:
            pending.append(p)
    last_frame=max([1]+[f for tr in ir.camera_graph+ir.motion_graph
                        for f in tr.get('frames') or [1+i*24 for i in range(len(tr['points']))]])
    concepts=wm0_shot_entries(wm0)
    treatments=[]
    max_attempts = 3
    initial = {}
    if bounded and phase in ('pre_anchor', 'final_review', 'delivery_review'):
        initial = p8.initial_views(ir, families, cap, backend, ws, folder/'exteriors', phase, designs)
    size = p8.PAGE_SIZE if bounded else 8
    try:
        llm_conc = max(1, min(8, int(os.environ.get('COWORLD_LLM_CONCURRENCY', '1'))))
    except (TypeError, ValueError):
        llm_conc = 1

    def _prepare_page(group, reshoots, attempt):
        nodes = {n for p in group for n in members[p]}
        pixels = {n: {k: v for k, v in cap.coverage.get(n, {}).get('per_view', {}).items()
                      if v >= 64 and k in cap.rgb_paths} for n in nodes}
        # Each family can nominate a close view and a distinct instance for repetition checks.
        # Always include newly captured reshoot views so requested close-ups are never shadowed.
        names = [r['view'] for r in reshoots.values()]
        for p in group:
            examples = sorted(members[p], key=lambda n: max(pixels[n].values(), default=0), reverse=True)
            if bounded:
                family_views = list(initial.get(families[p]['best'], []))
                for n in examples[:2]:
                    if pixels[n]:
                        family_views.append(max(pixels[n], key=pixels[n].get))
                if attempt:
                    # Reshoots are authoritative. Keep one earlier context view if space allows.
                    family_views = [v for v in family_views if v not in names][:1]
                proposed = list(dict.fromkeys(names + list(dict.fromkeys(family_views))[:3]))
                if len(proposed) + len(concepts) > p8.AUDIT_IMAGES:
                    if attempt:
                        continue
                    group = group[:group.index(p)]
                    nodes = {n for pid in group for n in members[pid]}
                    break
                names = proposed
                continue
            for n in examples[:2]:
                if pixels[n]:
                    names.append(max(pixels[n], key=pixels[n].get))
        if not attempt and not group:
            raise Failure('invalid_config', 'no room for audit evidence')
        names = list(dict.fromkeys(names)) or list(cap.rgb_paths)[:2]
        measured = {n: {k: v for k, v in pixels[n].items() if k in names} for n in sorted(nodes)}
        payload = dict(phase=phase, revision=revision, reshoots=reshoots, attempt=attempt,
            attempts_remaining=max_attempts - 1 - attempt, brief=brief, views=names, last_frame=last_frame,
            scene=p4_views.compact(ir, nodes), measured=measured,
            families={p: families[p] for p in group}, designs={p: designs.get(p) for p in group},
            prior={p: previous[p] for p in group if p in previous})
        if bounded:
            payload['inspection'] = p8.AUDIT
        images = [cap.rgb_paths[k] for k in names] + [s['path'] for s in concepts]
        return group, names, measured, payload, images

    def _invoke_audit(group, measured, reshoots, payload, images):
        def check(response):
            return check_audit(response, group, measured, members, last_frame, reshoots)
        try:
            result = call('p6_audit', payload, Audit, images, check=check)
            return check(Audit.model_validate(result)), None
        except Failure as exc:
            if not bounded or exc.code != 'invalid_response':
                raise
            return None, str(exc)[:400]

    def _record_and_extract(start, attempt, group, reshoots, names, page, err):
        if page is None:
            for p in group:
                records[p] = dict(status='need_view', evidence=err)
            return []
        write(folder / f'page-{start}-{attempt}.json',
              dict(revision=revision, reshoots=reshoots, views=names, **page.model_dump()))
        requests = []
        for row in page.findings:
            p = row.prototype
            records[p] = row.model_dump()
            if row.status == 'need_view':
                requests.append(row)
                continue
            families[p]['best'] = row.instance
            if row.status != 'verified':
                treatments.append(p5_art.Treatment(prototype=p, instance=row.instance, view=row.view,
                    grade=families[p]['grade'], placeholder=row.status == 'placeholder',
                    defect=row.evidence, design=row.design))
        return requests

    def _capture_reshoots(start, attempt, requests):
        extra_dir = folder / (f'extra-{start}' if attempt == 0 else f'extra-{start}-r{attempt}')
        page_tag = start if attempt == 0 else f'{start}_r{attempt}'
        used = _capture([r.shot for r in requests], cap, backend, ws, extra_dir, ir, page_tag)
        if not used:
            return {}
        # Bind each reshoot to the exact captured instance (preferring the requested instance,
        # or an unobstructed sibling captured when the requested instance failed all prechecks).
        reshoots = {}
        for r in requests:
            if r.instance in used:
                reshoots[r.prototype] = dict(instance=r.instance, view=used[r.instance])
            else:
                sib = next((nid for nid in members[r.prototype] if nid in used), None)
                if sib is not None:
                    reshoots[r.prototype] = dict(instance=sib, view=used[sib])
        return reshoots

    if llm_conc > 1:
        # Wave-parallel audit: all disjoint pages at the same attempt run concurrently,
        # while reshoot captures mutate `cap` sequentially on the main thread between waves.
        wave = []
        cursor = 0
        while cursor < len(pending):
            start = cursor
            group, names, measured, payload, images = _prepare_page(pending[start:start + size], {}, 0)
            cursor += len(group)
            wave.append((start, group, {}, names, measured, payload, images))
        for attempt in range(max_attempts):
            if not wave:
                break
            if len(wave) > 1:
                with ThreadPoolExecutor(max_workers=min(len(wave), llm_conc)) as pool:
                    futs = [
                        pool.submit(
                            contextvars.copy_context().run,
                            _invoke_audit, group, measured, reshoots, payload, images,
                        )
                        for _, group, reshoots, _, measured, payload, images in wave
                    ]
                    outcomes = [f.result() for f in futs]
            else:
                _, group, reshoots, _, measured, payload, images = wave[0]
                outcomes = [_invoke_audit(group, measured, reshoots, payload, images)]
            next_wave = []
            for (start, group, reshoots, names, _, _, _), (page, err) in zip(wave, outcomes):
                requests = _record_and_extract(start, attempt, group, reshoots, names, page, err)
                if not requests or attempt >= max_attempts - 1:
                    continue
                new_reshoots = _capture_reshoots(start, attempt, requests)
                if new_reshoots:
                    n_group, n_names, n_measured, n_payload, n_images = _prepare_page(
                        list(new_reshoots), new_reshoots, attempt + 1
                    )
                    next_wave.append((start, n_group, new_reshoots, n_names, n_measured, n_payload, n_images))
            wave = next_wave
    else:
        cursor = 0
        while cursor < len(pending):
            start = cursor
            group = pending[start:start + size]
            reshoots = {}
            for attempt in range(max_attempts):
                group, names, measured, payload, images = _prepare_page(group, reshoots, attempt)
                if not attempt:
                    cursor += len(group)
                page, err = _invoke_audit(group, measured, reshoots, payload, images)
                requests = _record_and_extract(start, attempt, group, reshoots, names, page, err)
                if not requests or attempt >= max_attempts - 1:
                    break
                reshoots = _capture_reshoots(start, attempt, requests)
                if not reshoots:
                    break
                group = list(reshoots)
    write(folder/'audit.json',records)
    write(folder/'priorities.json',families)
    missing=[p for p in ids if families[p]['mandatory'] and records[p]['status']=='need_view']
    if missing and not bounded:
        raise Failure('p6_insufficient_evidence', ', '.join(missing))
    direction=Direction(assessment=f'Inspected {len(pending)} families in {phase}',treatments=treatments)
    write(folder/'direction.json',direction.model_dump())
    report = dict(direction=direction.model_dump(),families=families)
    if bounded:
        report['revision'] = revision
        report['unverified'] = [p for p in ids if records[p]['status']=='need_view']
    return report


def sign_off(report, revision, key, path, *, strict=True):
    if report.get('revision') != revision:
        raise Failure('stale_revision', 'asset review differs from delivery')
    direction = Direction.model_validate(report['direction'])
    remaining = p5_art.critical(direction, report['families'])
    record = dict(revision=revision, review=key, assessment=direction.assessment,
                  findings=[t.model_dump() for t in direction.treatments],
                  unresolved_placeholders=remaining, passed=not remaining)
    if 'unverified' in report:
        record['unverified'] = report['unverified']
        record['passed'] = not (report['unverified'] or any(t.placeholder for t in direction.treatments))
        record['unresolved_placeholders'] = [t.prototype for t in direction.treatments if t.placeholder]
    write(path, record)
    if remaining and strict:
        raise Failure('p6_unresolved_placeholder', ', '.join(remaining))
    return record
