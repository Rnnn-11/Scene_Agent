"""Stage 4 Multi-View Hero Prototype Refinement with anti-diffusion, L4 gates, and real-3D blind A/B."""

import secrets
import shutil
import tempfile
from pathlib import Path
from typing import Callable, Literal

from PIL import Image
from pydantic import Field

from ..contracts import Strict
from ..guidance import GuidanceResult, run_visual_guidance
from ..workspace import Failure, filehash, read, write
from ..world.ir import WorldIR


class ViewScores(Strict):
    geometry: float | None = Field(default=None, ge=0.0, le=1.0)
    material: float | None = Field(default=None, ge=0.0, le=1.0)
    spatial: float | None = Field(default=None, ge=0.0, le=1.0)
    motion: float | None = Field(default=None, ge=0.0, le=1.0)


class BlindABVerdict(ViewScores):
    """Real 3D render-only blind A/B decision (Qwen target images are never passed to the judge)."""

    winner: Literal['A', 'B', 'tie']
    accepted: bool
    gain: float = Field(default=0.0, ge=-1.0, le=1.0)
    other_scores: ViewScores | None = None
    remaining_issues: list[str] = Field(default_factory=list)
    reason: str = ''
    regression: bool = False
    preserve: list[str] = Field(default_factory=list)
    avoid: list[str] = Field(default_factory=list)
    next_strategy: str = ''

    def paired_losses(self):
        """Compare the winner only against its opponent on the same views."""
        if not self.other_scores:
            return []
        losses = []
        for name in ViewScores.model_fields:
            old, new = getattr(self.other_scores, name), getattr(self, name)
            if old is not None and new is not None and new < old:
                losses.append(f'{name}:{old}->{new}')
        return losses


class RefinementOutcome(Strict):
    stage: Literal['global_refine', 'hero_refine', 'region_refine', 'boundary_refine']
    target_id: str
    accepted: bool
    reverted: bool
    status: Literal['accepted', 'reverted_diffusion', 'reverted_gate', 'reverted_ab', 'skipped_no_scope']
    decision_reasons: list[str] = Field(default_factory=list)
    guidance_tier: str = 'code_only'
    changed_files: list[str] = Field(default_factory=list)
    unauthorized_files: list[str] = Field(default_factory=list)
    gate_errors: list[str] = Field(default_factory=list)
    ab_verdict: BlindABVerdict | None = None


def snapshot_source_hashes(workspace):
    return {
        str(p.relative_to(workspace)): filehash(p)
        for p in workspace.rglob('*')
        if p.is_file() and not p.is_symlink()
    }


def anonymous_views(paths, directory, label):
    """Strip PNG metadata, including Blender frame, file and timing fields."""
    result = {}
    for i, path in enumerate(paths.values()):
        name = f'view_{i:03d}'
        dest = directory / f'{label}_{name}.png'
        with Image.open(path) as image:
            clean = image.convert('RGB')
            clean.info.clear()
            clean.save(dest)
        result[name] = str(dest)
    return result


def guidance_view(capture, target_ids):
    """Choose the best readable target view and keep its mask paired."""
    from ..v5.inspector import verify_rendered_frame

    def pixels(name):
        return sum(capture.coverage[nid]['per_view'].get(name, 0) for nid in target_ids)

    fallback = (None, None)
    for name in sorted(capture.rgb_paths, key=pixels, reverse=True):
        path = Path(capture.rgb_paths[name])
        if pixels(name) <= 0 or not path.is_file():
            continue
        status = verify_rendered_frame(path, camera_name=name, formal=False).status
        if status == 'ok':
            return str(path), capture.mask_paths.get(name)
        if status == 'low_light_diagnostic' and fallback[0] is None:
            fallback = (str(path), capture.mask_paths.get(name))
    return fallback


def _blind(before, after, judge, wd, *, audit=False, importance=None, camera_track=None, flexible=False, precise=False, objectives=()):
    names = [c.name for c in before.cameras]
    matching = before.cameras == after.cameras and before.temporal == after.temporal
    if camera_track is not None:
        # Camera-only transaction. Positions are the sole experimental variable.
        def schedule(cap):
            return [(c.model_dump(exclude={'position'}),
                     {k:v for k,v in cap.temporal[c.name].items() if k!='position'})
                    for c in cap.cameras]
        matching = (all(c.track == camera_track for c in before.cameras + after.cameras)
                    and schedule(before) == schedule(after))
    if (
        not names
        or list(before.rgb_paths) != names
        or list(after.rgb_paths) != names
        or not matching
    ):
        raise Failure('invalid_capture', 'camera mismatch')
    from ..v5.inspector import verify_rendered_frame

    usable = []
    for cam in before.cameras:
        old, new = [
            verify_rendered_frame(Path(cap.rgb_paths[cam.name]), camera_name=cam.name, formal=False)
            for cap in (before, after)
        ]
        if new.status == 'capture_failure' and old.status != 'capture_failure':
            return None, [f'candidate_capture_failure:{cam.name}']
        if old.status != 'capture_failure':
            usable.append(cam.name)
    if not usable:
        return None, ['no_readable_pairs']
    order = wd / 'private-order.json'
    if not order.exists():
        write(order, {'candidate': secrets.choice(('A', 'B'))})
    candidate = read(order)['candidate']
    a, b = (after, before) if candidate == 'A' else (before, after)
    with tempfile.TemporaryDirectory() as tmp:
        left = anonymous_views({n: a.rgb_paths[n] for n in usable}, Path(tmp), 'A')
        right = anonymous_views({n: b.rgb_paths[n] for n in usable}, Path(tmp), 'B')
        for key, path in left.items():
            with Image.open(path) as first, Image.open(right[key]) as second:
                if first.size != second.size:
                    raise Failure('invalid_capture', 'resolution mismatch')
        if all(filehash(path) == filehash(right[key]) for key, path in left.items()):
            return None, ['identical_views']
        diffs = {}
        if audit or len(usable) > 8:
            from PIL import ImageChops, ImageStat

            def _difference(key):
                with Image.open(left[key]) as one, Image.open(right[key]) as two:
                    return sum(ImageStat.Stat(ImageChops.difference(one, two)).mean)

            diffs = {k: _difference(k) for k in left}
        if audit:
            # Save one matched pair for the next author, separate from the blind judge packet.
            key = max(left, key=diffs.__getitem__)
            pair = {}
            for label, group in (('A', left), ('B', right)):
                path = wd / f'feedback-{label}.png'
                with Image.open(group[key]) as frame:
                    frame.thumbnail((480, 360))
                    frame.save(path)
                pair[label] = dict(path=str(path), sha256=filehash(path))
            write(wd / 'feedback-pair.json', pair)
        judge_usable = list(usable)
        skipped_unchanged: list[str] = []
        if len(usable) > 8:
            # Prune pixel-unchanged static views so local edits do not waste multiple
            # serial VLM judge batches on identical images, while keeping all changed
            # views (and at least the 8 most-changed views, plus motion sequences when
            # motion is prioritized).
            by_idx = [k for k in left]
            keep_idx = {i for i, k in enumerate(by_idx) if (diffs[k] > 0 if precise else diffs[k] >= 1.0)}
            if importance and importance.get('motion', 0) > 0.25:
                from ..v5.p4_judge import assessable_motion, camera_sequences
                paired_all = [c for c in before.cameras if c.name in usable]
                keep_idx.update(assessable_motion([c.frame for c in paired_all], camera_sequences(paired_all)))
            if len(keep_idx) < 8:
                ranked = sorted(range(len(by_idx)), key=lambda i: diffs[by_idx[i]], reverse=True)
                for i in ranked:
                    keep_idx.add(i)
                    if len(keep_idx) >= 8:
                        break
            if len(keep_idx) < len(usable):
                judge_usable = [usable[i] for i in sorted(keep_idx)]
                skipped_unchanged = [n for n in usable if n not in set(judge_usable)]
                left = anonymous_views({n: a.rgb_paths[n] for n in judge_usable}, Path(tmp), 'A_sel')
                right = anonymous_views({n: b.rgb_paths[n] for n in judge_usable}, Path(tmp), 'B_sel')
        meta = {}
        if importance:
            from ..v5.p4_judge import camera_sequences
            paired = [c for c in before.cameras if c.name in judge_usable]
            meta = dict(weights=importance, frames=[c.frame for c in paired],
                        sequences=camera_sequences(paired), flexible=bool(flexible))
        if objectives:
            meta['checks'] = list(objectives)
        verdict = BlindABVerdict.model_validate(judge(left, right, meta))
        write(wd / 'ab-verdict.json', verdict.model_dump())
        reasons = []
        if verdict.winner != candidate:
            reasons.append('candidate_did_not_win')
        if not verdict.accepted:
            reasons.append('judge_declined')
        if verdict.regression:
            reasons.append('explicit_regression')
        if verdict.gain <= 0:
            reasons.append('nonpositive_gain')
        reasons.extend(verdict.paired_losses())
        if importance:
            from ..v5.p4_judge import reasons_for
            reasons = reasons_for(verdict, candidate, importance, flexible=bool(flexible))
        if audit and (not reasons or (importance and (verdict.regression or verdict.winner in (candidate, 'tie')))):
            # Re-encode anonymous labels so the judge cannot infer the previous ordering.
            swapped = BlindABVerdict.model_validate(judge(
                anonymous_views({n: b.rgb_paths[n] for n in judge_usable}, Path(tmp), 'swapA'),
                anonymous_views({n: a.rgb_paths[n] for n in judge_usable}, Path(tmp), 'swapB'), meta,
            ))
            write(wd / 'ab-swapped.json', swapped.model_dump())
            expected = 'B' if candidate == 'A' else 'A'
            if importance:
                reverse = reasons_for(swapped, expected, importance, flexible=bool(flexible))
                if bool(reverse) != bool(reasons) or (not reasons and abs(swapped.gain-verdict.gain) > .10):
                    reasons.append('inconsistent_swap')
                elif reverse:
                    reasons.extend('swap_' + r for r in reverse)
            elif (swapped.winner != expected or not swapped.accepted or swapped.regression
                    or swapped.gain <= 0 or swapped.paired_losses()):
                reasons.append('inconsistent_swap')
        write(wd / 'ab-decision.json', dict(
            candidate=candidate, winner=verdict.winner, paired_views=judge_usable,
            **(dict(unchanged_views_skipped=skipped_unchanged) if skipped_unchanged else {}),
            **(dict(weights=importance, losses=verdict.paired_losses(),
                    margin_class='clear' if verdict.gain >= .05 else 'small' if verdict.gain >= .02 else 'uncertain')
               if importance else {}),
            excluded_views=[n for n in names if n not in usable], reasons=reasons,
        ))
        return verdict, reasons


def transact(
    *,
    ir,
    plan,
    backend,
    ws,
    wd,
    packet,
    allowed,
    author,
    judge,
    before,
    stage,
    target,
    qm,
    tier='code_only',
    max_repairs=0,
    audit_swap=False,
    p4=None,
    seed_sources=None,
):
    """Author and rebuild a disposable copy. Only a verified winner replaces the parent."""
    wd.mkdir(parents=True, exist_ok=True)
    changed = []

    def finish(status, errors=(), unauthorized=(), verdict=None, reasons=()):
        ok = status == 'accepted'
        if (p4 and getattr(p4.cfg, 'p6', False) and len(changed) > 1
                and status in ('reverted_ab', 'reverted_gate') and packet.get('asset_design')
                and not unauthorized and set(changed) <= allowed
                and all((candidate / path).is_file() for path in changed)):
            # Only in-scope modules from this transaction. Each is revalidated on its own.
            p4.split_sources = {path: (candidate / path).read_text() for path in changed}
        if qm and target in qm.entries:
            scores = (
                {k: getattr(verdict, k) for k in ('geometry', 'material', 'spatial', 'motion')}
                if ok
                else {}
            )
            qm.record_repair_outcome(
                target,
                accepted=ok,
                gain=verdict.gain if ok else 0.0,
                remaining_issues=verdict.remaining_issues if ok else None,
                **scores,
            )
        return RefinementOutcome(
            stage=stage,
            target_id=target,
            accepted=ok,
            reverted=not ok,
            status=status,
            decision_reasons=list(reasons),
            guidance_tier=tier,
            changed_files=changed,
            unauthorized_files=list(unauthorized),
            gate_errors=list(errors),
            ab_verdict=verdict,
        )

    paths = {f'assets/{p.id}.py' for p in ir.prototypes}
    protected = {f'assets/{n.prototype_id}.py' for n in ir.nodes if not n.editable}
    if not allowed or not allowed <= paths or allowed & protected:
        return finish('reverted_diffusion', unauthorized=sorted(allowed - paths | allowed & protected))
    parent = backend.validate_gates(ws, wd / 'parent-gates', ir=ir)
    if not parent.passed:
        raise Failure('invalid_parent', str(parent.errors))
    with tempfile.TemporaryDirectory(dir=ws.parent) as tmp:
        candidate = Path(tmp) / 'candidate'
        shutil.copytree(ws, candidate)
        original = snapshot_source_hashes(ws)
        packet['allowed_paths'] = sorted(allowed)
        packet['constraints'] = [r.model_dump() for r in ir.spatial_relations]
        packet['instances'] = [
            n.model_dump() for n in ir.nodes if f'assets/{n.prototype_id}.py' in allowed
        ]
        if qm and target in qm.entries:
            entry = qm.entries[target]
            packet['inspection'] = {
                'issues': entry.unresolved_issues,
                'prior_attempts': entry.repair_attempts,
                'verified_views': entry.view_count,
            }
        if p4:
            before = p4.prepare(packet, backend, ws, wd, ir, before, stage, target, qm)
        if seed_sources:
            for path, source in seed_sources.items():
                (candidate / path).write_text(source)
            if packet.get('source_ref') in seed_sources:
                packet['current_source'] = seed_sources[packet['source_ref']]
        if not packet.get('retain_only'):
            author(packet, candidate)
        links = [
            str(p.relative_to(candidate))
            for p in candidate.rglob('*')
            if p.is_symlink() or (not p.is_dir() and (not p.is_file() or p.stat().st_nlink != 1))
        ]
        if links:
            return finish('reverted_diffusion', unauthorized=links)
        current = snapshot_source_hashes(candidate)
        changed = sorted(
            k for k in original.keys() | current.keys() if original.get(k) != current.get(k)
        )
        unauthorized = sorted(set(changed) - allowed)
        if unauthorized:
            return finish('reverted_diffusion', unauthorized=unauthorized)
        if not changed:
            return finish('reverted_ab', ['no edits'])
        p7_enabled = p4 and getattr(p4.cfg, 'p7', False)
        if p7_enabled:
            from ..v5.p7 import candidate_key
            fingerprint = candidate_key(current, changed)
            prior = p4.rejected_candidates.get(fingerprint)
            if prior:
                write(wd / 'retry-stop.json', dict(reason='duplicate_candidate', files=changed))
                return finish(**dict(prior, reasons=[*prior.get('reasons', []), 'duplicate_candidate']))
        gate = backend.validate_gates(candidate, wd / 'after-gates', ir=ir)
        if not gate.passed:
            if p7_enabled and gate.errors and gate.errors == (packet.get('repair') or {}).get('gate_errors'):
                write(wd / 'retry-stop.json', dict(reason='repeated_gate', errors=gate.errors))
                return finish('reverted_gate', gate.errors, reasons=['repeated_gate'])
            if max_repairs and not packet.get('retain_only') and all((candidate / path).is_file() for path in changed):
                # Only checked in-scope sources enter the repair request. Start again from parent.
                feedback = {
                    'gate_errors': gate.errors,
                    'failed_sources': {path: (candidate / path).read_text() for path in changed},
                    'instruction': 'Fix the failed candidate in scope. The workspace is the original parent.',
                }
                if p7_enabled:
                    p4.rejected_candidates[fingerprint] = dict(status='reverted_gate', errors=gate.errors)
                write(wd / 'rejected-edit.json', feedback)
                return transact(
                    ir=ir, plan=plan, backend=backend, ws=ws, wd=wd / 'repair',
                    packet=dict(packet, repair=feedback), allowed=allowed, author=author,
                    judge=judge, before=before, stage=stage, target=target, qm=qm, tier=tier,
                    max_repairs=max_repairs - 1, audit_swap=audit_swap, p4=p4,
                )
            return finish('reverted_gate', gate.errors)
        left, right = (g.checks['blender_reopen_and_bvh'] for g in (parent, gate))
        permitted = {n.id for n in ir.nodes if f'assets/{n.prototype_id}.py' in changed}
        # Refining a floating vessel legitimately updates dynamic CoWorld_FloatCut Boolean
        # geometry on its declared floats_on fluid target (while source-file guards still
        # guarantee the fluid target's own asset file was never modified).
        derived_fluid_targets = {
            rel.target
            for rel in ir.spatial_relations
            if rel.relation == 'floats_on' and rel.subject in permitted and rel.target in {n.id for n in ir.nodes}
        }
        permitted_signatures = permitted | derived_fluid_targets

        def _check_invariants(left_data, right_data) -> list[str]:
            """Separate environment, camera-track, and motion-track invariant checks with physical tolerances."""
            failures: list[str] = []
            if left_data.get('environment') != right_data.get('environment'):
                failures.append('environment_changed')
            l_samples = left_data.get('samples') or []
            r_samples = right_data.get('samples') or []
            if len(l_samples) != len(r_samples):
                failures.append(f'sample_frame_count_changed:{len(l_samples)}->{len(r_samples)}')
                return failures
            for ls, rs in zip(l_samples, r_samples):
                frame = ls.get('frame')
                if frame != rs.get('frame'):
                    failures.append(f'sample_frame_mismatch:{frame}->{rs.get("frame")}')
                    continue
                l_cams = ls.get('cameras') or {}
                r_cams = rs.get('cameras') or {}
                if set(l_cams) != set(r_cams):
                    failures.append(f'camera_set_changed@frame={frame}')
                else:
                    for cid in sorted(l_cams):
                        lp = l_cams[cid].get('position') or []
                        rp = r_cams[cid].get('position') or []
                        if len(lp) != len(rp) or sum((a - b) ** 2 for a, b in zip(lp, rp)) ** 0.5 > 1e-4:
                            failures.append(f'camera_changed:{cid}@frame={frame}')
                l_mot = ls.get('motion') or {}
                r_mot = rs.get('motion') or {}
                if set(l_mot) != set(r_mot):
                    failures.append(f'motion_set_changed@frame={frame}')
                else:
                    for nid in sorted(l_mot):
                        ld = float(l_mot[nid].get('displacement_m', 0.0))
                        rd = float(r_mot[nid].get('displacement_m', 0.0))
                        # Match v5_runner.py's 0.005 m physical motion tolerance so float32 mesh centroid
                        # changes when refining a motion_code prototype do not trigger false diffusion rollbacks.
                        if abs(ld - rd) > 0.005:
                            failures.append(f'motion_changed:{nid}@frame={frame}({ld:.5f}->{rd:.5f})')
            return failures

        inv_failures = _check_invariants(left, right)
        if inv_failures:
            return finish('reverted_diffusion', inv_failures)
        diffs = {
            nid
            for frame, stamps in left['signatures'].items()
            for nid, value in stamps.items()
            if value != right['signatures'][frame].get(nid)
        }
        if diffs - permitted_signatures:
            return finish('reverted_diffusion', sorted(diffs - permitted_signatures))
        if not diffs:
            return finish('reverted_ab', ['no mesh or material change'])
        try:
            after = backend.capture_views_and_masks(
                candidate, wd / 'after-views', ir=ir,
                cameras=[c.model_copy(deep=True) for c in before.cameras]
            )
        except Failure as exc:
            return finish('reverted_gate', [str(exc)])
        if not p4 and not any(after.coverage[n]['pixels'] for n in diffs):
            return finish('reverted_ab', ['changed geometry invisible'])
        lost = [n for n in before.coverage if before.coverage[n]['pixels'] and not after.coverage[n]['pixels']]
        if p4 and p4.cfg.graded_ab:
            from ..v5.p4_views import formal_losses, resolve_visibility
            lost = sorted(set(lost) | formal_losses(before, after))
        if lost:
            if not (p4 and p4.cfg.graded_ab and resolve_visibility(
                    backend, ws, candidate, wd / 'visibility', ir, before, after, lost)):
                if (p4 and p4.cfg.graded_ab and max_repairs and not p4.visual_retry
                        and all((candidate / path).is_file() for path in changed)):
                    p4.visual_retry = True
                    loss = {nid: before.coverage[nid]['per_view'] for nid in lost}
                    feedback = dict(lost_visibility=loss, instruction=(
                        'The current candidate obscures these subjects. Restore their visibility '
                        'from the same views. Keep contacts, dimensions, appearance gains and '
                        'unrelated geometry intact. Do not move any cameras.'))
                    if p7_enabled:
                        p4.rejected_candidates[fingerprint] = dict(status='reverted_gate', errors=['lost visibility', *lost])
                    write(wd / 'visibility-retry.json', feedback)
                    return transact(
                        ir=ir, plan=plan, backend=backend, ws=ws, wd=wd / 'visibility-repair',
                        packet=dict(packet, repair=feedback), allowed=allowed, author=author,
                        judge=judge, before=before, stage=stage, target=target, qm=qm, tier=tier,
                        max_repairs=max_repairs-1, audit_swap=audit_swap, p4=p4,
                        seed_sources={path:(candidate/path).read_text() for path in changed})
                return finish('reverted_gate', ['lost visibility', *lost])
        if p4 and not any(after.coverage[n]['pixels'] for n in diffs):
            return finish('reverted_ab', ['changed geometry invisible'])
        bounded = bool(p4 and getattr(p4.cfg, 'p8', False))
        objectives = [t['defect'] for t in packet.get('asset_design', [])] if bounded else []
        verdict, reasons = _blind(before, after, judge, wd, audit=audit_swap and not objectives,
                                  precise=bounded, objectives=objectives,
                                  importance=p4.importance if p4 else None,
                                  flexible=bool(p4 and getattr(p4.cfg, 'p5', False)))
        if reasons:
            if (not objectives and p4 and p4.cfg.graded_ab and verdict and max_repairs and not seed_sources
                    and not p4.visual_retry and all((candidate / path).is_file() for path in changed)):
                p4.visual_retry = True
                if p7_enabled:
                    p4.rejected_candidates[fingerprint] = dict(status='reverted_ab', verdict=verdict, reasons=reasons)
                retry, seed = p4.recovery(wd, packet, candidate, changed, reasons, verdict, ir, parent_ws=ws)
                return transact(ir=ir, plan=plan, backend=backend, ws=ws, wd=wd / 'visual-repair',
                                packet=retry, allowed=allowed, author=author, judge=judge,
                                before=before, stage=stage, target=target, qm=qm, tier=tier,
                                max_repairs=max_repairs-1, audit_swap=audit_swap, p4=p4, seed_sources=seed)
            return finish('reverted_ab', verdict=verdict, reasons=reasons)
        backup = Path(tmp) / 'previous'
        ws.rename(backup)
        try:
            candidate.rename(ws)
        except BaseException:
            backup.rename(ws)
            raise
        return finish('accepted', verdict=verdict)


def build_hero_refinement_packet(
    *,
    ir: WorldIR,
    prototype_id: str,
    source_ref: str,
    source_code: str,
    real_views: dict[str, str],
    guidance: GuidanceResult | None,
    video_reference: dict | None = None,
    material_previews: dict | None = None,
    grounded_design_delta: dict | None = None,
    design_synthesis_enabled: bool = True,
    edit_grounding_enabled: bool = True,
) -> dict:
    """Assemble the full multi-view Hero Refinement Input: source + whitebox + StyleBible + neighbors + 4 real views + visual target."""
    proto = ir.prototype_map()[prototype_id]
    instances = [n for n in ir.nodes if n.prototype_id == prototype_id]
    regions = {n.region for n in instances}
    neighbors = [
        {'id': n.id, 'region': n.region, 'base': n.base, 'size': n.size, 'yaw': n.yaw}
        for n in ir.nodes
        if n.region in regions and n.prototype_id != prototype_id and n.authoring_mode != 'group'
    ]
    whitebox_constraints = [
        {
            'node_id': n.id,
            'region': n.region,
            'base': n.base,
            'size': n.size,
            'yaw': n.yaw,
            'volumes': [v.model_dump() for v in n.effective_volumes()],
        }
        for n in instances
    ]
    relations = [
        r.model_dump()
        for r in ir.spatial_relations
        if r.subject in {n.id for n in instances} or r.target in {n.id for n in instances}
    ]
    qwen_block = None
    if guidance is not None and guidance.admitted:
        qwen_block = {
            'target_image': str(Path(guidance.bundle_dir) / 'target.png'),
            'admission_tier': guidance.admission.tier,
            'whitebox_has_priority': True,
            'allowed_uses': guidance.admission.allowed_uses,
            'forbidden_uses': guidance.admission.forbidden_uses,
        }
    has_visual = bool(qwen_block or video_reference)
    pkt = {
        'prototype_id': prototype_id,
        'source_ref': source_ref,
        'current_source': source_code,
        'prototype': proto.model_dump(),
        'whitebox_constraints': whitebox_constraints,
        'spatial_relations': relations,
        'style_bible': ir.style_bible.model_dump() if ir.style_bible else None,
        'neighbors': neighbors,
        'real_views': dict(real_views),  # front / back / side / top real 3D renders
        'qwen_reference': qwen_block,
        'video_reference': video_reference,
        'material_previews': material_previews,
        'grounded_design_delta': grounded_design_delta if (design_synthesis_enabled and edit_grounding_enabled) else None,
        'design_synthesis_enabled': design_synthesis_enabled,
        'edit_grounding_enabled': edit_grounding_enabled,
        'visual_advice_mode': (
            'grounded_design_delta'
            if (has_visual and design_synthesis_enabled and edit_grounding_enabled and grounded_design_delta)
            else 'raw_reference_direct'
            if (has_visual and not design_synthesis_enabled)
            else 'ungrounded_visual_advice'
            if (has_visual and not edit_grounding_enabled)
            else 'code_only'
        ),
        'mode': 'render_to_edit' if has_visual else 'code_only',
    }
    return pkt


def refine_hero_prototype(
    *,
    ir: WorldIR,
    plan,
    backend,
    workspace: Path,
    work_dir: Path,
    prototype_id: str,
    source_ref: str,
    author_fn: Callable[[dict, Path], None],
    ab_judge_fn: Callable[[dict[str, str], dict[str, str], dict], BlindABVerdict],
    daemon=None,
    guidance_executor: Callable[[str, str | None, Path], dict | None] | None = None,
    material_previews: dict | None = None,
    design_synthesis_enabled: bool = True,
    edit_grounding_enabled: bool = True,
    quality_map=None,
    max_repairs=0,
    audit_swap=False,
    p4=None,
    focus_instance: str | None = None,
    seed: int = 0,
) -> RefinementOutcome:
    """Execute Stage 4 Hero multi-view refinement with anti-diffusion, L4 gate check and real-3D blind A/B."""
    ws = Path(workspace)
    wd = Path(work_dir)
    wd.mkdir(parents=True, exist_ok=True)
    if source_ref != f'assets/{prototype_id}.py' or prototype_id not in ir.prototype_map():
        raise Failure('invalid_path', source_ref)
    target_file = ws / source_ref
    if not target_file.is_file():
        raise Failure('missing_source', f'Hero prototype source not found: {target_file}')

    # 1. Capture real 4-view (front/back/side/top) renders + masks BEFORE editing.
    focus = (
        focus_instance
        if focus_instance and any(n.id == focus_instance and n.prototype_id == prototype_id for n in ir.nodes)
        else next(n.id for n in ir.nodes if n.prototype_id == prototype_id)
    )
    before_cap = backend.capture_views_and_masks(ws, wd / 'before-views', ir=ir, hero_target=focus)

    # 2. Optional visual guidance (routed strictly through ReferenceRouter when guidance_executor is provided).
    guidance: GuidanceResult | None = None
    video_reference: dict | None = None
    grounded_delta: dict | None = None
    front_img, front_mask = guidance_view(before_cap, [focus])
    if guidance_executor is not None and front_img and Path(front_img).is_file():
        routed = guidance_executor(front_img, front_mask, wd / 'reference')
        if routed:
            guidance = routed.get('guidance')
            video_reference = routed.get('video_reference')
            grounded_delta = routed.get('grounded_design_delta')
    elif daemon is not None and front_img and Path(front_img).is_file():
        proto = ir.prototype_map()[prototype_id]
        guidance = run_visual_guidance(
            daemon,
            dest_dir=wd / 'reference',
            scope='hero_prototype',
            target_id=prototype_id,
            source_image=front_img,
            source_mask=front_mask,
            style_bible=ir.style_bible,
            style_fallback=ir.style,
            visible_context=f'Hero prototype {prototype_id} ({proto.category}) rendered in scene context with neighbors.',
            refinement_focus=f'{proto.brief}. Checks: {", ".join(proto.checks)}.',
            seed=seed,
            max_repairs=max_repairs,
        )

    packet = build_hero_refinement_packet(
        ir=ir,
        prototype_id=prototype_id,
        source_ref=source_ref,
        source_code=target_file.read_text(encoding='utf-8'),
        real_views=before_cap.rgb_paths,
        guidance=guidance,
        video_reference=video_reference,
        material_previews=material_previews,
        grounded_design_delta=grounded_delta,
        design_synthesis_enabled=design_synthesis_enabled,
        edit_grounding_enabled=edit_grounding_enabled,
    )
    write(wd / 'hero-packet.json', {k: v for k, v in packet.items() if k != 'current_source'})

    return transact(
        ir=ir,
        plan=plan,
        backend=backend,
        ws=ws,
        wd=wd,
        packet=packet,
        allowed={source_ref},
        author=author_fn,
        judge=ab_judge_fn,
        before=before_cap,
        stage='hero_refine',
        target=prototype_id,
        qm=quality_map,
        audit_swap=audit_swap,
        p4=p4,
        max_repairs=max_repairs,
        tier=guidance.tier if guidance else ('Video' if video_reference else 'code_only'),
    )
