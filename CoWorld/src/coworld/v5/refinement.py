"""P3 author-only feedback and bounded scheduling."""

from ..workspace import filehash, read


def feedback(outcome, wd, parent, version):
    verdict = outcome.get('ab_verdict') or {}
    decisions = sorted(wd.glob('**/ab-decision.json'), key=lambda p: len(p.parts))
    decision = read(decisions[-1]) if decisions and verdict else {}
    pair = decisions[-1].parent / 'feedback-pair.json' if decision else None
    return dict(
        views=read(pair) if pair and pair.exists() else {},
        target=outcome['target_id'],
        parent=parent,
        committed=version,
        status=outcome['status'],
        changed=outcome['changed_files'],
        candidate=decision.get('candidate'),
        winner=verdict.get('winner'),
        winning_margin=verdict.get('gain'),
        regression=verdict.get('regression'),
        reasons=outcome.get('decision_reasons', []),
        gate_errors=outcome['gate_errors'][:6],
        explanation=verdict.get('reason', '')[:1200],
        remaining=verdict.get('remaining_issues', [])[:6],
        preserve=verdict.get('preserve', [])[:6],
        avoid=verdict.get('avoid', [])[:6],
        next_strategy=verdict.get('next_strategy', '')[:800],
    )


def author_context(outcomes, target, packet, risks):
    allowed = set(packet['allowed_paths'])
    history = [
        o['feedback']
        for o in outcomes
        if 'feedback' in o and (o['target_id'] == target or allowed.intersection(o['changed_files']))
    ]
    return dict(
        packet,
        prior_feedback=history[-2:],
        evidence_gaps=risks.get(target, []),
        revision_instruction=(
            'Current source is authoritative. Preserve verified details. Winning margin is '
            'not candidate gain. After a rollback change strategy, address the specific '
            'cause and never import rejected code. Respect all frozen contracts.'
        ),
    )


def refresh_due(outcomes, checkpoints, limit):
    if sum(k.startswith('inspect-') for k in checkpoints) >= limit:
        return False
    n = len(outcomes)
    last = max((i for i in range(n + 1) if f'p3-reviewed-{i}' in checkpoints), default=0)
    return n - last >= 4 or (n - last >= 3 and all(not o['accepted'] for o in outcomes[-3:]))


def actionable(rows):
    risks = {}
    for row in rows:
        if row['status'] != 'unverified':
            continue
        for item in row['instances']:
            if not item['issues'] or not item['prototype']:
                continue
            risks.setdefault(item['prototype'], []).append(
                dict(
                    requirement=row['index'],
                    subject=item['id'],
                    issues=item['issues'],
                    path=item['path'],
                    max_gap_m=item['max_gap_m'],
                )
            )
    return risks


def retained_sources(run, workspace, traces):
    """Report exact source retention separately from adoption at commit time."""
    rows = []
    for trace in traces:
        if not trace.get('retained_in_committed') or not trace.get('world_revision_after'):
            continue
        version = run / 'versions' / trace['world_revision_after']
        same = []
        changed = []
        for rel in trace['changed_files']:
            old, new = version / rel, workspace / rel
            if (
                old.resolve().is_relative_to((run / 'versions').resolve())
                and new.resolve().is_relative_to(workspace.resolve())
                and old.is_file()
                and new.is_file()
                and filehash(old) == filehash(new)
            ):
                same.append(rel)
            else:
                changed.append(rel)
        rows.append(
            dict(
                request_id=trace['request_id'],
                tx_id=trace['tx_id'],
                unchanged=same,
                changed_or_missing=changed,
            )
        )
    return rows
