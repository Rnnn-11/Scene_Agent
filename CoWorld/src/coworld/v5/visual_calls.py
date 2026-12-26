"""Bound visual requests without dropping evidence or changing A/B ordering."""

import json

from PIL import Image

from ..optimization import BlindABVerdict
from ..workspace import read


class SplitComparison(Exception):
    """Release the serial invocation lock before dispatching smaller pairs."""


_TRANSIENT_FAILURE_MARKERS = (
    'stream disconnected before completion',
    '429 too many requests',
    'too many requests',
    'rate limit',
    '500 internal server error',
    '502 bad gateway',
    '503 service unavailable',
    '504 gateway timeout',
    'connection reset',
)


def _terminal_failed_reason(log) -> str | None:
    """Return terminal failure reason when a call failed cleanly without completing or writing a receipt."""
    if (log / 'receipt.json').exists() or not all(
        (log / name).is_file() for name in ('events.jsonl', 'invocation.json', 'pending.json')
    ):
        return None
    invocation = read(log / 'invocation.json')
    pending = read(log / 'pending.json')
    if (
        invocation.get('status') != 'failed'
        or not invocation.get('exit')
        or not invocation.get('key')
        or invocation['key'] != pending.get('key')
    ):
        return None
    events = [json.loads(line) for line in (log / 'events.jsonl').read_text().splitlines() if line.strip()]
    if not events or any(e.get('type') == 'turn.completed' for e in events):
        return None
    last = events[-1]
    if last.get('type') != 'turn.failed':
        return None
    return str(last.get('reason') or '')


def transient_rate_limit_or_5xx(log) -> bool:
    """True when a terminal CLI failure was a confirmed transient 429/5xx/network error."""
    reason = (_terminal_failed_reason(log) or '').lower()
    if not reason:
        return False
    return any(m in reason for m in _TRANSIENT_FAILURE_MARKERS[1:])


def disconnected(log):
    """Require a terminal CLI failure (stream disconnect or transient 429/5xx), never uncertain/pending."""
    reason = (_terminal_failed_reason(log) or '').lower()
    if not reason:
        return False
    return any(m in reason for m in _TRANSIENT_FAILURE_MARKERS)


def combine(rows):
    winners = {v.winner for v in rows if v.winner != 'tie'}
    # Check each batch before aggregation: minima from different views cannot be paired.
    losses = [f'Batch {i}: {item}' for i, v in enumerate(rows, 1) for item in v.paired_losses()]
    regression = bool(losses) or any(v.regression for v in rows)
    winner = next(iter(winners)) if len(winners) == 1 else 'tie'
    accepted = (
        winner != 'tie'
        and not regression
        and all(v.accepted and v.gain > 0 for v in rows if v.winner == winner)
    )
    scores = {}
    for dim in ('geometry', 'material', 'spatial', 'motion'):
        vals = [getattr(v, dim) for v in rows if v.winner == winner and getattr(v, dim) is not None]
        scores[dim] = min(vals) if accepted and vals else None
    return BlindABVerdict(
        winner=winner,
        accepted=accepted,
        regression=regression,
        gain=min((v.gain for v in rows if v.winner == winner), default=0) if accepted else 0,
        remaining_issues=list(dict.fromkeys(issue for v in rows for issue in v.remaining_issues)),
        reason=' | '.join([f'Batch {i + 1} {v.winner} {v.reason}' for i, v in enumerate(rows)] + losses),
        preserve=list(dict.fromkeys(x for v in rows for x in v.preserve)),
        avoid=list(dict.fromkeys(x for v in rows for x in v.avoid)),
        next_strategy=' | '.join(v.next_strategy for v in rows if v.next_strategy),
        **scores,
    )


def sheets(paths, labels, root):
    """Losslessly tile large sets of small renders. Keep view IDs in the prompt."""
    output, layout = [], []
    for start in range(0, len(paths), 9):
        group = paths[start : start + 9]
        sizes = []
        for path in group:
            with Image.open(path) as img:
                sizes.append(img.size)
        width, height = map(max, zip(*sizes))
        cols = min(3, len(group))
        canvas = Image.new('RGB', (cols * width, ((len(group) + cols - 1) // cols) * height))
        for i, path in enumerate(group):
            with Image.open(path) as img:
                canvas.paste(img, ((i % cols) * width, (i // cols) * height))
        dest = root / f'sheet-{start:03d}.png'
        canvas.save(dest)
        output.append(dest)
        layout.append({'columns': cols, 'row_major_view_ids': labels[start : start + len(group)]})
    return output, layout


def coverage_summary(coverage, names):
    """Keep detailed per-mesh measurements local. View indexes refer to this batch."""
    summary = {}
    for key, row in coverage.items():
        per_view = row['per_view']
        visible = [(i, per_view.get(v, 0)) for i, v in enumerate(names) if per_view.get(v, 0) > 0]
        components = row.get('components', {})
        summary[key] = {
            'visible_views': len(visible),
            'pixels': sum(n for _, n in visible),
            'verified_views': sum(n >= 512 for _, n in visible),
            'top_view_index_pixels': sorted(visible, key=lambda item: -item[1])[:4],
            'components_total': len(components),
            'components_verified': sum(
                any(c['per_view'].get(v, 0) >= 64 for v in names) for c in components.values()
            ),
        }
    return summary


def merge_inspections(batches):
    """Retain the weakest observed score per dimension and distinct visible issues."""
    merged = {}
    for batch in batches:
        for key, row in batch.items():
            result = merged.setdefault(key, dict(row, issues=[]))
            for dim in ('geometry', 'material', 'spatial', 'motion'):
                val = row.get(dim)
                if val is not None and (result.get(dim) is None or val < result[dim]):
                    result[dim] = val
            result['issues'] = list(dict.fromkeys(result['issues'] + row.get('issues', [])))
    return merged
