"""Bound visual requests without dropping evidence or changing A/B ordering."""

import json

from PIL import Image

from ..optimization import BlindABVerdict
from ..workspace import read


class SplitComparison(Exception):
    """Release the serial invocation lock before dispatching smaller pairs."""


def disconnected(log):
    """Require a terminal CLI failure, never just a reconnect or pending record."""
    if (log / 'receipt.json').exists() or not all(
        (log / name).is_file() for name in ('events.jsonl', 'invocation.json', 'pending.json')
    ):
        return False
    invocation = read(log / 'invocation.json')
    pending = read(log / 'pending.json')
    if (
        invocation.get('status') != 'failed'
        or not invocation.get('exit')
        or not invocation.get('key')
        or invocation['key'] != pending.get('key')
    ):
        return False
    events = [json.loads(line) for line in (log / 'events.jsonl').read_text().splitlines()]
    return bool(
        events
        and events[-1].get('type') == 'turn.failed'
        and 'stream disconnected before completion' in events[-1].get('reason', '')
        and not any(e.get('type') == 'turn.completed' for e in events)
    )


def combine(rows):
    winners = {v.winner for v in rows if v.winner != 'tie'}
    regression = any(v.regression for v in rows)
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
        reason=' | '.join(f'Batch {i + 1} {v.winner} {v.reason}' for i, v in enumerate(rows)),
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
