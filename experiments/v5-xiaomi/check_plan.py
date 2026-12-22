"""Read saved plan-repair artifacts without invoking a model or changing the run."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2] / 'CoWorld'
sys.path.insert(0, str(ROOT / 'src'))

from coworld.v5.live_drivers import Proposal
from coworld.v5.local_patch import region_translation_bounds, translation_scope
from coworld.v5.plan_normalize import normalize
from coworld.world.massing import ir_conflicts


def diagnose(record):
    proposal = Proposal.model_validate(record['proposal'])
    ir = proposal.ir
    conflicts = ir_conflicts(ir, proposal.plan, cameras=ir.camera_graph)
    _, remaining, actions = normalize(proposal, conflicts)
    allowed, locked = translation_scope(ir, conflicts)
    bounds = region_translation_bounds(proposal, conflicts)
    attempted = (record.get('patch') or {}).get('translations', {})
    return {
        'normalization': actions,
        'remaining': dict(Counter(e['kind'] for e in remaining)),
        'remaining_ids': [e['ids'] for e in remaining],
        'counts': dict(Counter(e['kind'] for e in conflicts)),
        'matches_saved_conflicts': conflicts == record['conflicts'],
        'rejected_translations': {
            k: locked.get(k, 'unknown or unrelated') for k in attempted if k not in allowed
        } if 'error' in record['feedback'] else {},
        'locked_in_conflict': locked,
        'too_large_for_region': sorted(k for k, v in bounds.items() if not v['fits']),
        'outside_locked': sorted(locked.keys() & bounds.keys()),
        'regions': {r.id: [r.center, r.extents] for r in proposal.plan.regions},
        'examples': [next(e for e in conflicts if e['kind'] == kind)
                     for kind in sorted({e['kind'] for e in conflicts})],
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    args = parser.parse_args()
    paths = sorted((ROOT / 'runs' / args.run / 'optimization').glob('plan-patch-*.json'))
    if not paths:
        raise SystemExit('No saved plan patches found')
    for path in paths:
        print(path.name, json.dumps(diagnose(json.loads(path.read_text())), ensure_ascii=False))
