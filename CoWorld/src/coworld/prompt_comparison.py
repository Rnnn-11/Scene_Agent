"""Read final submissions and compare preregistered pairs for any registered benchmark case."""

import re
from decimal import Decimal
from typing import Literal

from pydantic import Field

from .case_import import load_case
from .contracts import Strict
from .evaluate import native_unrounded_score
from .scene_records import Artifact, verify_artifact
from .workspace import Failure, canonical, digest, read, write


class Submission(Strict):
    group: int = Field(ge=1, le=3)
    side: Literal['native', 'coworld']
    protocol_sha256: str
    harness_commit: str
    status: Literal['delivered', 'system_failed']
    scene: Artifact | None
    judgment: Artifact | None
    gate_report: Artifact
    model_log: Artifact
    model_calls: int = Field(ge=0)
    reference_model_uses: dict[str, int]
    elapsed_s: float = Field(ge=0)
    usd: float | None = Field(ge=0)
    cost_receipt: Artifact | None
    fault_records: list[Artifact]
    temporal_evidence: dict[str, list[Artifact]]


def comparison_report(run, protocol):
    if protocol.get('status') != 'frozen':
        raise Failure('unfrozen_protocol', 'the official comparison requires a frozen protocol')
    groups = protocol['groups']
    pilot = protocol.get('scope') == 'preliminary'
    if groups != (1 if pilot else 3):
        raise Failure('invalid_protocol', 'expected 1 pair for preliminary or 3 pairs for formal comparison')
    case = load_case(protocol['case']['id'])
    if protocol['case']['content_sha256'] != case['content_sha256']:
        raise Failure('invalid_protocol', 'official case hash disagrees with the upstream original')
    commits = {side: protocol['sides'][side]['commit'] for side in ('native', 'coworld')}
    if any(not isinstance(commit, str) or not re.fullmatch(r'[a-f0-9]{40}', commit) for commit in commits.values()):
        raise Failure('invalid_protocol', 'both Harness commits must be pinned')
    protocol_sha = digest(canonical(protocol))
    rows = read(run / 'submissions.json')
    cells = {}
    scores = {}
    count = protocol['case']['must_have_count']
    expected_count = len(case['must_have'])
    if count != expected_count:
        raise Failure('invalid_protocol', f'expected the {expected_count} official must-have items')
    required = [f'must{i}' for i in range(1, count + 1)]
    temporal = set(protocol['required_temporal_evidence'])
    for item in rows:
        cell = Submission.model_validate(item)
        if cell.group > groups:
            raise Failure('invalid_submission', 'group exceeds the frozen pair count')
        key = (cell.group, cell.side)
        if key in cells:
            raise Failure('duplicate_submission', str(key))
        if cell.protocol_sha256 != protocol_sha or cell.harness_commit != commits[cell.side]:
            raise Failure('stale_revision', f'protocol or Harness commit changed for {key}')
        if set(cell.temporal_evidence) != temporal or any(n < 0 for n in cell.reference_model_uses.values()):
            raise Failure('invalid_submission', f'incomplete temporal or model-use record for {key}')
        refs = [cell.scene, cell.judgment, cell.gate_report, cell.model_log, cell.cost_receipt, *cell.fault_records]
        refs.extend(ref for entries in cell.temporal_evidence.values() for ref in entries)
        for ref in (ref for ref in refs if ref is not None):
            verify_artifact(run, ref)
        if cell.usd is not None and cell.cost_receipt is None:
            raise Failure('missing_receipt', f'cannot report a numeric cost for {key}')
        if cell.status == 'system_failed':
            if cell.scene or cell.judgment or not cell.fault_records:
                raise Failure('invalid_submission', f'system failure requires fault evidence and no delivered scene for {key}')
            score, must = Decimal(0), dict.fromkeys(required, 'unverified')
        else:
            if cell.scene is None or cell.judgment is None:
                raise Failure('invalid_submission', f'missing scene or independent judgment for {key}')
            if any(not entries for entries in cell.temporal_evidence.values()):
                raise Failure('missing_evidence', f'temporal evidence or runtime record needed for {key}')
            judgment = read(verify_artifact(run, cell.judgment))
            score = native_unrounded_score(judgment)
            must = {key: judgment['acceptance_results'].get(key, False) for key in required}
        scores[key] = score
        cells[key] = {**cell.model_dump(), 'score': str(score), 'must_have': must,
                      'cost_status': 'verified' if cell.usd is not None else 'not_obtained'}
    pairs = []
    for group in range(1, groups + 1):
        native, coworld = (group, 'native'), (group, 'coworld')
        partial = native not in scores or coworld not in scores
        delta = None if partial else scores[coworld] - scores[native]
        pairs.append({'group': group, 'native': cells.get(native), 'coworld': cells.get(coworld),
                      'delta': str(delta) if delta is not None else None,
                      'outcome': None if delta is None else 'coworld' if delta > 0 else 'native' if delta < 0 else 'tie'})
    complete = len(cells) == 2 * groups
    totals, win = None, None
    if complete:
        totals = {side: sum(scores[(group, side)] for group in range(1, groups + 1)) for side in ('native', 'coworld')}
        win = totals['coworld'] > totals['native']
    result = {'protocol_sha256': protocol_sha, 'status': 'complete' if complete else 'incomplete',
              'groups': pairs, 'score_sums': {k: str(v) for k, v in totals.items()} if complete else None,
              'means': {k: str(v / groups) for k, v in totals.items()} if complete else None,
              'coworld_passed': win if not pilot else None}
    write(run / 'comparison-report.json', result)
    return result
