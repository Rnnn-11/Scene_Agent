"""Single-candidate multi-step edit transaction with crash recovery and stale commit rejection.

Implements CoWorld V5.3.1 Section 1.1 & Section 7.4:
- One isolated candidate workspace per transaction.
- Intermediate steps check execution safety, write scope, and recoverability only
  (e.g., removing old windows before inserting new ones); quality comparison runs
  only after completeness is restored.
- Persistent tx-journal.json records base revision, read dependency versions,
  allowed write scope, step checkpoints, and rollback pointer.
- Interrupted transactions (open / stepping / verifying) recover cleanly without
  mutating the committed baseline.
- Commit checks current committed revision & read dependency versions; stale
  commits are strictly rejected.
"""

import shutil
import time
from pathlib import Path
from typing import Callable, Literal

from pydantic import Field

from ..contracts import Strict
from ..workspace import Failure, canonical, digest, filehash, read, write

TxStatus = Literal['open', 'stepping', 'verifying', 'committed', 'rolled_back', 'aborted']


class TxStepRecord(Strict):
    step_index: int = Field(ge=0)
    name: str = Field(min_length=1)
    changed_files: list[str] = Field(default_factory=list)
    safety_passed: bool = True
    complete_for_quality: bool = False
    note: str = ''
    timestamp: float = 0.0


class TransactionJournal(Strict):
    tx_id: str = Field(min_length=1)
    base_revision: str = Field(min_length=1)
    read_versions: dict[str, str] = Field(default_factory=dict)
    allowed_paths: list[str] = Field(min_length=1)
    candidate_dir: str = Field(min_length=1)
    rollback_dir: str = Field(min_length=1)
    status: TxStatus = 'open'
    steps: list[TxStepRecord] = Field(default_factory=list)
    new_revision: str | None = None
    abort_reason: str | None = None


def _workspace_hashes(ws: Path) -> dict[str, str]:
    result = {}
    for p in sorted(ws.rglob('*')):
        if p.is_symlink():
            raise Failure('invalid_workspace', f'symlink forbidden in transaction: {p.name}')
        if p.is_file():
            result[str(p.relative_to(ws))] = filehash(p)
    return result


def _copy_dir(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


class SingleCandidateTransaction:
    """Manages one multi-step isolated candidate transaction against a committed workspace."""

    def __init__(
        self,
        *,
        tx_dir: Path,
        committed_ws: Path,
        revision_store: Path,
    ):
        self.tx_dir = Path(tx_dir).resolve()
        self.committed_ws = Path(committed_ws).resolve()
        self.revision_store = Path(revision_store).resolve()
        self.journal_path = self.tx_dir / 'tx-journal.json'

    def _current_state(self) -> dict:
        if not self.revision_store.is_file():
            raise Failure('missing_revision_store', str(self.revision_store))
        return read(self.revision_store)

    def _save_journal(self, journal: TransactionJournal) -> None:
        write(self.journal_path, journal.model_dump())

    def load_journal(self) -> TransactionJournal:
        return TransactionJournal.model_validate(read(self.journal_path))

    def begin(
        self,
        *,
        tx_id: str,
        allowed_paths: list[str],
        read_versions: dict[str, str] | None = None,
    ) -> TransactionJournal:
        """Open a new isolated candidate transaction snapshotting current committed revision."""
        if self.journal_path.exists():
            existing = self.load_journal()
            if existing.status in ('open', 'stepping', 'verifying'):
                raise Failure('transaction_in_progress', f'unrecovered transaction {existing.tx_id}')
        state = self._current_state()
        base_rev = state['revision']
        dep_versions = dict(state.get('dependencies', {}))
        if read_versions:
            dep_versions.update(read_versions)

        self.tx_dir.mkdir(parents=True, exist_ok=True)
        cand = self.tx_dir / 'candidate'
        rollback = self.tx_dir / 'rollback'
        _copy_dir(self.committed_ws, cand)
        _copy_dir(self.committed_ws, rollback)

        journal = TransactionJournal(
            tx_id=tx_id,
            base_revision=base_rev,
            read_versions=dep_versions,
            allowed_paths=sorted(set(allowed_paths)),
            candidate_dir=str(cand),
            rollback_dir=str(rollback),
            status='open',
        )
        self._save_journal(journal)
        return journal

    def apply_step(
        self,
        name: str,
        step_fn: Callable[[Path], None],
        *,
        complete_for_quality: bool = False,
        safety_check_fn: Callable[[Path], tuple[bool, str]] | None = None,
    ) -> TransactionJournal:
        """Execute one intermediate or final edit step inside the isolated candidate.

        Intermediate steps enforce write-scope & execution safety without triggering
        premature quality rejection.
        """
        journal = self.load_journal()
        if journal.status not in ('open', 'stepping'):
            raise Failure('invalid_transaction_state', f'cannot step in state {journal.status}')
        cand = Path(journal.candidate_dir)
        before_hashes = _workspace_hashes(cand)
        base_hashes = _workspace_hashes(Path(journal.rollback_dir))

        journal = journal.model_copy(update={'status': 'stepping'})
        self._save_journal(journal)

        step_fn(cand)
        after_hashes = _workspace_hashes(cand)
        changed_from_base = sorted(
            k for k in base_hashes.keys() | after_hashes.keys() if base_hashes.get(k) != after_hashes.get(k)
        )
        allowed = set(journal.allowed_paths)
        unauthorized = sorted(set(changed_from_base) - allowed)
        if unauthorized:
            # Unauthorized write inside transaction immediately aborts & rolls back candidate.
            self.rollback(reason=f'unauthorized_write:{unauthorized}')
            raise Failure('unauthorized_write', f'out-of-scope edits: {unauthorized}')

        safety_ok, note = (True, '')
        if safety_check_fn is not None:
            safety_ok, note = safety_check_fn(cand)
            if not safety_ok:
                # Restore candidate to pre-step state? Keep journal recoverable; caller may retry or rollback.
                step_rec = TxStepRecord(
                    step_index=len(journal.steps),
                    name=name,
                    changed_files=sorted(
                        k for k in before_hashes.keys() | after_hashes.keys()
                        if before_hashes.get(k) != after_hashes.get(k)
                    ),
                    safety_passed=False,
                    complete_for_quality=False,
                    note=note,
                    timestamp=time.time(),
                )
                journal = journal.model_copy(update={'steps': [*journal.steps, step_rec]})
                self._save_journal(journal)
                raise Failure('step_safety_failed', note or name)

        step_changed = sorted(
            k for k in before_hashes.keys() | after_hashes.keys() if before_hashes.get(k) != after_hashes.get(k)
        )
        step_rec = TxStepRecord(
            step_index=len(journal.steps),
            name=name,
            changed_files=step_changed,
            safety_passed=True,
            complete_for_quality=complete_for_quality,
            note=note,
            timestamp=time.time(),
        )
        journal = journal.model_copy(update={'steps': [*journal.steps, step_rec]})
        self._save_journal(journal)
        return journal

    def commit(
        self,
        *,
        verify_fn: Callable[[Path], tuple[bool, str]],
        updated_dependencies: dict[str, str] | None = None,
    ) -> TransactionJournal:
        """Verify completeness, check for stale parent/dependencies, then atomically commit."""
        journal = self.load_journal()
        if journal.status not in ('open', 'stepping', 'verifying'):
            raise Failure('invalid_transaction_state', f'cannot commit in state {journal.status}')
        if not journal.steps or not journal.steps[-1].complete_for_quality:
            raise Failure('incomplete_transaction', 'final step must mark complete_for_quality=True before commit')

        # 1. Check stale revision & dependency versions BEFORE touching committed workspace.
        state = self._current_state()
        if state['revision'] != journal.base_revision:
            self.rollback(reason=f"stale_base_revision:{journal.base_revision}!={state['revision']}")
            raise Failure(
                'stale_revision',
                f"committed revision advanced from {journal.base_revision} to {state['revision']}",
            )
        current_deps = state.get('dependencies', {})
        for dep_key, expected_ver in journal.read_versions.items():
            if current_deps.get(dep_key) != expected_ver:
                self.rollback(reason=f'stale_dependency:{dep_key}')
                raise Failure(
                    'stale_revision',
                    f"dependency {dep_key} changed: read {expected_ver}, current {current_deps.get(dep_key)}",
                )

        journal = journal.model_copy(update={'status': 'verifying'})
        self._save_journal(journal)

        cand = Path(journal.candidate_dir)
        ok, reason = verify_fn(cand)
        if not ok:
            self.rollback(reason=f'verification_failed:{reason}')
            raise Failure('verification_failed', reason)

        # 2. Re-check revision right before atomic promotion.
        state_now = self._current_state()
        if state_now['revision'] != journal.base_revision:
            self.rollback(reason='stale_revision_race')
            raise Failure('stale_revision', 'committed revision changed during verification')

        # 3. Promote candidate into committed workspace and advance revision store.
        cand_hashes = _workspace_hashes(cand)
        new_rev = digest(canonical([journal.base_revision, cand_hashes]))[:16]
        _copy_dir(cand, self.committed_ws)
        new_deps = dict(current_deps)
        if updated_dependencies:
            new_deps.update(updated_dependencies)
        write(
            self.revision_store,
            {
                'revision': new_rev,
                'parent_revision': journal.base_revision,
                'tx_id': journal.tx_id,
                'dependencies': new_deps,
                'workspace_hashes': cand_hashes,
            },
        )
        journal = journal.model_copy(update={'status': 'committed', 'new_revision': new_rev})
        self._save_journal(journal)
        return journal

    def rollback(self, *, reason: str = 'manual_rollback') -> TransactionJournal:
        """Restore committed baseline integrity and mark transaction rolled_back."""
        journal = self.load_journal()
        rollback_dir = Path(journal.rollback_dir)
        # Ensure committed workspace still matches rollback snapshot if commit never finished.
        if journal.status != 'committed' and rollback_dir.is_dir():
            if _workspace_hashes(self.committed_ws) != _workspace_hashes(rollback_dir):
                _copy_dir(rollback_dir, self.committed_ws)
        journal = journal.model_copy(update={'status': 'rolled_back', 'abort_reason': reason})
        self._save_journal(journal)
        return journal

    def recover_if_crashed(self) -> TransactionJournal | None:
        """Recover from a crash while open/stepping/verifying by rolling back cleanly."""
        if not self.journal_path.exists():
            return None
        journal = self.load_journal()
        if journal.status in ('open', 'stepping', 'verifying'):
            return self.rollback(reason=f'crash_recovery_from_{journal.status}')
        return journal
