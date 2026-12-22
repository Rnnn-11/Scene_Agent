"""Single-candidate multi-step edit transaction with crash recovery and stale commit rejection.

Implements CoWorld V5.3.1 Section 1.1 & Section 7.4:
- One isolated candidate workspace per transaction.
- Intermediate steps check execution safety, write scope, and recoverability only;
  quality comparison runs only after completeness is restored.
- Stale/rejected transactions ONLY discard their own candidate directory and NEVER
  modify the committed workspace (preventing clobbering newer committed revisions).
- Lock-protected atomic commit via staged sibling rename + persistent commit-intent
  log so mid-commit crashes recover cleanly with 100% revision/hash consistency.
"""

import shutil
import time
from pathlib import Path
from typing import Callable, Literal

from pydantic import Field

from ..contracts import Strict
from ..workspace import Failure, canonical, digest, filehash, lock, read, write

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


def recover_commit_intent(committed_ws: Path, revision_store: Path) -> dict | None:
    """Recover an interrupted atomic directory swap recorded in commit-intent.json.

    Guarantees committed_ws contents and revision_store['workspace_hashes'] agree.
    """
    committed_ws = Path(committed_ws).resolve()
    revision_store = Path(revision_store).resolve()
    intent_path = revision_store.parent / '.tx-commit-intent.json'
    if not intent_path.is_file():
        return None
    with lock(revision_store.parent / '.tx-commit.lock'):
        if not intent_path.is_file():
            return None
        intent = read(intent_path)
        stage_dir = Path(intent['stage_dir'])
        backup_dir = Path(intent['backup_dir'])
        target_state = intent['new_state']
        target_hashes = target_state['workspace_hashes']

        # Case 1: Swap completed and committed_ws already holds the staged target -> finish metadata write.
        if committed_ws.is_dir() and _workspace_hashes(committed_ws) == target_hashes:
            write(revision_store, target_state)
            if backup_dir.exists():
                shutil.rmtree(backup_dir)
            if stage_dir.exists():
                shutil.rmtree(stage_dir)
            intent_path.unlink(missing_ok=True)
            return {'action': 'completed_forward', 'revision': target_state['revision']}

        # Case 2: Swap moved committed_ws to backup_dir, then crashed before stage_dir -> committed_ws.
        if not committed_ws.exists() and stage_dir.is_dir() and _workspace_hashes(stage_dir) == target_hashes:
            stage_dir.rename(committed_ws)
            write(revision_store, target_state)
            if backup_dir.exists():
                shutil.rmtree(backup_dir)
            intent_path.unlink(missing_ok=True)
            return {'action': 'completed_swap_forward', 'revision': target_state['revision']}

        # Case 3: Crash before swap or stage corrupted -> restore backup_dir if committed_ws missing.
        if not committed_ws.exists() and backup_dir.is_dir():
            backup_dir.rename(committed_ws)
        if stage_dir.exists():
            shutil.rmtree(stage_dir)
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
        intent_path.unlink(missing_ok=True)
        return {'action': 'rolled_back_intent', 'revision': read(revision_store)['revision']}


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
        self.commit_lock_path = self.revision_store.parent / '.tx-commit.lock'
        self.commit_intent_path = self.revision_store.parent / '.tx-commit-intent.json'

    def _current_state(self) -> dict:
        recover_commit_intent(self.committed_ws, self.revision_store)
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
        with lock(self.commit_lock_path):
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
        """Execute one intermediate or final edit step inside the isolated candidate."""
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
            self.rollback(reason=f'unauthorized_write:{unauthorized}')
            raise Failure('unauthorized_write', f'out-of-scope edits: {unauthorized}')

        safety_ok, note = (True, '')
        if safety_check_fn is not None:
            safety_ok, note = safety_check_fn(cand)
            if not safety_ok:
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

    def _validate_not_stale(self, journal: TransactionJournal, state: dict) -> str | None:
        if state['revision'] != journal.base_revision:
            return f"stale_base_revision:{journal.base_revision}!={state['revision']}"
        current_deps = state.get('dependencies', {})
        for dep_key, expected_ver in journal.read_versions.items():
            if current_deps.get(dep_key) != expected_ver:
                return f"stale_dependency:{dep_key}({expected_ver}!={current_deps.get(dep_key)})"
        return None

    def commit(
        self,
        *,
        verify_fn: Callable[[Path], tuple[bool, str]],
        updated_dependencies: dict[str, str] | None = None,
        _simulate_crash_point: Literal['after_intent', 'after_backup_rename'] | None = None,
    ) -> TransactionJournal:
        """Verify completeness, check stale parent & read dependencies, then atomically swap under lock."""
        journal = self.load_journal()
        if journal.status not in ('open', 'stepping', 'verifying'):
            raise Failure('invalid_transaction_state', f'cannot commit in state {journal.status}')
        if not journal.steps or not journal.steps[-1].complete_for_quality:
            raise Failure('incomplete_transaction', 'final step must mark complete_for_quality=True before commit')

        # 1. Pre-verification stale check (never touches committed_ws).
        state = self._current_state()
        stale_reason = self._validate_not_stale(journal, state)
        if stale_reason:
            self.rollback(reason=stale_reason)
            raise Failure('stale_revision', stale_reason)

        journal = journal.model_copy(update={'status': 'verifying'})
        self._save_journal(journal)

        cand = Path(journal.candidate_dir)
        ok, reason = verify_fn(cand)
        if not ok:
            self.rollback(reason=f'verification_failed:{reason}')
            raise Failure('verification_failed', reason)

        # 2. Locked final stale check + staged atomic swap + commit-intent log.
        with lock(self.commit_lock_path):
            state_now = self._current_state()
            stale_now = self._validate_not_stale(journal, state_now)
            if stale_now:
                self.rollback(reason=stale_now)
                raise Failure('stale_revision', stale_now)

            cand_hashes = _workspace_hashes(cand)
            new_rev = digest(canonical([journal.base_revision, cand_hashes]))[:16]
            new_deps = dict(state_now.get('dependencies', {}))
            if updated_dependencies:
                new_deps.update(updated_dependencies)
            new_state = {
                'revision': new_rev,
                'parent_revision': journal.base_revision,
                'tx_id': journal.tx_id,
                'dependencies': new_deps,
                'workspace_hashes': cand_hashes,
            }

            stage_dir = self.committed_ws.parent / f'.stage-{journal.tx_id}-{new_rev}'
            backup_dir = self.committed_ws.parent / f'.backup-{journal.tx_id}-{journal.base_revision}'
            _copy_dir(cand, stage_dir)
            if backup_dir.exists():
                shutil.rmtree(backup_dir)

            write(
                self.commit_intent_path,
                {
                    'tx_id': journal.tx_id,
                    'base_revision': journal.base_revision,
                    'new_revision': new_rev,
                    'stage_dir': str(stage_dir),
                    'backup_dir': str(backup_dir),
                    'new_state': new_state,
                },
            )
            if _simulate_crash_point == 'after_intent':
                raise RuntimeError('simulated_crash_after_intent')

            self.committed_ws.rename(backup_dir)
            if _simulate_crash_point == 'after_backup_rename':
                raise RuntimeError('simulated_crash_after_backup_rename')

            stage_dir.rename(self.committed_ws)
            write(self.revision_store, new_state)
            self.commit_intent_path.unlink(missing_ok=True)
            shutil.rmtree(backup_dir, ignore_errors=True)

        journal = journal.model_copy(update={'status': 'committed', 'new_revision': new_rev})
        self._save_journal(journal)
        return journal

    def rollback(self, *, reason: str = 'manual_rollback') -> TransactionJournal:
        """Discard ONLY this transaction's candidate directory. NEVER mutates committed_ws."""
        journal = self.load_journal()
        cand = Path(journal.candidate_dir)
        if cand.exists():
            shutil.rmtree(cand, ignore_errors=True)
        journal = journal.model_copy(update={'status': 'rolled_back', 'abort_reason': reason})
        self._save_journal(journal)
        return journal

    def recover_if_crashed(self) -> TransactionJournal | None:
        """Recover any interrupted commit-intent swap first, then discard incomplete candidate."""
        recover_commit_intent(self.committed_ws, self.revision_store)
        if not self.journal_path.exists():
            return None
        journal = self.load_journal()
        if journal.status in ('open', 'stepping', 'verifying'):
            # If our own commit-intent was completed forward during recovery, reflect committed state.
            state = read(self.revision_store) if self.revision_store.is_file() else {}
            if state.get('tx_id') == journal.tx_id and state.get('parent_revision') == journal.base_revision:
                journal = journal.model_copy(
                    update={'status': 'committed', 'new_revision': state['revision']}
                )
                self._save_journal(journal)
                return journal
            return self.rollback(reason=f'crash_recovery_from_{journal.status}')
        return journal
