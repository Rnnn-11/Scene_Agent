"""Multi-object joint transactions with all-or-nothing commit & rollback (CoWorld V5.3.1 Section 6.4).

Wave 3 extension (disabled by default in Tier-1 Q0-Q3 main table):
- Initiated by the lowest common parent (`parent_owner`) over a frozen read/write scope.
- Read-only neighbors NEVER gain write permission.
- All participating objects edit inside ONE shared isolated candidate backed by
  SingleCandidateTransaction's atomic lock-protected swap.
- Joint verification checks local, regional, global, and motion constraints together.
- If ANY single member fails, writes out-of-scope, or reads a stale version, the ENTIRE
  joint transaction rolls back cleanly with ZERO partial publication.
"""

import ast
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import Field, model_validator

from ..contracts import Strict
from ..workspace import Failure, write
from .transaction import SingleCandidateTransaction

JointStatus = Literal['committed', 'rolled_back', 'disabled']


class JointMemberTask(Strict):
    """One participating object/asset inside a joint transaction."""

    member_id: str = Field(min_length=1)
    allowed_paths: list[str] = Field(min_length=1)
    objective: str = Field(min_length=1)


class JointTransactionSpec(Strict):
    """Frozen scope declared by the lowest common parent before starting a joint transaction."""

    tx_id: str = Field(min_length=1)
    parent_owner: str = Field(min_length=1)
    members: list[JointMemberTask] = Field(min_length=2)
    read_only_neighbors: list[str] = Field(default_factory=list)
    read_only_paths: list[str] = Field(default_factory=list)
    shared_materials: list[str] = Field(default_factory=list)
    regression_views: list[str] = Field(min_length=1)
    read_versions: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode='after')
    def check_disjoint_readonly(self):
        member_ids = [m.member_id for m in self.members]
        if len(member_ids) != len(set(member_ids)):
            raise ValueError('duplicate member_id in joint transaction')
        overlap_ids = set(member_ids) & set(self.read_only_neighbors)
        if overlap_ids:
            raise ValueError(f'read-only neighbors cannot be writable members: {sorted(overlap_ids)}')
        writable = {p for m in self.members for p in m.allowed_paths}
        overlap_paths = writable & set(self.read_only_paths)
        if overlap_paths:
            raise ValueError(f'read-only paths cannot be in writable scope: {sorted(overlap_paths)}')
        return self

    def all_writable_paths(self) -> list[str]:
        return sorted({p for m in self.members for p in m.allowed_paths})


class JointTransactionResult(Strict):
    tx_id: str
    parent_owner: str
    status: JointStatus
    base_revision: str | None = None
    new_revision: str | None = None
    members_executed: list[str] = Field(default_factory=list)
    failed_member: str | None = None
    joint_checks: dict[str, bool] = Field(default_factory=dict)
    reason: str = ''
    journal_path: str | None = None


class JointTransactionCoordinator:
    """Executes multi-object joint transactions atomically via one shared candidate workspace."""

    def __init__(self, *, run_dir: Path, enabled: bool = False):
        self.run_dir = Path(run_dir).resolve()
        self.enabled = enabled
        self.history: list[JointTransactionResult] = []

    def execute_joint(
        self,
        *,
        spec: JointTransactionSpec,
        committed_ws: Path,
        revision_store: Path,
        member_executors: dict[str, Callable[[Path], None]],
        joint_verifier: Callable[[Path], tuple[bool, dict[str, bool], str]],
        updated_dependencies: dict[str, str] | None = None,
    ) -> JointTransactionResult:
        """Run all member edits in one shared candidate and commit atomically or roll back everything."""
        if not self.enabled:
            res = JointTransactionResult(
                tx_id=spec.tx_id,
                parent_owner=spec.parent_owner,
                status='disabled',
                reason='joint_transactions_disabled_escalate_to_parent_replan',
            )
            self._save(res)
            return res

        missing_exec = [m.member_id for m in spec.members if m.member_id not in member_executors]
        if missing_exec:
            raise Failure('missing_joint_executor', f'missing member executors: {missing_exec}')

        tx_dir = self.run_dir / 'v531/joint-tx' / spec.tx_id
        tx = SingleCandidateTransaction(
            tx_dir=tx_dir,
            committed_ws=Path(committed_ws).resolve(),
            revision_store=Path(revision_store).resolve(),
        )
        tx.recover_if_crashed()
        journal = tx.begin(
            tx_id=spec.tx_id,
            allowed_paths=spec.all_writable_paths(),
            read_versions=spec.read_versions,
        )
        base_rev = journal.base_revision
        executed: list[str] = []

        # Execute every member sequentially inside the SAME shared candidate workspace.
        # Per-member scope is enforced strictly so member A cannot modify member B's or read-only files!
        for idx, member in enumerate(spec.members):
            is_last = idx == len(spec.members) - 1
            cand_dir = Path(journal.candidate_dir)
            pre_snapshot = {
                str(p.relative_to(cand_dir)): p.read_bytes()
                for p in sorted(cand_dir.rglob('*'))
                if p.is_file()
            }
            try:
                def _run_member(cdir: Path, m=member):
                    member_executors[m.member_id](cdir)

                def _check_member_scope(cdir: Path, m=member, before=pre_snapshot) -> tuple[bool, str]:
                    after = {
                        str(p.relative_to(cdir)): p.read_bytes()
                        for p in sorted(cdir.rglob('*'))
                        if p.is_file()
                    }
                    touched = sorted(
                        k for k in before.keys() | after.keys() if before.get(k) != after.get(k)
                    )
                    bad = sorted(set(touched) - set(m.allowed_paths))
                    if bad:
                        return False, f'member_{m.member_id}_wrote_outside_scope:{bad}'
                    # Comments and formatting cannot satisfy a member's edit obligation.
                    def substantive(path):
                        if not path.endswith('.py') or path not in before or path not in after:
                            return True
                        return ast.dump(ast.parse(before[path])) != ast.dump(ast.parse(after[path]))

                    if not any(substantive(path) for path in touched):
                        return False, f'empty_member_edit:{m.member_id}'
                    return True, 'ok'

                tx.apply_step(
                    f'member:{member.member_id}',
                    _run_member,
                    complete_for_quality=is_last,
                    safety_check_fn=_check_member_scope,
                )
                executed.append(member.member_id)
            except Exception as exc:
                # Any single member failure rolls back the ENTIRE joint transaction (zero partial commit!).
                cur_j = tx.load_journal()
                if cur_j.status not in ('rolled_back', 'aborted', 'committed'):
                    tx.rollback(reason=f'member_failed:{member.member_id}:{exc}')
                res = JointTransactionResult(
                    tx_id=spec.tx_id,
                    parent_owner=spec.parent_owner,
                    status='rolled_back',
                    base_revision=base_rev,
                    members_executed=executed,
                    failed_member=member.member_id,
                    reason=f'member_failed:{member.member_id}:{exc}',
                    journal_path=str(tx.journal_path),
                )
                self._save(res)
                return res

        # Joint verification (local + regional + global + motion) + atomic commit.
        mandatory_checks = ('local', 'regional', 'global', 'motion')
        checks_holder: dict[str, Any] = {}

        def _verify_joint(cdir: Path) -> tuple[bool, str]:
            ok, checks, msg = joint_verifier(cdir)
            checks_dict = {str(k): bool(v) for k, v in (checks or {}).items()}
            checks_holder['checks'] = checks_dict
            missing = [k for k in mandatory_checks if k not in checks_dict]
            if missing:
                return False, f'missing_mandatory_joint_checks:{missing}'
            failed = [k for k, v in checks_dict.items() if not v]
            if failed:
                return False, f'joint_checks_failed:{failed}:{msg}'
            if not ok:
                return False, msg or 'joint_verifier_rejected'
            return True, msg or 'joint_verification_passed'

        try:
            done = tx.commit(verify_fn=_verify_joint, updated_dependencies=updated_dependencies)
            res = JointTransactionResult(
                tx_id=spec.tx_id,
                parent_owner=spec.parent_owner,
                status='committed',
                base_revision=base_rev,
                new_revision=done.new_revision,
                members_executed=executed,
                joint_checks=checks_holder.get('checks', {}),
                reason='joint_verification_passed',
                journal_path=str(tx.journal_path),
            )
        except Failure as exc:
            res = JointTransactionResult(
                tx_id=spec.tx_id,
                parent_owner=spec.parent_owner,
                status='rolled_back',
                base_revision=base_rev,
                members_executed=executed,
                joint_checks=checks_holder.get('checks', {}),
                reason=f'{exc.code}:{exc}',
                journal_path=str(tx.journal_path),
            )
        self._save(res)
        return res

    def _save(self, res: JointTransactionResult) -> None:
        self.history.append(res)
        write(
            self.run_dir / 'v531/joint-transactions.json',
            {'enabled': self.enabled, 'count': len(self.history), 'results': [r.model_dump() for r in self.history]},
        )
