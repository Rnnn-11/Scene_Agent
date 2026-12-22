"""Generic RoleTaskRunner with max_llm_concurrency=1, 0-LLM Inspector ban, and Q0 zero-WM guard.

Implements CoWorld V5.3.1 Sections 7.1, 11.1, and 11.2:
- One unified RoleTaskRunner parameterized by RoleSpec (never 11 separate orchestrators).
- Inspector is permanently locked to deterministic script execution (zero LLM calls,
  zero generative reference requests).
- Q0 (code-only) strictly disables wm0..wm3, sets query_policy='off', clears generative
  backend bindings, and rejects any generative visual reference attempt.
"""

from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import Field, model_validator

from ..contracts import Strict
from ..workspace import Failure, lock

RoleName = Literal[
    'Planner',
    'Architect',
    'ArtDirector',
    'EnvironmentDesigner',
    'DesignSynthesizer',
    'Builder',
    'TransitionAgent',
    'AnimationAgent',
    'Inspector',
    'Critic',
    'RepairAgent',
]
QueryPolicy = Literal['off', 'scheduled', 'active', 'hybrid']
ExperimentGroup = Literal['Q0', 'Q1', 'Q2', 'Q3', 'E0', 'E1', 'E2', 'E3']

FORBIDDEN_INSPECTOR_TOOLS = frozenset({'llm_call', 'request_design_reference', 'generate_image', 'generate_video'})


class ExperimentPolicy(Strict):
    """Pre-registered experiment group permissions & shared paired_q limits."""

    group: ExperimentGroup = 'Q0'
    query_policy: QueryPolicy = 'off'
    wm0: bool = False
    wm1: bool = False
    wm2: bool = False
    wm3: bool = False
    allow_image: bool = False
    allow_video: bool = False
    image_backend: str | None = None
    video_backend: str | None = None
    max_inspection_rounds: int = Field(default=6, ge=1)
    max_repair_rounds: int = Field(default=6, ge=1)
    max_candidate_commits: int = Field(default=12, ge=1)

    @model_validator(mode='after')
    def enforce_group_invariants(self):
        if self.group in ('Q0', 'E0'):
            if self.query_policy != 'off' or any((self.wm0, self.wm1, self.wm2, self.wm3)):
                raise ValueError(f'{self.group} must keep query_policy=off and wm0..wm3=False')
            if self.allow_image or self.allow_video or self.image_backend or self.video_backend:
                raise ValueError(f'{self.group} must clear all generative modality and backend bindings')
        return self

    def allows_wm_stage(self, purpose: Literal['WM0', 'WM1', 'WM2', 'WM3']) -> bool:
        if self.query_policy == 'off':
            return False
        return bool(getattr(self, purpose.lower()))


class RoleSpec(Strict):
    """Declarative role contract consumed by the single generic RoleTaskRunner."""

    role: RoleName
    prompt_instructions: str = Field(min_length=1)
    allowed_tools: list[str] = Field(default_factory=list)
    writable_scope: list[str] = Field(default_factory=list)
    requires_llm: bool = True

    @model_validator(mode='after')
    def enforce_inspector_zero_llm(self):
        if self.role == 'Inspector':
            if self.requires_llm:
                raise ValueError('Inspector must be a deterministic script with requires_llm=False')
            bad = sorted(set(self.allowed_tools) & FORBIDDEN_INSPECTOR_TOOLS)
            if bad:
                raise ValueError(f'Inspector is forbidden from LLM/WM tools: {bad}')
        return self


class RoleTaskResult(Strict):
    role: RoleName
    task_id: str
    status: Literal['ok', 'blocked', 'rejected']
    used_llm: bool = False
    wm_requests: int = 0
    output: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class RoleTaskRunner:
    """Single generic execution harness for all V5.3.1 roles with strict concurrency & Q0 guards."""

    def __init__(
        self,
        *,
        run_dir: Path,
        policy: ExperimentPolicy,
        max_llm_concurrency: int = 1,
    ):
        if max_llm_concurrency < 1:
            raise ValueError('max_llm_concurrency must be >= 1')
        self.run_dir = Path(run_dir).resolve()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.policy = policy
        self.max_llm_concurrency = max_llm_concurrency
        self.llm_calls_by_role: dict[str, int] = {}
        self.inspector_llm_calls: int = 0
        self.generative_wm_requests: int = 0
        self.rejected_wm_requests: int = 0

    def request_design_reference(
        self,
        *,
        role: RoleSpec,
        purpose: Literal['WM0', 'WM1', 'WM2', 'WM3'],
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Central gate for any generative visual reference request (strictly blocked for Inspector & Q0)."""
        if role.role == 'Inspector' or 'request_design_reference' not in role.allowed_tools:
            self.rejected_wm_requests += 1
            raise Failure('unauthorized_wm_request', f'{role.role} is not permitted to request {purpose}')
        if not self.policy.allows_wm_stage(purpose):
            self.rejected_wm_requests += 1
            raise Failure(
                'wm_disabled_by_policy',
                f'{purpose} denied under group={self.policy.group}, query_policy={self.policy.query_policy}',
            )
        self.generative_wm_requests += 1
        return {'status': 'authorized', 'purpose': purpose, 'payload': payload}

    def run_task(
        self,
        *,
        spec: RoleSpec,
        task_id: str,
        context: dict[str, Any],
        executor: Callable[[dict[str, Any]], dict[str, Any]],
    ) -> RoleTaskResult:
        """Execute a role task under serial LLM locking (if requires_llm) or direct deterministic execution."""
        if spec.role == 'Inspector':
            if spec.requires_llm:
                raise Failure('inspector_llm_forbidden', 'Inspector cannot invoke LLM')
            out = executor(context)
            return RoleTaskResult(
                role=spec.role,
                task_id=task_id,
                status='ok',
                used_llm=False,
                wm_requests=0,
                output=out,
            )

        if spec.requires_llm:
            with lock(self.run_dir / '.v531-llm-serial.lock'):
                self.llm_calls_by_role[spec.role] = self.llm_calls_by_role.get(spec.role, 0) + 1
                out = executor(context)
            return RoleTaskResult(
                role=spec.role,
                task_id=task_id,
                status='ok',
                used_llm=True,
                wm_requests=0,
                output=out,
            )

        out = executor(context)
        return RoleTaskResult(
            role=spec.role,
            task_id=task_id,
            status='ok',
            used_llm=False,
            wm_requests=0,
            output=out,
        )

    def telemetry(self) -> dict[str, Any]:
        return {
            'group': self.policy.group,
            'query_policy': self.policy.query_policy,
            'max_llm_concurrency': self.max_llm_concurrency,
            'llm_calls_by_role': dict(self.llm_calls_by_role),
            'inspector_llm_calls': self.inspector_llm_calls,
            'generative_wm_requests': self.generative_wm_requests,
            'rejected_wm_requests': self.rejected_wm_requests,
        }


def make_q0_policy(**overrides) -> ExperimentPolicy:
    """Create the canonical Wave 1 Q0 code-only policy (zero WM, zero media backends)."""
    data = {
        'group': 'Q0',
        'query_policy': 'off',
        'wm0': False,
        'wm1': False,
        'wm2': False,
        'wm3': False,
        'allow_image': False,
        'allow_video': False,
        'image_backend': None,
        'video_backend': None,
    }
    data.update(overrides)
    return ExperimentPolicy.model_validate(data)
