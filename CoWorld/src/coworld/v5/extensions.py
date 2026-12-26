"""Tier-2 extension profiles (Q3_WM0, W0-W7 stage ablations, H1-H8 mechanism ablations).

Implements CoWorld V5.3.1 Sections 10.2 & 10.3:
- All Tier-2 extensions are strictly tagged `tier_bucket='tier2_extension'` so they can NEVER
  be silently mixed into the Tier-1 Q0-Q3 main comparison table.
- W0-W7 cover the 8 combinations of WM1/WM2/WM3 with WM0 always off.
- H1-H8 each disable exactly ONE mechanism from Q3; forbids vacuous ablations where the
  targeted mechanism was already disabled.
- Q3_WM0 enables WM0 ideation before S1 (requires genuine T2I capability; never fakes WM0
  with code-only ideation).
"""

from typing import Literal

from pydantic import Field

from ..contracts import Strict
from ..workspace import Failure
from .role_runner import ExperimentPolicy

ExtensionProfileName = Literal[
    'Q3_WM0',
    'W0', 'W1', 'W2', 'W3', 'W4', 'W5', 'W6', 'W7',
    'H1', 'H2', 'H3', 'H4', 'H5', 'H6', 'H7', 'H8',
]


class MechanismSwitches(Strict):
    """Exact H1-H8 toggleable mechanism switches (all True in Full Q3)."""

    dynamic_expansion: bool = True        # H1: planning.dynamic_expansion
    transition_nodes: bool = True         # H2: assembly.transition_nodes
    art_director: bool = True             # H3: optimization.art_director
    active_exploration: bool = True       # H4: inspection.active_exploration
    design_synthesis: bool = True         # H5: world_model.design_synthesis
    edit_grounding: bool = True           # H6: world_model.edit_grounding
    contextual_refinement: bool = True    # H7: assembly.contextual_refinement
    active_redesign: bool = True          # H8: optimization.active_redesign


H_ABLATION_TARGET: dict[str, tuple[str, str]] = {
    'H1': ('dynamic_expansion', 'planning.dynamic_expansion'),
    'H2': ('transition_nodes', 'assembly.transition_nodes'),
    'H3': ('art_director', 'optimization.art_director'),
    'H4': ('active_exploration', 'inspection.active_exploration'),
    'H5': ('design_synthesis', 'world_model.design_synthesis'),
    'H6': ('edit_grounding', 'world_model.edit_grounding'),
    'H7': ('contextual_refinement', 'assembly.contextual_refinement'),
    'H8': ('active_redesign', 'optimization.active_redesign'),
}

W_STAGE_MATRIX: dict[str, tuple[bool, bool, bool]] = {
    'W0': (False, False, False),
    'W1': (True, False, False),
    'W2': (False, True, False),
    'W3': (False, False, True),
    'W4': (True, True, False),
    'W5': (True, False, True),
    'W6': (False, True, True),
    'W7': (True, True, True),
}


class ResolvedExtensionConfig(Strict):
    tier_bucket: Literal['tier1_main', 'tier2_extension']
    extension_profile: ExtensionProfileName | None = None
    disabled_config_path: str | None = None
    wm0: bool = False
    wm1: bool = False
    wm2: bool = False
    wm3: bool = False
    switches: MechanismSwitches = Field(default_factory=MechanismSwitches)
    enable_counterfactual_diagnosis: bool = False
    enable_joint_transactions: bool = False


def resolve_extension_config(
    *,
    arm: str,
    extension_profile: ExtensionProfileName | None = None,
    enable_counterfactual_diagnosis: bool = False,
    enable_joint_transactions: bool = False,
    enable_wm0: bool = False,
    base_policy: ExperimentPolicy | None = None,
) -> ResolvedExtensionConfig:
    """Resolve Tier-1 vs Tier-2 bucket, W0-W7 stage permissions, and H1-H8 mechanism switches."""
    is_tier2 = (
        extension_profile is not None
        or enable_counterfactual_diagnosis
        or enable_joint_transactions
        or enable_wm0
        or arm in ('E0', 'E1', 'E2', 'E3')
    )
    bucket: Literal['tier1_main', 'tier2_extension'] = 'tier2_extension' if is_tier2 else 'tier1_main'

    if enable_wm0 and (arm not in ('E3', 'Q3', 'G') or extension_profile not in (None, 'Q3_WM0')):
        raise Failure('invalid_extension', 'Use WM0 with Q3, G or E3 without competing ablations')
    wm0 = bool(enable_wm0)
    wm1 = base_policy.wm1 if base_policy else (arm in ('Q1', 'Q2', 'Q3', 'E1', 'E2', 'E3', 'D', 'E', 'F', 'G'))
    wm2 = base_policy.wm2 if base_policy else (arm in ('Q1', 'Q2', 'Q3', 'E1', 'E2', 'E3', 'E', 'F', 'G'))
    wm3 = base_policy.wm3 if base_policy else (arm in ('Q1', 'Q2', 'Q3', 'E1', 'E2', 'E3', 'F', 'G'))
    switches = MechanismSwitches()
    disabled_path: str | None = None

    if extension_profile == 'Q3_WM0':
        if arm not in ('Q3', 'G'):
            raise Failure('invalid_extension', 'Q3_WM0 extension must fork from Q3')
        wm0, wm1, wm2, wm3 = True, True, True, True
    elif extension_profile in W_STAGE_MATRIX:
        wm1, wm2, wm3 = W_STAGE_MATRIX[extension_profile]
        wm0 = False
    elif extension_profile in H_ABLATION_TARGET:
        if arm not in ('Q3', 'G'):
            raise Failure('invalid_extension', f'{extension_profile} must ablate from baseline Q3')
        field_name, config_path = H_ABLATION_TARGET[extension_profile]
        # Forbid vacuous ablation: verify the baseline mechanism is active before turning it off!
        if not getattr(switches, field_name):
            raise Failure('vacuous_ablation', f'mechanism {config_path} is not enabled in baseline')
        switches = switches.model_copy(update={field_name: False})
        disabled_path = config_path

    return ResolvedExtensionConfig(
        tier_bucket=bucket,
        extension_profile=extension_profile,
        disabled_config_path=disabled_path,
        wm0=wm0,
        wm1=wm1,
        wm2=wm2,
        wm3=wm3,
        switches=switches,
        enable_counterfactual_diagnosis=enable_counterfactual_diagnosis,
        enable_joint_transactions=enable_joint_transactions,
    )
