"""Extensible WorldModelGuide interfaces reserved for future 6-DoF / dynamic / DA3 / physics models."""
from pathlib import Path
from typing import Literal, Protocol

from pydantic import Field

from ..contracts import Strict
from ..world.ir import TerrainProfile
from ..world.style import StyleBible


class ExplorationFrame(Strict):
    frame_path: str
    camera_pose: list[float] = Field(min_length=6, max_length=6)  # [x, y, z, yaw, pitch, roll]
    timestamp_s: float = 0.0


class WorldModelResult(Strict):
    """Typed output for any WorldModelGuide capability; disabled adapters honestly return status='disabled'."""
    capability: Literal[
        'explore_views',
        'motion_prior',
        'terrain_depth',
        'physics_diagnostic',
    ]
    status: Literal['succeeded', 'disabled', 'failed']
    backend_name: str = 'none'
    frames: list[ExplorationFrame] = Field(default_factory=list)
    terrain_suggestion: TerrainProfile | None = None
    diagnostics: list[dict] = Field(default_factory=list)
    gpu_elapsed_s: float = 0.0
    note: str = ''


class WorldModelGuide(Protocol):
    """Pluggable contract for world models (e.g. SANA-WM, HY-World, LingBot-World, Matrix-Game, DA3)."""

    backend_name: str

    def explore_views(
        self,
        anchor_image: Path,
        camera_trajectory: list[list[float]],
        style_bible: StyleBible | None,
        out_dir: Path,
    ) -> WorldModelResult:
        """Role 1: 6-DoF camera-conditioned cross-view consistent exploration from global anchor."""
        ...

    def generate_motion_prior(
        self,
        source_image: Path,
        motion_brief: str,
        duration_s: float,
        fps: int,
        out_dir: Path,
    ) -> WorldModelResult:
        """Role 2: Dynamic/physical rollout prior guiding motion_code and shader/particle effects."""
        ...

    def estimate_terrain_depth(
        self,
        frames: list[Path],
        existing_terrain: TerrainProfile,
        out_dir: Path,
    ) -> WorldModelResult:
        """Role 3: Metric depth estimation (e.g. DA3) feeding back into WorldIR.terrain."""
        ...

    def diagnose_physics(
        self,
        rendered_frames: list[Path],
        motion_graph: list[dict],
        out_dir: Path,
    ) -> WorldModelResult:
        """Role 4: Counterfactual physical plausibility diagnostics (internal advisory only)."""
        ...


class NullWorldModelGuide:
    """Default image-only stub when no world-model backend is enabled; never fabricates outputs."""

    backend_name = 'disabled'

    def explore_views(
        self,
        anchor_image: Path,
        camera_trajectory: list[list[float]],
        style_bible: StyleBible | None,
        out_dir: Path,
    ) -> WorldModelResult:
        return WorldModelResult(
            capability='explore_views',
            status='disabled',
            backend_name=self.backend_name,
            note='Image-only guidance mode active; world model view exploration is not enabled.',
        )

    def generate_motion_prior(
        self,
        source_image: Path,
        motion_brief: str,
        duration_s: float,
        fps: int,
        out_dir: Path,
    ) -> WorldModelResult:
        return WorldModelResult(
            capability='motion_prior',
            status='disabled',
            backend_name=self.backend_name,
            note='Image-only guidance mode active; world model motion prior is not enabled.',
        )

    def estimate_terrain_depth(
        self,
        frames: list[Path],
        existing_terrain: TerrainProfile,
        out_dir: Path,
    ) -> WorldModelResult:
        return WorldModelResult(
            capability='terrain_depth',
            status='disabled',
            backend_name=self.backend_name,
            note='Image-only guidance mode active; depth-to-terrain feedback is not enabled.',
        )

    def diagnose_physics(
        self,
        rendered_frames: list[Path],
        motion_graph: list[dict],
        out_dir: Path,
    ) -> WorldModelResult:
        return WorldModelResult(
            capability='physics_diagnostic',
            status='disabled',
            backend_name=self.backend_name,
            note='Image-only guidance mode active; counterfactual physics diagnostic is not enabled.',
        )
