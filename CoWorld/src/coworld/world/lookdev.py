"""Scene-agnostic S3/S4 Lookdev snapshot and environment lighting contract.

Neutral by default (never assumes sunset or any scene-specific mood). S3 establishes
base lighting for whitebox validation; S4 freezes primary lights, sky/environment,
key reflective surface response, and color management/exposure for S5-S7 inheritance.
Any change to primary light, sky, color management, or exposure changes lookdev_hash()
and invalidates cached renders and material previews.
"""

from typing import Literal

from pydantic import Field, model_validator

from ..contracts import Strict
from ..workspace import canonical, digest


class LightSpec(Strict):
    """Engine-agnostic primary or local light definition applied in Blender."""

    name: str = Field(pattern=r'^[A-Za-z0-9_-]{1,64}$')
    light_type: Literal['SUN', 'AREA', 'POINT', 'SPOT'] = 'SUN'
    color_rgb: list[float] = Field(default_factory=lambda: [1.0, 1.0, 1.0], min_length=3, max_length=3)
    energy: float = Field(default=3.0, ge=0.0, le=100000.0)
    rotation_euler: list[float] = Field(default_factory=lambda: [0.65, 0.15, 0.45], min_length=3, max_length=3)
    location: list[float] | None = Field(default=None, min_length=3, max_length=3)
    angle_deg: float = Field(default=0.526, gt=0.0, le=180.0)
    size_m: float | None = Field(default=None, gt=0.0)
    role: Literal['primary', 'fill', 'local'] = 'primary'

    @model_validator(mode='after')
    def check_rgb(self):
        if any(c < 0.0 or c > 10.0 for c in self.color_rgb):
            raise ValueError('light color_rgb channels must be in [0, 10]')
        if self.light_type != 'SUN' and self.location is None:
            raise ValueError(f'{self.light_type} light requires an explicit location')
        return self


class SkySpec(Strict):
    """Sky/background definition applied to Blender world shader."""

    mode: Literal['solid', 'gradient', 'sky_texture'] = 'solid'
    color_rgba: list[float] = Field(default_factory=lambda: [0.52, 0.65, 0.84, 1.0], min_length=4, max_length=4)
    horizon_rgba: list[float] | None = Field(default=None, min_length=4, max_length=4)
    strength: float = Field(default=1.0, ge=0.0, le=100.0)
    sun_elevation_deg: float | None = Field(default=None, ge=-10.0, le=90.0)
    sun_rotation_deg: float | None = Field(default=None, ge=-360.0, le=360.0)
    turbidity: float = Field(default=2.2, ge=1.0, le=10.0)


class ColorManagementSpec(Strict):
    """Blender color management and fixed exposure contract."""

    view_transform: str = Field(default='Filmic', min_length=1)
    look: str = Field(default='None', min_length=1)
    exposure: float = Field(default=0.0, ge=-10.0, le=10.0)
    gamma: float = Field(default=1.0, gt=0.0, le=5.0)
    protocol_locked: bool = False


class ReflectiveSurfaceBaseline(Strict):
    """Optional reflective-surface response record (skipped when scene has no key reflectors)."""

    surface_id: str = Field(min_length=1)
    roughness: float = Field(ge=0.0, le=1.0)
    ior: float = Field(default=1.333, ge=1.0, le=3.0)
    normal_strength: float = Field(default=0.1, ge=0.0, le=5.0)
    verified: bool = False


class LookdevSnapshot(Strict):
    """Versioned S3 trial / S4 frozen lighting & color-management snapshot."""

    version: int = Field(default=1, ge=1)
    stage: Literal['S3_trial', 'S4_frozen'] = 'S3_trial'
    frozen: bool = False
    lighting_intent: str = Field(default='neutral_daylight', min_length=1)
    interior: bool = False
    lights: list[LightSpec] = Field(default_factory=lambda: [LightSpec(name='PrimarySun')])
    sky: SkySpec = Field(default_factory=SkySpec)
    color_management: ColorManagementSpec = Field(default_factory=ColorManagementSpec)
    reflective_baselines: list[ReflectiveSurfaceBaseline] = Field(default_factory=list)
    shared_state: dict = Field(
        default_factory=lambda: {
            'water_level_m': None,
            'wind_dir_xy': None,
            'wind_speed_mps': None,
            'weather': 'clear',
            'time_of_day': 'neutral',
        }
    )
    lookdev_views_checked: list[str] = Field(default_factory=list)
    parent_hash: str | None = None

    @model_validator(mode='after')
    def check_freeze_contract(self):
        if not any(light.role == 'primary' for light in self.lights):
            raise ValueError('LookdevSnapshot requires at least one primary light')
        if self.frozen and self.stage != 'S4_frozen':
            raise ValueError('only S4_frozen lookdev snapshots may be marked frozen')
        return self

    def lookdev_hash(self) -> str:
        """Hash of all rendering-relevant lighting, sky, reflective and color-management state."""
        payload = {
            'lights': [l.model_dump() for l in self.lights],
            'sky': self.sky.model_dump(),
            'color_management': self.color_management.model_dump(),
            'reflective_baselines': [r.model_dump() for r in self.reflective_baselines],
            'shared_state': self.shared_state,
            'interior': self.interior,
        }
        return digest(canonical(payload))

    def freeze_at_s4(self, *, views_checked: list[str] | None = None) -> 'LookdevSnapshot':
        """Freeze this snapshot at the S4 gate for S5-S7 inheritance."""
        return self.model_copy(
            update={
                'stage': 'S4_frozen',
                'frozen': True,
                'lookdev_views_checked': list(views_checked or self.lookdev_views_checked),
            }
        )

    def revise(self, **updates) -> 'LookdevSnapshot':
        """Create a new S3/S4 revision chained to the current hash (requires re-freeze at S4)."""
        if self.color_management.protocol_locked and 'color_management' in updates:
            new_cm = updates['color_management']
            if isinstance(new_cm, ColorManagementSpec):
                if new_cm.exposure != self.color_management.exposure:
                    raise ValueError('cannot alter protocol-locked exposure')
            elif isinstance(new_cm, dict) and new_cm.get('exposure') != self.color_management.exposure:
                raise ValueError('cannot alter protocol-locked exposure')
        payload = self.model_dump()
        payload.update(updates)
        payload['version'] = self.version + 1
        payload['parent_hash'] = self.lookdev_hash()
        payload['stage'] = 'S3_trial'
        payload['frozen'] = False
        return LookdevSnapshot.model_validate(payload)

    def to_blender_payload(self) -> dict:
        """Compact dict passed into world-ir-meta.json for v5_scene.py application."""
        return {
            'version': self.version,
            'stage': self.stage,
            'frozen': self.frozen,
            'hash': self.lookdev_hash(),
            'lights': [l.model_dump() for l in self.lights],
            'sky': self.sky.model_dump(),
            'color_management': self.color_management.model_dump(),
            'shared_state': dict(self.shared_state),
        }


def default_lookdev(*, interior: bool = False) -> LookdevSnapshot:
    """Neutral baseline lookdev matching legacy defaults without baking any scene-specific mood."""
    return LookdevSnapshot(
        interior=interior,
        lighting_intent='neutral_interior' if interior else 'neutral_daylight',
        sky=SkySpec(color_rgba=[0.35, 0.34, 0.33, 1.0] if interior else [0.52, 0.65, 0.84, 1.0]),
        lights=[LightSpec(name='Sun', light_type='SUN', energy=3.0, rotation_euler=[0.65, 0.15, 0.45])],
        color_management=ColorManagementSpec(view_transform='Standard', look='None', exposure=0.0, gamma=1.0),
    )
