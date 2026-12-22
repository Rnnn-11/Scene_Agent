"""Scene-agnostic S3/S4 Lookdev snapshot and environment lighting contract.

Neutral by default (never assumes sunset or any scene-specific mood). S3 establishes
base lighting for whitebox validation; S4 freezes primary lights, sky/environment,
key reflective surface response, and color management/exposure for S5-S7 inheritance.
Any change to primary light, sky, color management, or exposure changes lookdev_hash()
and invalidates cached renders and material previews.
"""

import math
import re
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


class AtmosphereSpec(Strict):
    """Optional outdoor atmospheric perspective / distance haze contract (disabled for interiors)."""

    enabled: bool = False
    density: float = Field(default=0.0, ge=0.0, le=0.05)
    color_rgb: list[float] = Field(default_factory=lambda: [0.85, 0.88, 0.94], min_length=3, max_length=3)
    horizon_haze: float = Field(default=0.35, ge=0.0, le=1.0)
    anisotropy: float = Field(default=0.35, ge=-0.9, le=0.9)

    @model_validator(mode='after')
    def check_rgb(self):
        if any(c < 0.0 or c > 2.0 for c in self.color_rgb):
            raise ValueError('atmosphere color_rgb channels must be in [0, 2]')
        return self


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
    atmosphere: AtmosphereSpec | None = None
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
        if self.atmosphere is not None:
            payload['atmosphere'] = self.atmosphere.model_dump()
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
        payload = {
            'version': self.version,
            'stage': self.stage,
            'frozen': self.frozen,
            'hash': self.lookdev_hash(),
            'interior': self.interior,
            'lights': [l.model_dump() for l in self.lights],
            'sky': self.sky.model_dump(),
            'color_management': self.color_management.model_dump(),
            'shared_state': dict(self.shared_state),
        }
        if self.atmosphere is not None:
            payload['atmosphere'] = self.atmosphere.model_dump()
        return payload


def default_lookdev(*, interior: bool = False) -> LookdevSnapshot:
    """Neutral baseline lookdev matching legacy defaults without baking any scene-specific mood."""
    return LookdevSnapshot(
        interior=interior,
        lighting_intent='neutral_interior' if interior else 'neutral_daylight',
        sky=SkySpec(color_rgba=[0.35, 0.34, 0.33, 1.0] if interior else [0.52, 0.65, 0.84, 1.0]),
        lights=[LightSpec(name='Sun', light_type='SUN', energy=3.0, rotation_euler=[0.65, 0.15, 0.45])],
        color_management=ColorManagementSpec(view_transform='Standard', look='None', exposure=0.0, gamma=1.0),
    )


def _degrees(value, minimum, maximum):
    if type(value) in (int, float) and minimum <= value <= maximum:
        return float(value)
    return None


def _solar_elevation(intent, sun):
    """Read an explicit solar altitude, never a camera angle or sun disc size."""
    value = _degrees(sun.get('elevation_deg'), 0, 90)
    if value is not None:
        return value
    angle = r'(?<![-\d.])(\d{1,2}(?:\.\d+)?)\s*(?:°|[- ]?deg(?:rees?)?\b)'
    for pattern in (
        r'\b(?:solar|sun)\s+(?:altitude|elevation)(?:\s+of|\s+is)?\s*[:=]?\s*' + angle,
        angle + r'(?!\s+(?:camera|lens|field|fov|tilt|azimuth)\b)(?:\s+[a-z]+){0,3}\s+sun\b'
        r'(?!\s+(?:disc|disk|diameter|azimuth))',
    ):
        match = re.search(pattern, intent, re.I)
        if match:
            return _degrees(float(match.group(1)), 0, 90)
    return None


def lookdev_from_intent(
    lighting_intent: str | None = None,
    *,
    weather: str | None = None,
    sun: dict | None = None,
    interior: bool = False,
) -> LookdevSnapshot:
    """Derive general, physically plausible S3/S4 Lookdev from declared lighting & weather intent.

    Strictly respects `interior=True` (never adds outdoor sky gradients, horizon haze, or fog to interiors).
    """
    intent_text = (lighting_intent or '').strip()
    weather_text = (weather or '').strip()
    combined = f'{intent_text} {weather_text}'.lower()

    if interior:
        warm_int = any(k in combined for k in ('warm', 'cozy', 'amber', 'candle', 'lamp', 'tungsten', 'fireplace'))
        cool_int = any(k in combined for k in ('cool', 'fluorescent', 'clinical', 'moon', 'blue', 'neon'))
        if warm_int and not cool_int:
            light_rgb, sky_rgba = [1.0, 0.88, 0.72], [0.34, 0.30, 0.27, 1.0]
        elif cool_int and not warm_int:
            light_rgb, sky_rgba = [0.84, 0.91, 1.0], [0.28, 0.31, 0.36, 1.0]
        else:
            light_rgb, sky_rgba = [1.0, 0.96, 0.92], [0.35, 0.34, 0.33, 1.0]
        return LookdevSnapshot(
            interior=True,
            lighting_intent=intent_text or 'neutral_interior',
            sky=SkySpec(mode='solid', color_rgba=sky_rgba, strength=0.85),
            lights=[
                LightSpec(
                    name='KeyLight',
                    light_type='SUN',
                    color_rgb=light_rgb,
                    energy=2.6,
                    rotation_euler=[0.70, 0.15, 0.45],
                    angle_deg=4.0,
                    role='primary',
                )
            ],
            color_management=ColorManagementSpec(view_transform='Filmic', look='None', exposure=0.0, gamma=1.0),
            atmosphere=None,
            shared_state={
                'water_level_m': None,
                'wind_dir_xy': None,
                'wind_speed_mps': None,
                'weather': weather_text or 'interior',
                'time_of_day': 'interior',
            },
        )

    is_night = any(k in combined for k in ('night', 'midnight', 'moonlit', 'moonlight', 'nocturnal', 'starlight'))
    is_twilight = any(k in combined for k in ('twilight', 'blue hour', 'dusk')) and not any(
        k in combined for k in ('golden', 'honey', 'amber', 'warm sun')
    )
    is_warm_low = any(
        k in combined
        for k in (
            'golden',
            'sunset',
            'sunrise',
            'dawn',
            'honey',
            'amber',
            'late afternoon',
            'low sun',
            'grazing',
            'warm sun',
            'warm light',
            'low-angle',
        )
    )
    sun = sun if isinstance(sun, dict) else {}
    elevation = _solar_elevation(intent_text, sun)
    azimuth = _degrees(sun.get('azimuth_deg'), -360, 360)
    diameter = _degrees(sun.get('angular_diameter_deg'), 0.001, 180)
    # Prefer numeric directions in the +Y-up world over the default bearing.
    direction = sun.get('direction_toward_sun')
    if (isinstance(direction, (tuple, list)) and len(direction) == 3
            and all(type(v) in (int, float) and math.isfinite(v) for v in direction)):
        x, y, z = direction
        horizontal = math.hypot(x, z)
        if horizontal and azimuth is None:
            azimuth = math.degrees(math.atan2(x, z))
        if y >= 0 and (horizontal or y) and sun.get('elevation_deg') is None:
            elevation = math.degrees(math.atan2(y, horizontal))
    declared = {key: value for key, value in (
        ('sun_elevation_deg', elevation), ('sun_azimuth_deg', azimuth), ('sun_angle_deg', diameter),
    ) if value is not None}
    is_overcast = bool(re.search(r'\b(overcast|cloudy|rain|storm|gloomy|fog)\b', combined))
    if elevation is not None and not is_overcast and not re.search(r'\b(cold|cool|neutral)\b', intent_text, re.I):
        is_warm_low |= elevation <= 18

    def solar_angles(default_elevation, default_azimuth):
        alt = default_elevation if elevation is None else elevation
        bearing = default_azimuth if azimuth is None else azimuth
        return [math.radians(90 - alt), 0.0, math.radians(bearing)]

    if is_night:
        return LookdevSnapshot(
            interior=False,
            lighting_intent=intent_text or 'night_moonlight',
            sky=SkySpec(
                mode='gradient',
                color_rgba=[0.04, 0.06, 0.14, 1.0],
                horizon_rgba=[0.14, 0.18, 0.30, 1.0],
                strength=0.75,
            ),
            lights=[
                LightSpec(
                    name='MoonSun',
                    light_type='SUN',
                    color_rgb=[0.66, 0.78, 1.0],
                    energy=1.1,
                    rotation_euler=[1.10, 0.12, 0.45],
                    angle_deg=2.2,
                    role='primary',
                )
            ],
            color_management=ColorManagementSpec(view_transform='Filmic', look='None', exposure=0.35, gamma=1.0),
            atmosphere=AtmosphereSpec(
                enabled=True,
                density=0.0020,
                color_rgb=[0.16, 0.21, 0.34],
                horizon_haze=0.50,
            ),
            shared_state={
                'water_level_m': None,
                'wind_dir_xy': None,
                'wind_speed_mps': None,
                'weather': weather_text or 'clear_night',
                'time_of_day': 'night',
            },
        )

    if is_twilight:
        return LookdevSnapshot(
            interior=False,
            lighting_intent=intent_text or 'twilight',
            sky=SkySpec(
                mode='gradient',
                color_rgba=[0.10, 0.18, 0.38, 1.0],
                horizon_rgba=[0.58, 0.42, 0.48, 1.0],
                strength=0.90,
            ),
            lights=[
                LightSpec(
                    name='TwilightSun',
                    light_type='SUN',
                    color_rgb=[0.95, 0.72, 0.58],
                    energy=2.0,
                    rotation_euler=[1.36, 0.08, 0.52],
                    angle_deg=3.0,
                    role='primary',
                )
            ],
            color_management=ColorManagementSpec(view_transform='Filmic', look='None', exposure=0.15, gamma=1.0),
            atmosphere=AtmosphereSpec(
                enabled=True,
                density=0.0024,
                color_rgb=[0.54, 0.46, 0.56],
                horizon_haze=0.55,
            ),
            shared_state={
                'water_level_m': None,
                'wind_dir_xy': None,
                'wind_speed_mps': None,
                'weather': weather_text or 'clear',
                'time_of_day': 'twilight',
            },
        )

    if is_warm_low:
        haze_boost = 0.0028 if any(k in combined for k in ('mist', 'haze', 'fog')) else 0.0018
        return LookdevSnapshot(
            interior=False,
            lighting_intent=intent_text or 'golden_hour',
            sky=SkySpec(
                mode='gradient',
                color_rgba=[0.24, 0.42, 0.74, 1.0],
                horizon_rgba=[0.96, 0.68, 0.40, 1.0],
                strength=1.05,
                sun_elevation_deg=15.0 if elevation is None else elevation,
                sun_rotation_deg=32.0 if azimuth is None else azimuth,
                turbidity=3.2,
            ),
            lights=[
                LightSpec(
                    name='Sun',
                    light_type='SUN',
                    color_rgb=[1.0, 0.76, 0.46],
                    energy=4.4,
                    rotation_euler=solar_angles(15, 32),
                    angle_deg=diameter or 1.8,
                    role='primary',
                )
            ],
            color_management=ColorManagementSpec(view_transform='Filmic', look='None', exposure=0.0, gamma=1.0),
            atmosphere=AtmosphereSpec(
                enabled=True,
                density=haze_boost,
                color_rgb=[0.94, 0.74, 0.52],
                horizon_haze=0.50,
            ),
            shared_state={
                'water_level_m': None,
                'wind_dir_xy': None,
                'wind_speed_mps': None,
                'weather': weather_text or 'clear',
                'time_of_day': 'golden_hour',
                'declared_sun_angles': declared,
            },
        )

    if is_overcast:
        return LookdevSnapshot(
            interior=False,
            lighting_intent=intent_text or 'overcast_daylight',
            sky=SkySpec(
                mode='gradient',
                color_rgba=[0.48, 0.54, 0.62, 1.0],
                horizon_rgba=[0.76, 0.79, 0.83, 1.0],
                strength=1.15,
            ),
            lights=[
                LightSpec(
                    name='Sun',
                    light_type='SUN',
                    color_rgb=[0.90, 0.93, 0.97],
                    energy=1.9,
                    rotation_euler=solar_angles(45, 20),
                    angle_deg=diameter or 14.0,
                    role='primary',
                )
            ],
            color_management=ColorManagementSpec(view_transform='Filmic', look='None', exposure=0.0, gamma=1.0),
            atmosphere=AtmosphereSpec(
                enabled=True,
                density=0.0032,
                color_rgb=[0.76, 0.79, 0.83],
                horizon_haze=0.65,
            ),
            shared_state={
                'water_level_m': None,
                'wind_dir_xy': None,
                'wind_speed_mps': None,
                'weather': weather_text or 'overcast',
                'time_of_day': 'daylight',
                'declared_sun_angles': declared,
            },
        )

    # Clear natural daylight exterior (gradient sky + subtle aerial depth, never flat cyan cutout).
    return LookdevSnapshot(
        interior=False,
        lighting_intent=intent_text or 'clear_daylight',
        sky=SkySpec(
            mode='gradient',
            color_rgba=[0.28, 0.48, 0.80, 1.0],
            horizon_rgba=[0.84, 0.89, 0.95, 1.0],
            strength=1.0,
            sun_elevation_deg=36.0 if elevation is None else elevation,
            sun_rotation_deg=26.0 if azimuth is None else azimuth,
            turbidity=2.2,
        ),
        lights=[
            LightSpec(
                name='Sun',
                light_type='SUN',
                color_rgb=[1.0, 0.95, 0.86],
                energy=3.6,
                rotation_euler=solar_angles(36, 26),
                angle_deg=diameter or 0.8,
                role='primary',
            )
        ],
        color_management=ColorManagementSpec(view_transform='Filmic', look='None', exposure=0.0, gamma=1.0),
        atmosphere=AtmosphereSpec(
            enabled=True,
            density=0.0010,
            color_rgb=[0.82, 0.88, 0.95],
            horizon_haze=0.35,
        ),
        shared_state={
            'water_level_m': None,
            'wind_dir_xy': None,
            'wind_speed_mps': None,
            'weather': weather_text or 'clear',
            'time_of_day': 'daylight',
            'declared_sun_angles': declared,
        },
    )
