"""Native Blender Python (bpy)."""

from .base import (
    AssembleResult,
    CameraSpec,
    CaptureBundle,
    CompileResult,
    DeliverableManifest,
    GateResult,
    SceneBackend,
    build_inspection_cameras,
)
from .blender import BlenderNativeBackend


def make_backend(name: str, cfg: dict | None = None) -> SceneBackend:
    if name == 'blender':
        return BlenderNativeBackend(cfg)
    raise ValueError(f'Unknown backend: {name}')


__all__ = [
    'AssembleResult',
    'BlenderNativeBackend',
    'CameraSpec',
    'CaptureBundle',
    'CompileResult',
    'DeliverableManifest',
    'GateResult',
    'SceneBackend',
    'build_inspection_cameras',
    'make_backend',
]
