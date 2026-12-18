"""S6 Material Family Dual-Light Preview Cache & S7/S8 Walkthrough Deduplicator.

Implements CoWorld V5.3.1 Section 5.3:
- Material previews (512px long-edge low-sample Cycles, dual light directions without
  mutating S4 Lookdev) are cached & reused per (material_family_hash, uv_scale,
  rep_geometry_hash, lookdev_hash) and automatically invalidated on any change.
- S7 assembly & S8 dressing walkthroughs deduplicate identical (scene_version_hash,
  camera_key, frame) captures so shared shots are rendered once and reused.
"""

from pathlib import Path
from typing import Callable

from pydantic import Field

from ..contracts import Strict
from ..workspace import canonical, digest, filehash, read, write


class MaterialPreviewEntry(Strict):
    cache_key: str
    family_id: str
    material_hash: str
    uv_scale: float
    rep_geometry_hash: str
    lookdev_hash: str
    primary_rgb: str
    secondary_rgb: str
    long_edge_px: int = 512


class MaterialPreviewCache:
    """Reuses S6 dual-light material family previews until material/UV/rep-geom/lookdev changes."""

    def __init__(self, cache_dir: Path):
        self.cache_dir = Path(cache_dir).resolve()
        self.index_path = self.cache_dir / 'material-preview-index.json'
        self.hits = 0
        self.misses = 0

    def _load(self) -> dict[str, dict]:
        if not self.index_path.is_file():
            return {}
        return read(self.index_path)

    def _save(self, data: dict[str, dict]) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        write(self.index_path, data)

    @staticmethod
    def make_key(
        *,
        family_id: str,
        material_hash: str,
        uv_scale: float,
        rep_geometry_hash: str,
        lookdev_hash: str,
    ) -> str:
        return digest(
            canonical(
                {
                    'family_id': family_id,
                    'material_hash': material_hash,
                    'uv_scale': round(float(uv_scale), 6),
                    'rep_geometry_hash': rep_geometry_hash,
                    'lookdev_hash': lookdev_hash,
                }
            )
        )[:20]

    def get_or_render(
        self,
        *,
        family_id: str,
        material_hash: str,
        uv_scale: float,
        rep_geometry_hash: str,
        lookdev_hash: str,
        render_fn: Callable[[Path], tuple[str, str]],
        long_edge_px: int = 512,
    ) -> tuple[MaterialPreviewEntry, bool]:
        """Return (entry, cache_hit). Invokes render_fn(out_dir) -> (primary_png, secondary_png) on miss."""
        key = self.make_key(
            family_id=family_id,
            material_hash=material_hash,
            uv_scale=uv_scale,
            rep_geometry_hash=rep_geometry_hash,
            lookdev_hash=lookdev_hash,
        )
        index = self._load()
        raw = index.get(key)
        if raw is not None:
            entry = MaterialPreviewEntry.model_validate(raw)
            if Path(entry.primary_rgb).is_file() and Path(entry.secondary_rgb).is_file():
                self.hits += 1
                return entry, True

        self.misses += 1
        dest = self.cache_dir / f'{family_id}_{key}'
        dest.mkdir(parents=True, exist_ok=True)
        primary_path, secondary_path = render_fn(dest)
        entry = MaterialPreviewEntry(
            cache_key=key,
            family_id=family_id,
            material_hash=material_hash,
            uv_scale=round(float(uv_scale), 6),
            rep_geometry_hash=rep_geometry_hash,
            lookdev_hash=lookdev_hash,
            primary_rgb=str(primary_path),
            secondary_rgb=str(secondary_path),
            long_edge_px=long_edge_px,
        )
        index[key] = entry.model_dump()
        self._save(index)
        return entry, False

    def telemetry(self) -> dict:
        return {'hits': self.hits, 'misses': self.misses}


class WalkthroughRequest(Strict):
    """One requested walkthrough view to be deduplicated across S7/S8 batches."""

    camera_key: str = Field(min_length=1)
    frame: int = Field(default=1, ge=1)
    position: list[float] = Field(min_length=3, max_length=3)
    target: list[float] = Field(min_length=3, max_length=3)
    fov: float = Field(default=50.0, gt=10.0, lt=140.0)
    track: int | None = None
    requester: str = Field(default='assembly', min_length=1)


class WalkthroughDeduplicator:
    """Deduplicates identical (scene_version_hash, camera_pose_or_track, frame) captures in S7/S8."""

    def __init__(self, cache_dir: Path):
        self.cache_dir = Path(cache_dir).resolve()
        self.index_path = self.cache_dir / 'walkthrough-dedup-index.json'
        self.hits = 0
        self.misses = 0

    def _load(self) -> dict[str, dict]:
        if not self.index_path.is_file():
            return {}
        return read(self.index_path)

    def _save(self, data: dict[str, dict]) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        write(self.index_path, data)

    @staticmethod
    def shot_key(scene_version_hash: str, lookdev_hash: str, req: WalkthroughRequest) -> str:
        pose = (
            {'track': req.track}
            if req.track is not None
            else {
                'position': [round(v, 4) for v in req.position],
                'target': [round(v, 4) for v in req.target],
                'fov': round(float(req.fov), 3),
            }
        )
        return digest(
            canonical(
                {
                    'scene_version_hash': scene_version_hash,
                    'lookdev_hash': lookdev_hash,
                    'frame': req.frame,
                    'pose': pose,
                }
            )
        )[:20]

    def resolve_batch(
        self,
        *,
        scene_version_hash: str,
        lookdev_hash: str,
        requests: list[WalkthroughRequest],
        render_batch_fn: Callable[[list[WalkthroughRequest], Path], dict[str, str]],
    ) -> dict[str, dict]:
        """Deduplicate both within-batch and across-batch requests under the same scene & lookdev version."""
        index = self._load()
        resolved: dict[str, dict] = {}
        to_render: dict[str, WalkthroughRequest] = {}
        key_for_req: list[tuple[WalkthroughRequest, str]] = []

        for req in requests:
            skey = self.shot_key(scene_version_hash, lookdev_hash, req)
            key_for_req.append((req, skey))
            cached = index.get(skey)
            if cached and Path(cached['rgb_path']).is_file():
                self.hits += 1
                resolved[req.camera_key] = {**cached, 'dedup_hit': True}
            elif skey in to_render:
                # Duplicate within the exact same batch.
                self.hits += 1
            else:
                self.misses += 1
                to_render[skey] = req

        if to_render:
            batch_list = list(to_render.values())
            out_dir = self.cache_dir / f'batch_{scene_version_hash[:10]}_{lookdev_hash[:10]}'
            out_dir.mkdir(parents=True, exist_ok=True)
            rendered = render_batch_fn(batch_list, out_dir)
            for skey, req in to_render.items():
                path = rendered[req.camera_key]
                entry = {
                    'shot_key': skey,
                    'scene_version_hash': scene_version_hash,
                    'lookdev_hash': lookdev_hash,
                    'frame': req.frame,
                    'rgb_path': str(path),
                    'rgb_sha256': filehash(Path(path)),
                }
                index[skey] = entry
            self._save(index)

        for req, skey in key_for_req:
            if req.camera_key not in resolved:
                resolved[req.camera_key] = {
                    **index[skey],
                    'dedup_hit': to_render.get(skey) is not req,
                }
        return resolved

    def telemetry(self) -> dict:
        return {'hits': self.hits, 'misses': self.misses}
