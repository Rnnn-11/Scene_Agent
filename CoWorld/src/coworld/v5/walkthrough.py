"""S6 Material Family Dual-Light Preview Cache & S7/S8 Walkthrough Deduplicator.

Implements CoWorld V5.3.1 Section 5.3:
- Material previews (512px long-edge low-sample Cycles, dual light directions without
  mutating S4 Lookdev) are cached & reused per (material_family_hash, uv_scale,
  rep_geometry_hash, lookdev_hash) and automatically invalidated on any change.
- S7 assembly & S8 dressing walkthroughs deduplicate identical (scene_version_hash,
  lookdev_hash, camera_pose_or_track, frame) captures into immutable per-shot files
  and verify saved image sha256 on every cache hit (preventing cross-frame overwrites).
"""

import shutil
import threading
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
    primary_sha256: str = ''
    secondary_sha256: str = ''
    long_edge_px: int = 512


class MaterialPreviewCache:
    """Reuses S6 dual-light material family previews until material/UV/rep-geom/lookdev changes."""

    def __init__(self, cache_dir: Path):
        self.cache_dir = Path(cache_dir).resolve()
        self.index_path = self.cache_dir / 'material-preview-index.json'
        self._lock = threading.Lock()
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
        """Return (entry, cache_hit). Verifies stored PNG hashes on hit."""
        key = self.make_key(
            family_id=family_id,
            material_hash=material_hash,
            uv_scale=uv_scale,
            rep_geometry_hash=rep_geometry_hash,
            lookdev_hash=lookdev_hash,
        )
        with self._lock:
            index = self._load()
            raw = index.get(key)
            if raw is not None:
                entry = MaterialPreviewEntry.model_validate(raw)
                p1, p2 = Path(entry.primary_rgb), Path(entry.secondary_rgb)
                if (
                    p1.is_file()
                    and p2.is_file()
                    and (not entry.primary_sha256 or filehash(p1) == entry.primary_sha256)
                    and (not entry.secondary_sha256 or filehash(p2) == entry.secondary_sha256)
                ):
                    self.hits += 1
                    return entry, True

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
            primary_sha256=filehash(Path(primary_path)),
            secondary_sha256=filehash(Path(secondary_path)),
            long_edge_px=long_edge_px,
        )
        with self._lock:
            self.misses += 1
            index = self._load()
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
    """Deduplicates identical (scene_version_hash, lookdev_hash, camera_pose_or_track, frame) captures.

    Every unique shot is stored under its immutable shot_key filename (`shots/<skey>.png`)
    and verified against `rgb_sha256` on every cache hit, preventing cross-frame overwrites.
    """

    def __init__(self, cache_dir: Path):
        self.cache_dir = Path(cache_dir).resolve()
        self.index_path = self.cache_dir / 'walkthrough-dedup-index.json'
        self.shots_dir = self.cache_dir / 'shots'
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

    def _valid_cached(self, entry: dict | None) -> bool:
        if not entry:
            return False
        path = Path(entry.get('rgb_path', ''))
        expected = entry.get('rgb_sha256')
        return path.is_file() and bool(expected) and filehash(path) == expected

    def resolve_batch(
        self,
        *,
        scene_version_hash: str,
        lookdev_hash: str,
        requests: list[WalkthroughRequest],
        render_batch_fn: Callable[[list[WalkthroughRequest], Path], dict[str, str]],
    ) -> dict[str, dict]:
        """Deduplicate within-batch & across-batch requests with immutable per-shot files & hash checks."""
        index = self._load()
        resolved: dict[str, dict] = {}
        to_render: dict[str, WalkthroughRequest] = {}
        key_for_req: list[tuple[WalkthroughRequest, str]] = []

        for req in requests:
            skey = self.shot_key(scene_version_hash, lookdev_hash, req)
            key_for_req.append((req, skey))
            cached = index.get(skey)
            if self._valid_cached(cached):
                self.hits += 1
                resolved[req.camera_key] = {**cached, 'dedup_hit': True}
            elif skey in to_render:
                self.hits += 1
            else:
                self.misses += 1
                to_render[skey] = req

        if to_render:
            # Group unique uncached shots into isolated scratch directory per batch so frame N never clobbers frame M.
            batch_key = digest(canonical(sorted(to_render.keys())))[:12]
            scratch_dir = self.cache_dir / f'scratch_{batch_key}'
            scratch_dir.mkdir(parents=True, exist_ok=True)
            self.shots_dir.mkdir(parents=True, exist_ok=True)

            # Give every uncached request a unique camera_key if two different frames share the same camera_key in one batch.
            dispatched: list[tuple[str, WalkthroughRequest, WalkthroughRequest]] = []
            used_names: set[str] = set()
            for skey, req in to_render.items():
                if req.camera_key in used_names:
                    unique_req = req.model_copy(update={'camera_key': f'{req.camera_key}_f{req.frame}_{skey[:6]}'})
                else:
                    unique_req = req
                used_names.add(unique_req.camera_key)
                dispatched.append((skey, req, unique_req))

            rendered = render_batch_fn([u for _, _, u in dispatched], scratch_dir)
            for skey, req, unique_req in dispatched:
                src_path = Path(rendered[unique_req.camera_key])
                immutable_dest = self.shots_dir / f'{skey}.png'
                shutil.copyfile(src_path, immutable_dest)
                entry = {
                    'shot_key': skey,
                    'scene_version_hash': scene_version_hash,
                    'lookdev_hash': lookdev_hash,
                    'frame': req.frame,
                    'rgb_path': str(immutable_dest),
                    'rgb_sha256': filehash(immutable_dest),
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
