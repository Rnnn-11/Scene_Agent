"""Run-local LRU of immutable capture pixels. Never share data with independent evaluation."""

import threading
from collections import OrderedDict
from copy import deepcopy
from pathlib import Path

from ..workspace import Failure, canonical, digest, filehash, write


class RenderCache:
    def __init__(self, capacity):
        self.limit = capacity
        self.size = 0
        self.entries = OrderedDict()
        self.lock = threading.Lock()

    def _get(self, key):
        with self.lock:
            if key in self.entries:
                self.entries.move_to_end(key)
                return deepcopy(self.entries[key][1])

    def _put(self, key, item):
        size = sum(len(v) for v in item[0].values()) + len(canonical(item[1:]))
        if size > self.limit:
            return
        with self.lock:
            if key in self.entries:
                return
            while self.size + size > self.limit:
                self.size -= self.entries.popitem(last=False)[1][0]
            self.entries[key] = (size, deepcopy(item))
            self.size += size

    def capture(self, ws, out, request, identity, render, trace):
        # scene.blend includes evaluated materials, lights and camera tracks.
        rev = [filehash(ws / name) for name in ("scene.blend", "world-ir-meta.json")]
        options = {k: v for k, v in request.items() if k != "cameras"}
        prefix = digest(canonical([identity, rev, options]))
        cams = request["cameras"]
        keys = {c["name"]: digest(canonical([prefix, c])) for c in cams}
        hits = {
            n: item for n, key in keys.items() if (item := self._get(key)) is not None
        }
        todo = [c for c in cams if c["name"] not in hits]
        if trace:
            trace.event("cache", hits=len(hits), misses=len(todo))
        data = (
            render(dict(request, cameras=todo))
            if todo
            else {"temporal": {}, "rgb_paths": {}, "mask_paths": {}}
        )
        kinds = ("rgb",) if request["skip_masks"] else ("rgb", "mask")
        if todo:
            palette, owners = data["id_palette"], data["owners"]
        else:
            _, _, palette, owners = next(iter(hits.values()))
            data.update(id_palette=palette, owners=owners)
        for name, (files, temporal, colors, labels) in hits.items():
            if (colors, labels) != (palette, owners):
                raise Failure("invalid_capture", "cache mask palette mismatch")
            for kind, pixels in files.items():
                path = out / f"{name}_{kind}.png"
                path.write_bytes(pixels)
                data[kind + "_paths"][name] = str(path)
            data["temporal"][name] = temporal
        for c in todo:
            name = c["name"]
            files = {k: Path(data[k + "_paths"][name]).read_bytes() for k in kinds}
            self._put(keys[name], (files, data["temporal"][name], palette, owners))
        if hits:
            for field in ("temporal", "rgb_paths", "mask_paths"):
                if data[field]:
                    data[field] = {n: data[field][n] for n in keys}
            write(out / "blender-capture.json", data)
        return data
