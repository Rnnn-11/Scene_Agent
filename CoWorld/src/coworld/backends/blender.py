"""Blender-only assembly, isolated compilation and measured Cycles evidence."""

import copy
import json
import time
from contextlib import contextmanager
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from ..performance import resources, schedule, timing, worker_limit
from .render_cache import RenderCache
from ..scene_records import ScenePlan
from ..workspace import Failure, canonical, digest, filehash, read, write
from ..world.ir import WorldIR
from ..world.prototype import ParametricControls
from ..world.lookdev import LookdevSnapshot
from ..world.spatial import passage_role
from ..world.massing import _support_elevation, ir_conflicts, save_ir_whitebox
from .base import (
    AssembleResult,
    CameraSpec,
    CaptureBundle,
    CompileResult,
    DeliverableManifest,
    GateResult,
    build_inspection_cameras,
)

RUNTIME = Path(__file__).resolve().parents[3] / 'runtime/blender'
BLENDER_RUNNER = RUNTIME / 'v5_runner.py'
PARAMETRIC_KIT_PY = (RUNTIME / 'v5_kit.py').read_text()
# Prior v5_runner.py releases whose `build` semantics are byte-compatible with the
# current runner (changes limited to preview/mask/precheck speedups). Keeping these
# accepted in _ensure() avoids mutating immutable versions/<hash> workspaces in place
# when a run resumes after a pure-speedup runner update.
BUILD_COMPATIBLE_PRIOR_RUNNER_SHAS = (
    'f877b2c9f46cddb17bf49ef55708f774270e711365dfce1dfa74c6cadfb85f47',
    'a7eb1776acc5117b133b0eba739b705115aa372c837f6527b33de81718752cbb',
    'e373712773d565a627392060b52564e9d06aa62cb7cf3158a1c7ba4dc8e2cdd2',
    'a48d0f9e83626e6740892fcf160c6ff0f7b0973c8462e183b96b93319811c256',
    'a33d2f285527dbb013cc9d450adedd26700f56bc2eb9a698e91821d588083a17',
)


def _compute_mask_coverage(mask_paths, id_palette, owners=None):
    """Each mesh gets a distinct code. Sum disjoint pixels per logical instance."""
    owners = owners or {key: key for key in id_palette}
    codes = {r * 65536 + g * 256 + b: key for key, (r, g, b) in id_palette.items()}
    if not codes or 0 in codes or len(codes) != len(id_palette):
        raise Failure('invalid_capture', 'ambiguous mask palette')
    counts = {key: {} for key in id_palette}
    total = 0
    for name, path in mask_paths.items():
        with Image.open(path) as image:
            arr = np.asarray(image.convert('RGB'), dtype=np.uint32)
        vals, pixels = np.unique(
            arr @ np.array([65536, 256, 1], dtype=np.uint32), return_counts=True
        )
        hist = dict(zip(vals.tolist(), pixels.tolist()))
        total += arr.shape[0] * arr.shape[1]
        for code, key in codes.items():
            counts[key][name] = hist.get(code, 0)

    def summarize(row, threshold):
        return dict(
            per_view=row,
            pixels=sum(row.values()),
            views=sum(p > 0 for p in row.values()),
            coverage_ratio=round(sum(row.values()) / total, 7),
            verified_views=sum(p >= threshold for p in row.values()),
            status='verified' if max(row.values()) >= threshold else 'unverified',
        )

    stats = {}
    for nid in sorted(set(owners.values())):
        components = {k: summarize(counts[k], 64) for k, v in owners.items() if v == nid}
        row = {cam: sum(v['per_view'][cam] for v in components.values()) for cam in mask_paths}
        stats[nid] = dict(summarize(row, 512), components=components)
    return stats


def _mesh_feedback(conflicts, scene):
    """Show different failure kinds before repeated instances and frames."""
    counts = Counter(e['kind'] for e in conflicts)
    prototypes = {n.id: n.prototype_id for n in scene.nodes}
    first, more, seen = {}, [], set()
    for e in conflicts:
        kind = e['kind']
        key = (kind, tuple(prototypes.get(i, i) for i in e.get('ids', [])))
        if key in seen:
            continue
        seen.add(key)
        if kind not in first:
            first[kind] = e
        elif len(more) < 12:
            more.append(e)
    examples = list(first.values()) + more[:max(0, 12 - len(first))]
    return dict(counts=dict(counts), examples=examples)


def _metadata(ir, plan, *, legacy_bounds=False):
    ordered = ir.validate_tree(plan)
    bound = {t['node_id'] for t in ir.motion_graph}
    if any(n.authoring_mode == 'motion_code' and n.id not in bound for n in ordered):
        raise Failure('invalid_ir', 'motion prototype requires an explicit track')
    if ir.style_bible and ir.style_bible.anchor_sha256:
        style = ir.style_bible.model_copy(
            update={'anchor_ref': 'sha256/' + ir.style_bible.anchor_sha256}
        )
        ir = ir.model_copy(update={'style_bible': style})
    zones = {r.id: r.zone for r in plan.regions}
    by_id = {n.id: n for n in ir.nodes}
    contact = {
        r.subject
        for r in ir.spatial_relations
        if r.relation in ('attached_to', 'floats_on', 'embedded_in', 'supported_by')
    }

    attached = {(r.subject, r.target) for r in ir.spatial_relations if r.relation == 'attached_to'}
    supported = {r.subject for r in ir.spatial_relations if r.relation == 'supported_by'}

    def volume_spec(node, v):
        expected = None
        if (
            v.grounded
            and node.grounded
            and v.kind == 'solid'
            and node.id not in contact
            and node.support not in by_id
        ):
            expected = _support_elevation(node, by_id, ir.terrain, v.base[0], v.base[2])
        # A lateral attachment may coexist with a grounded base. Only use terrain
        # when it independently corroborates the declared base elevation.
        if (node.grounded and v.grounded and v.kind == 'solid' and node.id not in supported
                and (node.id, node.support) in attached):
            terrain = _support_elevation(node, by_id, ir.terrain, v.base[0], v.base[2])
            if abs(terrain - v.base[1]) <= 0.015:
                expected = terrain
        spec = dict(v.model_dump(), ground_y=expected)
        if v.kind == 'void':
            spec['passage'] = passage_role(v.role)
        return spec

    instances = [
        dict(
            n.model_dump(),
            zone=zones[n.region],
            materials=ir.materials,
            size=n.effective_size(),
            scale=[1.0, 1.0, 1.0],
            bounds=[volume_spec(n, v) for v in n.effective_volumes()],
        )
        for n in ordered
        if n.authoring_mode != 'group'
    ]

    def track(t):
        return dict(t, frames=t.get('frames', [1 + 24 * i for i in range(len(t['points']))]))

    motion = list(map(track, ir.motion_graph))
    cameras = list(map(track, ir.camera_graph))
    keys = sorted({1, *(f for t in motion + cameras for f in t['frames'])})
    frames = sorted(set(keys + [(a + b) // 2 for a, b in zip(keys, keys[1:])]))
    meta = dict(
        ir_sha256=ir.fingerprint(),
        ir=ir.model_dump(),
        plan=plan.model_dump(),
        instances=instances,
        expected_nodes=[n['id'] for n in instances],
        background=[0.35, 0.34, 0.33, 1] if ir.interior else [0.52, 0.65, 0.84, 1],
        cameras=cameras,
        motion=motion,
        frames=frames,
        default_view=build_inspection_cameras(ir, legacy_bounds=legacy_bounds)[1][0].model_dump(),
    )
    if isinstance(ir.environment, dict) and 'lookdev' in ir.environment and ir.environment['lookdev']:
        snap = LookdevSnapshot.model_validate(ir.environment['lookdev'])
        meta['lookdev'] = snap.to_blender_payload()
    return meta


def _parametric_source(proto):
    spec = proto.model_dump(exclude={'source_ref', 'source_sha256'})
    return (
        'from assets.parametric_kit import build_parametric\n'
        f'PROTOTYPE_SPEC = {spec!r}\n\n'
        'def build(instance_spec, collection, root_origin):\n'
        '    return build_parametric(instance_spec, PROTOTYPE_SPEC, collection, root_origin)\n'
    )


def source_hashes(ws):
    paths = [ws / 'scene_main.py', ws / 'world-ir-meta.json', *sorted((ws / 'assets').glob('*.py'))]
    if any(p.is_symlink() for p in ws.rglob('*')):
        raise Failure('invalid_workspace', 'symlinks not allowed')
    return {str(p.relative_to(ws)): filehash(p) for p in paths}


class BlenderNativeBackend:
    backend = 'blender'

    def __init__(self, cfg=None):
        self.cfg = cfg or {}
        self._diagnostic = threading.local()
        self.blender_bin = shutil.which(self.cfg.get('blender_binary', 'blender'))
        self._validate_cache: dict[tuple[str, str, str], tuple[dict, dict]] = {}
        self._validate_lock = threading.Lock()
        self.perf = self.render_cache = None
        self.fast = False
        self.gpu_lock_path: Path | None = None

    def _use_gpu_capture(self) -> bool:
        raw = str(self.cfg.get('cycles_device') or os.environ.get('COWORLD_BLENDER_GPU') or '').strip().lower()
        return raw in ('1', 'true', 'yes', 'gpu', 'cuda', 'optix')

    def configure_performance(self, trace, fast):
        self.perf, self.fast = trace, fast
        self.render_cache = None
        if fast:
            self.parallelism = schedule(*resources(), threads=self.cfg.get('threads'))
            trace.event('schedule', **self.parallelism)
            self.render_cache = RenderCache(min(256 << 20, self.parallelism['available_bytes'] // 20))
            self.render_identity = None
            self._identity_lock = threading.Lock()

    def _require_blender(self):
        if not self.blender_bin:
            raise Failure('missing_backend', 'Blender executable not found')
        mode = self.cfg.get('sandbox', 'bwrap')
        if mode not in ('bwrap', 'landlock'):
            raise Failure('missing_sandbox', 'unknown Blender sandbox')
        if mode == 'bwrap' and not shutil.which('bwrap'):
            raise Failure('missing_sandbox', 'bubblewrap required')
        return str(Path(self.blender_bin).resolve())

    def _command(self, tmp, blender, runner, action, *, use_gpu: bool = False):
        inputs, outputs = Path(tmp) / 'in', Path(tmp) / 'out'
        resources = [
            Path(p) for p in ('/usr/share', '/usr/lib', '/lib', '/lib64') if Path(p).is_dir()
        ]
        binary = Path(blender)
        # Preserve the portable Blender distribution's relative resource layout.
        bundled = []
        if binary.parent != Path('/usr/bin'):
            bundled = [
                d
                for d in binary.parent.iterdir()
                if d.is_dir() and (d.name == 'lib' or re.fullmatch(r'\d+\.\d+', d.name))
            ]
        raw_threads = self.cfg.get('threads', os.environ.get('COWORLD_BLENDER_THREADS', '4'))
        try:
            threads = max(1, min(16, int(raw_threads)))
        except (TypeError, ValueError):
            threads = 4
        if self.fast:
            threads = self.parallelism['threads']
        home = '/tmp'
        if self.cfg.get('sandbox') == 'landlock':
            scratch = Path(tmp) / 'scratch'
            scratch.mkdir()
            home = str(scratch)
            cmd = [
                sys.executable,
                '-I',
                '-S',
                str(RUNTIME / 'v5_landlock.py'),
                blender,
                str(runner),
                str(inputs),
                str(outputs),
                home,
                action,
                *map(str, resources + bundled),
            ]
        else:
            cmd = [
                shutil.which('bwrap'),
                '--unshare-all',
                '--die-with-parent',
                '--new-session',
                '--cap-drop',
                'ALL',
                '--dev',
                '/dev',
                '--proc',
                '/proc',
                '--tmpfs',
                '/tmp',
            ]
            for path in [
                *map(str, resources),
                '/usr/bin',
                '/etc/alternatives',
                '/etc/ld.so.cache',
            ]:
                if Path(path).exists():
                    cmd += ['--ro-bind', path, path]
            if use_gpu and action == 'capture':
                import glob as _glob

                for pat in ('/dev/nvidia*', '/dev/dri'):
                    for dev in _glob.glob(pat):
                        if Path(dev).exists():
                            cmd += ['--dev-bind', dev, dev]
                for extra in ('/proc/driver/nvidia', '/sys/devices', '/sys/bus/pci', '/etc/OpenCL'):
                    if Path(extra).exists():
                        cmd += ['--ro-bind', extra, extra]
            if binary.parent != Path('/usr/bin'):
                cmd += ['--ro-bind', blender, '/runtime/blender']
                for folder in bundled:
                    cmd += ['--ro-bind', str(folder), '/runtime/' + folder.name]
                blender = '/runtime/blender'
            cmd += [
                '--ro-bind',
                str(inputs),
                '/work',
                '--ro-bind',
                str(runner),
                '/worker.py',
                '--bind',
                str(outputs),
                '/out',
                '--chdir',
                '/work',
                blender,
                '-b',
                '-noaudio',
                '-t',
                str(threads),
                '--factory-startup',
                '--disable-autoexec',
                '--python-exit-code',
                '1',
                '--python',
                '/worker.py',
                '--',
                '/work',
                '/out',
                action,
            ]
        env = {
            'PATH': '/usr/bin:/bin',
            'HOME': home,
            'TMPDIR': home,
            'LANG': 'C.UTF-8',
            'OMP_NUM_THREADS': str(threads),
            'OPENBLAS_NUM_THREADS': '1',
            'PYTHONDONTWRITEBYTECODE': '1',
            'PYTHONHASHSEED': '0',
            'PYTHONUNBUFFERED': '1',
            'COWORLD_BLENDER_THREADS': str(threads),
        }
        if use_gpu and action == 'capture':
            env['COWORLD_LANDLOCK_GPU'] = '1'
            env['OPTIX_CACHE_PATH'] = home
            env['CUDA_CACHE_PATH'] = home
            if 'CUDA_VISIBLE_DEVICES' in os.environ:
                env['CUDA_VISIBLE_DEVICES'] = os.environ['CUDA_VISIBLE_DEVICES']
        return cmd, env

    @contextmanager
    def diagnostic_session(self, ws, ir, folder):
        """Reuse a sandbox only for serial read-only requests on one verified revision."""
        ws = Path(ws)
        self._ensure(ws, ir)
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp, (folder/'worker.log').open('w') as log:
            inputs, outputs = Path(tmp)/'in', Path(tmp)/'out'
            inputs.mkdir()
            outputs.mkdir()
            files = ('scene.blend', 'world-ir-meta.json')
            for rel in files:
                shutil.copyfile(ws / rel, inputs / rel)
            hashes = [filehash(inputs / rel) for rel in files]
            shutil.copyfile(BLENDER_RUNNER, inputs / 'runner.py')
            cmd, env = self._command(tmp, self._require_blender(), RUNTIME/'p4_worker.py', 'diagnostic')
            proc = subprocess.Popen(cmd, env=env, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT)
            count = 0

            def execute(action, root, out, request):
                nonlocal count
                if root != ws or hashes != [filehash(ws / rel) for rel in files]:
                    raise Failure('stale_revision', 'diagnostic workspace changed')
                if proc.poll() is not None:
                    # A timed-out persistent worker cannot accept split retries.
                    del self._diagnostic.execute
                    try:
                        return self._run_worker(action, root, out, request)
                    finally:
                        self._diagnostic.execute = execute
                count += 1
                message = json.dumps([action, request], allow_nan=False).encode() + b'\n'
                proc.stdin.write(message)
                proc.stdin.flush()
                default_timeout = 600 if action == 'capture' else 300
                timeout = (
                    self.cfg.get('capture_timeout_s', self.cfg.get('timeout_s', default_timeout))
                    if action == 'capture'
                    else self.cfg.get('timeout_s', default_timeout)
                )
                deadline = time.monotonic() + timeout
                batch = outputs / str(count)
                while not (batch / 'done').is_file():
                    if proc.poll() is not None:
                        raise Failure('blender_failed', str(folder/'worker.log'))
                    if time.monotonic() > deadline:
                        proc.kill()
                        proc.wait()
                        raise Failure('blender_timeout', 'diagnostic session')
                    time.sleep(.04)
                if batch.is_symlink() or any(not f.is_file() or f.is_symlink() for f in batch.iterdir()):
                    raise Failure('blender_failed', 'invalid worker output')
                write(out / 'diagnostic-worker.json', dict(request=count, pid=proc.pid, revision=hashes))
                return self._publish(action, ws, out, request, batch)

            self._diagnostic.execute = execute
            try:
                yield
            finally:
                del self._diagnostic.execute
                try:
                    proc.stdin.close()
                    proc.wait(timeout=3)
                except (BrokenPipeError, subprocess.TimeoutExpired):
                    proc.kill()
                    proc.wait()

    def _worker(self, action, ws, out, request=None):
        def execute(payload):
            fields = {}
            if action == 'capture':
                fields.update(views=len((payload or {}).get('cameras', [])), masks=not (payload or {}).get('skip_masks'))
            with timing('blender.' + action, trace=self.perf, **fields):
                return self._run_worker(action, ws, out, payload)

        if action != 'capture' or self.render_cache is None or hasattr(self._diagnostic, 'execute'):
            return execute(request)
        out.mkdir(parents=True, exist_ok=True)
        with self._identity_lock:
            files = (Path(self._require_blender()), Path(BLENDER_RUNNER))
            stamp = tuple((f, f.stat().st_ctime_ns) for f in files)
            if self.render_identity is None or stamp != self._identity_stamp:
                device_tag = 'CYCLES_GPU' if self._use_gpu_capture() else 'CYCLES_CPU'
                self.render_identity = (*map(filehash, files), device_tag, self.parallelism['threads'])
                self._identity_stamp = stamp
        return self.render_cache.capture(ws, out, request, self.render_identity, execute, self.perf)

    def _run_worker(self, action, ws, out, request=None):
        """Stage the required inputs only and run the worker under the configured sandbox."""
        blender = self._require_blender()
        out.mkdir(parents=True, exist_ok=True)
        if action in ('precheck', 'capture') and hasattr(self._diagnostic, 'execute'):
            return self._diagnostic.execute(action, ws, out, request)
        with tempfile.TemporaryDirectory() as tmp:
            inputs, outputs = Path(tmp) / 'in', Path(tmp) / 'out'
            inputs.mkdir()
            outputs.mkdir()
            if action == 'build':
                paths = source_hashes(ws)
            elif action == 'preview' and (request or {}).get('kind') == 'material_dual_light':
                paths = []
            else:
                paths = ['scene.blend', 'world-ir-meta.json']
            for rel in paths:
                (inputs / rel).parent.mkdir(exist_ok=True)
                shutil.copyfile(ws / rel, inputs / rel)
            req_payload = dict(request or {})
            use_gpu = (action == 'capture') and bool(req_payload.get('use_gpu', False))
            log = out / (action + '.log')
            default_timeout = 600 if action == 'capture' else 300
            timeout = (
                self.cfg.get('capture_timeout_s', self.cfg.get('timeout_s', default_timeout))
                if action == 'capture'
                else self.cfg.get('timeout_s', default_timeout)
            )
            from contextlib import ExitStack
            from ..guidance.single_gpu_media import GPULockTimeout, shared_gpu_device_lock

            lock_note = None
            with ExitStack() as lock_stack:
                if use_gpu and self.gpu_lock_path is not None:
                    raw_lock_timeout = self.cfg.get(
                        'gpu_lock_timeout_s',
                        os.environ.get('COWORLD_GPU_LOCK_TIMEOUT_S'),
                    )
                    gpu_lock_timeout_s = (
                        max(0.05, float(raw_lock_timeout))
                        if raw_lock_timeout is not None
                        else min(30.0, max(5.0, float(timeout) * 0.25))
                    )
                    try:
                        lock_stack.enter_context(
                            shared_gpu_device_lock(
                                self.gpu_lock_path,
                                owner='cycles',
                                timeout_s=gpu_lock_timeout_s,
                            )
                        )
                    except GPULockTimeout as exc:
                        use_gpu = False
                        req_payload['use_gpu'] = False
                        lock_note = (
                            f'[V5] GPU lock timed out after {gpu_lock_timeout_s:.1f}s '
                            f'({exc}); falling back to CPU'
                        )
                write(inputs / 'request.json', req_payload)
                cmd, env = self._command(tmp, blender, BLENDER_RUNNER, action, use_gpu=use_gpu)
                with log.open('w') as fh:
                    if lock_note:
                        print(lock_note, file=fh, flush=True)
                    print(f'[V5] {action} launch, timeout={timeout}s, use_gpu={use_gpu}', file=fh, flush=True)
                    try:
                        result = subprocess.run(
                            cmd,
                            check=False,
                            stdout=fh,
                            stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL,
                            env=env,
                            timeout=timeout,
                        )
                    except subprocess.TimeoutExpired as exc:
                        with log.open('rb') as stream:
                            stream.seek(max(0, log.stat().st_size - 1200))
                            tail = stream.read(1200).decode(errors='replace').strip()
                        raise Failure(
                            'blender_timeout', f'{action} timed out after {timeout}s. Log tail: {tail}'
                        ) from exc
            if result.returncode or any(
                not f.is_file() or f.is_symlink() for f in outputs.iterdir()
            ):
                raise Failure('blender_failed', log.read_text(errors='replace')[-1200:])
            return self._publish(action, ws, out, request, outputs)

    def _publish(self, action, ws, out, request, outputs):
        report = outputs / 'report.json'
        if not report.is_file():
            raise Failure('blender_failed', 'missing worker report')
        data = read(report)
        if action == 'build':
            blend = outputs / 'scene.blend'
            if not blend.is_file() or blend.stat().st_size == 0:
                raise Failure('blender_failed', 'missing scene.blend')
            shutil.copyfile(blend, ws / 'scene.blend')
        if action == 'capture':
            kinds = ('rgb',) if (request or {}).get('skip_masks') else ('rgb', 'mask')
            for kind in kinds:
                for cam in request['cameras']:
                    name = cam['name']
                    rel = f'{name}_{kind}.png'
                    with Image.open(outputs / rel) as img:
                        if img.size != (request['width'], request['height']):
                            raise Failure('invalid_capture', 'wrong resolution')
                        img.verify()
                    shutil.copyfile(outputs / rel, out / rel)
                    data[kind + '_paths'][name] = str(out / rel)
        elif action == 'preview':
            if (request or {}).get('kind') == 'material_dual_light':
                for key, rel in (('primary_rgb', 'material_primary.png'), ('secondary_rgb', 'material_secondary.png')):
                    src_img = outputs / rel
                    with Image.open(src_img) as img:
                        img.verify()
                    shutil.copyfile(src_img, out / rel)
                    data[key] = str(out / rel)
            else:
                copied = {}
                for name, src_path in (data.get('image_paths') or {}).items():
                    rel = Path(src_path).name
                    src_img = outputs / rel
                    with Image.open(src_img) as img:
                        img.verify()
                    shutil.copyfile(src_img, out / rel)
                    copied[name] = str(out / rel)
                data['image_paths'] = copied
        write(out / f'blender-{action}.json', data)
        return data
    def _ensure(self, ws, ir=None, log_dir: Path | None = None):
        self._require_blender()
        hashes = source_hashes(ws)
        meta = read(ws / 'world-ir-meta.json')
        plan = ScenePlan.model_validate(meta['plan'])
        stored = WorldIR.model_validate(meta['ir'])
        # Replay pre-core-framing workspaces byte-for-byte. Verify the full legacy
        # metadata as well, never bypass integrity checks on an arbitrary default_view.
        legacy = meta != _metadata(stored, plan)
        if legacy and meta != _metadata(stored, plan, legacy_bounds=True):
            raise Failure('stale_revision', 'inconsistent scene metadata')
        scene = ir or stored
        originals = stored.prototype_map()
        if scene.prototype_map().keys() != originals.keys():
            raise Failure('stale_revision', 'changed prototype registry requires new sources')
        for pid, proto in scene.prototype_map().items():
            old = originals[pid]
            if old.authoring_mode != proto.authoring_mode:
                raise Failure('stale_revision', 'authoring mode change requires new sources')
            if proto.authoring_mode == 'parametric' and _parametric_source(
                old
            ) != _parametric_source(proto):
                module = ws / 'assets' / f'{pid}.py'
                if module.read_text() != _parametric_source(old):
                    raise Failure('stale_revision', 'cannot overwrite a customized prototype')
                module.write_text(_parametric_source(proto))
                hashes[f'assets/{pid}.py'] = filehash(module)
        expected = {'assets/' + p.id + '.py' for p in scene.prototypes}
        unexpected = (
            set(hashes)
            - expected
            - {
                'assets/parametric_kit.py',
                'assets/__init__.py',
                'scene_main.py',
                'world-ir-meta.json',
            }
        )
        if unexpected:
            raise Failure('invalid_workspace', 'unbound source module')
        bound = []
        for proto in scene.prototypes:
            rel = f'assets/{proto.id}.py'
            if rel not in hashes:
                raise Failure('missing_source', rel)
            bound.append(proto.model_copy(update=dict(source_ref=rel, source_sha256=hashes[rel])))
        requested = _metadata(scene.model_copy(update=dict(prototypes=bound)), plan, legacy_bounds=legacy)
        if meta != requested:
            meta = requested
            write(ws / 'world-ir-meta.json', meta)
            hashes = source_hashes(ws)
        stamp = ws / 'build.json'
        blend = ws / 'scene.blend'
        runner_sha = filehash(BLENDER_RUNNER)
        key = digest(canonical([hashes, runner_sha]))
        if stamp.exists() and blend.is_file():
            old = read(stamp)
            valid_keys = {key}
            if old.get('sources') == hashes and old.get('ir_sha256') == meta['ir_sha256']:
                valid_keys.update(
                    digest(canonical([hashes, prior])) for prior in BUILD_COMPATIBLE_PRIOR_RUNNER_SHAS
                )
            if old.get('key') in valid_keys and old.get('blend') == filehash(blend):
                return meta
        stamp.unlink(missing_ok=True)
        blend.unlink(missing_ok=True)
        # Keep worker logs and diagnostics strictly outside the scene workspace so
        # source/artifact transactions never observe extraneous build logs as edits.
        build_log_dir = Path(log_dir) if log_dir is not None else ws.parent / f'.{ws.name}-build-logs'
        self._worker('build', ws, build_log_dir)
        write(
            stamp, dict(key=key, blend=filehash(blend), sources=hashes, ir_sha256=meta['ir_sha256'])
        )
        return meta

    def render_proxy(self, ir: WorldIR, plan, out_dir: Path, *, cameras=None) -> dict:
        out_dir = Path(out_dir)
        files = save_ir_whitebox(out_dir, ir, plan, cameras=cameras)
        return {
            'backend': self.backend,
            'obj': str(files[0]),
            'review': str(files[1]),
            'summary': read(files[1]),
        }

    def compile_parametric(self, ir: WorldIR, plan, workspace: Path) -> CompileResult:
        ws = Path(workspace)
        assets_dir = ws / 'assets'
        assets_dir.mkdir(parents=True, exist_ok=True)
        (assets_dir / '__init__.py').write_text('', encoding='utf-8')
        kit_path = assets_dir / 'parametric_kit.py'
        kit = PARAMETRIC_KIT_PY
        if self.cfg.get('p6'):
            # Forked S3 workspaces retain their original kit. Only fresh builds reach this compiler.
            cards = self.cfg.get('asset_designs', {})
            levels = {k: v['detail'] for k, v in cards.items()}
            controls = {k: ParametricControls.model_validate(v['controls']).model_dump(exclude={'schema_version'})
                        for k, v in cards.items() if v.get('controls') is not None}
            kit += f'\n_P6_LEVELS = {levels!r}\n_P6_CONTROLS = {controls!r}\n_basic_builder = build_parametric\n'
            kit += (RUNTIME / 'p6_kit.py').read_text() + '\nbuild_parametric = detailed_builder\n'
        kit_path.write_text(kit, encoding='utf-8')

        compiled: dict[str, str] = {}
        hashes: dict[str, str] = {}
        for proto in ir.prototypes:
            if proto.authoring_mode != 'parametric':
                continue
            rel = f'assets/{proto.id}.py'
            target = ws / rel
            code = _parametric_source(proto)
            target.write_text(code, encoding='utf-8')
            compiled[proto.id] = rel
            hashes[proto.id] = filehash(target)

        return CompileResult(
            backend=self.backend,
            compiled_prototypes=compiled,
            source_hashes=hashes,
            shared_library='assets/parametric_kit.py',
        )

    def bind_layout(self, workspace, ir, plan):
        """Bind a newly validated registry in a disposable P5 candidate only."""
        ws = Path(workspace)
        ir.validate_tree(plan)
        write(ws / 'world-ir-meta.json', _metadata(ir, plan))

    def assemble(
        self,
        ir: WorldIR,
        plan,
        workspace: Path,
        custom_sources: dict[str, str] | None = None,
    ) -> AssembleResult:
        ws = Path(workspace)
        ws.mkdir(parents=True, exist_ok=True)
        self._require_blender()
        if any(p.is_symlink() for p in ws.rglob('*')):
            raise Failure('invalid_workspace', 'symlinks not allowed')
        meta = _metadata(ir, plan)
        custom = custom_sources or {}
        comp = self.compile_parametric(ir, plan, ws)

        proto_refs: dict[str, dict[str, str]] = {}
        for pid, rel in comp.compiled_prototypes.items():
            proto_refs[pid] = {'source_ref': rel, 'source_sha256': comp.source_hashes[pid]}

        for proto in ir.prototypes:
            if proto.authoring_mode == 'parametric':
                continue
            rel = f'assets/{proto.id}.py'
            target = ws / rel
            if not custom.get(proto.id, '').strip():
                raise Failure('missing_source', proto.id)
            target.write_text(custom[proto.id])
            proto_refs[proto.id] = dict(source_ref=rel, source_sha256=filehash(target))
        if self.cfg.get('p9') and not ir.environment.get('p9_outdoor_horizon', False):
            scene = (RUNTIME / 'v5_scene.py').read_text()
            hook = '    _build_outdoor_horizon(scene, data)\n'
            if scene.count(hook) != 1:
                raise Failure('invalid_workspace', 'unexpected horizon hook')
            (ws / 'scene_main.py').write_text(scene.replace(hook, ''))
        else:
            shutil.copyfile(RUNTIME / 'v5_scene.py', ws / 'scene_main.py')
        write(ws / 'world-ir-meta.json', meta)
        self._ensure(ws, ir)
        return AssembleResult(
            backend='blender',
            workspace=str(ws),
            entrypoint='scene_main.py',
            mounted_nodes=meta['expected_nodes'],
            prototype_refs=proto_refs,
            ir_sha256=ir.fingerprint(),
        )

    def validate_gates(self, workspace, out_dir, *, ir=None, use_cache: bool = True):
        ws, out = Path(workspace), Path(out_dir)
        errors, checks = [], {}
        l4 = dict(status='unverified', conflicts=[])
        cache_key = None
        try:
            hashes = source_hashes(ws)
            for rel in hashes:
                if rel.endswith('.py'):
                    compile((ws / rel).read_text(), rel, 'exec')
            checks['py_syntax'] = {'status': 'pass'}
            meta = self._ensure(ws, ir)
            blend = ws / 'scene.blend'
            if use_cache and blend.is_file():
                post_hashes = source_hashes(ws)
                cache_key = (
                    digest(canonical([post_hashes, filehash(BLENDER_RUNNER)])),
                    filehash(blend),
                    meta['ir_sha256'],
                )
                with self._validate_lock:
                    cached = self._validate_cache.get(cache_key)
                if cached is not None:
                    cached_data, cached_report = cached
                    out.mkdir(parents=True, exist_ok=True)
                    write(out / 'blender-validate.json', copy.deepcopy(cached_data))
                    report_copy = copy.deepcopy(cached_report)
                    write(out / 'v5-gates.json', report_copy)
                    return GateResult.model_validate(report_copy)
            scene = WorldIR.model_validate(meta['ir'])
            conflicts = ir_conflicts(
                scene, ScenePlan.model_validate(meta['plan']), cameras=scene.camera_graph
            )
            checks['whitebox'] = dict(conflicts=conflicts, status='fail' if conflicts else 'pass')
            if conflicts:
                errors.append(str(conflicts[:5]))
            data = self._worker('validate', ws, out)
            checks['blender_reopen_and_bvh'] = data
            l4 = data['l4_mesh_check']
            if data['status'] != 'pass' or l4['status'] != 'verified':
                errors.append(str(dict(missing=data['missing_nodes'], **_mesh_feedback(l4['conflicts'], scene))))
        except (Failure, OSError, ValueError, SyntaxError) as exc:
            checks.setdefault('py_syntax', {'status': 'fail'})
            errors.append(str(exc))
        report = GateResult(
            backend='blender', passed=not errors, checks=checks, l4_mesh_check=l4, errors=errors
        )
        write(out / 'v5-gates.json', report.model_dump())
        if report.passed and cache_key is not None:
            with self._validate_lock:
                if len(self._validate_cache) >= 64:
                    self._validate_cache.pop(next(iter(self._validate_cache)))
                self._validate_cache[cache_key] = (
                    copy.deepcopy(checks['blender_reopen_and_bvh']),
                    report.model_dump(),
                )
        return report

    def capture_views_and_masks(
        self,
        workspace,
        out_dir,
        *,
        ir=None,
        cameras=None,
        interior=False,
        hero_target=None,
        width=None,
        height=None,
        samples=None,
        clip_start: float = 0.10,
        skip_masks: bool = False,
        denoise: bool = False,
        subframes: dict[str, float] | None = None,
        parallel: bool = True,
        overview_cameras: list[CameraSpec] | None = None,
    ):
        ws, out = Path(workspace), Path(out_dir).resolve()
        self._require_blender()
        if not (ws / 'scene.blend').is_file():
            raise Failure('missing_deliverable', 'scene.blend')
        meta = self._ensure(ws, ir)
        ir = ir or WorldIR.model_validate(meta['ir'])
        mode, default = build_inspection_cameras(ir, interior=interior, hero_target=hero_target)
        base_default = (
            [c.model_copy(deep=True) for c in overview_cameras]
            if (overview_cameras and not hero_target)
            else default
        )
        cams = list(base_default if cameras is None else cameras)
        if cameras is None and not hero_target:
            motion_frames = sorted({f for t in meta['motion'] for f in t['frames']})
            for idx, t in enumerate(meta['cameras'] or ([{}] if meta['motion'] else [])):
                t_frames = sorted(set(t.get('frames') or []))
                if not t_frames:
                    sample_frames = list(meta['frames'])
                elif len(t.get('points') or []) > 1:
                    mids = [(a + b) // 2 for a, b in zip(t_frames, t_frames[1:])]
                    in_range_motion = [f for f in motion_frames if t_frames[0] <= f <= t_frames[-1]]
                    sample_frames = sorted(set(t_frames + mids + in_range_motion))
                elif motion_frames:
                    m_pick = [motion_frames[0], motion_frames[len(motion_frames) // 2], motion_frames[-1]]
                    sample_frames = sorted({t_frames[0], *m_pick})
                else:
                    sample_frames = [t_frames[0]]
                for frame in sample_frames:
                    cams.append(
                        CameraSpec(
                            name=f'shot_{idx}_{frame}',
                            frame=frame,
                            track=idx if t else None,
                            position=t['points'][0] if t else base_default[0].position,
                            target=t.get('target', base_default[0].target),
                            fov=t.get('fov', base_default[0].fov),
                        )
                    )
        if hero_target and not any(
            hero_target in (n.id, n.prototype_id) for n in ir.nodes if n.prototype_id
        ):
            raise Failure('invalid_capture', 'unknown hero')
        if not cams or len({c.name for c in cams}) != len(cams):
            raise Failure('invalid_capture', 'empty or duplicate cameras')
        size = self.cfg.get('size', [256, 192])
        cam_payload = []
        for c in cams:
            item = c.model_dump()
            if subframes and c.name in subframes:
                item['subframe'] = float(subframes[c.name])
            cam_payload.append(item)
        use_gpu = self._use_gpu_capture() and not hasattr(self._diagnostic, 'execute')
        req = dict(
            cameras=cam_payload,
            width=width or size[0],
            height=height or size[1],
            samples=samples or self.cfg.get('samples', 6),
            clip_start=float(clip_start),
            skip_masks=bool(skip_masks),
            denoise=bool(denoise),
            interior=bool(interior or getattr(ir, 'interior', False)),
        )
        if use_gpu:
            req['use_gpu'] = True
        write(out / 'capture-request.json', req)
        workers = 1
        if parallel and not use_gpu and len(cam_payload) >= 8 and not hasattr(self._diagnostic, 'execute'):
            max_workers = worker_limit(self, ws)
            workers = min(max_workers, max(1, len(cam_payload) // 4))
        if workers > 1:
            chunk_sz = (len(cam_payload) + workers - 1) // workers
            batches = [
                (idx, cam_payload[start : start + chunk_sz])
                for idx, start in enumerate(range(0, len(cam_payload), chunk_sz))
            ]

            def _run_capture_batch(item):
                bidx, b_cams = item
                b_out = out / f'_batch-{bidx}'
                b_req = dict(req, cameras=b_cams)
                return bidx, b_cams, self._worker('capture', ws, b_out, b_req)

            with ThreadPoolExecutor(max_workers=len(batches)) as pool:
                batch_results = list(pool.map(_run_capture_batch, batches))

            merged_rgb: dict[str, str] = {}
            merged_mask: dict[str, str] = {}
            merged_temporal: dict[str, dict] = {}
            id_palette: dict = {}
            owners: dict = {}
            log_parts: list[str] = []
            kinds = ('rgb',) if skip_masks else ('rgb', 'mask')
            for bidx, b_cams, bdata in batch_results:
                b_out = out / f'_batch-{bidx}'
                if not skip_masks:
                    if not id_palette:
                        id_palette = dict(bdata['id_palette'])
                        owners = dict(bdata['owners'])
                    elif bdata['id_palette'] != id_palette or bdata['owners'] != owners:
                        raise Failure('invalid_capture', 'inconsistent mask palette across parallel batches')
                for cspec in b_cams:
                    cname = cspec['name']
                    for kind in kinds:
                        rel = f'{cname}_{kind}.png'
                        src_file = b_out / rel
                        dst_file = out / rel
                        os.replace(src_file, dst_file)
                        if kind == 'rgb':
                            merged_rgb[cname] = str(dst_file)
                        else:
                            merged_mask[cname] = str(dst_file)
                    merged_temporal[cname] = bdata['temporal'][cname]
                blog = b_out / 'capture.log'
                if blog.is_file():
                    log_parts.append(f'=== batch {bidx} ===\n' + blog.read_text(errors='replace'))
                shutil.rmtree(b_out, ignore_errors=True)
            if log_parts:
                (out / 'capture.log').write_text('\n'.join(log_parts), encoding='utf-8')
            data = dict(
                rgb_paths=merged_rgb,
                mask_paths=merged_mask,
                id_palette=id_palette,
                owners=owners,
                temporal=merged_temporal,
            )
            write(out / 'blender-capture.json', data)
        else:
            data = self._worker('capture', ws, out, req)
        for cam in cams:
            actual = data['temporal'][cam.name]
            if cam.track is not None:
                cam.position = actual['position']
        if skip_masks:
            coverage = {}
            mask_paths = {}
        else:
            coverage = _compute_mask_coverage(data['mask_paths'], data['id_palette'], data['owners'])
            if set(coverage) != set(meta['expected_nodes']) or not any(
                c['pixels'] for c in coverage.values()
            ):
                raise Failure('invalid_capture', 'missing objects or entirely empty masks')
            mask_paths = data['mask_paths']
        bundle = CaptureBundle(
            backend='blender',
            capture_mode=mode,
            cameras=cams,
            rgb_paths=data['rgb_paths'],
            mask_paths=mask_paths,
            coverage=coverage,
            temporal=data['temporal'],
            out_dir=str(out),
        )
        write(out / 'capture-bundle.json', bundle.model_dump())
        return bundle

    def precheck_cameras(
        self,
        workspace,
        out_dir,
        *,
        ir=None,
        camera_specs: list[dict],
        width: int = 256,
        height: int = 192,
        clip_start: float = 0.10,
        check_near_occlusion: bool = False,
        interior: bool = False,
        near_occlusion_dist_m: float | None = None,
    ) -> dict:
        """Run deterministic 0-LLM BVH camera precheck in Blender BEFORE invoking Cycles."""
        ws, out = Path(workspace), Path(out_dir).resolve()
        self._require_blender()
        if not (ws / 'scene.blend').is_file():
            raise Failure('missing_deliverable', 'scene.blend')
        self._ensure(ws, ir)
        req = dict(
            cameras=camera_specs,
            width=int(width),
            height=int(height),
            clip_start=float(clip_start),
            check_near_occlusion=bool(check_near_occlusion),
            interior=bool(interior),
        )
        if near_occlusion_dist_m is not None:
            req['near_occlusion_dist_m'] = float(near_occlusion_dist_m)
        write(out / 'precheck-request.json', req)
        from .precheck_batches import BATCH_SIZE, precheck_batches

        initial_timeout = False
        if len(camera_specs) <= BATCH_SIZE and not (out / 'precheck-batches').is_dir():
            try:
                return self._worker('precheck', ws, out, req)
            except Failure as exc:
                if exc.code != 'blender_timeout' or len(camera_specs) <= 1:
                    raise
                initial_timeout = True
        identity = [filehash(f) for f in (ws/'scene.blend', ws/'world-ir-meta.json', BLENDER_RUNNER)]
        binary = Path(self._require_blender())
        identity.extend((str(binary), binary.stat().st_ctime_ns))
        return precheck_batches(
            out, req, identity, lambda folder, chunk: self._worker('precheck', ws, folder, chunk),
            initial_timeout=initial_timeout,
        )

    def render_geometry_preview(
        self,
        workspace,
        out_dir,
        *,
        ir=None,
        cameras: list[CameraSpec],
        engine: str = 'BLENDER_WORKBENCH',
        width: int = 256,
        height: int = 192,
    ) -> dict:
        """Render S6 clay preview via Workbench/EEVEE with deterministic headless software fallback."""
        ws, out = Path(workspace), Path(out_dir).resolve()
        self._require_blender()
        if not (ws / 'scene.blend').is_file():
            raise Failure('missing_deliverable', 'scene.blend')
        self._ensure(ws, ir)
        req = dict(
            kind='clay',
            engine=engine,
            cameras=[c.model_dump() for c in cameras],
            width=int(width),
            height=int(height),
        )
        try:
            return self._worker('preview', ws, out, req)
        except Failure as exc:
            if exc.code != 'blender_failed' or engine == 'software_silhouette':
                raise
            # Process-level OpenGL/EGL exit in headless Linux -> deterministic software silhouette fallback.
            fallback_req = dict(req, engine='software_silhouette', fallback_reason=str(exc)[-240:])
            res = self._worker('preview', ws, out, fallback_req)
            res['engine_requested'] = engine
            res['fallback_used'] = True
            return res

    def render_material_preview(
        self,
        out_dir,
        *,
        material_spec: dict,
        lookdev: dict | None = None,
        long_edge_px: int = 512,
        samples: int = 6,
    ) -> dict:
        """Render isolated 512px dual-light Cycles preview for a material family (never mutates S4 Lookdev)."""
        out = Path(out_dir).resolve()
        self._require_blender()
        req = dict(
            kind='material_dual_light',
            material_spec=material_spec,
            lookdev=lookdev or {},
            long_edge_px=int(long_edge_px),
            samples=int(samples),
        )
        return self._worker('preview', out, out, req)

    def export_deliverable(self, workspace, out_dir):
        ws, dest = Path(workspace), Path(out_dir).resolve()
        if not (ws / 'scene.blend').is_file():
            raise Failure('missing_deliverable', 'scene.blend')
        self._ensure(ws)
        if dest.exists() and any(dest.iterdir()):
            raise Failure('delivery_exists', str(dest))
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            stage = Path(tmp) / 'delivery'
            for rel in [*source_hashes(ws), 'scene.blend', 'build.json']:
                (stage / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ws / rel, stage / rel)
            gate = self.validate_gates(stage, Path(tmp) / 'check')
            if not gate.passed:
                raise Failure('deliverable_reopen_failed', str(gate.errors))
            hashes = {
                str(p.relative_to(stage)): filehash(p) for p in stage.rglob('*') if p.is_file()
            }
            manifest = DeliverableManifest(
                backend='blender',
                status='reopened',
                deliverable_dir=str(dest),
                primary_file='scene.blend',
                artifacts=sorted(hashes),
                hashes=hashes,
            )
            write(stage / 'manifest.json', manifest.model_dump())
            stage.replace(dest)
            return manifest
