"""Internal exploration of a native scene. Never add these views to the benchmark."""
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from .scene_records import artifact, verify_artifact
from .workspace import Failure, canonical, describe, digest, filehash, lock, read, write


def inspection_views(plan):
    """World-space poses, fixed by the plan so before/after views are comparable."""
    centers = np.array([r.center for r in plan.regions])
    half = np.array([r.extents for r in plan.regions]) / 2
    low, high = (centers - half).min(0), (centers + half).max(0)
    middle = (low + high) / 2
    span = max(float(max(high - low)), 1.0)
    views = []

    def add(name, position, target, region=None):
        views.append(dict(name=name, position=position.tolist(), lookAt=target.tolist(),
                          fov=50, far=max(200., span * 6), region=region))

    add("overhead", middle + span * np.array([0, 1.35, .01]), middle)
    for name, axis in [('west', [-1, .48, .27]), ('east', [1, .48, -.27]),
                       ('north', [-.2, .32, -1]), ('south', [.2, .32, 1])]:
        add(name, middle + span * np.array(axis) * .89, middle)

    for i, (region, center, radius) in enumerate(zip(plan.regions, centers, half, strict=True)):
        # Look in from the outer edge and along the long axis of each district.
        narrow = 0 if radius[0] <= radius[2] else 2
        long = 2 - narrow
        outward = np.eye(3)[narrow] * (1 if center[narrow] >= middle[narrow] else -1)
        along = np.eye(3)[long]
        distance = max(radius[narrow], radius[1], radius[long] * .32, 1.)
        for sign, label in [(-1, 'outer-a'), (1, 'outer-b')]:
            target = center + along * sign * radius[long] * .48
            eye = target + outward * (radius[narrow] + distance * 1.45)
            eye += along * sign * distance * .5
            eye[1] = center[1] + max(radius[1] * 1.25, distance * .66)
            if radius[1] < radius[narrow] * .5 and radius[long] > radius[narrow] * 2:
                # A low channel or path can be occluded from both banks.
                eye = center + along * sign * radius[long] * .93
                eye[1] += max(radius[narrow] * .8, radius[1] * 2, 1.5)
            add(f"region-{i}-{label}", eye, target, region.id)
    return views


def measure(plan, folder, views, capture):
    """Measure actual mask support, separately from any semantic quality judgment."""
    rows = capture['registry']
    zones = {r.zone: r.id for r in plan.regions}
    if len(zones) != len(plan.regions):
        raise Failure('invalid_plan', 'ambiguous region to zone mapping')
    objects = {r['object_id']: dict(zone=r['zone_id'], views={}) for r in rows}
    codes = {row['instance_id']: row for row in rows}
    if len(codes) != len(rows) or len(objects) != len(rows) or 0 in codes:
        raise Failure('invalid_registry', 'duplicate or reserved mask IDs')
    frames = []
    for pose, frame in zip(views, capture['frames'], strict=True):
        if frame['camera']['camera_id'] != pose['name']:
            raise Failure('invalid_trajectory', pose['name'])
        files = {key: artifact(folder, folder / frame['passes'][key]).model_dump()
                 for key in ('instance', 'rgb')}
        with Image.open(folder / files['instance']['path']) as im:
            mask = np.array(im.convert('RGB'), dtype=np.uint32)
        ids = mask[:, :, 0] + 256 * mask[:, :, 1] + 65536 * mask[:, :, 2]
        pixels = {r.id: 0 for r in plan.regions}
        for key, count in zip(*np.unique(ids, return_counts=True), strict=True):
            if key == 0:
                continue
            if key not in codes:
                raise Failure('invalid_registry', f'unmapped instance mask {key}')
            row = codes[key]
            objects[row['object_id']]['views'][pose['name']] = int(count)
            if row['zone_id'] in zones:
                pixels[zones[row['zone_id']]] += int(count)
        frames.append(dict(**files, name=pose['name'], target=pose['region'], pixels=pixels))
    # A mesh-free parent has no instance pixels of its own. Propagate its descendants.
    parents = {r['object_id']: r.get('parent_id') for r in rows}
    for oid in reversed(objects):
        child = objects[oid]
        if parent := parents[oid]:
            totals = objects[parent]['views']
            for view, count in child['views'].items():
                totals[view] = totals.get(view, 0) + count
        child['visibility'] = 'observed' if max(child['views'].values(), default=0) >= 64 else 'unverified'
    regions = {}
    for region in plan.regions:
        seen = [f['name'] for f in frames if f['pixels'][region.id] >= 512]
        outer = [f['name'] for f in frames if f['target'] == region.id and f['name'] in seen]
        regions[region.id] = dict(zone=region.zone, observed_views=seen, outer_views=outer,
                                  visibility='observed' if len(seen) >= 2 and outer else 'unverified')
    return dict(regions=regions, objects=objects, frames=frames)


def inspect_scene(ws, folder, plan, cfg, *, extra=()):
    ws, folder = ws.resolve(), folder.resolve()
    if folder.is_relative_to(ws):
        raise Failure('invalid_path', 'inspection output must be outside the scene')
    views = inspection_views(plan) + list(extra)
    request = dict(width=768, height=432, fps=1, frames=len(views), views=views, object_id=None)
    runtime = Path('runtime/capture')
    identity = dict(source=describe(ws), plan=digest(canonical(plan.model_dump())),
                    settings=request, renderer={n: filehash(runtime / n)
                                                for n in ('frame_host.mjs', 'capture.mjs')})
    with lock(folder / '.inspect.lock'):
        path = folder / 'coverage.json'
        if path.exists():
            report = read(path)
            if report['identity'] != identity:
                raise Failure('stale_revision', str(folder))
            capture = read(verify_artifact(folder, report['capture']))
            for frame in report['frames']:
                for key in ('rgb', 'instance'):
                    verify_artifact(folder, frame[key])
            measured = measure(plan, folder, views, capture)
            if any(report[key] != value for key, value in measured.items()):
                raise Failure('corrupt_artifact', str(path))
            return report
        request_path = folder / 'request.json'
        if request_path.exists() and read(request_path) != identity:
            raise Failure('stale_revision', str(folder))
        write(request_path, identity)
        write(folder / 'plan.json', request)
        rt = (Path(cfg['verse']) / 'harness/runtime_js').resolve()
        with (folder / 'capture.log').open('a') as log:
            subprocess.run(['node', runtime / 'capture.mjs', ws, folder, rt, folder / 'plan.json'],
                           check=True, timeout=900, stdout=log, stderr=subprocess.STDOUT)
        if describe(ws) != identity['source']:
            raise Failure('stale_revision', 'source changed during inspection')
        capture = folder / 'frames.json'
        report = dict(identity=identity, capture=artifact(folder, capture).model_dump(),
                      **measure(plan, folder, views, read(capture)))
        write(path, report)
        return report


def write_gallery(folder, report):
    """One offline HTML file for review from machines without port forwarding."""
    import base64
    from html import escape
    from io import StringIO

    path = folder / 'inspection.html'
    with StringIO() as page:
        page.write("""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'">
<title>CoWorld · 场景巡检</title><style>
body{background:#101c21;color:#e3eced;font:15px system-ui;margin:3vw}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(460px,100%),1fr));gap:20px}
figure{margin:0;background:#1d3239;border-radius:10px;overflow:hidden}img{width:100%;display:block}
figcaption{padding:12px;line-height:1.7}b{color:#94dfcb}small{color:#b6c9ce}
</style><h1>CoWorld · 场景巡检</h1><p>固定机位 · 第 0 秒 · 仅供内部诊断</p>
<p>像素数来自物体遮罩，仅表示可见范围。遮挡、镜头朝向和未登记的背景都会影响结果。</p>""")
        for rid, region in report['regions'].items():
            status = '有多视角证据' if region['visibility'] == 'observed' else '证据不足'
            page.write(f'<p><b>{escape(rid)}</b> · {status} · {len(region["observed_views"])} 个可见视角</p>')
        page.write('<main>')
        for f in report['frames']:
            uri = base64.b64encode(verify_artifact(folder, f['rgb']).read_bytes()).decode('ascii')
            counts = sorted(f['pixels'].items(), key=lambda pair: -pair[1])
            names = ' · '.join(f'{escape(key)} {count:,} px' for key, count in counts if count)
            label = escape(f['name']) + ' · ' + escape(f['target'] or '全景')
            page.write(f'<figure><img loading="lazy" alt="{label}" src="data:image/png;base64,{uri}">'
                       f'<figcaption><b>{label}</b><br><small>{names or "未观测到已登记区域"}</small></figcaption></figure>')
        page.write('</main></html>')
        path.write_text(page.getvalue(), encoding='utf-8')
    return path
