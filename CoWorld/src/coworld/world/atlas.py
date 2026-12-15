"""Planning roles and deterministic internal sampling, independent of benchmark cameras."""
from collections import Counter
from typing import Literal

from pydantic import Field, model_validator

from .graph import Part, World

BRIEF = (
    "Map primary subjects, secondary spaces and perimeter transitions where appropriate to the brief. "
    "Use layer core, secondary, edge or backdrop for every task, including logical groups. "
    "Backdrop is unreachable scenery only. A small scene may need only core. "
    "Make reachable backs and side paths independently inspectable. Resolve ground seams, "
    "ends of routes, sightlines beyond corners and low-angle silhouettes. Maintain detail at "
    "walking distance throughout. Vary repeated modules and furnish spaces according to use. "
    "Respect the user's style and scale. Include concrete visual checks per task."
)


class LayerPart(Part):
    layer: Literal['core', 'secondary', 'edge', 'backdrop']

    @model_validator(mode='after')
    def reachable(self):
        if self.accessible and self.layer == 'backdrop':
            raise ValueError('accessible tasks cannot be backdrop')
        return self


class LayerWorld(World):
    nodes: list[LayerPart] = Field(min_length=1, max_length=512)

    def split(self):
        plain = World.model_validate(self.model_dump(exclude={'nodes': {'__all__': {'layer'}}}))
        return plain, {p.id: p.layer for p in self.nodes}


def ranked(world, layers, survey, skip, *, components=False):
    """Balance visits across districts and depth layers before revisiting the same cell."""
    nodes = [p for p in world.nodes if p.kind != 'group']
    regions, bands, cells = Counter(), Counter(), Counter()

    def count(p):
        regions[p.region] += 1
        bands[layers[p.id]] += 1
        cells[p.region, layers[p.id]] += 1

    gaps = Counter()
    if components:
        from .quality import component_views
        for p in nodes:
            if p.accessible:
                gaps[p.id] = sum(not views for views in component_views(p, survey).values())

    def priority(p):
        layer = layers[p.id]
        values = survey['objects'][p.oid]['views'].values()
        return (regions[p.region], bands[layer], cells[p.region, layer], -gaps[p.id],
                sum(x >= 512 for x in values), max(values, default=0),
                layer == 'backdrop', p.id)

    remaining = []
    for p in nodes:
        if p.id in skip:
            count(p)
        else:
            remaining.append(p)
    while remaining:
        part = min(remaining, key=priority)
        remaining.remove(part)
        yield part
        count(part)


def summarize(world, layers, report):
    """Visibility evidence only. Never infer a missing object from a missing view."""
    cells, rows = {}, {}
    frames = {f['name']: f['target'] for f in report['frames']}
    for part in world.nodes:
        if part.kind == 'group':
            continue
        cell = cells.setdefault(part.region, {}).setdefault(layers[part.id],
                                                           dict(total=0, observed=0, unverified=[]))
        counts = report['objects'][part.oid]['views']
        visible = sorted(k for k, v in counts.items() if v >= 512 and k in frames)
        supported = len(visible) >= 2 and any(frames[k] == part.region for k in visible)
        cell['total'] += 1
        if supported:
            cell['observed'] += 1
        else:
            cell['unverified'].append(part.id)
        rows[part.id] = dict(layer=layers[part.id], region=part.region, views=visible,
                             status='observed' if supported else 'unverified')
    return dict(cells=cells, objects=rows, threshold_px=512)


def within_part(old, new, part):
    """Only permit changes inside an existing ownership tree, preserving IDs and transforms."""
    return within_parts(old, new, [part])


def within_parts(old, new, parts):
    if old.keys() != new.keys() or not parts or any(p.oid not in old for p in parts):
        return False
    anchors = {p.oid: p for p in parts}
    for oid, row in old.items():
        edited = new[oid]
        if row == edited:
            continue
        root = '/'.join(oid.split('/')[:2])
        if root not in anchors:
            return False
        part, anchor = anchors[root], old[root]
        if any(row.get(k) != edited.get(k) for k in ('parent_id', 'zone_id', 'edit_paths', 'editable')):
            return False
        if row['zone_id'] != anchor['zone_id'] or part.path not in row.get('edit_paths', []):
            return False
        if oid == part.oid and row.get('transform') != edited.get('transform'):
            return False
        cursor, seen = oid, set()
        while cursor != part.oid:
            if cursor in seen or cursor not in old or not cursor.startswith(part.oid + '/'):
                return False
            seen.add(cursor)
            cursor = old[cursor].get('parent_id')
    return True


def perimeter_views(plan):
    """Face inwards from two opposite corners, near street height for outdoor scenes."""
    import numpy as np

    centers = np.array([r.center for r in plan.regions])
    radii = np.array([r.extents for r in plan.regions]) / 2
    low, high = (centers - radii).min(0), (centers + radii).max(0)
    middle = (low + high) / 2
    span = max(1., high[0] - low[0], high[2] - low[2])
    middle[1] = min(high[1], max(low[1], 0.) + min(1.6, span * .12))
    offset = np.array([.57 * (high[0] - low[0]), .025 * span, .57 * (high[2] - low[2])])
    return [dict(name='edge-' + name, position=(middle + offset * [sign, 1, sign]).tolist(),
                 lookAt=middle.tolist(), fov=57, far=max(200., 6 * span), region=None)
            for sign, name in [(1, 'a'), (-1, 'b')]]


def survey_revision(run, source, revision, cfg):
    from ..scene_coverage import inspect_scene, write_gallery
    from ..scene_records import ScenePlan, artifact, verify_artifact
    from ..workspace import read, write
    from .scheduler import check_bindings

    folder = run / 'coverage' / revision
    plan = ScenePlan.model_validate(read(run / 'scene-plan.json'))
    world = World.model_validate(read(run / 'world/graph.json'))
    report = inspect_scene(source, folder, plan, cfg, extra=perimeter_views(plan))
    check_bindings(world, plan, read(verify_artifact(folder, report['capture'])))
    atlas = summarize(world, read(run / 'world/layers.json'), report)
    gallery = write_gallery(folder, report)
    atlas.update(revision=revision, gallery=artifact(run, gallery).model_dump(), evidence=artifact(run, folder / 'coverage.json').model_dump())
    write(folder / 'atlas.json', atlas)
    return atlas


def delivery_atlas(run, source, selected, cfg):
    """Consolidate overview and matching detail evidence without leaking it to the judge."""
    from ..scene_coverage import write_gallery
    from ..scene_records import artifact, verify_artifact
    from ..workspace import describe, read, write

    revision = selected['snapshot']['revision']
    overview = survey_revision(run, source, revision, cfg)
    origin = verify_artifact(run, overview['evidence'])
    expected = describe(source)
    graph = World.model_validate(read(run / 'world/graph.json'))
    layers = read(run / 'world/layers.json')
    reports = [origin]
    for ref in selected['evidence']:
        if ref['path'].endswith(('/before/coverage.json', '/after/coverage.json')):
            reports.append(verify_artifact(run, ref))

    frames, refs, used = [], [], set()
    objects = {p.oid: dict(views={}) for p in graph.nodes if p.kind != 'group'}
    if cfg.get('specialists'):
        from .quality import FACES, delivery_quality
        objects.update({p.oid + '/' + face: dict(views={})
                        for p in graph.nodes if p.kind == 'building' for face in FACES})
    for path in reports:
        report = read(path)
        if report['identity']['source'] != expected:
            continue
        refs.append(artifact(run, path).model_dump())
        for frame in report['frames']:
            name = frame['name']
            if name in used or (path != origin and not name.startswith('detail-')):
                continue
            used.add(name)
            for key in ('rgb', 'instance'):
                image = verify_artifact(path.parent, frame[key])
                frame[key] = artifact(run, image).model_dump()
            frames.append(frame)
            for oid in objects:
                objects[oid]['views'][name] = report['objects'].get(oid, {}).get('views', {}).get(name, 0)
    result = summarize(graph, layers, dict(frames=frames, objects=objects))
    regions = {}
    for region, cells in result['cells'].items():
        seen = [f['name'] for f in frames if f['pixels'][region] >= 512]
        regions[region] = dict(observed_views=seen, visibility=(
            'observed' if all(c['observed'] == c['total'] for c in cells.values()) else 'unverified'))
    gallery = write_gallery(run, dict(frames=frames, regions=regions))
    if cfg.get('specialists'):
        quality = delivery_quality(run, selected, graph, layers, objects, revision, expected)
        result['quality'] = quality
        refs.append(quality)
    result.update(revision=revision, evidence=refs, gallery=artifact(run, gallery).model_dump())
    dest = run / 'coverage' / revision / 'delivery-atlas.json'
    write(dest, result)
    return artifact(run, dest)
