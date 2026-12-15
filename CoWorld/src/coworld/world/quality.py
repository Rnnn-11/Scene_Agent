"""Roll up measured component coverage and visual findings for exactly one snapshot."""
from collections import Counter

from ..scene_records import artifact, verify_artifact
from ..workspace import read, write

FACES = ('Front', 'East', 'Rear', 'West', 'Roof')


def component_views(node, report):
    if node.kind != 'building':
        return {}
    result = {}
    for name in FACES:
        key = node.oid + '/' + name
        counts = report['objects'].get(key, {}).get('views', {})
        result[name] = sorted(v for v, count in counts.items() if count >= 64)
    return result


def register_quality(world, layers, report, reviews, checks):
    rows = {}
    for node in world.nodes:
        if node.kind == 'group':
            continue
        components = component_views(node, report)
        gaps = [name for name, views in components.items() if not views]
        review = reviews.get(node.id)
        status = 'unverified'
        if review and review['quality'] is not None:
            if review['defect'].strip():
                status = 'defect'
            elif not gaps:
                status = 'reviewed'
        rows[node.id] = dict(region=node.region, layer=layers[node.id], checks=checks[node.id],
                             components=components, missing_views=gaps, review=review, status=status)

    def counts(parts):
        return dict(Counter(rows[p.id]['status'] for p in parts))

    groups = {}
    for group in (p for p in world.nodes if p.kind == 'group'):
        children, pending = [], [group.id]
        while pending:
            parent = pending.pop()
            for child in world.nodes:
                if child.parent == parent:
                    if child.kind == 'group':
                        pending.append(child.id)
                    else:
                        children.append(child)
        groups[group.id] = dict(checks=group.checks, descendants=counts(children))
    regions = {r: counts(n for n in world.nodes if n.region == r and n.kind != 'group')
               for r in sorted({n.region for n in world.nodes})}
    return dict(objects=rows, groups=groups, regions=regions)


def delivery_quality(run, selected, world, layers, objects, revision, expected):
    """Only include ratings with matching request source and verified cited images."""
    refs = {r['path']: r for r in selected['evidence']}
    reviews = {}
    for path, ref in sorted(refs.items()):
        if not path.endswith('/diagnosis.json'):
            continue
        folder = verify_artifact(run, ref).parent
        source = (folder / 'before/coverage.json').relative_to(run).as_posix()
        if source not in refs:
            continue
        report = read(verify_artifact(run, refs[source]))
        if report['identity']['source'] != expected:
            continue
        frames = {f['name']: f for f in report['frames']}
        for item in read(folder / 'diagnosis.json')['regions']:
            evidence = [artifact(run, verify_artifact(folder / 'before', frames[name]['rgb'])).model_dump()
                        for name in item['views']]
            reviews[item['region']] = dict(**item, evidence=evidence)
    checks = {t['id']: t['checks'] for t in read(run / 'world/queue.json')['tasks']}
    result = register_quality(world, layers, dict(objects=objects), reviews, checks)
    dest = run / 'coverage' / revision / 'quality.json'
    write(dest, dict(revision=revision, scope='internal_only', **result))
    return artifact(run, dest).model_dump()
