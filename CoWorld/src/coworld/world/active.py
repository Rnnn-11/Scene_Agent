"""Derive supplementary viewpoints from measured object visibility, never from the blind judge."""
import math
import numpy as np

from ..scene_coverage import inspect_scene
from ..scene_records import verify_artifact
from ..workspace import read, write
from .scheduler import check_bindings


def _blocked(eye, target, boxes):
    # Segment vs inflated AABB. Final visibility must still be measured by masks.
    direction=target-eye
    for lower,upper in boxes:
        near,far=0.,1.
        for origin,delta,lo,hi in zip(eye,direction,lower-.12,upper+.12):
            if abs(delta)<1e-8:
                if not lo<=origin<=hi:
                    break
            else:
                a,b=sorted(((lo-origin)/delta,(hi-origin)/delta))
                near,far=max(near,a),min(far,b)
                if near>far:
                    break
        else:
            return True
    return False


def next_views(world, capture, survey, skip=(), limit=3, *, layers=None, attempted=None, components=False):
    # Descendant meshes inside the target must not occlude their own anchor.
    anchors = {n.oid for n in world.nodes if n.kind != 'group'}
    bounds={r['object_id']:np.asarray(r['world_aabb_m'],float)
            for r in capture['registry'] if r.get('world_aabb_m') and r['object_id'] in anchors}
    candidates=[]
    for n in world.nodes if layers is None else ():
        if n.kind=='group' or not n.accessible or n.id in skip or n.oid not in bounds:
            continue
        counts=survey['objects'][n.oid]['views']
        rank=(n.kind!='building',sum(x>=512 for x in counts.values()),max(counts.values(),default=0),n.id)
        candidates.append((rank,n))
    output=[]
    if layers is not None:
        from .atlas import ranked
        queue = ranked(world, layers, survey, skip, components=components)
    else:
        queue = (node for _, node in sorted(candidates)[:limit])
    sampled = 0
    for node in queue:
        if sampled >= limit:
            break
        if attempted is not None:
            attempted.append(node.id)
        start = len(output)
        box=bounds[node.oid]
        center=box.mean(0)
        span=max(.5,float(max(box[1]-box[0])))
        others=[b for oid,b in bounds.items() if oid!=node.oid]
        detailed = components and node.kind == 'building'
        for face,angle in [('rear',180),('front',0),('side',90),('west',270)]:
            a=math.radians(node.yaw+angle)
            for height in (.15,.72,1.35):
                eye=center+span*np.array([1.42*math.sin(a),height,1.42*math.cos(a)])
                if not _blocked(eye,center,others):
                    output.append(dict(name='detail-'+node.id+'-'+face,position=eye.tolist(),
                        lookAt=center.tolist(),fov=50,far=max(200.,span*10),region=node.region))
                    break
            if not detailed and len(output) - start >= 2:
                break
        if detailed:
            eye = center + span*np.array([0., 1.5, .13])
            if not _blocked(eye, center, others):
                output.append(dict(name='detail-'+node.id+'-roof', position=eye.tolist(),
                                   lookAt=center.tolist(), fov=50, far=max(200., span*10), region=node.region))
        if layers is not None and len(output) - start < 2:
            del output[start:]
        elif len(output) > start:
            sampled += 1
    return output


def inspect_assets(source, out, plan, world, cfg, skip=(), *, layers=None, survey_dir=None):
    from .atlas import perimeter_views
    folder = survey_dir or out / 'survey'
    baseline = inspect_scene(source, folder, plan, cfg, extra=perimeter_views(plan) if layers else ())
    capture = read(verify_artifact(folder, baseline['capture']))
    check_bindings(world,plan,capture)
    attempted = []
    extra = next_views(world, capture, baseline, skip, cfg.get('active_assets', 3),
                       layers=layers, attempted=attempted, components=bool(cfg.get('specialists')))
    before=inspect_scene(source,out/'before',plan,cfg,extra=extra)
    scores={}
    for n in world.nodes:
        if n.kind=='group':
            continue
        pixels=before['objects'][n.oid]['views']
        views=[f['name'] for f in extra if f['name'].startswith('detail-'+n.id+'-')
               and pixels.get(f['name'],0)>=512]
        scores[n.id]=dict(region=n.region,kind=n.kind,measurements=pixels,
            checks=n.checks,observed_views=views,outer_views=views,zone=n.id,
            visibility='observed' if len(views)>=2 else 'unverified')
    if cfg.get('specialists'):
        from .quality import component_views
        for node in world.nodes:
            if node.kind != 'group':
                scores[node.id].update(parent=node.parent, components=component_views(node, before))
    index = dict(objects=scores, extra_views=extra, skipped=list(skip))
    if layers is not None:
        from .atlas import summarize
        for key, row in scores.items():
            row['layer'] = layers[key]
        index.update(attempted=attempted, atlas=summarize(world, layers, before))
    write(out / 'assets.json', index)
    return before,scores,extra


def asset_packet(before,scores):
    # Provide the existing review contract with object-specific, measured support.
    frames=[]
    for f in before['frames']:
        name=f['name']
        target=next((k for k in scores if name in scores[k]['observed_views']),None)
        if name.startswith('detail-') and not target:
            continue
        if target or f['target'] is None:
            frames.append(dict(f,target=target,pixels={
                k:row['measurements'].get(name,0) for k,row in scores.items()}))
    return dict(frames=frames,regions=scores)
