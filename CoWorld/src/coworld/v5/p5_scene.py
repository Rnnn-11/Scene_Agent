"""Conservative, reversible layout and lookdev candidates for P5."""
import shutil
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import Field, ValidationError

from ..contracts import Strict
from ..optimization.hero_refine import _blind, RefinementOutcome, snapshot_source_hashes
from ..world.ir import Prototype, RecursiveNode
from ..world.massing import ir_conflicts
from ..workspace import Failure,write
from .agent_decisions import apply_lookdev_adjustment
from .inspector import verify_rendered_frame
from .p4_judge import weights
from .p4_views import regression


class Dressing(Strict):
    id:str
    family:str
    category:str
    region:str
    support:str
    base:list[float]=Field(min_length=3,max_length=3)
    size:list[float]=Field(min_length=3,max_length=3)
    yaw:float=0
    brief:str=Field(min_length=1,max_length=500)


class Placement(Strict):
    id:str
    base:list[float]=Field(min_length=3,max_length=3)
    size:list[float]|None=Field(default=None,min_length=3,max_length=3)
    region:str|None=None


class Split(Strict):
    instances:list[str]=Field(min_length=1,max_length=24)
    family:str
    design:str=Field(min_length=1,max_length=500)


class Layout(Strict):
    reason:str=Field(min_length=1,max_length=600)
    add:list[Dressing]=Field(default_factory=list,max_length=12)
    place:list[Placement]=Field(default_factory=list,max_length=8)
    split:list[Split]=Field(default_factory=list,max_length=3)
    remove:list[str]=Field(default_factory=list,max_length=8)


def layout_candidate(ir,plan,patch,inventory,optional):
    """Original IDs, contracts, motion, ports and occupied interfaces are protected."""
    trial=ir.model_copy(deep=True)
    protected={i for r in trial.spatial_relations for i in (r.subject,r.target)}
    protected.update(t['node_id'] for t in trial.motion_graph)
    protected.update(i for n in trial.nodes for i in (n.support,n.parent))
    protected.update(i for _,r in inventory.rules() for b in r.instances for i in (b.subject_id,b.counterpart_id))
    nodes={n.id:n for n in trial.nodes}
    regions={r.id for r in plan.regions}
    ids=set(nodes)|regions|set(trial.prototype_map())|{'parametric_kit','__init__'}
    touched=set()
    sources={}
    def claim(nid):
        n=nodes.get(nid)
        if not n or nid in touched or not n.editable or not n.prototype_id or n.authoring_mode=='motion_code':
            raise Failure('invalid_layout','unavailable instance '+nid)
        touched.add(nid)
        return n
    for nid in patch.remove:
        claim(nid)
        if nid not in optional or nid in protected:
            raise Failure('invalid_layout','protected deletion')
        del nodes[nid]
    for move in patch.place:
        n=claim(move.id)
        if n.id in protected or n.accessible or n.layer not in ('background','secondary'):
            raise Failure('invalid_layout','protected placement')
        if move.size is not None:
            if n.id not in optional or n.volumes:
                raise Failure('invalid_layout','resize only free dressing')
            n.size=move.size
        if move.region is not None and move.region!=n.region:
            if move.region not in regions or n.parent!=n.region or n.id not in optional:
                raise Failure('invalid_layout','invalid reparenting')
            n.parent=n.region=move.region
        delta=[b-a for a,b in zip(n.base,move.base)]
        n.base=move.base
        for v in n.volumes:
            v.base=[a+d for a,d in zip(v.base,delta)]
    for group in patch.split:
        members=[claim(nid) for nid in group.instances]
        old=trial.prototype_map()[members[0].prototype_id]
        if group.family in ids or any(n.prototype_id!=old.id for n in members) or not any(
                n.prototype_id==old.id and n.id not in group.instances for n in nodes.values()):
            raise Failure('invalid_layout','split a proper subset of one family')
        clone=Prototype(id=group.family,category=old.category,authoring_mode='hero_code',
                        checks=old.checks,interface_spec=old.interface_spec,brief=old.brief+' '+group.design)
        trial.prototypes.append(clone)
        sources[clone.id]=old.id
        ids.add(clone.id)
        for n in members:
            n.prototype_id=clone.id
            n.authoring_mode='hero_code'
    for item in patch.add:
        if item.family not in ids:
            proto=Prototype(id=item.family,authoring_mode='hero_code',category=item.category,
                brief=item.brief,checks=['Grounded, editable and within the approved envelope'])
            sources[item.family]=None
            ids.add(item.family)
            trial.prototypes.append(proto)
        if (item.id in ids or item.region not in regions or item.family not in sources
            or sources[item.family] is not None or item.support not in set(nodes)|{'terrain'}):
            raise Failure('invalid_layout','new optional dressing requires a fresh family and valid support')
        nodes[item.id]=RecursiveNode(id=item.id,parent=item.region,region=item.region,depth=1,
            layer='secondary',accessible=False,interior=trial.interior,authoring_mode='hero_code',
            prototype_id=item.family,base=item.base,size=item.size,yaw=item.yaw,
            support=item.support,grounded=True,brief=item.brief,checks=['Support contact'])
        ids.add(item.id)
        touched.add(item.id)
    if not touched:
        raise Failure('invalid_layout','empty candidate')
    trial.nodes=list(nodes.values())
    retired={n.prototype_id for n in ir.nodes if n.id in patch.remove}-{n.prototype_id for n in trial.nodes}
    trial.prototypes=[p for p in trial.prototypes if p.id not in retired]
    trial=type(ir).model_validate(trial.model_dump())
    trial.validate_tree(plan)
    errors=ir_conflicts(trial,plan,cameras=trial.camera_graph)
    if errors:
        raise Failure('invalid_layout',str(errors[:6]))
    return trial,touched,sources


def invariant(parent,after,touched,lighting):
    if not lighting and parent['environment']!=after['environment']:
        return False
    for key,stamps in parent['signatures'].items():
        current=after['signatures'].get(key,{})
        if any(stamps.get(n)!=current.get(n) for n in (set(current)|set(stamps))-touched):
            return False
    def timeline(data):
        return [(s['frame'],s.get('motion'),{k:{a:b for a,b in c.items() if a!='clearance_m'}
                  for k,c in s['cameras'].items()}) for s in data['samples']]
    return timeline(parent)==timeline(after)


def propose(*,ir,plan,inventory,optional,backend,ws,root,brief,author,judge,lighting,layout,lookdev,promote,overviews=None):
    out=RefinementOutcome(stage='global_refine',target_id='scene/lighting' if lighting else 'scene/layout',
                           status='reverted_gate',accepted=False,reverted=True)
    root.mkdir(parents=True,exist_ok=True)
    def reject(reason):
        out.gate_errors=[str(reason)[:1500]]
        return out
    base=backend.validate_gates(ws,root/'parent-check',ir=ir)
    if not base.passed:
        raise Failure('invalid_parent',str(base.errors))
    cameras=regression(ir,overviews=overviews)
    before=backend.capture_views_and_masks(ws,root/'before',ir=ir,cameras=cameras)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        target=Path(tmp)/'scene'
        shutil.copytree(ws,target)
        try:
            if lighting:
                revised=apply_lookdev_adjustment(lookdev,lighting)
                if revised.lookdev_hash()==lookdev.lookdev_hash():
                    return reject('unchanged lookdev')
                trial=ir.model_copy(deep=True)
                trial.environment['lookdev']=revised.model_dump()
                touched=set()
            else:
                trial,touched,sources=layout_candidate(ir,plan,layout,inventory,optional)
                paths={f'assets/{key}.py' for key in sources}
                for key,old in sources.items():
                    seed=(ws/f'assets/{old}.py').read_text() if old else ''
                    (target/f'assets/{key}.py').write_text(seed)
                if paths:
                    original=snapshot_source_hashes(target)
                    author(dict(allowed_paths=sorted(paths),brief=brief,real_views=before.rgb_paths,
                        instances=[n.model_dump() for n in trial.nodes if n.prototype_id in sources],
                        prototypes=[p.model_dump() for p in trial.prototypes if p.id in sources],
                        style=trial.style_bible.model_dump() if trial.style_bible else None,
                        design=layout.reason,require_new_native_generators=True),target)
                    current=snapshot_source_hashes(target)
                    if any(p.is_symlink() or (p.is_file() and p.stat().st_nlink!=1) for p in target.rglob('*')):
                        return reject('invalid candidate workspace')
                    diff={k for k in set(original)|set(current) if original.get(k)!=current.get(k)}
                    if diff!=paths or any(not (target/p).read_text().strip() for p in paths):
                        return reject('missing or unauthorized module')
                    out.changed_files=sorted(paths)
                for key in set(ir.prototype_map())-set(trial.prototype_map()):
                    (target/f'assets/{key}.py').unlink()
                backend.bind_layout(target,trial,plan)
            gate=backend.validate_gates(target,root/'gates',ir=trial,use_cache=False)
            if not gate.passed:
                return reject(gate.errors)
            left,right=[g.checks['blender_reopen_and_bvh'] for g in (base,gate)]
            if not invariant(left,right,touched,lighting):
                return reject('unrelated scene change')
            after=backend.capture_views_and_masks(target,root/'after',ir=trial,cameras=cameras)
            removed=set(layout.remove) if layout and not lighting else set()
            for nid,row in before.coverage.items():
                if nid in removed:
                    continue
                new=after.coverage[nid]
                if (row['verified_views'] and not new['verified_views']) or any(
                    c.track is not None and row['per_view'].get(c.name,0)>=512 and
                    not new['per_view'].get(c.name,0) for c in cameras):
                    return reject('lost visibility '+nid)
            if lighting:
                if any(verify_rendered_frame(Path(path),camera_name=k,formal=True).status in
                       ('scene_defect','capture_failure') for k,path in after.rgb_paths.items()):
                    return reject('unreadable lighting')
                trial.environment['lookdev']=revised.freeze_at_s4(views_checked=list(after.rgb_paths)).model_dump()
                final=backend.validate_gates(target,root/'frozen-gates',ir=trial,use_cache=False)
                if not final.passed or final.checks['blender_reopen_and_bvh']['environment']!=right['environment']:
                    return reject('failed lookdev revalidation')
            verdict,reasons=_blind(before,after,judge,root,audit=True,
                                   importance=weights('material' if lighting else 'spatial'),
                                   flexible=True)
        except (ValidationError,ValueError) as exc:
            return reject(exc)
        except Failure as exc:
            if exc.code not in ('invalid_layout','invalid_ir','invalid_capture','blender_failed','invalid_paths','bad_source'):
                raise
            return reject(exc)
        out.ab_verdict=verdict
        out.decision_reasons=reasons
        if reasons:
            out.status='reverted_ab'
            return out
        promote(target,trial)
        out.status='accepted'
        out.accepted=True
        out.reverted=False
        return out
