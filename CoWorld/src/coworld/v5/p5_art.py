"""Production design from observed scale, before reference synthesis and after refinement."""
import math
from typing import Literal

from PIL import Image
from pydantic import Field

from ..contracts import Strict
from ..workspace import Failure, write
from .p4_views import compact
from .p5_scene import Layout
from .agent_decisions import LookdevAdjustment
from .wm0_ideation import wm0_shot_entries


class Treatment(Strict):
    prototype: str
    instance: str
    view: str
    grade: Literal['S','A','B','C','D']
    defect: str = Field(min_length=1,max_length=400)
    design: str = Field(min_length=1,max_length=700)
    placeholder: bool = False


class Direction(Strict):
    assessment: str = Field(min_length=1,max_length=1200)
    treatments: list[Treatment] = Field(default_factory=list, max_length=24)
    layout: Layout | None = None
    lighting: LookdevAdjustment | None = None


def priorities(ir, cap, inventory):
    """Rank by actual projected area, persistence, declared importance and count coverage."""
    sizes = {}
    for view,path in cap.rgb_paths.items():
        with Image.open(path) as img:
            sizes[view]=img.width*img.height
    required = {i for _,r in inventory.rules() for b in r.instances
                for i in (b.subject_id,b.counterpart_id)}
    tracks = {cam.name for cam in cap.cameras if cam.track is not None}
    families={}
    for proto in ir.prototypes:
        nodes=[n for n in ir.nodes if n.prototype_id==proto.id]
        if not nodes:
            continue
        rows=[]
        for node in nodes:
            views=cap.coverage.get(node.id,{}).get('per_view',{})
            visible={k:v for k,v in views.items() if k in sizes and v>=64}
            area=max((v/sizes[k] for k,v in visible.items()),default=0.)
            duration=len(tracks.intersection(visible))/max(1,len(tracks))
            score=math.sqrt(area)+duration*.18+(.07 if node.id in required else 0)
            rows.append(dict(id=node.id,peak=round(area,5),rank=round(score,5),
                formal=len(tracks.intersection(visible)),required=node.id in required,
                views=sorted(visible,key=visible.get,reverse=True)[:3]))
        rows.sort(key=lambda r:(r['peak']>0,r['rank']),reverse=True)
        first=rows[0]
        grade=('D' if not first['peak'] else 'S' if first['peak']>=.12 else
               'A' if first['rank']>=.22 or len(rows)>=5 else 'B' if first['rank']>=.08 else 'C')
        families[proto.id]=dict(grade=grade, count=len(nodes),best=first['id'],rank=first['rank'],
            editable=all(n.editable for n in nodes),mode=proto.authoring_mode,priority=proto.priority,
            template=proto.parametric.archetype if proto.parametric else None,
            design=proto.brief[:300],examples=rows[:3])
    return families


def representative(ir,pid,ranking,qm):
    candidates=[n.id for n in ir.nodes if n.prototype_id==pid]
    evidence=qm.entries[pid].instance_evidence if qm and pid in qm.entries else {}
    proposed=ranking.get(pid,{}).get('best')
    return max(candidates,key=lambda nid:(
        bool(evidence.get(nid,{}).get('assessment',{}).get('issues')),
        nid==proposed, evidence.get(nid,{}).get('verified_views',0)))


def review(ir,plan,cap,inventory,brief,wm0,call,folder,phase,prior,optional,lookdev):
    families=priorities(ir,cap,inventory)
    names=list(cap.rgb_paths)
    if not names:
        raise Failure('invalid_capture','missing director views')
    # Sample across tracks instead of truncating the last production camera.
    names=[names[round(i*(len(names)-1)/15)] for i in range(16)] if len(names)>16 else names
    concepts=wm0_shot_entries(wm0)
    locked_angles=sorted((lookdev.shared_state.get('declared_sun_angles') or {}).keys())
    protocol_locked=bool(lookdev.color_management.protocol_locked)
    locked_fields=(['exposure'] if protocol_locked else [])+locked_angles
    editable_fields=[
        f for f in (
            'sun_color_rgb','sun_energy','sun_elevation_deg','sun_azimuth_deg','sun_angle_deg',
            'sky_mode','sky_zenith_rgba','sky_horizon_rgba','sky_strength',
            'view_transform','exposure',
            'atmosphere_enabled','atmosphere_density','atmosphere_color_rgb','atmosphere_horizon_haze',
        )
        if f not in locked_fields and (not lookdev.interior or not f.startswith('atmosphere_'))
    ]
    payload=dict(phase=phase,brief=brief,scene=compact(ir),regions=[r.model_dump() for r in plan.regions],
        families=families, optional_additions=sorted(optional),prior=prior,views=names,
        cameras=[c.model_dump() for c in cap.cameras if c.name in names],
        concept_count=len(concepts), lookdev=lookdev.model_dump(),
        lookdev_constraints=dict(
            protocol_locked=protocol_locked,
            locked_fields=locked_fields,
            editable_fields=editable_fields,
        ),
        contacts=[[r.subject,r.relation,r.target] for r in ir.spatial_relations],
        measured={k:{n:v for n,v in row['per_view'].items() if n in names and v>=64}
                  for k,row in cap.coverage.items()})
    if phase in ('pre_check','pre_recheck'):
        payload['review_instruction'] = (
            'Re-evaluate the fresh post-edit renders, including the previous treatments. '
            'Report every visible unresolved placeholder. Do not repeat resolved issues. '
            'Propose only outstanding asset treatments, no lighting or layout. '
            'An intentional simplified style alone is not a placeholder.')
    elif phase == 'final_review':
        payload['review_instruction'] = (
            'Inspect the current whole scene. Prioritize remaining visible craft issues, '
            'then suggest only useful, independent layout and lighting adjustments.')
    images=[cap.rgb_paths[n] for n in names]+[s['path'] for s in concepts]
    def check(direction):
        seen=set()
        for t in direction.treatments:
            if t.prototype in seen or not any(n.id==t.instance and n.prototype_id==t.prototype for n in ir.nodes):
                raise Failure('invalid_response','use one observed instance per family')
            if not payload['measured'].get(t.instance,{}).get(t.view):
                raise Failure('invalid_response','cite a visible subject and view')
            seen.add(t.prototype)
        return direction
    result=call('p5_direct',payload,Direction,images,check=check)
    direction=check(Direction.model_validate(result))
    for item in direction.treatments:
        families[item.prototype].update(best=item.instance,grade=item.grade)
    write(folder/'priorities.json',families)
    write(folder/'direction.json',direction.model_dump())
    return dict(direction=direction.model_dump(),families=families)


def batches(direction,families):
    work=[item for item in direction.treatments if families[item.prototype]['editable']]
    work.sort(key=lambda t:(not t.placeholder,'SABCD'.index(t.grade),-families[t.prototype]['rank']))
    return [work[i:i+3] for i in range(0,len(work),3)]


def author_packet(ir,cap,batch):
    ids={t.prototype for t in batch}
    return dict(real_views=cap.rgb_paths, style_bible=ir.style_bible.model_dump() if ir.style_bible else None,
        asset_design=[t.model_dump() for t in batch],prototypes=[p.model_dump() for p in ir.prototypes if p.id in ids],
        production_instruction=(
            'Write one reusable native Blender generator per requested family. Replace placeholder '
            'geometry with purpose-built meshes. Preserve the scale, occupied solids, axes, identity '
            'and contacts of every instance. Use the approved three-dimensional space for layered '
            'silhouettes, visible construction, material response and appropriate dressing. Use stable '
            'per-instance seeds. Define independent top-level helper functions for each component. '
            'Do not merely change palette, subdivide a box or increase polygon counts. Respect style. '
            'S means close hero craft, A full structural detail, B recognizable construction, C economical '
            'but convincing silhouette, D minimal off-screen geometry. Implement the explicit treatments.'))

def counted_rounds(outcomes):
    """Count primary repair rounds without double-charging P6 batch-split replays."""
    return sum(1 for o in outcomes if not o.get('split_from_batch'))


def capacity(limits, outcomes, *, final=False, reserve=0):
    """All P5 proposal paths share both ceilings. Hold slots for craft, layout and lighting."""
    slots = min(limits.max_repair_rounds - counted_rounds(outcomes),
                limits.max_candidate_commits - sum(bool(o.get('accepted')) for o in outcomes))
    if not final:
        reserve = max(reserve, min(3, limits.max_repair_rounds // 3, limits.max_candidate_commits // 3))
    return max(0, slots - reserve)


def critical(direction, families):
    return [t.prototype for t in direction.treatments if t.placeholder and (
        t.grade in ('S', 'A') or families[t.prototype]['rank'] >= .22 or families[t.prototype].get('mandatory')
    )]
