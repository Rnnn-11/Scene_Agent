"""P6 production design, evidence accounting and native geometry contracts."""
import shutil
import subprocess
from types import SimpleNamespace

import pytest
from PIL import Image
from pydantic import ValidationError

from coworld.backends import BlenderNativeBackend
from coworld.v5 import V5Config, p6, p5_art
from coworld.v5.requirements import Inventory
from coworld.workspace import Failure,read
from coworld.world.ir import ParametricStyle,Prototype,RecursiveNode,WorldIR


def _ir(count=1):
    return WorldIR(style="test",prototypes=[Prototype(
        id=f"art_{i}",authoring_mode="parametric",category="sculpture",brief="Handmade sculpture",
        checks=["grounded"],parametric=ParametricStyle(archetype="tree_foliage")) for i in range(count)],
        nodes=[RecursiveNode(id=f"obj_{i}", parent="room",region="room",depth=1,layer="core",accessible=False,
            authoring_mode="parametric",prototype_id=f"art_{i}",base=[2*i,0,0],size=[1,2,1],
            brief="display",checks=["visible"]) for i in range(count)])


def _cap(tmp_path,ir):
    path=tmp_path/"image.png"
    Image.new('RGB',(100,100),(120,135,180)).save(path)
    return SimpleNamespace(rgb_paths={"test":str(path)},cameras=[SimpleNamespace(name="test",track=0)],
        coverage={n.id:{"per_view":{"test":1800}} for n in ir.nodes})


def test_p6_opt_in():
    assert "p6" not in V5Config(arm="Q3",p5=True).model_dump()
    cfg=V5Config(arm="E3",p6=True)
    assert cfg.p5 and cfg.p4=="D" and cfg.p3
    with pytest.raises(ValidationError):
        V5Config(arm="E2",p6=True)
    with pytest.raises(ValidationError):
        V5Config(arm="Q3",p6=True,p4="B")


def test_p6_pages_over_24_and_missing_family(tmp_path):
    ir=_ir(26)
    calls=[]
    def observe(stage,data,schema,images,**kwargs):
        if stage=="p6_design":
            calls.append(len(data["prototypes"]))
            return schema(designs=[dict(
                controls=dict(projection=0.9, detail_density=1., roughness=0.65, shape_variation=0.5),
                prototype=p["id"],detail="hero",silhouette="taper",components="joins",
                materials="stone",variation="grain") for p in data["prototypes"]])
        assert stage=="p6_audit" and len(images)==1
        return schema(findings=[dict(prototype=pid,instance=f["best"],status="placeholder",evidence="blank box",
            design="model curves",view="test") for pid,f in data["families"].items()])
    designs=p6.design(ir,{},None,observe)
    assert calls==[12,12,2] and len(designs)==26
    def incomplete(*args, **kwargs):
        page = observe(*args, **kwargs)
        page.designs[0].controls = None
        return page
    with pytest.raises(Failure, match="controls"):
        p6.design(ir, {}, None, incomplete)
    with pytest.raises(ValidationError):
        p6.Design.model_validate(dict(designs["art_0"], controls=dict(designs["art_0"]["controls"], projection=2)))
    args=(ir,_cap(tmp_path,ir),Inventory(requirements=[]),{})
    tail=(tmp_path,"pre_anchor",None,designs,None,None,None)
    report=p6.review(*args,observe,*tail)
    direction=p6.Direction.model_validate(report["direction"])
    assert len(p5_art.critical(direction,report["families"]))==26
    with pytest.raises(Failure, match="differs from delivery"):
        p6.sign_off(dict(report, revision="old"), "new", "check", tmp_path/"signoff.json")
    with pytest.raises(Failure, match="art_0"):
        p6.sign_off(dict(report, revision="new"), "new", "check", tmp_path/"signoff.json")
    assert not read(tmp_path/"signoff.json")["passed"]
    assert len(read(tmp_path/"audit.json"))==26
    def omit(*a,**kw):
        page=observe(*a,**kw)
        page.findings.pop()
        return page
    with pytest.raises(Failure,match="every requested"):
        p6.review(*args,omit,*tail)


@pytest.mark.parametrize("instance, view", [("obj_0","unknown"),("obj_2","test")])
def test_p6_cannot_claim_unseen_or_foreign_view(instance,view):
    page=p6.Audit(findings=[dict(prototype="art_0",instance=instance,status="verified",evidence="good",view=view)])
    with pytest.raises(Failure):
        p6.check_audit(page,["art_0"],{"obj_0":{"test":128}},{"art_0":["obj_0"]},1)


def test_p6_needs_evidence_and_reshoot(tmp_path,monkeypatch):
    ir=_ir()
    cap=_cap(tmp_path,ir)
    def audit(stage,data,schema,images,**kw):
        if data["attempt"]:
            assert "detail" in data["views"]
            return schema(findings=[dict(prototype="art_0",instance="obj_0",status="verified",
                evidence="visible curves",view="detail")])
        return schema(findings=[dict(prototype="art_0",instance="obj_0",status="need_view",evidence="occluded",
            shot=dict(subject="obj_0",position=[1,2,3],target=[0,1,0],fov=45,purpose="geometry",reason="side"))])
    args=(ir,cap,Inventory(requirements=[]),{},audit,tmp_path,"pre_anchor",None,{},None,None,None)
    monkeypatch.setattr(p6,"_capture",lambda *_:[])
    with pytest.raises(Failure,match="art_0"):
        p6.review(*args)
    def reshoot(shots,cap,*args):
        cap.rgb_paths["detail"]=cap.rgb_paths["test"]
        # Even if the older view has MORE pixels than the new detail shot, the reshoot view MUST be sent.
        cap.coverage["obj_0"]["per_view"]["detail"]=900
        return {"obj_0": "detail"}
    monkeypatch.setattr(p6,"_capture",reshoot)
    assert p6.review(*args)["direction"]["treatments"]==[]
    assert read(tmp_path/"audit.json")["art_0"]["view"]=="detail"


def test_p6_capture_falls_back_to_deterministic_closeup_on_precheck_failure(tmp_path, monkeypatch):
    from coworld.v5 import p4_views

    ir = _ir(1)
    cap = _cap(tmp_path, ir)
    shot = p4_views.Shot(
        subject="obj_0", position=[0.0, 0.5, 0.0], target=[0.0, 1.0, 0.0],
        fov=45.0, purpose="geometry", reason="close check"
    )
    precheck_calls = []

    def fake_checked(backend, ws, folder, ir_arg, raw):
        precheck_calls.append(len(raw))
        # First call (GPT's single shot) fails precheck; second call (deterministic fallback) passes!
        if len(precheck_calls) == 1:
            return []
        return [raw[0]]

    monkeypatch.setattr(p4_views, "checked", fake_checked)
    monkeypatch.setattr(p6, "_apply_post_render_gate", lambda extra, **kw: set())
    monkeypatch.setattr(p4_views, "append_views", lambda c, e, u: None)

    class DummyBackend:
        def capture_views_and_masks(self, ws, out, *, ir, cameras, interior):
            names = [c.name for c in cameras]
            return SimpleNamespace(
                cameras=cameras,
                rgb_paths={n: cap.rgb_paths["test"] for n in names},
                mask_paths={n: cap.rgb_paths["test"] for n in names},
                temporal={},
                coverage={"obj_0": {"per_view": {n: 1200 for n in names}}},
            )

    used = p6._capture([shot], cap, DummyBackend(), tmp_path, tmp_path / "extra", ir, 0)
    assert len(precheck_calls) == 2 and len(used) == 1 and used["obj_0"].startswith("p6_fallback_0_0_")


@pytest.mark.skipif(not shutil.which("blender"), reason="Blender required")
@pytest.mark.parametrize("p7", [False, True])
def test_p6_multi_batch_citing_existing_overview_does_not_crash(tmp_path, monkeypatch, p7):
    """Regression test: batch 1 citing an overview already in regression() must not pass cameras=[] to Blender."""
    from pathlib import Path
    from coworld.optimization.hero_refine import BlindABVerdict
    from coworld.scene_records import ScenePlan
    from coworld.v5 import V5Drivers, run_v5
    from coworld.world.style import StyleBible

    ir = _ir(4)
    plan = ScenePlan(
        intent_sha256="test", capabilities=[], assumptions=[], spatial_relations=[],
        edit_granularity="object",
        regions=[{"id": "room", "zone": "Hall", "center": [3, 2, 0], "extents": [16, 6, 12],
                  "editable_paths": [], "shared_resources": [], "neighbors": []}],
        acceptance=[{"id": "open", "text": "reopen", "intent_ids": [], "method": "native_reopen", "hard": True}],
    )
    style = StyleBible(
        architecture_language="studio", geometry_vocabulary=["forms"], material_palette=["wood"],
        color_palette=["#886644"], lighting="daylight", weather="clear", detail_density="high",
        age_and_weathering="light", vegetation="none", forbidden_features=[],
    )
    monkeypatch.setattr("coworld.optimization.hero_refine.secrets.choice", lambda _: "A")
    palette = ["#c82020", "#2050c8", "#20a848", "#c88820"]
    step = [0]

    def author(packet, cand_ws):
        col = palette[step[0] % len(palette)]
        step[0] += 1
        for rel in packet["allowed_paths"]:
            p = cand_ws / rel
            txt = p.read_text()
            for old in ("#b89f87", *palette):
                if old in txt and old != col:
                    txt = txt.replace(old, col, 1)
                    break
            p.write_text(txt)

    parity = [0]

    def judge(*args):
        w = "A" if parity[0] % 2 == 0 else "B"
        parity[0] += 1
        return BlindABVerdict(
            winner=w, accepted=True, gain=0.14, geometry=0.92, material=0.94, spatial=0.92,
            other_scores={"geometry": 0.78, "material": 0.80, "spatial": 0.78},
        )

    audit_calls = [0]
    reviews = {}

    def observe(stage, data, schema, images, **kw):
        if stage == "p6_design":
            return schema(designs=[dict(
                controls=dict(projection=0.9, detail_density=1., roughness=0.65, shape_variation=0.5),
                prototype=p["id"], detail="standard", silhouette="tree",
                components="trunk and crown", materials="bark", variation="seed") for p in data["prototypes"]])
        if stage == "p5_overview_camera":
            return schema(approved=True, summary="ok",
                          verdicts=[dict(name=c["name"], qualified=True) for c in data["cameras"]])
        if stage == "p6_environment":
            return schema(assessment="ok")
        if stage == "p6_audit":
            audit_calls[0] += 1
            # First pre_anchor pass marks all 4 families refine citing an existing overview view -> 2 batches (3 + 1)!
            reviews[data["phase"]] = data["revision"]
            status = "refine" if data["phase"] in ("pre_anchor", "final_review") else "verified"
            rows = []
            for pid, fam in data["families"].items():
                nid = fam["best"]
                view = next(iter(data["measured"][nid]))
                row = dict(prototype=pid, instance=nid, status=status, evidence="checked", view=view)
                if status == "refine":
                    row["design"] = "improve material tone"
                rows.append(row)
            return schema(findings=rows)
        if stage == "p4_inspection_plan":
            return schema(priority="material")
        if stage == "p4_inspection_review":
            return schema(action="accept")
        if stage == "p4_visual_gap":
            res = schema(gaps=[])
            return kw["check"](res) if kw.get("check") else res
        if stage == "p5_ref_audit":
            return schema(approved=True, craft_score=0.9, reason="ok")
        raise AssertionError(stage)

    cfg = V5Config(arm="Q3", p6=True, p7=p7, qwen_mock=True, blender_capture_size=[128, 96],
                   blender_capture_samples=1, max_failed_repairs=1, max_capture_attempts=1)
    drivers = V5Drivers(
        plan_fn=lambda *_: (plan, ir, style),
        requirements_fn=lambda ctx: {"requirements": [{"index": 0, "rules": []}]},
        observation_fn=observe,
        author_global_fn=author,
        author_hero_fn=author,
        ab_judge_fn=judge,
        inspect_fn=lambda *_: {k: {"geometry": 0.95, "material": 0.95, "spatial": 0.95}
                               for k in ([p.id for p in ir.prototypes] + ["region/room"])},
        independent_judge_fn=lambda brief, views, dynamic: {
            "overall": 0.92, "passed": True,
            "findings": [{"index": 0, "passed": True, "evidence": "ok", "views": [next(iter(views))]}],
        },
        backend_cfg={"sandbox": "landlock", "timeout_s": 90},
    )
    done = run_v5(tmp_path / "run", "Four display trees", cfg, drivers)
    assert done["status"] == "scored", done.get("error")
    signoff = read(tmp_path / "run/stage6/p6-signoff.json")
    if p7:
        perf = read(tmp_path / "run/performance/bottlenecks.json")
        assert perf["counters"]["rendered_views"] > 0
        assert perf["counters"]["hits"] > 0
        import json
        timeline = tmp_path / "run/performance/timeline.jsonl"
        rows = [json.loads(line) for line in timeline.read_text().splitlines()]
        final = [r for r in rows if r["stage"] in {"stage6_deliver", "stage7_independent"}]
        assert any(r["kind"] == "blender.capture" for r in final)
        assert all(r["kind"] != "cache" for r in final)
        size = timeline.stat().st_size
        resumed = run_v5(tmp_path / "run", "Four display trees", cfg, drivers, resume=True)
        assert resumed["status"] == "scored" and timeline.stat().st_size == size
        assert read(tmp_path / "run/experiment-report.json")["paired_q"]["profile"] == "p7"
    assert signoff["passed"]
    assert reviews["final_review"] != reviews["delivery_review"]
    assert signoff["revision"] == reviews["delivery_review"] == done["workspace_hash"]
    assert "p5-pre-batch-0" in done["checkpoints"] and "p5-pre-batch-1" in done["checkpoints"]


def test_p6_environment_exposes_locked_fields_and_returns_proposals(tmp_path):
    from coworld.scene_records import ScenePlan
    from coworld.world.lookdev import lookdev_from_intent

    ir = _ir(2)
    plan = ScenePlan(
        intent_sha256="test", capabilities=[], assumptions=[], spatial_relations=[],
        edit_granularity="object",
        regions=[{"id": "room", "zone": "Hall", "center": [0, 2, 0], "extents": [12, 6, 12],
                  "editable_paths": [], "shared_resources": [], "neighbors": []}],
        acceptance=[{"id": "open", "text": "reopen", "intent_ids": [], "method": "native_reopen", "hard": True}],
    )
    cap = _cap(tmp_path, ir)
    ld = lookdev_from_intent("bright gallery", interior=False)
    ld = ld.model_copy(update={
        "color_management": ld.color_management.model_copy(update={"protocol_locked": True}),
        "shared_state": {"declared_sun_angles": {"sun_elevation_deg": 24.0}},
    })
    seen = {}

    def call(stage, data, schema, images):
        assert stage == "p6_environment"
        seen.update(data)
        return schema(assessment="horizon needs subtle mist", lighting=dict(
            keep_current=False, atmosphere_enabled=True, atmosphere_density=0.002, rationale="depth cue"
        ))

    env = p6.environment(ir, plan, cap, {"prompt": "gallery"}, None, call, {"opt_a"}, ld, "pre_anchor")
    assert "exposure" in seen["locked_fields"] and "sun_elevation_deg" in seen["locked_fields"]
    assert seen["optional"] == ["opt_a"]
    assert env.lighting is not None and env.lighting.atmosphere_enabled is True


@pytest.mark.skipif(not shutil.which("blender"), reason="Blender required")
def test_p6_kit_rotated_scaled_variants_and_void(tmp_path):
    ir=_ir()
    BlenderNativeBackend({}).compile_parametric(ir,None,tmp_path/"base")
    assert "detailed_builder" not in (tmp_path/"base/assets/parametric_kit.py").read_text()
    controls = dict(projection=1., detail_density=1.25, roughness=.85, shape_variation=0.)
    variants = {"art_0": {}, "narrow": {"projection": .7}, "smooth": {"roughness": .2},
                "simple": {"detail_density": .75}, "varied": {"shape_variation": 1.}}
    cards = {k: dict(detail="hero", controls=dict(controls, **v)) for k, v in variants.items()}
    BlenderNativeBackend(dict(p6=True,asset_designs=cards)).compile_parametric(ir,None,tmp_path)
    script=tmp_path/"verify.py"
    script.write_text("""
import sys,math,bpy
from mathutils import Vector,Matrix
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from assets.parametric_kit import (
    build_parametric, branch_network, window_recess, trim_moulding, scatter_surface, _make_material
)
root=bpy.data.objects.new('origin',None)
c=bpy.context.scene.collection
c.objects.link(root)
solid=dict(id='solid',kind='solid',base=[-2,1,3],yaw=-28,size=[2,4,3])
for i,(kind,needed) in enumerate([('lamp_fixture','hood'),('tree_foliage','leaves'),
                                 ('furniture_set','apron'),('pitched_building','gable')]):
    spec=dict(id='example'+str(i),size=[3,3,2],scale=[2,3,2],base=[1,0,-4],yaw=17,volumes=[solid],
              variation=dict(roof_style='stepped',floors=2,window_bays=3))
    proto=dict(id='art_0',parametric=dict(archetype=kind,facade_detail='shutters'))
    anchor=build_parametric(spec,proto,c,root)
    bpy.context.view_layer.update()
    assert any(needed in o.name for o in anchor.children)
    pts=[]
    for o in anchor.children:
        assert o['coworld_id']==spec['id'] and o.data.materials
        for v in o.data.vertices:
            x,y,z=Matrix.Rotation(math.radians(28),3,'Y') @ (o.matrix_world @ v.co-Vector(solid['base']))
            assert abs(x)<1.0001 and -.0001<=y<=4.0001 and abs(z)<1.5001,(kind,o.name,x,y,z)
            pts.append(y)
    assert min(pts)<.0001
# Same instance, same quality level. Vary one design field at a time.
def measure(pid):
    fixture=dict(spec,id='fixture')
    lamp=dict(id=pid,parametric=dict(archetype='lamp_fixture'))
    built=build_parametric(fixture,lamp,c,root)
    bpy.context.view_layer.update()
    hood=next(o for o in built.children if '_hood' in o.name)
    shader=next(n for n in hood.data.materials[0].node_tree.nodes if n.type=='BSDF_PRINCIPLED')
    rough=shader.inputs['Roughness'].links[0].from_node.inputs['To Max'].default_value
    return (max(math.hypot(v.co.x,v.co.z) for v in hood.data.vertices),len(hood.data.vertices),rough)
base=measure('art_0')
assert measure('narrow')[0] < base[0]
assert measure('simple')[1] < base[1]
assert measure('smooth')[2] < base[2]
assert measure('varied')[0] < base[0]
assert measure('varied') == measure('varied')
# Verify newly exported public P6 kit APIs work cleanly inside local bounds with ownership tags.
api_anchor=bpy.data.objects.new('api_test',None)
api_anchor.parent=root
api_anchor['coworld_id']='api_test'
c.objects.link(api_anchor)
m_wood=_make_material('m_wood','#7a5838',instance_id='api_test')
m_glass=_make_material('m_glass','#88b0c8',roughness=.15,instance_id='api_test')
b_parts=branch_network('bn',[(0,0,0),(0,1.2,0)],[.12,.06],[([(0,.6,0),(.4,1.1,0)],[.05,.02])],m_wood,api_anchor,c)
w_parts=window_recess('win',(0,1.0,.5),.8,1.1,.08,1,m_wood,m_glass,api_anchor,c,mullions=1,shutter_mat=m_wood)
t_parts=trim_moulding('cornice',(2.0,.18,.12),(0,2.0,.5),m_wood,api_anchor,c,tiers=3)
s_obj=scatter_surface('pebbles',(-.5,0,-.5),(.5,.1,.5),8,(.08,.04,.08),m_wood,api_anchor,c)
s_flat=scatter_surface('flat_pebbles',(-.5,0,-.5),(.5,0,.5),6,(.08,.08,.08),m_wood,api_anchor,c,jitter=0.0)
bpy.context.view_layer.update()
assert len(b_parts)==2 and len(w_parts)>=6 and len(t_parts)==3 and len(s_obj.data.vertices)>0
assert all(o['coworld_id']=='api_test' for o in (*b_parts,*w_parts,*t_parts,s_obj,s_flat))
# window_recess must remain strictly inside its declared (width, height, depth) around center (0, 1.0, 0.5).
for o in w_parts:
    for v in o.data.vertices:
        p = o.matrix_world @ v.co
        assert abs(p.x) <= 0.4001 and 0.4499 <= p.y <= 1.5501 and 0.4599 <= p.z <= 0.5401, (o.name, p[:])
# scatter_surface on a flat plane (by0 == by1 == 0) must keep item height (~0.08), not squash to 0.01!
flat_ys = [(s_flat.matrix_world @ v.co).y for v in s_flat.data.vertices]
assert max(flat_ys) > 0.06, max(flat_ys)
spec['volumes']=[dict(solid,id='a'+str(i),base=[i,0,0],kind='solid' if i else 'void',
                      size=[1,1,1],yaw=0) for i in range(-1,2)]
a=build_parametric(spec,proto,c,root)
bpy.context.view_layer.update()
assert len(a.children)==2
assert all(abs((o.matrix_world@v.co).x)>.49 for o in a.children for v in o.data.vertices)
""")
    subprocess.run(["blender","-b","-t","2","--factory-startup","--python-exit-code","1","-P",str(script)],check=True,timeout=90)


@pytest.mark.parametrize("target,view", [("obj_0", "test"), ("sibling", "close"), ("obj_0", "close")])
def test_reshoot_is_bound_to_instance_and_new_view(tmp_path, monkeypatch, target, view):
    ir = _ir(2)
    ir.nodes.append(ir.nodes[0].model_copy(update={"id": "sibling"}))
    cap = _cap(tmp_path, ir)

    def capture(shots, cap, *_):
        cap.rgb_paths["close"] = cap.rgb_paths["test"]
        for n in cap.coverage.values():
            n["per_view"]["close"] = 200
        return {"obj_0": "close"}  # second requested shot failed

    def audit(stage, data, schema, images, **kw):
        if not data["attempt"]:
            return schema(findings=[dict(prototype=f"art_{i}", instance=f"obj_{i}",
                status="need_view", evidence="occluded", shot=dict(subject=f"obj_{i}",
                position=[1,2,3], target=[0,1,0], fov=45, purpose="geometry", reason="side"))
                for i in range(2)])
        assert list(data["families"]) == ["art_0"]
        return schema(findings=[dict(prototype="art_0", instance=target, status="verified",
                                     evidence="detail", view=view)])

    monkeypatch.setattr(p6, "_capture", capture)
    # Even a valid first reshoot cannot verify the other mandatory family.
    match = "art_1" if (target, view) == ("obj_0", "close") else "reshoot"
    with pytest.raises(Failure, match=match):
        p6.review(ir, cap, Inventory(requirements=[]), {}, audit, tmp_path, "pre_anchor",
                  None, {}, None, None, None)


def test_p6_second_reshoot_and_pulled_back_fallback(tmp_path, monkeypatch):
    """When attempt 1's first close-up is clipped, P6 allows a refined second reshoot
    and fallback candidates use pulled-back framing instead of tight 1.6x crops."""
    import math
    from coworld.v5 import p4_views

    ir = _ir(1)
    cap = _cap(tmp_path, ir)
    capture_tags = []

    def capture(shots, cap_arg, backend, ws, folder, ir_arg, page):
        capture_tags.append((folder.name, page))
        vname = f"reshoot_{len(capture_tags)}"
        cap_arg.rgb_paths[vname] = cap_arg.rgb_paths["test"]
        cap_arg.coverage["obj_0"]["per_view"][vname] = 900
        return {"obj_0": vname}

    seen_attempts = []

    def audit(stage, data, schema, images, **kw):
        seen_attempts.append((data["attempt"], data["attempts_remaining"]))
        if data["attempt"] == 0:
            return schema(findings=[dict(
                prototype="art_0", instance="obj_0", status="need_view", evidence="occluded",
                shot=dict(subject="obj_0", position=[1, 2, 3], target=[0, 1, 0], fov=45, purpose="geometry", reason="first"),
            )])
        if data["attempt"] == 1:
            assert data["reshoots"]["art_0"]["view"] == "reshoot_1"
            return schema(findings=[dict(
                prototype="art_0", instance="obj_0", status="need_view", evidence="head clipped at top",
                view="reshoot_1",
                shot=dict(subject="obj_0", position=[2, 2.5, 4.5], target=[0, 1, 0], fov=52, purpose="geometry", reason="pull back"),
            )])
        assert data["reshoots"]["art_0"]["view"] == "reshoot_2"
        return schema(findings=[dict(
            prototype="art_0", instance="obj_0", status="verified", evidence="full profile clear",
            view="reshoot_2",
        )])

    monkeypatch.setattr(p6, "_capture", capture)
    report = p6.review(ir, cap, Inventory(requirements=[]), {}, audit, tmp_path, "pre_anchor",
                       None, {}, None, None, None)
    assert report["direction"]["treatments"] == []
    assert seen_attempts == [(0, 2), (1, 1), (2, 0)]
    assert capture_tags == [("extra-0", 0), ("extra-0-r1", "0_r1")]
    assert read(tmp_path / "audit.json")["art_0"]["view"] == "reshoot_2"

    # Verify _capture fallback starts at pulled-back distance (>= 2.2x span) on attempt 0
    # and pulls back even further (>= 3.0x span) on retry ('0_r1').
    monkeypatch.undo()
    seen_dists = {}
    for page_tag in (0, "0_r1"):
        captured_raw = []

        def fake_checked(backend, ws, folder, ir_arg, raw):
            if folder.name == "precheck":
                return []
            captured_raw.extend(raw)
            return [raw[0]]

        monkeypatch.setattr(p4_views, "checked", fake_checked)
        monkeypatch.setattr(p6, "_apply_post_render_gate", lambda extra, **kw: set())
        monkeypatch.setattr(p4_views, "append_views", lambda c, e, u: None)

        class DummyBackend:
            def capture_views_and_masks(self, ws, out, *, ir, cameras, interior):
                names = [c.name for c in cameras]
                return SimpleNamespace(
                    cameras=cameras,
                    rgb_paths={n: cap.rgb_paths["test"] for n in names},
                    mask_paths={n: cap.rgb_paths["test"] for n in names},
                    temporal={},
                    coverage={"obj_0": {"per_view": {n: 1200 for n in names}}},
                )

        shot = p4_views.Shot(subject="obj_0", position=[0, 0.5, 0], target=[0, 1, 0], fov=45, purpose="geometry", reason="check")
        p6._capture([shot], cap, DummyBackend(), tmp_path, tmp_path / f"ex_{page_tag}", ir, page_tag)
        cam0 = captured_raw[0][0]
        span = max(ir.nodes[0].effective_size())
        seen_dists[page_tag] = math.dist(cam0.position, cam0.target) / span
    assert seen_dists[0] >= 2.2
    assert seen_dists["0_r1"] >= 3.0


def test_p6_split_budget_sibling_fallback_and_non_strict_signoff(tmp_path, monkeypatch):
    """Verify: (1) batch-split replays don't double-charge max_repair_rounds;
    (2) trapped target instance falls back to an unobstructed same-prototype sibling;
    (3) sign_off(strict=False) records unresolved placeholders honestly without aborting."""
    from coworld.v5 import p4_views
    from coworld.v5.paired_q import PairedQLimits

    # 1. Split replays share the parent repair round while still counting accepted commits.
    limits = PairedQLimits(max_repair_rounds=12, max_candidate_commits=12)
    outcomes = [
        {"accepted": False},  # failed parent batch (counts as 1 round)
        {"accepted": False, "split_from_batch": True},
        {"accepted": False, "split_from_batch": True},
        {"accepted": True, "split_from_batch": True},
    ]
    assert p5_art.counted_rounds(outcomes) == 1
    assert p5_art.capacity(limits, outcomes, final=False) == 12 - 1 - 3

    # 2. Sibling fallback when requested instance fails all prechecks.
    ir = _ir(1)
    ir.nodes.append(ir.nodes[0].model_copy(update={"id": "obj_0_sib", "base": [6, 0, 0]}))
    cap = _cap(tmp_path, ir)
    cap.mask_paths = {"test": cap.rgb_paths["test"]}
    cap.temporal = {}
    cap.coverage["obj_0_sib"]["per_view"]["test"] = 2400

    def fake_checked(backend, ws, folder, ir_arg, raw):
        if folder.name in ("precheck", "precheck-fallback"):
            return []  # obj_0 is completely trapped
        assert folder.name == "precheck-sibling"
        assert raw and raw[0][1] == "obj_0_sib"
        return [raw[0]]

    monkeypatch.setattr(p4_views, "checked", fake_checked)
    monkeypatch.setattr(p6, "_apply_post_render_gate", lambda extra, **kw: set())

    class DummyBackend:
        def capture_views_and_masks(self, ws, out, *, ir, cameras, interior):
            names = [c.name for c in cameras]
            return SimpleNamespace(
                cameras=cameras,
                rgb_paths={n: cap.rgb_paths["test"] for n in names},
                mask_paths={n: cap.rgb_paths["test"] for n in names},
                temporal={},
                coverage={
                    "obj_0": {"per_view": {n: 0 for n in names}},
                    "obj_0_sib": {"per_view": {n: 1100 for n in names}},
                },
            )

    seen_reshoots = []

    def audit(stage, data, schema, images, **kw):
        if data["attempt"] == 0:
            return schema(findings=[dict(
                prototype="art_0", instance="obj_0", status="need_view", evidence="blocked",
                shot=dict(subject="obj_0", position=[1, 2, 3], target=[0, 1, 0], fov=45, purpose="geometry", reason="side"),
            )])
        seen_reshoots.append(data["reshoots"]["art_0"])
        r = data["reshoots"]["art_0"]
        assert r["instance"] == "obj_0_sib" and r["view"].startswith("p6_sibling_0_0_0_")
        return schema(findings=[dict(
            prototype="art_0", instance=r["instance"], status="verified", evidence="sibling clear", view=r["view"],
        )])

    report = p6.review(ir, cap, Inventory(requirements=[]), {}, audit, tmp_path / "sib", "pre_anchor",
                       None, {}, DummyBackend(), tmp_path, None)
    assert len(seen_reshoots) == 1
    assert report["direction"]["treatments"] == []

    # 3. Non-strict sign_off records failure honestly without raising; strict=True still raises.
    placeholder_report = dict(
        revision="rev1",
        direction=dict(
            assessment="one placeholder left",
            treatments=[dict(
                prototype="art_0", instance="obj_0", view="test", grade="A",
                defect="boxy", design="rebuild", placeholder=True,
            )],
        ),
        families={"art_0": {"grade": "A", "rank": 0.3, "mandatory": True}},
    )
    rec = p6.sign_off(placeholder_report, "rev1", "k", tmp_path / "signoff_nonstrict.json", strict=False)
    assert rec["passed"] is False and rec["unresolved_placeholders"] == ["art_0"]
    with pytest.raises(Failure, match="art_0"):
        p6.sign_off(placeholder_report, "rev1", "k", tmp_path / "signoff_strict.json", strict=True)


def test_p6_review_wave_parallel_pages_when_llm_concurrency_gt_1(tmp_path, monkeypatch):
    """When COWORLD_LLM_CONCURRENCY > 1, disjoint audit pages execute concurrently in wave 0
    while keeping deterministic treatment ordering and main-thread reshoot captures."""
    import threading

    monkeypatch.setenv("COWORLD_LLM_CONCURRENCY", "4")
    # 18 prototypes -> 3 pages of 8 (8, 8, 2) in standard P6 review.
    ir = _ir(18)
    cap = _cap(tmp_path, ir)
    barrier = threading.Barrier(3, timeout=5.0)

    def audit(stage, data, schema, images, **kw):
        assert stage == "p6_audit"
        if data["attempt"] == 0:
            barrier.wait()  # Proves all 3 pages enter p6_audit concurrently
        return schema(findings=[
            dict(
                prototype=pid,
                instance=f"obj_{pid.split('_')[1]}",
                status="refine" if pid in ("art_0", "art_10") else "verified",
                evidence="rough surface" if pid in ("art_0", "art_10") else "clean",
                view="test",
                design="add bevels" if pid in ("art_0", "art_10") else None,
            )
            for pid in data["families"]
        ])

    report = p6.review(
        ir, cap, Inventory(requirements=[]), {}, audit, tmp_path / "par", "pre_anchor",
        None, {}, None, None, None,
    )
    assert [t["prototype"] for t in report["direction"]["treatments"]] == ["art_0", "art_10"]
    assert all((tmp_path / "par" / f"page-{s}-0.json").is_file() for s in (0, 8, 16))



