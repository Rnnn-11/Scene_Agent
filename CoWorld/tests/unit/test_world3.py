from pathlib import Path
import pytest
from coworld.scene_records import ScenePlan
from coworld.workspace import Failure
from coworld.world.graph import World, Part


def plan():
    return ScenePlan(intent_sha256='f', capabilities=[], assumptions=[], spatial_relations=[],
        edit_granularity='object', regions=[dict(id='town', zone='Town', center=[0.,0.,0.],
        extents=[100.,20.,100.], editable_paths=['src/zones/town.js'],
        neighbors=[], shared_resources=['src/env.js'])], acceptance=[dict(id='a', text='open',
        intent_ids=[], method='native_reopen', hard=True)])


def part(name='rear', kind='building', parent='town'):
    return Part(id=name, parent=parent, region='town', kind=kind, base=[0.,0.,0.],
                size=[5.,10.,8.], yaw=0., variant=5, color='#ba856a', accessible=True,
                brief='rear dwelling', checks=['complete facade'])


def test_graph():
    w = World(style='brick', nodes=[part('block','group'), part(parent='block')])
    p = plan()
    assert [n.id for n in w.order(p)] == ['rear', 'block']
    assert w.permissions(p).regions[0].editable_paths[-1] == part().path
    assert part().path not in p.regions[0].editable_paths


@pytest.mark.parametrize('nodes', [
    [part(),part()], [part('sdk')], [part(parent='absent')], [part('a','group','a')],
    [part('a','group','b'),part('b','group','a')], [part('empty','group')],
    [part().model_copy(update={'region':'other'})],
    [part().model_copy(update={'base':[102.,0.,0.]})]])
def test_invalid_graph(nodes):
    with pytest.raises(Failure):
        World(style='brick',nodes=nodes).order(plan())


@pytest.mark.parametrize('facades', [False, True])
def test_native_sdk(tmp_path, facades):
    import subprocess
    from coworld.world.compiler import compile_modules, install
    nodes = [part('house' + str(i), kind) for i, kind in enumerate(['building','tree','path','prop'])]
    modules = compile_modules(World(style='brick', nodes=nodes), plan(), {}, facades=facades)
    install(tmp_path, modules)
    three = Path('vendor/3dcodeverse/harness/runtime_js/node_modules/three/build/three.module.js').resolve()
    js = """
import assert from 'node:assert/strict';
import {mountWorld} from './src/assets/cw3_assembly.js';
const scene = new T.Scene(), zone = new T.Group();
zone.userData.c3d_zone='Town';
zone.position.x = 3;
scene.add(zone);
mountWorld(T,scene)(0,0);
assert.equal(zone.children.length,4);
const house = zone.children[0];
assert.equal(house.userData.coworldId,'cw3/house0');
for(const face of ['Front','East','Rear','West']) {
  assert(house.getObjectByName(face).getObjectByName('Glass'));
}
assert(house.getObjectByName('Roof'));
const b=new T.Box3().setFromObject(house);
assert(Math.abs(b.getCenter(new T.Vector3()).x)<.1);
assert(b.max.y>=9.9 && b.min.y>-.12);
"""
    if facades:
        js += """
for (const face of ['Front', 'East', 'Rear', 'West']) {
  const wall = house.getObjectByName(face);
  assert(wall.getObjectByName('Plinth'));
  assert(wall.getObjectByName('Downpipe'));
}
assert(house.getObjectByName('Rear').getObjectByName('Threshold'));
assert(house.getObjectByName('Ridge'));
"""
    (tmp_path/'verify.mjs').write_text(f"import * as T from '{three.as_uri()}';\n"+js)
    subprocess.run(['node','verify.mjs'], cwd=tmp_path, check=True)
    (tmp_path/part('house0').path).write_text('untracked change')
    with pytest.raises(Failure):
        install(tmp_path,modules)


def test_task_recovery(tmp_path,monkeypatch):
    from coworld.world.scheduler import configure,schedule
    cfg=configure(dict(codex={'model':'fixture'} ,budgets={}))
    calls=[]
    def invoke(self,stage,root,log,payload,**kwargs):
        calls.append(stage)
        if stage=='world_director':
            return World(style='brick',nodes=[part(),part('clock','motion')]).model_dump()
        if len(calls)==2:
            raise Failure('interrupted','test')
        return {'source':'export function build(T){return new T.Group()}'}
    monkeypatch.setattr('coworld.adapters.codex.CodexAgent.invoke',invoke)
    args=(tmp_path,plan(),dict(prompt='fixture',must_have=[]),cfg,[])
    with pytest.raises(Failure):
        schedule(*args)
    schedule(*args)
    schedule(*args)
    assert calls==['world_director','world_author','world_author']
    (tmp_path/'world/tasks/author-clock/result.json').write_text('{}')
    with pytest.raises(Failure,match='result.json'):
        schedule(*args)


def test_media_scoped_to_use(tmp_path):
    from coworld.world.media import references
    from coworld.scene_records import artifact
    from coworld.workspace import write
    p=tmp_path/'layout-proposals/video/0.png'
    p.parent.mkdir(parents=True)
    p.write_bytes(b'fixture')
    write(p.parents[1]/'admission.json',dict(decisions=[dict(index=1,admit=True,cue='foam',
        roles=['motion_hint'],targets=['town'],image=artifact(tmp_path,p).model_dump())]))
    assert references(tmp_path,[p],'town')==([],[])
    assert references(tmp_path,[p],'elsewhere',True)==([],[])
    assert references(tmp_path,[p],'town',True)[0]==[p]
    p.write_text('changed')
    with pytest.raises(Failure):
        references(tmp_path,[p],'town',True)


def test_active_evidence():
    from coworld.world.active import next_views
    w=World(style='brick',nodes=[part(),part('b')])
    capture=dict(registry=[dict(object_id='cw3/rear',world_aabb_m=[[-2,0,-2],[2,5,2]]),
                           dict(object_id='cw3/b',world_aabb_m=[[-3,0,-11],[3,10,-4]])])
    data=dict(objects={'cw3/rear':dict(views={}), 'cw3/b':dict(views={'x':5000})})
    views=next_views(w,capture,data,limit=1)
    assert len(views)==2 and all(v['name'].startswith('detail-rear-') for v in views)
    assert not any(v['name'].endswith('-rear') for v in views)
    assert next_views(w,capture,data,skip=['b','rear'])==[]


def test_library_only_accepts_versioned_data(tmp_path):
    from coworld.world.library import freeze
    from coworld.world.compiler import SDK
    from coworld.workspace import write,filehash
    path=tmp_path/'recipes.json'
    data=dict(sdk_sha256=filehash(SDK),sources=['a','b'],recipes=[
        dict(kind='tree',variant=2,color='#438964',independent_sources=2)])
    write(path,data)
    assert freeze(path)['sha256']==filehash(path)
    write(path,dict(data,sources=['a','a']))
    with pytest.raises(Failure):
        freeze(path)
    write(path,dict(data,code='untrusted'))
    with pytest.raises(ValueError):
        freeze(path)


def test_syntax_normalizes_unicode_digits_and_preserves_strings_and_comments(tmp_path):
    from coworld.workspace import digest, read
    from coworld.world.syntax import check_module

    # Exact regression from Xiaomi canal-v3-pilot line 137 plus integer-start digits and strings/comments.
    raw = (
        "// comment with ۳.۱۳ stays intact\n"
        "export function build(T) {\n"
        "  const label = '3.۱۳';\n"
        "  const a = [0.216*sx, 3.۱۳, 0.216*sz];\n"
        "  const b = [۳.13, ۱۳, .۵];\n"
        "  return new T.Group();\n"
        "}\n"
    )
    audit = tmp_path / "syntax-0.json"
    fixed, error = check_module(raw, audit)
    assert error == ""
    assert "const a = [0.216*sx, 3.13, 0.216*sz];" in fixed
    assert "const b = [3.13, 13, .5];" in fixed
    assert "// comment with ۳.۱۳ stays intact" in fixed
    assert "const label = '3.۱۳';" in fixed
    record = read(audit)
    assert record["status"] == "pass"
    assert record["input_sha256"] == digest(raw.encode())
    assert record["output_sha256"] == digest(fixed.encode())
    assert len(record["changes"]) == 4

    # Unsafe property/identifier contexts and genuine syntax errors must NOT be silently mangled.
    for bad in (
        "export function build(T){return obj.۱۳;}",
        "export function build(T){return ۱۳foo;}",
        "export function build(T){return (;}",
        "function helper(){return 1;}",
    ):
        out, err = check_module(bad, tmp_path / "bad.json")
        assert err != ""
        assert out == bad


def test_scheduler_repairs_unicode_digits_deterministically_and_retries_model_on_syntax_error(tmp_path, monkeypatch):
    from coworld.workspace import read
    from coworld.world.scheduler import configure, schedule

    cfg = configure(dict(codex={"model": "fixture"}, budgets={}))
    calls = []

    def invoke(self, stage, root, log, payload, **kwargs):
        calls.append((stage, log.name, "syntax_repair" in payload))
        if stage == "world_director":
            return World(
                style="brick",
                nodes=[part("lamp", "custom"), part("boat", "motion")],
            ).model_dump()
        if payload["task"]["id"] == "lamp":
            return {"source": "export function build(T){const y=3.۱۳;return new T.Group();}"}
        if "syntax_repair" not in payload:
            return {"source": "export function build(T){return (;}"}
        assert "SyntaxError" in payload["syntax_repair"]["diagnostic"]
        assert payload["syntax_repair"]["attempt"] == 1
        return {"source": "export function build(T){return new T.Group();}"}

    monkeypatch.setattr("coworld.adapters.codex.CodexAgent.invoke", invoke)
    schedule(tmp_path, plan(), dict(prompt="fixture", must_have=[]), cfg, [])

    # world.order() visits boat before lamp: boat repaired via 1 repair call; lamp fixed deterministically in 1 call.
    assert calls == [
        ("world_director", "call", False),
        ("world_author", "call", False),
        ("world_author", "repair-1", True),
        ("world_author", "call", False),
    ]
    lamp_res = read(tmp_path / "world/tasks/author-lamp/result.json")
    assert "3.13" in lamp_res["source"]
    assert read(tmp_path / "world/tasks/author-lamp/syntax-0.json")["status"] == "pass"
    assert read(tmp_path / "world/tasks/author-boat/syntax-0.json")["status"] == "invalid"
    assert read(tmp_path / "world/tasks/author-boat/syntax-1.json")["status"] == "pass"


def test_recover_forks_blocked_world_engine_and_resumes_without_recalling_model(tmp_path, monkeypatch):
    import json
    from coworld.workspace import canonical, digest, filehash, read, write
    from coworld.world.recover import recover
    from coworld.world.scheduler import Module, configure, schedule

    engine = tmp_path / "orig/group-01/coworld/engine"
    engine.mkdir(parents=True)
    cfg = configure(dict(codex={"model": "fixture"}, budgets={}))
    write(engine / "generation-state.json", dict(status="blocked", stage="world", completed=["intent", "plan"]))
    write(engine / "generation-config.json", cfg)

    # Simulate an interrupted world stage where director succeeded and author-lamp
    # wrote call/receipt.json + call/result.json with Persian digits before syntax check failed.
    def failing_invoke(self, stage, root, log, payload, **kwargs):
        log.mkdir(parents=True, exist_ok=True)
        if stage == "world_director":
            return World(style="brick", nodes=[part("lamp", "custom")]).model_dump()
        prompt_text = (
            (Path(__file__).parents[2] / "src/coworld/prompts" / (stage + ".md")).read_text()
            + "\n"
            + json.dumps(payload, ensure_ascii=False)
        )
        (log / "prompt.txt").write_text(prompt_text)
        res = {"source": "export function build(T){const y=3.۱۳;return new T.Group();}"}
        write(log / "result.json", res)
        key = digest(canonical([str(log.resolve()), prompt_text, self.cfg, [], kwargs["schema"]]))
        write(log / "receipt.json", dict(key=key, result_sha256=filehash(log / "result.json"), tokens=10, edited_files={}))
        raise Failure("simulated_old_node_failure", "node check failed")

    monkeypatch.setattr("coworld.adapters.codex.CodexAgent.invoke", failing_invoke)
    with pytest.raises(Failure, match="node check failed"):
        schedule(engine, plan(), dict(prompt="fixture", must_have=[]), cfg, [])
    assert not (engine / "world/tasks/author-lamp/done.json").exists()

    target = tmp_path / "diag-fork"
    report = recover(engine, target)
    assert report["scope"] == "diagnostic_only"
    assert [r["task"] for r in report["recovered"]] == ["author-lamp"]
    # Original frozen engine remains completely untouched.
    assert not (engine / "world/tasks/author-lamp/done.json").exists()
    assert (target / "world/tasks/author-lamp/done.json").exists()
    assert "3.13" in read(target / "world/tasks/author-lamp/result.json")["source"]

    # Resuming schedule() on the diagnostic fork requires ZERO live model calls.
    def forbid_invoke(*args, **kwargs):
        raise AssertionError("Should not invoke model after recovery")

    monkeypatch.setattr("coworld.adapters.codex.CodexAgent.invoke", forbid_invoke)
    artifacts = schedule(target, plan(), dict(prompt="fixture", must_have=[]), cfg, [])
    assert any(p.name == "cw3_lamp.js" for p in artifacts)


def test_materialize_internal_symlinks_copies_safe_aliases_and_rejects_escapes(tmp_path):
    from coworld.workspace import describe, filehash, materialize_internal_symlinks

    ws = tmp_path / "ws"
    (ws / "src/assets").mkdir(parents=True)
    (ws / "public").mkdir()
    (ws / "spec.json").write_text("{}")
    (ws / "plan.json").write_text("{}")
    target = ws / "src/assets/bicycle.js"
    target.write_text("export function buildBicycle(){return null;}\n")
    alias = ws / "src/assets/Bicycle.js"
    alias.symlink_to("bicycle.js")

    changed = materialize_internal_symlinks(ws)
    assert changed == ["src/assets/Bicycle.js"]
    assert not alias.is_symlink() and alias.is_file()
    assert filehash(alias) == filehash(target)
    assert describe(ws)["tree_sha256"]

    # Escaping symlink must still be rejected.
    outside = tmp_path / "secret.txt"
    outside.write_text("nope")
    escape = ws / "src/assets/Escape.js"
    escape.symlink_to(outside)
    with pytest.raises(Failure) as exc:
        materialize_internal_symlinks(ws)
    assert exc.value.code == "invalid_path"
    escape.unlink()

    # Dangling symlink must still be rejected.
    dangling = ws / "src/assets/Missing.js"
    dangling.symlink_to("does_not_exist.js")
    with pytest.raises(Failure) as exc:
        materialize_internal_symlinks(ws)
    assert exc.value.code == "invalid_path"


def test_multi_source_anchor_binding():
    from coworld.world.scheduler import check_bindings
    node = part()
    world = World(style='brick', nodes=[node])
    paths = ['src/regions/facade.js', node.path, 'src/assets/window.js']
    row = dict(object_id=node.oid, zone_id='Town', edit_paths=paths,
               world_aabb_m=[[-2, 0, -2], [2, 5, 2]])
    child = dict(row, object_id=node.oid + '/door')
    check_bindings(world, plan(), {'registry': [row, child]})
    assert row['edit_paths'] == ['src/regions/facade.js', node.path, 'src/assets/window.js']
    for bad in [dict(zone_id='Other'), dict(edit_paths=['src/other.js']),
                dict(edit_paths=node.path), dict(edit_paths=[node.path]*2),
                dict(world_aabb_m=None), dict(object_id='cw3/rear_alt')]:
        with pytest.raises(Failure, match='cw3/rear'):
            check_bindings(world, plan(), {'registry': [dict(row, **bad), child]})
    with pytest.raises(Failure, match='duplicate'):
        check_bindings(world, plan(), {'registry': [row, row]})


def test_active_view_does_not_block_on_own_mesh():
    from coworld.world.active import next_views
    world = World(style='brick', nodes=[part()])
    row = dict(object_id='cw3/rear', world_aabb_m=[[-2, 0, -2], [2, 5, 2]])
    child = dict(row, object_id='cw3/rear/wall', parent_id='cw3/rear')
    views = next_views(world, {'registry': [row, child]}, {'objects': {'cw3/rear': {'views': {}}}})
    assert len(views) == 2
