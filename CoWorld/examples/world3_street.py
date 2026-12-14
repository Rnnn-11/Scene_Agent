"""Offline SDK demonstration. No model, official prompt or scoring."""
import argparse
from coworld.scene_records import ScenePlan
from coworld.workspace import write, runpath, config
from coworld.world.graph import Part, World
from coworld.world.compiler import compile_modules, install
from coworld.scene_adapter import BlenderSceneAdapter

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--run', required=True)
args = parser.parse_args()
root = runpath(args.run)
root.mkdir(parents=True,exist_ok=False)
ws = root/'workspace'
plan = ScenePlan(intent_sha256='offline-example', capabilities=['inspect rear facades'],
    assumptions=['procedural demo'], spatial_relations=['parallel rows'], edit_granularity='building',
    regions=[dict(id='street', zone='Street', center=[0.,5.,0.], extents=[70.,20.,50.],
                  shared_resources=[], neighbors=[], editable_paths=[])],
    acceptance=[dict(id='rear',text='rear facades visible',intent_ids=[],method='visual',hard=True)])
nodes=[]


def add(name,kind,base,size,color,variant=0,parent='street'):
    nodes.append(Part(id=name,kind=kind,parent=parent,region='street',base=base,size=size,
        yaw=0.,variant=variant,color=color,accessible=True,brief=name,checks=['rear street detail']))


colors=['#aa5138','#c8a06c','#704236','#b9ad94','#91533f','#a17958','#8b4136']
for j,z in enumerate([-7.,8.]):
    row='row_'+str(j)
    add(row,'group',[0.,0.,z],[44.,16.,8.],'#666666')
    for i,color in enumerate(colors):
        k=(i+3*j)%7
        add(f'house_{j}_{i}','building',[(i-3)*6.3,0.,z],[5.87,9.3+(k*7%5)*.92,7.],
            colors[k],i+7*j,row)
add('road','path',[0.,-.2,-15.5],[62.,.16,5.],'#777476')
for i,x in enumerate([-23.,-16.,-10.,1.,14.,22.]):
    add('tree_'+str(i),'tree',[x,0.,-12.],[1.5,3.7+i%3,1.5],'#53794d',i)
world=World(style='brick rowhouses',nodes=nodes)
write(root/'world/graph.json',world.model_dump())
write(root/'scene-plan.json',plan.model_dump())
write(ws/'spec.json',{'example':'SDK demonstration only'})
write(ws/'plan.json',{'zones':[{'name':'Street'}]})
install(ws,compile_modules(world,plan,{}))
(ws/'src/scene.js').write_text("""
import {mountWorld} from './assets/cw3_assembly.js';
export function createScene({THREE:T}) {
  const scene=new T.Scene(), zone=new T.Group();
  zone.name=zone.userData.c3d_zone='Street';
  scene.add(zone);
  const ground=new T.Mesh(new T.BoxGeometry(120,.35,105),new T.MeshStandardMaterial({color:0xb4aa94}));
  ground.position.y=-.235;
  const sun=new T.DirectionalLight(0xffe2b7,3);
  sun.position.set(16,21,-15);
  scene.background=new T.Color(0xa5cbe9);
  scene.add(ground,sun,new T.HemisphereLight(0xfff3da,0x66748a,1.5));
  const update=mountWorld(T,scene);
  return {scene, update, cameras:[
    {name:'RearStreet',position:[13,9,-27],lookAt:[-3,4,-9],fov:42},
    {name:'Roofscape',position:[32,29,-33],lookAt:[0,3,0],fov:48},
    {name:'Front',position:[-10,5,25],lookAt:[0,4,9],fov:44}]};
}
""")
result=BlenderSceneAdapter().export(ws,root/'blender',config('configs/mvp.yaml'))
print(result['metrics'],root/'blender/scene.blend')
