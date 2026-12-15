"""Run inside Blender. Only the measured scene data crosses the process boundary."""
import base64
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

mode, directory = sys.argv[sys.argv.index('--')+1:]
root = Path(directory)
file = root/'scene.blend'
axis = Matrix.Rotation(math.pi/2,4,'X')


def apply_matrix(obj, values, frame=None):
    mat = Matrix([values[j::4] for j in range(4)])
    loc, rot, scale = mat.decompose()
    if rot.dot(obj.rotation_quaternion) < 0:
        rot.negate()
    obj.location, obj.rotation_quaternion, obj.scale = loc, rot, scale
    if frame:
        for prop in ('location','rotation_quaternion','scale'):
            obj.keyframe_insert(data_path=prop, frame=frame)


def build(data):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.samples = 24
    scene.render.resolution_x, scene.render.resolution_y = 768,432
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.render.fps, scene.frame_end = 24,37
    world = scene.world = bpy.data.worlds.new("Daylight")
    world.use_nodes = True
    world.node_tree.nodes.get("Background").inputs[0].default_value = (.52,.63,.8,1)
    sun = bpy.data.lights.new("Sun",'SUN')
    sun.energy = 3.2
    light = bpy.data.objects.new("Sun",sun)
    light.rotation_euler = (.58,-.6,.35)
    scene.collection.objects.link(light)
    lights=[n['sun'] for n in data['nodes'] if 'sun' in n]
    if lights:
        key=max(lights,key=lambda item:item['power'])
        light.rotation_euler=(axis @ Vector(key['direction'])).to_track_quat('-Z','Y').to_euler()
        sun.energy=key['power']*1.5
        sun.color=key['color']
    textures=[]
    for index,item in enumerate(data['textures']):
        path=root/('base-%03d.png'%index)
        path.write_bytes(base64.b64decode(item['png'],validate=True))
        image=bpy.data.images.load(str(path))
        if not item['srgb']:
            image.colorspace_settings.name='Non-Color'
        image.pack()
        image.filepath='//'+path.name
        textures.append(image)
    mats=[]
    for m in data['materials']:
        mat=bpy.data.materials.new(m['name'])
        mat.diffuse_color=(*m['color'],m['opacity'])
        mat.use_nodes=True
        bsdf=next(n for n in mat.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
        for name,val in [('Base Color',mat.diffuse_color),('Roughness',m['roughness']),
                         ('Metallic',m['metalness']),('Alpha',m['opacity'])]:
            if name in bsdf.inputs:
                bsdf.inputs[name].default_value=val
        if m['map'] is not None:
            nodes=mat.node_tree.nodes
            links=mat.node_tree.links
            tex=nodes.new('ShaderNodeTexImage')
            tex.image=textures[m['map']]
            tex.location=(-650,200)
            mix=nodes.new('ShaderNodeMixRGB')
            mix.location=(-360,200)
            mix.blend_type='MULTIPLY'
            mix.inputs[0].default_value=1.
            mix.inputs[2].default_value=mat.diffuse_color
            links.new(tex.outputs['Color'],mix.inputs[1])
            links.new(mix.outputs[0],bsdf.inputs['Base Color'])
        mats.append(mat)
    origin=bpy.data.objects.new('CoWorld Y-up',None)
    scene.collection.objects.link(origin)
    origin.matrix_world=axis
    objects, meshes, collections = [],{},{}
    for i,n in enumerate(data['nodes']):
        parent=origin if n['parent'] is None else objects[n['parent']]
        zone=n.get('zone') or parent.get('zone','Environment')
        if zone not in collections:
            collections[zone]=bpy.data.collections.new(zone)
            scene.collection.children.link(collections[zone])
        mesh=None
        if 'geometry' in n:
            k=(n['geometry'],tuple(n['materials']))
            if k not in meshes:
                g=data['geometry'][k[0]]
                mesh=bpy.data.meshes.new(n['name'])
                mesh.from_pydata(g['vertex'],[],g['faces'])
                for idx in k[1]:
                    mesh.materials.append(mats[idx])
                if len(k[1])>1:
                    for face,slot in zip(mesh.polygons,g['slots']):
                        face.material_index=slot
                if g['tex']:
                    uv=mesh.uv_layers.new()
                    uv.data.foreach_set('uv',[c for f in g['faces'] for j in f for c in g['tex'][j]])
                mesh.update()
                meshes[k]=mesh
            mesh=meshes[k]
        obj=bpy.data.objects.new(n['name'],mesh)
        collections[zone].objects.link(obj)
        if n['name'].lower() in ('physicalsky','skydome','skybox','sky'):
            obj.hide_render=True
            obj.hide_viewport=True
        obj.parent=parent
        objects.append(obj)
        obj['zone']=zone
        obj['source_index']=i
        if n.get('id'):
            obj['coworld_id']=n['id']
        obj.rotation_mode='QUATERNION'
        apply_matrix(obj,n['matrix'],1 if n['keys'] else None)
        for frame,values in n['keys']:
            apply_matrix(obj,values,frame)
    for i,c in enumerate(data['cameras']):
        cam=bpy.data.cameras.new(c['name'])
        cam.sensor_fit='VERTICAL'
        cam.clip_end=5000
        obj=bpy.data.objects.new(c['name'],cam)
        scene.collection.objects.link(obj)
        for f,pose in enumerate(c.get('keys',[c]),1):
            cam.lens=cam.sensor_height/(2*math.tan(math.radians(pose['fov'])/2))
            obj.location=axis @ Vector(pose['position'])
            obj.rotation_euler=(axis @ Vector(pose['lookAt'])-obj.location).to_track_quat('-Z','Y').to_euler()
            if any(k!=c['keys'][0] for k in c.get('keys',[])):
                for prop in ('location','rotation_euler'):
                    obj.keyframe_insert(data_path=prop,frame=f)
                cam.keyframe_insert(data_path='lens',frame=f)
        if i==0:
            scene.camera=obj
    scene.frame_set(1)
    bpy.context.view_layer.update()
    return scene


def measure(scene):
    scene.frame_set(1)
    objects=[o for o in scene.objects if 'source_index' in o]
    geometry=[o for o in objects if o.type=='MESH']
    return dict(nodes=len(objects),meshes=len(geometry),
                polygons=sum(len(o.data.polygons) for o in geometry),
                cameras=sum(o.type=='CAMERA' for o in scene.objects),
                materials=len(bpy.data.materials), packed_maps=sum(bool(im.packed_file) for im in bpy.data.images),
                camera_tracks=sum(bool(o.animation_data) for o in scene.objects if o.type=='CAMERA'),
                animated=sum(bool(o.animation_data and o.animation_data.action) for o in objects),
                ids=sorted(o['coworld_id'] for o in objects if 'coworld_id' in o),
                zones=sorted({o['zone'] for o in objects}),
                transforms={str(o['source_index']):[round(v,4) for row in o.matrix_world for v in row]
                            for o in objects if 'coworld_id' in o})


if mode=='create':
    data=json.loads((root/'data.json').read_text())
    scene=build(data)
    result=measure(scene)
    expected=sum(len(data['geometry'][n['geometry']]['faces']) for n in data['nodes'] if 'geometry' in n)
    if not (result['polygons']==expected>0 and result['nodes']==len(data['nodes']) and scene.camera):
        raise ValueError('mesh or camera transfer failed')
    bpy.ops.wm.save_as_mainfile(filepath=str(file))
elif mode=='reopen':
    bpy.ops.wm.open_mainfile(filepath=str(file))
    scene=bpy.context.scene
    result=measure(scene)
    if result!=json.loads((root/'create.json').read_text()):
        raise ValueError('reopened scene differs')
    scene.render.filepath=str(root/'preview.png')
    bpy.ops.render.render(write_still=True)
else:
    raise ValueError(mode)
(root/(mode+'.json')).write_text(json.dumps(result,allow_nan=False))
