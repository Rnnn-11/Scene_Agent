"""Editable CoWorld scene. Run with Blender's Python interpreter."""

import importlib
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

AXIS = Matrix.Rotation(math.pi / 2, 4, 'X')


def key(obj, data_path, frame):
    obj.keyframe_insert(data_path=data_path, frame=frame)
    action = obj.animation_data.action
    for curve in getattr(action, 'fcurves', ()):
        for point in curve.keyframe_points:
            point.interpolation = 'LINEAR'


def _apply_lookdev(scene, data):
    lookdev = data.get('lookdev')
    scene.world = bpy.data.worlds.new('World')
    scene.world.use_nodes = True
    nt = scene.world.node_tree
    bg = nt.nodes.get('Background')
    if not lookdev:
        if bg:
            bg.inputs[0].default_value = data['background']
        light = bpy.data.lights.new('Sun', 'SUN')
        light.energy = 3
        sun = bpy.data.objects.new('Sun', light)
        sun.rotation_euler = (0.65, 0.15, 0.45)
        scene.collection.objects.link(sun)
        return

    sky = lookdev.get('sky', {})
    sky_mode = sky.get('mode', 'solid')
    color_rgba = sky.get('color_rgba', data['background'])
    strength = float(sky.get('strength', 1.0))
    if bg:
        bg.inputs[0].default_value = color_rgba
        bg.inputs[1].default_value = strength
    if sky_mode == 'gradient' and bg and sky.get('horizon_rgba'):
        coord = nt.nodes.new('ShaderNodeTexCoord')
        sep = nt.nodes.new('ShaderNodeSeparateXYZ')
        ramp = nt.nodes.new('ShaderNodeValToRGB')
        ramp.color_ramp.elements[0].position = 0.0
        ramp.color_ramp.elements[0].color = sky['horizon_rgba']
        ramp.color_ramp.elements[1].position = 0.45
        ramp.color_ramp.elements[1].color = color_rgba
        nt.links.new(coord.outputs['Generated'], sep.inputs['Vector'])
        nt.links.new(sep.outputs['Z'], ramp.inputs['Fac'])
        nt.links.new(ramp.outputs['Color'], bg.inputs['Color'])
    elif sky_mode == 'sky_texture' and bg:
        try:
            tex = nt.nodes.new('ShaderNodeTexSky')
            for candidate in ('NISHITA', 'HOSEK_WILKIE', 'PREETHAM'):
                try:
                    tex.sky_type = candidate
                    break
                except (TypeError, ValueError):
                    continue
            if sky.get('sun_elevation_deg') is not None and hasattr(tex, 'sun_elevation'):
                tex.sun_elevation = math.radians(float(sky['sun_elevation_deg']))
            if sky.get('sun_rotation_deg') is not None and hasattr(tex, 'sun_rotation'):
                tex.sun_rotation = math.radians(float(sky['sun_rotation_deg']))
            if hasattr(tex, 'turbidity'):
                tex.turbidity = float(sky.get('turbidity', 2.2))
            nt.links.new(tex.outputs['Color'], bg.inputs['Color'])
        except Exception:
            pass

    for lspec in lookdev.get('lights', []):
        ltype = lspec.get('light_type', 'SUN')
        ldata = bpy.data.lights.new(lspec['name'], ltype)
        ldata.color = tuple(lspec.get('color_rgb', [1.0, 1.0, 1.0]))
        ldata.energy = float(lspec.get('energy', 3.0))
        if ltype == 'SUN' and hasattr(ldata, 'angle') and lspec.get('angle_deg') is not None:
            ldata.angle = math.radians(float(lspec['angle_deg']))
        if ltype == 'AREA' and hasattr(ldata, 'size') and lspec.get('size_m') is not None:
            ldata.size = float(lspec['size_m'])
        lobj = bpy.data.objects.new(lspec['name'], ldata)
        lobj.rotation_euler = tuple(lspec.get('rotation_euler', [0.65, 0.15, 0.45]))
        if lspec.get('location') is not None:
            lobj.location = AXIS @ Vector(lspec['location'])
        scene.collection.objects.link(lobj)

    cm = lookdev.get('color_management') or {}
    if cm:
        vt = cm.get('view_transform')
        if vt:
            for candidate in (vt, 'Filmic', 'Standard'):
                try:
                    scene.view_settings.view_transform = candidate
                    break
                except (TypeError, ValueError):
                    continue
        if cm.get('look'):
            try:
                scene.view_settings.look = cm['look']
            except (TypeError, ValueError):
                pass
        if cm.get('exposure') is not None:
            scene.view_settings.exposure = float(cm['exposure'])
        if cm.get('gamma') is not None:
            scene.view_settings.gamma = float(cm['gamma'])


def build_scene(scene):
    root = Path(__file__).parent
    sys.path.insert(0, str(root))
    data = json.loads((root / 'world-ir-meta.json').read_text())
    # Blender 5 uses layered actions without action.fcurves.
    bpy.context.preferences.edit.keyframe_new_interpolation_type = 'LINEAR'
    scene.render.engine = 'CYCLES'
    _apply_lookdev(scene, data)
    origin = bpy.data.objects.new('CoWorld_Y_Up', None)
    origin.matrix_world = AXIS
    scene.collection.objects.link(origin)
    zones = {}
    anchors = {}
    for node in data['instances']:
        zone = node['zone']
        if zone not in zones:
            zones[zone] = bpy.data.collections.new(zone)
            scene.collection.children.link(zones[zone])
        builder = importlib.import_module('assets.' + node['prototype_id'])
        anchor = builder.build(node, zones[zone], origin)
        if anchor is None or anchor.parent != origin:
            raise ValueError('builder must return an anchor parented to root_origin')
        anchor['anchor_id'] = node['id']
        anchors[node['id']] = anchor
    for path in data['motion']:
        anchor = anchors[path['node_id']]
        for frame, pt in zip(path['frames'], path['points']):
            anchor.location = Vector(pt)
            key(anchor, 'location', frame)
    for index, path in enumerate(data['cameras']):
        camera = bpy.data.objects.new('Shot', bpy.data.cameras.new('Lens'))
        camera['track'] = index
        scene.collection.objects.link(camera)
        if not index:
            scene.camera = camera
        camera.data.angle = math.radians(path.get('fov', 50))
        for frame, pt in zip(path['frames'], path['points']):
            camera.location = AXIS @ Vector(pt)
            camera.rotation_euler = (
                (AXIS @ Vector(path['target']) - camera.location).to_track_quat('-Z', 'Y').to_euler()
            )
            key(camera, 'location', frame)
            key(camera, 'rotation_euler', frame)
    if not data['cameras']:
        view = data['default_view']
        camera = bpy.data.objects.new('Overview', bpy.data.cameras.new('Overview'))
        scene.collection.objects.link(camera)
        camera.location = AXIS @ Vector(view['position'])
        camera.rotation_euler = (
            (AXIS @ Vector(view['target']) - camera.location).to_track_quat('-Z', 'Y').to_euler()
        )
        camera.data.angle = math.radians(view['fov'])
        scene.camera = camera
    scene.frame_end = max(data['frames'])
    scene.frame_set(1)


if __name__ == '__main__':
    bpy.ops.wm.read_factory_settings(use_empty=True)
    build_scene(bpy.context.scene)
