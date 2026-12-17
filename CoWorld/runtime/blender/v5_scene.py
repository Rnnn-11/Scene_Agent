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


def build_scene(scene):
    root = Path(__file__).parent
    sys.path.insert(0, str(root))
    data = json.loads((root / 'world-ir-meta.json').read_text())
    # Blender 5 uses layered actions without action.fcurves.
    bpy.context.preferences.edit.keyframe_new_interpolation_type = 'LINEAR'
    scene.render.engine = 'CYCLES'
    scene.world = bpy.data.worlds.new('World')
    scene.world.use_nodes = True
    scene.world.node_tree.nodes.get('Background').inputs[0].default_value = data['background']
    light = bpy.data.lights.new('Sun', 'SUN')
    light.energy = 3
    sun = bpy.data.objects.new('Sun', light)
    sun.rotation_euler = (0.65, 0.15, 0.45)
    scene.collection.objects.link(sun)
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
