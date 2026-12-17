"""Editable tube mesh for a static dock line in local Y-up space."""

import math

import bpy
from assets.parametric_kit import _make_material
from mathutils import Vector


def build(instance_spec, collection, root_origin):
    nid = instance_spec['id']
    spec = PROTOTYPE_SPEC['interface_spec']  # noqa: F821
    points = [Vector(p) for p in spec['paths'][nid]]
    anchor = bpy.data.objects.new(nid, None)
    anchor.parent = root_origin
    anchor.location = Vector(instance_spec['base'])
    anchor['coworld_id'] = nid
    collection.objects.link(anchor)
    vertices, faces = [], []
    sides = 12
    for i, point in enumerate(points):
        tangent = (points[min(i + 1, len(points) - 1)] - points[max(i - 1, 0)]).normalized()
        u = tangent.cross(Vector((0, 1, 0))).normalized()
        v = tangent.cross(u)
        for j in range(sides):
            t = math.tau * j / sides
            vertices.append(tuple(point + spec['radius'] * (math.cos(t) * u + math.sin(t) * v)))
            if i:
                a = (i - 1) * sides + j
                b = (i - 1) * sides + (j + 1) % sides
                faces.append((a, b, b + sides, a + sides))
    faces.extend(
        [tuple(reversed(range(sides))), tuple(range(len(vertices) - sides, len(vertices)))]
    )
    mesh = bpy.data.meshes.new(nid)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    mesh.materials.append(_make_material(nid, PROTOTYPE_SPEC['parametric']['primary_color']))  # noqa: F821
    obj = bpy.data.objects.new(nid + '_rope', mesh)
    obj.parent = anchor
    obj['coworld_id'] = nid
    collection.objects.link(obj)
    return anchor
