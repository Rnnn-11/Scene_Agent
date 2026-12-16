"""CoWorld V5 generic multi-style parametric builders (native Blender Python / bpy)."""

import math

import bmesh
import bpy
from mathutils import Vector


def _hex_to_rgba(hex_color):
    h = str(hex_color or '#b89f87').lstrip('#')
    if len(h) != 6:
        return (0.72, 0.62, 0.53, 1.0)
    return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0, 1.0)


def _make_material(name, hex_color, roughness=0.68, metallic=0.05):
    mat = bpy.data.materials.new(name)
    rgba = _hex_to_rgba(hex_color)
    mat.diffuse_color = rgba
    mat.use_nodes = True
    bsdf = next((n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if bsdf:
        if 'Base Color' in bsdf.inputs:
            bsdf.inputs['Base Color'].default_value = rgba
        if 'Roughness' in bsdf.inputs:
            bsdf.inputs['Roughness'].default_value = float(roughness)
        if 'Metallic' in bsdf.inputs:
            bsdf.inputs['Metallic'].default_value = float(metallic)
    return mat


def _add_box(name, size, center, mat, parent, collection, coworld_id):
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector((float(size[0]), float(size[1]), float(size[2]))), verts=bm.verts)
    bmesh.ops.translate(
        bm, vec=Vector((float(center[0]), float(center[1]), float(center[2]))), verts=bm.verts
    )
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    obj.parent = parent
    obj['coworld_id'] = coworld_id
    collection.objects.link(obj)
    return obj


def _add_prism_roof(shape, name, width, depth, height, base_y, mat, parent, collection, coworld_id):
    mesh = bpy.data.meshes.new(name)
    hw, hd = width / 2.0, depth / 2.0
    verts = [
        (-hw, base_y, -hd),
        (hw, base_y, -hd),
        (hw, base_y, hd),
        (-hw, base_y, hd),
        (0.0, base_y + height, -hd),
        (0.0, base_y + height, hd),
    ]
    faces = [
        (0, 1, 2, 3),
        (0, 4, 5, 3),
        (1, 2, 5, 4),
        (0, 1, 4),
        (2, 3, 5),
    ]
    if shape in ('hip', 'mansard', 'shed'):
        x, z = {'hip': (0.04, 0.58), 'mansard': (0.68, 0.70), 'shed': (1, 1)}[shape]
        verts = verts[:4] + [
            (u * hw * x, base_y + height * (0.12 if shape == 'shed' and u < 0 else 1), v * hd * z)
            for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1))
        ]
        faces = [(0, 1, 2, 3), (7, 6, 5, 4)] + [
            (i, i + 4, (i + 1) % 4 + 4, (i + 1) % 4) for i in range(4)
        ]
    else:
        faces = [faces[0]] + [tuple(reversed(face)) for face in faces[1:]]
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    obj.parent = parent
    obj['coworld_id'] = coworld_id
    collection.objects.link(obj)
    return obj


def build_parametric(spec, proto, collection, root_origin):
    """Build an editable native Blender object hierarchy in CoWorld +Y-up local coordinates."""
    nid = spec['id']
    s = [spec['size'][i] * spec['scale'][i] for i in range(3)]
    style = (proto or {}).get('parametric') or {}
    v = spec.get('variation') or {}
    variant = v.get('material_variant') or spec.get('material_variant')
    style = dict(style, **spec.get('materials', {}).get(variant, {}))
    primary = v.get('primary_color') or style.get('primary_color') or '#b89f87'
    trim = v.get('trim_color') or style.get('trim_color') or '#e6dfd3'
    accent = v.get('accent_color') or style.get('accent_color') or '#4a5c68'
    rough = min(0.95, max(0.25, 0.68 + float(v.get('weathering', 0.15)) * 0.25))
    metallic = 0.65 if style.get('material_family') == 'metal' else 0.05

    family = style.get('material_family')
    rough = style.get(
        'roughness',
        {
            'glass_curtain': 0.12,
            'fabric': 0.9,
            'timber': 0.55,
            'stone': 0.82,
            'foliage': 0.78,
            'plaster': 0.72,
        }.get(family, rough),
    )
    metallic = style.get('metallic', metallic)
    mat_main = _make_material(f'{nid}_main', primary, roughness=rough, metallic=metallic)
    mat_trim = _make_material(f'{nid}_trim', trim, roughness=0.72, metallic=0.05)
    mat_accent = _make_material(f'{nid}_accent', accent, roughness=0.55, metallic=0.1)

    anchor = bpy.data.objects.new(nid, None)
    anchor.parent = root_origin
    anchor.location = Vector((float(spec['base'][0]), float(spec['base'][1]), float(spec['base'][2])))
    anchor.rotation_euler = (0.0, math.radians(float(spec.get('yaw') or 0.0)), 0.0)
    anchor['coworld_id'] = nid
    collection.objects.link(anchor)

    def box(label, dims, center, mat):
        return _add_box(nid + '_' + label, dims, center, mat, anchor, collection, nid)

    if spec.get('volumes'):
        for volume in spec['volumes']:
            if volume['kind'] != 'solid':
                continue
            size = volume['size']
            part = box(volume['id'], size, (0, size[1] / 2, 0), mat_main)
            # Explicit volumes already have world-space dimensions and yaw.
            from mathutils import Matrix

            rot = Matrix.Rotation(-anchor.rotation_euler.y, 3, 'Y')
            part.location = rot @ (Vector(volume['base']) - anchor.location)
            part.rotation_euler.y = math.radians(volume['yaw']) - anchor.rotation_euler.y
        return anchor

    archetype = style.get('archetype') or 'prop_solid'
    shape = v.get('roof_style', 'default')
    if shape == 'default':
        shape = {'flat_building': 'flat', 'hip_building': 'hip'}.get(archetype, 'pitched')
    w, h, d = s
    if archetype in ('pitched_building', 'flat_building', 'hip_building', 'pavilion'):
        roof = {'none': 0, 'flat': h * 0.08}.get(shape, min(h * 0.3, w * 0.32))
        body = h - roof
        if archetype == 'pavilion':
            for x in (-0.43, 0.43):
                for z in (-0.43, 0.43):
                    box('column', (0.13 * w, body, 0.13 * d), (x * w, body / 2, z * d), mat_main)
        else:
            box('body', (w, body, d * 0.90), (0, body / 2, 0), mat_main)
            floors = v.get('floors') or max(1, min(12, round(body / 3)))
            bays = v.get('window_bays')
            bays = max(1, min(12, round(w / 2))) if bays is None else bays
            detail = v.get('facade_detail') or style.get('facade_detail')
            door = v.get('door_position', 'default')
            for side in (-1, 1):
                for row in range(floors):
                    for col in range(bays):
                        bw, bh = w / bays, body / floors
                        x, y = (col + 0.5) * bw - w / 2, (row + 0.5) * bh
                        entry = (
                            side == 1
                            and not row
                            and door != 'none'
                            and col == {'left': 0, 'right': bays - 1}.get(door, bays // 2)
                        )
                        box(
                            'frame',
                            (0.7 * bw, bh * (0.85 if entry else 0.61), d * 0.015),
                            (x, y if not entry else bh * 0.425, side * d * 0.4575),
                            mat_trim,
                        )
                        box(
                            'panel',
                            (0.55 * bw, bh * (0.78 if entry else 0.5), d * 0.012),
                            (x, y if not entry else bh * 0.39, side * d * 0.471),
                            mat_accent,
                        )
                        if detail in ('shutters', 'paneling', 'mullions', 'colonnade'):
                            box(
                                'bar',
                                (0.048 * bw, 0.56 * bh, 0.01 * d),
                                (x, y, side * d * 0.482),
                                mat_trim,
                            )
                        if detail in ('awning', 'planters', 'balconies') or v.get('balcony'):
                            box(
                                'ledge',
                                (0.82 * bw, 0.065 * bh, 0.05 * d),
                                (x, y + (0.34 if detail == 'awning' else -0.34) * bh, side * d * 0.475),
                                mat_trim,
                            )
        if shape in ('flat', 'stepped'):
            count = 3 if shape == 'stepped' else 1
            for i in range(count):
                box(
                    'parapet',
                    (w * (1 - i * 0.2), roof / count, d * (1 - i * 0.2)),
                    (0, body + roof * (i + 0.5) / count, 0),
                    mat_trim,
                )
        elif roof:
            _add_prism_roof(shape, nid + '_roof', w, d, roof, body, mat_accent, anchor, collection, nid)
    elif archetype == 'lamp_fixture':
        box('stem', (w * 0.12, h * 0.7, d * 0.12), (0, h * 0.35, 0), mat_accent)
        box('shade', (w, h * 0.3, d), (0, h * 0.85, 0), mat_main)
    elif archetype == 'furniture_set':
        top_h = s[1] * 0.14
        _add_box(
            f'{nid}_top',
            (s[0], top_h, s[2]),
            (0.0, s[1] - top_h / 2.0, 0.0),
            mat_main,
            anchor,
            collection,
            nid,
        )
        leg_h = s[1] - top_h
        for sx in (-0.42, 0.42):
            for sz in (-0.42, 0.42):
                _add_box(
                    f'{nid}_leg_{sx}_{sz}',
                    (0.08 * w, leg_h, 0.08 * d),
                    (sx * s[0], leg_h / 2.0, sz * s[2]),
                    mat_accent,
                    anchor,
                    collection,
                    nid,
                )
    elif archetype == 'tree_foliage':
        trunk_h = s[1] * 0.42
        _add_box(
            f'{nid}_trunk',
            (s[0] * 0.22, trunk_h, s[2] * 0.22),
            (0.0, trunk_h / 2.0, 0.0),
            mat_trim,
            anchor,
            collection,
            nid,
        )
        crown_h = s[1] - trunk_h
        _add_box(
            f'{nid}_crown',
            (s[0], crown_h, s[2]),
            (0.0, trunk_h + crown_h / 2.0, 0.0),
            mat_main,
            anchor,
            collection,
            nid,
        )
    else:
        _add_box(
            f'{nid}_solid', (s[0], s[1], s[2]), (0.0, s[1] / 2.0, 0.0), mat_main, anchor, collection, nid
        )
    return anchor
