"""CoWorld V5 generic multi-style parametric builders (native Blender Python / bpy)."""

import colorsys
import hashlib
import math

import bmesh
import bpy
from mathutils import Matrix, Vector


def instance_seed(instance_id, salt='default'):
    """Deterministic unit-interval float in [0, 1) derived from instance_id and salt."""
    digest = hashlib.sha256(f'{instance_id}::{salt}'.encode('utf-8')).digest()
    return int.from_bytes(digest[:8], 'big') / float(1 << 64)


def instance_rand(instance_id, salt, lo=0.0, hi=1.0):
    """Deterministic pseudo-random float in [lo, hi] for per-instance variation."""
    return float(lo) + (float(hi) - float(lo)) * instance_seed(instance_id, salt)


def modular_count(span_m, unit_m, *, lo=1, hi=24):
    """Compute discrete modular repeat count from physical span instead of stretching geometry."""
    if unit_m <= 1e-6:
        return int(lo)
    return max(int(lo), min(int(hi), int(round(float(span_m) / float(unit_m)))))


def _hex_to_rgba(hex_color):
    if isinstance(hex_color, (list, tuple)) and len(hex_color) in (3, 4):
        vals = [float(c) for c in hex_color]
        if any(c > 1.0 for c in vals[:3]):
            vals = [c / 255.0 for c in vals[:3]] + ([vals[3] / 255.0 if vals[3] > 1.0 else vals[3]] if len(vals) == 4 else [])
        return (vals[0], vals[1], vals[2], vals[3] if len(vals) == 4 else 1.0)
    h = str(hex_color or '#b89f87').lstrip('#')
    if len(h) != 6:
        return (0.72, 0.62, 0.53, 1.0)
    return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0, 1.0)


def jitter_rgba(rgba, instance_id, *, salt='albedo', value_jitter=0.07, sat_jitter=0.05, hue_jitter=0.015):
    """Apply subtle deterministic per-instance hue/saturation/value variation."""
    r, g, b = max(0.0, min(1.0, float(rgba[0]))), max(0.0, min(1.0, float(rgba[1]))), max(0.0, min(1.0, float(rgba[2])))
    a = float(rgba[3]) if len(rgba) > 3 else 1.0
    if not instance_id:
        return (r, g, b, a)
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    h = (h + instance_rand(instance_id, f'{salt}_h', -hue_jitter, hue_jitter)) % 1.0
    s = max(0.0, min(1.0, s + instance_rand(instance_id, f'{salt}_s', -sat_jitter, sat_jitter)))
    v = max(0.02, min(0.98, v + instance_rand(instance_id, f'{salt}_v', -value_jitter, value_jitter)))
    nr, ng, nb = colorsys.hsv_to_rgb(h, s, v)
    return (nr, ng, nb, a)


def make_varied_pbr_material(
    name,
    base_color,
    *,
    instance_id='',
    roughness=0.68,
    metallic=0.05,
    bump_strength=0.10,
    noise_scale=6.0,
    color_jitter=0.06,
):
    """Create a procedural Principled BSDF with deterministic per-instance tint, roughness and surface micro-variation."""
    mat = bpy.data.materials.new(name)
    rgba = jitter_rgba(_hex_to_rgba(base_color), instance_id, salt=name, value_jitter=color_jitter)
    eff_rough = max(0.05, min(0.98, float(roughness) + (instance_rand(instance_id, f'{name}_r', -0.06, 0.06) if instance_id else 0.0)))
    mat.diffuse_color = rgba
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if bsdf:
        if 'Base Color' in bsdf.inputs:
            bsdf.inputs['Base Color'].default_value = rgba
        if 'Roughness' in bsdf.inputs:
            bsdf.inputs['Roughness'].default_value = eff_rough
        if 'Metallic' in bsdf.inputs:
            bsdf.inputs['Metallic'].default_value = float(metallic)
        # Subtle procedural surface tonal/roughness/bump variation to prevent flat plastic look.
        try:
            tc = nt.nodes.new('ShaderNodeTexCoord')
            noise = nt.nodes.new('ShaderNodeTexNoise')
            noise.inputs['Scale'].default_value = float(noise_scale) + (
                instance_rand(instance_id, f'{name}_ns', -1.0, 1.0) if instance_id else 0.0
            )
            noise.inputs['Detail'].default_value = 5.0
            mix_col = nt.nodes.new('ShaderNodeMix')
            mix_col.data_type = 'RGBA'
            c_in = [s for s in mix_col.inputs if s.type == 'RGBA']
            c_out = [s for s in mix_col.outputs if s.type == 'RGBA']
            dark = (max(0.0, rgba[0] * 0.86), max(0.0, rgba[1] * 0.86), max(0.0, rgba[2] * 0.86), 1.0)
            light = (min(1.0, rgba[0] * 1.10), min(1.0, rgba[1] * 1.10), min(1.0, rgba[2] * 1.10), 1.0)
            c_in[0].default_value = dark
            c_in[1].default_value = light
            nt.links.new(tc.outputs['Object'], noise.inputs['Vector'])
            nt.links.new(noise.outputs['Fac'], mix_col.inputs[0])
            if 'Base Color' in bsdf.inputs:
                nt.links.new(c_out[0], bsdf.inputs['Base Color'])
            if 'Roughness' in bsdf.inputs:
                mr = nt.nodes.new('ShaderNodeMapRange')
                mr.clamp = True
                mr.inputs['To Min'].default_value = max(0.04, eff_rough - 0.10)
                mr.inputs['To Max'].default_value = min(0.98, eff_rough + 0.10)
                nt.links.new(noise.outputs['Fac'], mr.inputs['Value'])
                nt.links.new(mr.outputs['Result'], bsdf.inputs['Roughness'])
            if bump_strength > 0.0 and 'Normal' in bsdf.inputs:
                bump = nt.nodes.new('ShaderNodeBump')
                bump.inputs['Strength'].default_value = float(bump_strength)
                bump.inputs['Distance'].default_value = 0.015
                nt.links.new(noise.outputs['Fac'], bump.inputs['Height'])
                nt.links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])
        except Exception:
            pass
    return mat


def _make_material(name, hex_color, roughness=0.68, metallic=0.05, instance_id=''):
    return make_varied_pbr_material(
        name,
        hex_color,
        instance_id=instance_id,
        roughness=roughness,
        metallic=metallic,
        bump_strength=0.0 if roughness < 0.2 else 0.08,
    )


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
    mat_main = _make_material(f'{nid}_main', primary, roughness=rough, metallic=metallic, instance_id=nid)
    mat_trim = _make_material(f'{nid}_trim', trim, roughness=0.72, metallic=0.05, instance_id=nid)
    mat_accent = _make_material(f'{nid}_accent', accent, roughness=0.55, metallic=0.1, instance_id=nid)
    mat_glass_alt = _make_material(f'{nid}_pane_alt', accent, roughness=0.18, metallic=0.15, instance_id=f'{nid}_alt')

    anchor = bpy.data.objects.new(nid, None)
    anchor.parent = root_origin
    anchor.location = Vector((float(spec['base'][0]), float(spec['base'][1]), float(spec['base'][2])))
    anchor.rotation_euler = (0.0, math.radians(float(spec.get('yaw') or 0.0)), 0.0)
    anchor['coworld_id'] = nid
    collection.objects.link(anchor)

    def box(label, dims, center, mat):
        return _add_box(nid + '_' + label, dims, center, mat, anchor, collection, nid)

    # A single solid is a build envelope, not a replacement mesh. Its dimensions
    # and pose are absolute, even when the instance is scaled or rotated.
    volumes = spec.get('volumes') or []
    envelope = volumes[0] if len(volumes) == 1 and volumes[0]['kind'] == 'solid' else None
    if envelope:
        s = envelope['size']
    elif volumes:
        # Disconnected parts and reserved openings cannot be filled by one
        # full-size archetype. Preserve their individual occupancy contracts.
        for volume in volumes:
            if volume['kind'] != 'solid':
                continue
            size = volume['size']
            part = box(volume['id'], size, (0, size[1] / 2, 0), mat_main)
            # Explicit volumes already have world-space dimensions and yaw.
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
                        pane_mat = (
                            mat_accent
                            if entry or instance_seed(nid, f'pane_{side}_{row}_{col}') > 0.45
                            else mat_glass_alt
                        )
                        box(
                            'panel',
                            (0.55 * bw, bh * (0.78 if entry else 0.5), d * 0.012),
                            (x, y if not entry else bh * 0.39, side * d * 0.471),
                            pane_mat,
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
        box('foot', (w * 0.55, h * 0.08, d * 0.55), (0, h * 0.04, 0), mat_accent)
        box('stem', (w * 0.16, h * 0.64, d * 0.16), (0, h * 0.40, 0), mat_accent)
        box('collar', (w * 0.8, h * 0.04, d * 0.8), (0, h * 0.74, 0), mat_accent)
        box('shade', (w * 0.72, h * 0.19, d * 0.72), (0, h * 0.855, 0), mat_trim)
        box('cap', (w, h * 0.05, d), (0, h * 0.975, 0), mat_main)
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
    if envelope:
        inverse = Matrix.Rotation(-anchor.rotation_euler.y, 3, 'Y')
        offset = inverse @ (Vector(envelope['base']) - anchor.location)
        yaw = math.radians(envelope['yaw']) - anchor.rotation_euler.y
        for part in anchor.children:
            part.location = offset
            part.rotation_euler.y = yaw
    return anchor
