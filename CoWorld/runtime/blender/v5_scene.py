"""Editable CoWorld scene. Run with Blender's Python interpreter."""

import importlib
import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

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
        horiz = list(sky['horizon_rgba'])
        zenith = list(color_rgba)
        mid = [
            0.45 * horiz[0] + 0.55 * zenith[0],
            0.45 * horiz[1] + 0.55 * zenith[1],
            0.45 * horiz[2] + 0.55 * zenith[2],
            1.0,
        ]
        ramp.color_ramp.elements[0].position = 0.0
        ramp.color_ramp.elements[0].color = horiz
        mid_el = ramp.color_ramp.elements.new(0.16)
        mid_el.color = mid
        ramp.color_ramp.elements[-1].position = 0.52
        ramp.color_ramp.elements[-1].color = zenith
        nt.links.new(coord.outputs['Generated'], sep.inputs['Vector'])
        nt.links.new(sep.outputs['Z'], ramp.inputs['Fac'])
        sky_out = ramp.outputs['Color']
        # For outdoor scenes, add a soft directional solar halo aligned with the primary SUN lamp
        # so low-angle daylight/golden-hour skies have authentic radiance instead of a flat band.
        primary_sun = next(
            (l for l in lookdev.get('lights', []) if l.get('light_type', 'SUN') == 'SUN'),
            None,
        )
        if primary_sun is not None and not lookdev.get('interior'):
            try:
                rot = tuple(primary_sun.get('rotation_euler', [0.65, 0.15, 0.45]))
                sun_dir = (Euler(rot, 'XYZ').to_matrix() @ Vector((0.0, 0.0, 1.0))).normalized()
                sun_rgb = list(primary_sun.get('color_rgb', [1.0, 0.94, 0.84]))
                glow_rgba = (
                    min(1.6, max(horiz[0], sun_rgb[0] * 1.15)),
                    min(1.5, max(horiz[1], sun_rgb[1] * 1.05)),
                    min(1.4, max(horiz[2], sun_rgb[2] * 0.90)),
                    1.0,
                )
                dot = nt.nodes.new('ShaderNodeVectorMath')
                dot.operation = 'DOT_PRODUCT'
                dot.inputs[1].default_value = tuple(sun_dir)
                clamp_dot = nt.nodes.new('ShaderNodeMath')
                clamp_dot.operation = 'MAXIMUM'
                clamp_dot.inputs[1].default_value = 0.0
                tight = nt.nodes.new('ShaderNodeMath')
                tight.operation = 'POWER'
                tight.inputs[1].default_value = 12.0
                tight_s = nt.nodes.new('ShaderNodeMath')
                tight_s.operation = 'MULTIPLY'
                tight_s.inputs[1].default_value = 0.48
                broad = nt.nodes.new('ShaderNodeMath')
                broad.operation = 'POWER'
                broad.inputs[1].default_value = 3.0
                broad_s = nt.nodes.new('ShaderNodeMath')
                broad_s.operation = 'MULTIPLY'
                broad_s.inputs[1].default_value = 0.22
                glow_fac = nt.nodes.new('ShaderNodeMath')
                glow_fac.operation = 'ADD'
                glow_fac.use_clamp = True
                glow_mix = nt.nodes.new('ShaderNodeMix')
                glow_mix.data_type = 'RGBA'
                g_in = [s for s in glow_mix.inputs if s.type == 'RGBA']
                g_out = [s for s in glow_mix.outputs if s.type == 'RGBA']
                g_in[1].default_value = glow_rgba
                nt.links.new(coord.outputs['Generated'], dot.inputs[0])
                nt.links.new(dot.outputs['Value'], clamp_dot.inputs[0])
                nt.links.new(clamp_dot.outputs['Value'], tight.inputs[0])
                nt.links.new(tight.outputs['Value'], tight_s.inputs[0])
                nt.links.new(clamp_dot.outputs['Value'], broad.inputs[0])
                nt.links.new(broad.outputs['Value'], broad_s.inputs[0])
                nt.links.new(tight_s.outputs['Value'], glow_fac.inputs[0])
                nt.links.new(broad_s.outputs['Value'], glow_fac.inputs[1])
                nt.links.new(glow_fac.outputs['Value'], glow_mix.inputs[0])
                nt.links.new(sky_out, g_in[0])
                sky_out = g_out[0]
            except Exception:
                pass
        nt.links.new(sky_out, bg.inputs['Color'])
    elif sky_mode == 'sky_texture' and bg:
        try:
            tex = nt.nodes.new('ShaderNodeTexSky')
            for candidate in ('NISHITA', 'HOSEK_WILKIE', 'PREETHAM'):
                try:
                    tex.sky_type = candidate
                    break
                except (TypeError, ValueError):
                    continue
            if hasattr(tex, 'sun_disc'):
                tex.sun_disc = False
            if sky.get('sun_elevation_deg') is not None and hasattr(tex, 'sun_elevation'):
                tex.sun_elevation = math.radians(float(sky['sun_elevation_deg']))
            if sky.get('sun_rotation_deg') is not None and hasattr(tex, 'sun_rotation'):
                tex.sun_rotation = math.radians(float(sky['sun_rotation_deg']))
            if hasattr(tex, 'turbidity'):
                tex.turbidity = float(sky.get('turbidity', 2.2))
            if hasattr(tex, 'air_density'):
                tex.air_density = 1.15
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


def _scene_logical_bounds(data):
    """Compute logical XZ footprint and lowest elevation across all declared instances."""
    xs, ys, zs = [], [], []
    for inst in data.get('instances') or []:
        bounds = inst.get('bounds') or []
        if bounds:
            for vol in bounds:
                if vol.get('kind') == 'void':
                    continue
                bx, by, bz = vol.get('base', [0.0, 0.0, 0.0])
                sx, sy, sz = vol.get('size', [1.0, 1.0, 1.0])
                half = 0.5 * math.hypot(sx, sz)
                xs.extend((bx - half, bx + half))
                ys.extend((by, by + sy))
                zs.extend((bz - half, bz + half))
        else:
            bx, by, bz = inst.get('base', [0.0, 0.0, 0.0])
            sx, sy, sz = inst.get('size', [1.0, 1.0, 1.0])
            half = 0.5 * math.hypot(sx, sz)
            xs.extend((bx - half, bx + half))
            ys.extend((by, by + sy))
            zs.extend((bz - half, bz + half))
    if not xs:
        return None
    return min(xs), max(xs), min(ys), max(ys), min(zs), max(zs)


def _build_outdoor_horizon(scene, data):
    """Add scene-agnostic distant horizon continuation and atmospheric fade for exterior scenes only.

    Strictly skipped for interiors (`ir.interior == True`). All generated meshes carry
    `coworld_backdrop = True` so BVH collision/envelope validators and instance masks ignore them,
    and horizon ridges disable shadow casting so low grazing sunlight is never obstructed.
    """
    ir_meta = data.get('ir') or {}
    if ir_meta.get('interior', False) or (data.get('lookdev') or {}).get('interior'):
        return
    bounds = _scene_logical_bounds(data)
    if bounds is None:
        return
    min_x, max_x, min_y, _max_y, min_z, max_z = bounds
    cx = 0.5 * (min_x + max_x)
    cz = 0.5 * (min_z + max_z)
    span_x = max(max_x - min_x, 8.0)
    span_z = max(max_z - min_z, 8.0)
    span = max(span_x, span_z, 16.0)
    half_r = 0.5 * math.hypot(span_x, span_z)

    lookdev = data.get('lookdev') or {}
    sky = lookdev.get('sky') or {}
    atmo = lookdev.get('atmosphere') or {}
    horiz_rgba = sky.get('horizon_rgba') or sky.get('color_rgba') or data.get('background', [0.78, 0.84, 0.92, 1.0])
    haze_rgb = list(atmo.get('color_rgb') or horiz_rgba[:3])
    haze_strength = float(atmo.get('horizon_haze', 0.45))

    col = bpy.data.collections.new('CoWorld_HorizonBackdrop')
    scene.collection.children.link(col)

    # 1. Extended exterior ground plane placed slightly below scene min_y so foreground never z-fights
    #    and camera sightlines never drop into blank sky below/beyond the scene boundary.
    outer_r = max(240.0, span * 9.0)
    ground_y = min_y - 0.08
    # Include the furthest visible backdrop in both authored and inspection cameras.
    scene['coworld_horizon_radius'] = outer_r
    scene['coworld_horizon_center'] = tuple(AXIS @ Vector((cx, ground_y, cz)))
    rings = 96
    g_verts = []
    g_faces = []
    # Inner ring (under/around scene) -> near-surround -> midground -> far outer horizon ring
    radii = (
        max(half_r * 0.50, 4.0),
        max(half_r * 0.96, span * 0.55),
        max(half_r * 1.45, span * 0.95),
        max(half_r * 2.50, span * 2.15),
        outer_r,
    )
    # Center vertex under scene
    g_verts.append(AXIS @ Vector((cx, ground_y - 0.04, cz)))
    for ri, rad in enumerate(radii):
        # Gentle organic terrain continuation outside the authored footprint to eliminate
        # flat tabletop/diorama edges while never intruding into the authored scene.
        y_off = 0.0 if ri < 2 else (0.12 if ri == 2 else (0.35 if ri == 3 else max(1.6, span * 0.035)))
        for si in range(rings):
            ang = 2.0 * math.pi * si / rings
            px = cx + rad * math.cos(ang)
            pz = cz + rad * math.sin(ang)
            rise = 0.0
            if ri == 2:
                rise = 0.008 * rad * (0.5 + 0.5 * math.sin(6 * ang + 0.4) * math.cos(3 * ang))
            elif ri >= 3:
                rise = 0.014 * rad * (1.0 + 0.55 * math.sin(5 * ang + ri) + 0.38 * math.cos(9 * ang))
            g_verts.append(AXIS @ Vector((px, ground_y + y_off + rise, pz)))
    for si in range(rings):
        nxt = (si + 1) % rings
        g_faces.append((0, 1 + si, 1 + nxt))
    for ri in range(len(radii) - 1):
        b0 = 1 + ri * rings
        b1 = 1 + (ri + 1) * rings
        for si in range(rings):
            nxt = (si + 1) % rings
            g_faces.append((b0 + si, b1 + si, b1 + nxt, b0 + nxt))

    g_mesh = bpy.data.meshes.new('CoWorld_HorizonGroundMesh')
    g_mesh.from_pydata([tuple(v) for v in g_verts], [], g_faces)
    g_mesh.update()
    g_obj = bpy.data.objects.new('CoWorld_HorizonGround', g_mesh)
    g_obj['coworld_backdrop'] = True
    g_obj.visible_shadow = False
    col.objects.link(g_obj)

    g_mat = bpy.data.materials.new('CoWorld_HorizonGroundMat')
    g_mat.use_nodes = True
    gnt = g_mat.node_tree
    bsdf = gnt.nodes.get('Principled BSDF')
    if bsdf:
        # Distance-faded matte ground transitioning smoothly into the atmospheric horizon tone.
        geom = gnt.nodes.new('ShaderNodeNewGeometry')
        vmath = gnt.nodes.new('ShaderNodeVectorMath')
        vmath.operation = 'DISTANCE'
        vmath.inputs[1].default_value = tuple(AXIS @ Vector((cx, ground_y, cz)))
        mapr = gnt.nodes.new('ShaderNodeMapRange')
        mapr.clamp = True
        mapr.inputs['From Min'].default_value = max(half_r * 0.9, 6.0)
        mapr.inputs['From Max'].default_value = max(outer_r * 0.55, span * 3.5)
        mapr.inputs['To Min'].default_value = 0.0
        mapr.inputs['To Max'].default_value = min(0.95, max(0.55, haze_strength + 0.35))
        noise = gnt.nodes.new('ShaderNodeTexNoise')
        noise.inputs['Scale'].default_value = 0.06
        noise.inputs['Detail'].default_value = 6.0
        fine_noise = gnt.nodes.new('ShaderNodeTexNoise')
        fine_noise.inputs['Scale'].default_value = 0.35
        fine_noise.inputs['Detail'].default_value = 5.0
        def _rgba_sockets(mix_node):
            color_in = [s for s in mix_node.inputs if s.type == 'RGBA']
            color_out = [s for s in mix_node.outputs if s.type == 'RGBA']
            return mix_node.inputs[0], color_in[0], color_in[1], color_out[0]

        # Harmonize surrounding landscape tones gently with scene horizon/haze warmth
        # instead of a stark flat gray disc that accentuates rectangular scene borders.
        near_mix = gnt.nodes.new('ShaderNodeMix')
        near_mix.data_type = 'RGBA'
        n_fac, n_a, n_b, n_out = _rgba_sockets(near_mix)
        n_a.default_value = (
            0.16 + 0.10 * haze_rgb[0],
            0.18 + 0.09 * haze_rgb[1],
            0.14 + 0.07 * haze_rgb[2],
            1.0,
        )
        n_b.default_value = (
            0.25 + 0.12 * haze_rgb[0],
            0.24 + 0.10 * haze_rgb[1],
            0.20 + 0.08 * haze_rgb[2],
            1.0,
        )
        far_mix = gnt.nodes.new('ShaderNodeMix')
        far_mix.data_type = 'RGBA'
        f_fac, f_a, f_b, f_out = _rgba_sockets(far_mix)
        f_b.default_value = (
            haze_rgb[0] * 0.72,
            haze_rgb[1] * 0.72,
            haze_rgb[2] * 0.72,
            1.0,
        )
        gnt.links.new(geom.outputs['Position'], vmath.inputs[0])
        gnt.links.new(vmath.outputs['Value'], mapr.inputs['Value'])
        gnt.links.new(geom.outputs['Position'], noise.inputs['Vector'])
        gnt.links.new(geom.outputs['Position'], fine_noise.inputs['Vector'])
        gnt.links.new(noise.outputs['Fac'], n_fac)
        gnt.links.new(mapr.outputs['Result'], f_fac)
        gnt.links.new(n_out, f_a)
        gnt.links.new(f_out, bsdf.inputs['Base Color'])
        if 'Normal' in bsdf.inputs:
            gbump = gnt.nodes.new('ShaderNodeBump')
            gbump.inputs['Strength'].default_value = 0.22
            gbump.inputs['Distance'].default_value = 0.08
            gnt.links.new(fine_noise.outputs['Fac'], gbump.inputs['Height'])
            gnt.links.new(gbump.outputs['Normal'], bsdf.inputs['Normal'])
        if 'Roughness' in bsdf.inputs:
            bsdf.inputs['Roughness'].default_value = 0.92
        if 'Specular IOR Level' in bsdf.inputs:
            bsdf.inputs['Specular IOR Level'].default_value = 0.08
    g_obj.data.materials.append(g_mat)

    # 2a. Mid-distance atmospheric horizon silhouette band (breaks up empty aprons between
    #     the authored perimeter and far ridges without intruding into authored footprints).
    mid_r_in = max(half_r * 1.65, span * 1.55)
    mid_r_out = mid_r_in * 1.42
    mid_segs = 144
    m_verts, m_faces = [], []
    base_mid_y = ground_y - 0.15
    for si in range(mid_segs):
        ang = 2.0 * math.pi * si / mid_segs
        ca, sa = math.cos(ang), math.sin(ang)
        depth = 0.88 + 0.10 * math.sin(5 * ang + 0.6) + 0.07 * math.cos(11 * ang)
        inner = mid_r_in * depth
        outer = inner + (mid_r_out - mid_r_in) * (0.85 + 0.20 * math.sin(7 * ang))
        wave = (
            0.45
            + 0.22 * math.sin(4.0 * ang + 0.2)
            + 0.18 * math.cos(9.0 * ang - 0.5)
            + 0.15 * math.sin(17.0 * ang + 1.1)
        )
        crest = 0.5 * (inner + outer)
        crest_y = base_mid_y + max(2.2, crest * (0.025 + 0.042 * wave))
        m_verts.append(AXIS @ Vector((cx + inner * ca, base_mid_y, cz + inner * sa)))
        m_verts.append(AXIS @ Vector((cx + crest * ca, crest_y, cz + crest * sa)))
        m_verts.append(AXIS @ Vector((cx + outer * ca, base_mid_y, cz + outer * sa)))
    for si in range(mid_segs):
        nxt = (si + 1) % mid_segs
        a0, a1, a2 = 3 * si, 3 * si + 1, 3 * si + 2
        b0, b1, b2 = 3 * nxt, 3 * nxt + 1, 3 * nxt + 2
        m_faces.append((a0, a1, b1, b0))
        m_faces.append((a1, a2, b2, b1))

    m_mesh = bpy.data.meshes.new('CoWorld_HorizonMidBandMesh')
    m_mesh.from_pydata([tuple(v) for v in m_verts], [], m_faces)
    m_mesh.update()
    m_obj = bpy.data.objects.new('CoWorld_HorizonMidBand', m_mesh)
    m_obj['coworld_backdrop'] = True
    m_obj.visible_shadow = False
    col.objects.link(m_obj)

    m_mat = bpy.data.materials.new('CoWorld_HorizonMidBandMat')
    m_mat.use_nodes = True
    mnt = m_mat.node_tree
    m_bsdf = mnt.nodes.get('Principled BSDF')
    if m_bsdf:
        m_blend = min(0.75, max(0.42, haze_strength + 0.15))
        m_bsdf.inputs['Base Color'].default_value = (
            (1.0 - m_blend) * 0.19 + m_blend * haze_rgb[0] * 0.68,
            (1.0 - m_blend) * 0.21 + m_blend * haze_rgb[1] * 0.68,
            (1.0 - m_blend) * 0.18 + m_blend * haze_rgb[2] * 0.68,
            1.0,
        )
        if 'Roughness' in m_bsdf.inputs:
            m_bsdf.inputs['Roughness'].default_value = 0.96
        if 'Specular IOR Level' in m_bsdf.inputs:
            m_bsdf.inputs['Specular IOR Level'].default_value = 0.02
    m_obj.data.materials.append(m_mat)

    # 2b. Distant soft atmospheric horizon silhouette rim (shadow-invisible so grazing sun is never blocked).
    ridge_r_in = max(120.0, span * 4.2)
    ridge_r_out = ridge_r_in * 1.45
    segs = 160
    r_verts = []
    r_faces = []
    base_ridge_y = ground_y - 0.2
    for si in range(segs):
        ang = 2.0 * math.pi * si / segs
        ca, sa = math.cos(ang), math.sin(ang)
        # Vary depth independently of elevation. The nearest slopes stay
        # outside the authored footprint even at maximum displacement.
        depth = 0.76 + 0.17 * math.sin(4 * ang) + 0.11 * math.cos(9 * ang + 0.8)
        inner = ridge_r_in * depth
        outer = inner + (ridge_r_out - ridge_r_in) * (0.85 + 0.25 * math.cos(6 * ang))
        h_wave = 0.5 + 0.25 * math.sin(3.0 * ang + 0.4) + 0.15 * math.cos(7.0 * ang - 0.8) + 0.10 * math.sin(11.0 * ang)
        crest = (inner + outer) / 2
        crest_y = base_ridge_y + crest * (0.02 + 0.065 * h_wave + 0.007 * math.sin(23 * ang))
        r_verts.append(AXIS @ Vector((cx + inner * ca, base_ridge_y, cz + inner * sa)))
        r_verts.append(AXIS @ Vector((cx + crest * ca, crest_y, cz + crest * sa)))
        r_verts.append(AXIS @ Vector((cx + outer * ca, base_ridge_y, cz + outer * sa)))
    for si in range(segs):
        nxt = (si + 1) % segs
        a0, a1, a2 = 3 * si, 3 * si + 1, 3 * si + 2
        b0, b1, b2 = 3 * nxt, 3 * nxt + 1, 3 * nxt + 2
        r_faces.append((a0, a1, b1, b0))
        r_faces.append((a1, a2, b2, b1))

    r_mesh = bpy.data.meshes.new('CoWorld_HorizonRidgeMesh')
    r_mesh.from_pydata([tuple(v) for v in r_verts], [], r_faces)
    r_mesh.update()
    r_obj = bpy.data.objects.new('CoWorld_HorizonRidge', r_mesh)
    r_obj['coworld_backdrop'] = True
    r_obj.visible_shadow = False
    col.objects.link(r_obj)

    r_mat = bpy.data.materials.new('CoWorld_HorizonRidgeMat')
    r_mat.use_nodes = True
    rnt = r_mat.node_tree
    r_bsdf = rnt.nodes.get('Principled BSDF')
    if r_bsdf:
        blend = min(0.88, max(0.55, haze_strength + 0.25))
        base_col = (
            (1.0 - blend) * 0.16 + blend * haze_rgb[0] * 0.72,
            (1.0 - blend) * 0.18 + blend * haze_rgb[1] * 0.72,
            (1.0 - blend) * 0.19 + blend * haze_rgb[2] * 0.72,
            1.0,
        )
        r_bsdf.inputs['Base Color'].default_value = base_col
        if 'Roughness' in r_bsdf.inputs:
            r_bsdf.inputs['Roughness'].default_value = 0.98
        if 'Specular IOR Level' in r_bsdf.inputs:
            r_bsdf.inputs['Specular IOR Level'].default_value = 0.0
    r_obj.data.materials.append(r_mat)

    # 3. Zero-overhead physical aerial perspective via ViewLayer Mist Pass + Compositor
    #    (avoids Cycles CPU heterogeneous Volume Scatter ray-marching slowdown while never dimming SUN).
    #    Apply subtle default aerial depth for outdoor scenes even when lookdev leaves atmosphere unset.
    if atmo.get('enabled') is False and 'density' in atmo and float(atmo.get('density', 0.0)) == 0.0:
        atmo_density = 0.0014
    elif atmo.get('enabled'):
        atmo_density = float(atmo.get('density', 0.0022))
    else:
        atmo_density = 0.0016
    if atmo_density > 0.0 and scene.world is not None:
        try:
            # Physical inverse-quadratic falloff gives crisp foregrounds, gentle midground depth
            # separation, and smooth horizon fade (unlike QUADRATIC which is near-zero in midground).
            mist_strength = min(0.45, max(0.16, atmo_density * 95.0 + haze_strength * 0.22))
            scene.world.mist_settings.start = max(half_r * 0.25, 6.0)
            scene.world.mist_settings.depth = max(span * 2.4, 75.0)
            scene.world.mist_settings.falloff = 'INVERSE_QUADRATIC'
            for vl in scene.view_layers:
                if hasattr(vl, 'use_pass_mist'):
                    vl.use_pass_mist = True
            if hasattr(scene, 'compositing_node_group'):
                ng = bpy.data.node_groups.new('CoWorld_AtmoComp', 'CompositorNodeTree')
                scene.compositing_node_group = ng
                ng.interface.new_socket(name='Image', in_out='OUTPUT', socket_type='NodeSocketColor')
                rl = ng.nodes.new('CompositorNodeRLayers')
                mul = ng.nodes.new('ShaderNodeMath')
                mul.operation = 'MULTIPLY'
                mul.use_clamp = True
                mul.inputs[1].default_value = mist_strength
                mix = ng.nodes.new('ShaderNodeMix')
                mix.data_type = 'RGBA'
                m_color_in = [s for s in mix.inputs if s.type == 'RGBA']
                m_color_out = [s for s in mix.outputs if s.type == 'RGBA']
                m_color_in[1].default_value = (haze_rgb[0], haze_rgb[1], haze_rgb[2], 1.0)
                out_n = ng.nodes.new('NodeGroupOutput')
                ng.links.new(rl.outputs['Mist'], mul.inputs[0])
                ng.links.new(mul.outputs['Value'], mix.inputs[0])
                ng.links.new(rl.outputs['Image'], m_color_in[0])
                ng.links.new(m_color_out[0], out_n.inputs['Image'])
                scene.render.use_compositing = True
        except (AttributeError, RuntimeError, TypeError, KeyError, IndexError) as exc:
            scene['coworld_mist_error'] = str(exc)
            print('CoWorld atmosphere setup failed', exc)
            scene.render.use_compositing = False


def _apply_float_cutouts(scene, data, anchors):
    """Carve water/fluid surfaces inside hollow `floats_on` vessels using dynamic anchor-parented Boolean cutters.

    Completely general: driven solely by declared `floats_on` spatial relations. Each cutter is built
    from the submerged/waterline hull band of the floating node, shrunk slightly inward on XZ so the
    outer hull stays watertight against the fluid surface, and parented to the floating node's anchor
    Empty so cutouts follow animated vessels across every frame.
    """
    relations = (data.get('ir') or {}).get('spatial_relations') or []
    float_rels = [r for r in relations if r.get('relation') == 'floats_on']
    if not float_rels:
        return

    by_id = {n['id']: n for n in data.get('instances') or []}
    meshes_by_id = {}
    for obj in scene.objects:
        if obj.type == 'MESH' and not obj.get('coworld_backdrop'):
            cid = obj.get('coworld_id')
            if cid:
                meshes_by_id.setdefault(str(cid), []).append(obj)

    col = bpy.data.collections.get('CoWorld_FloatCutters')
    if col is None:
        col = bpy.data.collections.new('CoWorld_FloatCutters')
        scene.collection.children.link(col)

    axis_inv = AXIS.inverted()
    bpy.context.view_layer.update()

    for rel in float_rels:
        subj_id = rel.get('subject')
        tgt_id = rel.get('target')
        anchor = anchors.get(subj_id)
        subj_meshes = meshes_by_id.get(subj_id) or []
        tgt_meshes = meshes_by_id.get(tgt_id) or []
        if anchor is None or not subj_meshes or not tgt_meshes:
            continue

        # Compute fluid surface elevation in logical +Y-up coordinates.
        tgt_node = by_id.get(tgt_id)
        if tgt_node and tgt_node.get('bounds'):
            surface_y = max(
                float(v['base'][1]) + float(v['size'][1])
                for v in tgt_node['bounds']
                if v.get('kind') != 'void'
            )
        elif tgt_node:
            surface_y = float(tgt_node['base'][1]) + float(tgt_node['size'][1])
        else:
            surface_y = 0.0

        # Collect subject vertices in anchor-local logical (+Y-up) space.
        anchor_inv = anchor.matrix_world.inverted()
        local_pts = []
        world_ys = []
        for mobj in subj_meshes:
            m_to_anchor = anchor_inv @ mobj.matrix_world
            m_to_logical = axis_inv @ mobj.matrix_world
            for v in mobj.data.vertices:
                lp = m_to_anchor @ v.co
                wy = (m_to_logical @ v.co).y
                local_pts.append((lp, wy))
                world_ys.append(wy)
        if len(local_pts) < 4:
            continue

        min_wy = min(world_ys)
        # Only carve when the vessel actually dips below the fluid surface.
        if min_wy >= surface_y - 0.005:
            continue

        # Restrict cutter footprint to the submerged + lower-hull band (ignore high masts/oars/canopies).
        hull_cap_wy = max(surface_y + 0.30, min_wy + 0.55)
        band_pts = [lp for lp, wy in local_pts if wy <= hull_cap_wy]
        if len(band_pts) < 4:
            band_pts = [lp for lp, _ in local_pts]

        xs = [p.x for p in band_pts]
        ys = [p.y for p in band_pts]
        zs = [p.z for p in band_pts]
        cx = 0.5 * (min(xs) + max(xs))
        cz = 0.5 * (min(zs) + max(zs))
        span_x = max(1e-3, max(xs) - min(xs))
        span_z = max(1e-3, max(zs) - min(zs))
        # Shrink slightly inward toward hull centerline so outer hull keeps seamless contact with water.
        inset_x = min(0.06, max(0.015, span_x * 0.05))
        inset_z = min(0.06, max(0.015, span_z * 0.03))
        scale_x = max(0.70, (span_x - 2.0 * inset_x) / span_x)
        scale_z = max(0.75, (span_z - 2.0 * inset_z) / span_z)

        # Anchor-local Y offset corresponding to fluid surface + clearance above & below keel.
        y_shift = surface_y - min_wy
        y_bot = min(ys) - 0.04
        y_top = min(ys) + y_shift + 0.18

        bm = bmesh.new()
        for p in band_pts:
            sx = cx + (p.x - cx) * scale_x
            sz = cz + (p.z - cz) * scale_z
            bm.verts.new(Vector((sx, y_bot, sz)))
            bm.verts.new(Vector((sx, y_top, sz)))
        bm.verts.ensure_lookup_table()
        try:
            res = bmesh.ops.convex_hull(bm, input=bm.verts[:])
            keep = set(res['geom'])
            for f in list(bm.faces):
                if f not in keep:
                    bm.faces.remove(f)
            for e in list(bm.edges):
                if e not in keep:
                    bm.edges.remove(e)
            for v in list(bm.verts):
                if v not in keep:
                    bm.verts.remove(v)
            if len(bm.faces) < 4:
                bm.free()
                continue
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
            cmesh = bpy.data.meshes.new(f'CoWorld_FloatCutter_{subj_id}_Mesh')
            bm.to_mesh(cmesh)
            cmesh.update()
        finally:
            bm.free()

        cobj = bpy.data.objects.new(f'CoWorld_FloatCutter_{subj_id}', cmesh)
        cobj.parent = anchor
        cobj['coworld_backdrop'] = True
        cobj.hide_render = True
        cobj.hide_viewport = True
        col.objects.link(cobj)

        for tobj in tgt_meshes:
            mod = tobj.modifiers.new(f'CoWorld_FloatCut_{subj_id}', 'BOOLEAN')
            mod.operation = 'DIFFERENCE'
            mod.object = cobj
            for solver in ('FLOAT', 'EXACT'):
                try:
                    mod.solver = solver
                    break
                except Exception:
                    continue


def build_scene(scene):
    root = Path(__file__).parent
    sys.path.insert(0, str(root))
    data = json.loads((root / 'world-ir-meta.json').read_text())
    # Blender 5 uses layered actions without action.fcurves.
    bpy.context.preferences.edit.keyframe_new_interpolation_type = 'LINEAR'
    scene.render.engine = 'CYCLES'
    _apply_lookdev(scene, data)
    _build_outdoor_horizon(scene, data)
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
    scene.frame_set(1)
    _apply_float_cutouts(scene, data, anchors)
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
    if 'coworld_horizon_radius' in scene:
        center = Vector(scene['coworld_horizon_center'])
        for obj in scene.objects:
            if obj.type != 'CAMERA':
                continue
            points = data['cameras'][obj['track']]['points'] if 'track' in obj else [data['default_view']['position']]
            reach = max((AXIS @ Vector(pt) - center).length for pt in points)
            obj.data.clip_end = max(obj.data.clip_end, reach + 1.1 * scene['coworld_horizon_radius'])
    scene.frame_end = max(data['frames'])
    scene.frame_set(1)


if __name__ == '__main__':
    bpy.ops.wm.read_factory_settings(use_empty=True)
    build_scene(bpy.context.scene)
