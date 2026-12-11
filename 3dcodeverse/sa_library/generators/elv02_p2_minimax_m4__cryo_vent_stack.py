"""src/assets/cryo_vent_stack.py - Asset `CryoVentStack` (L1, observed).

Cryogenic exhaust vent stack, 1.2 x 1.2 x 2.2 m, built at the origin with the
plinth base on z = 0 and its front (ladder) face on -Y.  All solid parts are
procedural bmesh geometry merged into ONE multi-material mesh object
`CryoVentStack`; the vapor plume is the child mesh object
`CryoVentStack_Plume` (finite scatter-only volume, origin on the cap so zones
can scale / drift it without detaching it from the stack).
"""
import math

import bmesh
import bpy
from mathutils import Matrix, Vector

PLINTH = (1.2, 1.2, 0.25)
RISER_R, RISER_Z0, RISER_Z1, RISER_SEG = 0.25, 0.25, 2.00, 20
COLLAR_Z, COLLAR_R = (0.6, 1.2, 1.8), 0.31
BAND_Z, BAND_R, BAND_H = (0.8, 1.4, 1.95), 0.27, 0.22
CAP_Z0, CAP_Z1, CAP_R0, CAP_R1 = 2.00, 2.20, 0.25, 0.42
PLUME_Z = 2.15
PLUME_R = (0.25, 0.32, 0.40, 0.48, 0.55, 0.62, 0.68, 0.72, 0.75)
MATS = ("Concrete", "SteelPaint", "SteelDark", "CryoWhite", "HazardStripe")
_BOX_CACHE = {}


# --------------------------------------------------------------------------
# low level geometry emitters
# --------------------------------------------------------------------------
def _box_geo(sx, sy, sz, bev):
    key = (round(sx, 4), round(sy, 4), round(sz, 4), round(bev, 4))
    geo = _BOX_CACHE.get(key)
    if geo is None:
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0)
        for v in bm.verts:
            v.co = Vector((v.co.x * sx, v.co.y * sy, v.co.z * sz))
        if bev > 0.0:
            bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bev, segments=1,
                            affect='EDGES', profile=0.5)
        bm.verts.index_update()
        geo = ([v.co.copy() for v in bm.verts],
               [[v.index for v in f.verts] for f in bm.faces])
        bm.free()
        _BOX_CACHE[key] = geo
    return geo


def add_box(dst, center, size, rot=None, bev=0.006):
    """Chamfered box placed at `center` with an optional rotation matrix."""
    cos, faces = _box_geo(size[0], size[1], size[2], bev)
    m = Matrix.Translation(Vector(center))
    if rot is not None:
        m = m @ rot.to_4x4()
    vs = [dst.verts.new(m @ c) for c in cos]
    for f in faces:
        dst.faces.new([vs[i] for i in f])


def add_beam(dst, p0, p1, w, h, bev=0.004):
    p0, p1 = Vector(p0), Vector(p1)
    d = p1 - p0
    add_box(dst, (p0 + p1) * 0.5, (w, h, d.length), d.to_track_quat('Z', 'Y').to_matrix(), bev)


def add_rod(dst, p0, p1, r, sides=10, smooth=True, r2=None):
    """Cylinder (optionally tapered) between two points."""
    p0, p1 = Vector(p0), Vector(p1)
    d = p1 - p0
    m = Matrix.Translation((p0 + p1) * 0.5) @ d.to_track_quat('Z', 'Y').to_matrix().to_4x4()
    res = bmesh.ops.create_cone(dst, cap_ends=True, cap_tris=False, segments=sides,
                                radius1=r, radius2=r if r2 is None else r2,
                                depth=d.length, matrix=m)
    if smooth:
        for f in {f for v in res["verts"] for f in v.link_faces}:
            f.smooth = True


def add_lathe(dst, profile, seg=RISER_SEG, smooth=True, cap_top=False, cap_bottom=False):
    """Revolve a (radius, z) profile around Z; open ends unless capped."""
    rings = []
    for r, z in profile:
        rings.append([dst.verts.new((r * math.cos(k * math.tau / seg), r * math.sin(k * math.tau / seg), z))
                      for k in range(seg)])
    for i in range(len(rings) - 1):
        for k in range(seg):
            k2 = (k + 1) % seg
            face = dst.faces.new((rings[i][k], rings[i][k2], rings[i + 1][k2], rings[i + 1][k]))
            face.smooth = smooth
    if cap_bottom:
        dst.faces.new(list(reversed(rings[0])))
    if cap_top:
        dst.faces.new(rings[-1])


def add_tube(dst, pts, r, sides=8, up=(0.0, 0.0, 1.0)):
    """Swept tube along a polyline; `up` seeds the parallel-transported frame."""
    pts = [Vector(p) for p in pts]
    n = len(pts)
    tans = [(pts[min(i + 1, n - 1)] - pts[max(i - 1, 0)]).normalized() for i in range(n)]
    nrm = Vector(up) - tans[0] * tans[0].dot(Vector(up))
    if nrm.length < 1e-4:
        nrm = Vector((1.0, 0.0, 0.0))
    nrm.normalize()
    rings = []
    for i in range(n):
        t = tans[i]
        nrm = (nrm - t * nrm.dot(t)).normalized()
        bi = t.cross(nrm)
        rings.append([dst.verts.new(pts[i] + (nrm * math.cos(a) + bi * math.sin(a)) * r)
                      for a in (k * math.tau / sides for k in range(sides))])
    for i in range(n - 1):
        for k in range(sides):
            k2 = (k + 1) % sides
            face = dst.faces.new((rings[i][k], rings[i][k2], rings[i + 1][k2], rings[i + 1][k]))
            face.smooth = True
    dst.faces.new(list(reversed(rings[0])))
    dst.faces.new(rings[-1])


# --------------------------------------------------------------------------
# procedural PBR materials (no image textures, shared names reused if present)
# --------------------------------------------------------------------------
def _principled(name):
    m = bpy.data.materials.new(name)
    N, L = m.node_tree.nodes, m.node_tree.links
    bsdf = next((n for n in N if n.type == 'BSDF_PRINCIPLED'), None)
    if bsdf is None:
        N.clear()
        bsdf = N.new('ShaderNodeBsdfPrincipled')
        out = N.new('ShaderNodeOutputMaterial')
        L.new(bsdf.outputs['BSDF'], out.inputs['Surface'])
    return m, N, L, bsdf


def _pbr(name, base, metallic, rough, bump=0.25, scale=6.0, frost=0.0):
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    m, N, L, bsdf = _principled(name)
    m.diffuse_color = (base[0], base[1], base[2], 1.0)
    bsdf.inputs['Metallic'].default_value = metallic
    tc = N.new('ShaderNodeTexCoord')
    nz = N.new('ShaderNodeTexNoise')
    nz.inputs['Scale'].default_value = scale
    nz.inputs['Detail'].default_value = 7.0
    L.new(tc.outputs['Object'], nz.inputs['Vector'])
    ramp = N.new('ShaderNodeValToRGB')
    ramp.color_ramp.elements[0].position = 0.30
    ramp.color_ramp.elements[0].color = (0.72, 0.72, 0.72, 1.0)
    ramp.color_ramp.elements[1].position = 0.74
    ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    L.new(nz.outputs[0], ramp.inputs[0])
    mix = N.new('ShaderNodeMix')
    mix.data_type = 'RGBA'
    mix.blend_type = 'MULTIPLY'
    mix.inputs[0].default_value = 0.80
    mix.inputs[6].default_value = (base[0], base[1], base[2], 1.0)
    L.new(ramp.outputs[0], mix.inputs[7])
    col = mix.outputs[2]
    if frost > 0.0:                       # rime frost creeping up from the base
        sep = N.new('ShaderNodeSeparateXYZ')
        L.new(tc.outputs['Object'], sep.inputs[0])
        fr = N.new('ShaderNodeMapRange')
        fr.inputs['From Min'].default_value = 0.0
        fr.inputs['From Max'].default_value = 2.2
        fr.inputs['To Min'].default_value = frost
        fr.inputs['To Max'].default_value = 0.0
        L.new(sep.outputs[2], fr.inputs['Value'])
        fm = N.new('ShaderNodeMix')
        fm.data_type = 'RGBA'
        L.new(fr.outputs['Result'], fm.inputs[0])
        L.new(col, fm.inputs[6])
        fm.inputs[7].default_value = (0.86, 0.89, 0.92, 1.0)
        col = fm.outputs[2]
    L.new(col, bsdf.inputs['Base Color'])
    rr = N.new('ShaderNodeMapRange')
    rr.inputs['To Min'].default_value = max(0.05, rough - 0.10)
    rr.inputs['To Max'].default_value = min(1.0, rough + 0.10)
    L.new(nz.outputs[0], rr.inputs['Value'])
    L.new(rr.outputs['Result'], bsdf.inputs['Roughness'])
    bmp = N.new('ShaderNodeBump')
    bmp.inputs['Strength'].default_value = bump
    bmp.inputs['Distance'].default_value = 0.015
    L.new(nz.outputs[0], bmp.inputs['Height'])
    L.new(bmp.outputs['Normal'], bsdf.inputs['Normal'])
    return m


def _hazard(name):
    """45 deg yellow/black bands in object space with scuffed wear."""
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    m, N, L, bsdf = _principled(name)
    tc = N.new('ShaderNodeTexCoord')
    sep = N.new('ShaderNodeSeparateXYZ')
    L.new(tc.outputs['Object'], sep.inputs[0])
    add = N.new('ShaderNodeMath')
    add.operation = 'ADD'
    L.new(sep.outputs[0], add.inputs[0])
    L.new(sep.outputs[1], add.inputs[1])
    div = N.new('ShaderNodeMath')
    div.operation = 'DIVIDE'
    div.inputs[1].default_value = 0.14
    L.new(add.outputs[0], div.inputs[0])
    fr = N.new('ShaderNodeMath')
    fr.operation = 'FRACT'
    L.new(div.outputs[0], fr.inputs[0])
    gt = N.new('ShaderNodeMath')
    gt.operation = 'GREATER_THAN'
    gt.inputs[1].default_value = 0.5
    L.new(fr.outputs[0], gt.inputs[0])
    nz = N.new('ShaderNodeTexNoise')
    nz.inputs['Scale'].default_value = 9.0
    L.new(tc.outputs['Object'], nz.inputs['Vector'])
    wear = N.new('ShaderNodeMapRange')
    wear.inputs['From Min'].default_value = 0.45
    wear.inputs['From Max'].default_value = 0.80
    wear.inputs['To Min'].default_value = 0.55
    wear.inputs['To Max'].default_value = 1.0
    L.new(nz.outputs[0], wear.inputs['Value'])
    mix = N.new('ShaderNodeMix')
    mix.data_type = 'RGBA'
    L.new(gt.outputs[0], mix.inputs[0])
    mix.inputs[6].default_value = (0.035, 0.035, 0.04, 1.0)
    mix.inputs[7].default_value = (0.80, 0.58, 0.05, 1.0)
    mul = N.new('ShaderNodeMix')
    mul.data_type = 'RGBA'
    mul.blend_type = 'MULTIPLY'
    mul.inputs[0].default_value = 1.0
    L.new(mix.outputs[2], mul.inputs[6])
    L.new(wear.outputs['Result'], mul.inputs[7])
    L.new(mul.outputs[2], bsdf.inputs['Base Color'])
    bsdf.inputs['Metallic'].default_value = 0.2
    bsdf.inputs['Roughness'].default_value = 0.55
    return m


def _plume_volume(name):
    """Scatter-only vapor: density 0.9 broken up by a 0.4..1.4 noise multiplier."""
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    m = bpy.data.materials.new(name)
    N, L = m.node_tree.nodes, m.node_tree.links
    N.clear()
    out = N.new('ShaderNodeOutputMaterial')
    vol = N.new('ShaderNodeVolumePrincipled')
    vol.inputs['Color'].default_value = (0.93, 0.95, 0.97, 1.0)
    vol.inputs['Anisotropy'].default_value = 0.3
    vol.inputs['Emission Strength'].default_value = 0.0
    tc = N.new('ShaderNodeTexCoord')
    nz = N.new('ShaderNodeTexNoise')
    nz.inputs['Scale'].default_value = 1.6
    nz.inputs['Detail'].default_value = 5.0
    nz.inputs['Roughness'].default_value = 0.6
    L.new(tc.outputs['Object'], nz.inputs['Vector'])
    mr = N.new('ShaderNodeMapRange')
    mr.inputs['From Min'].default_value = 0.28
    mr.inputs['From Max'].default_value = 0.72
    mr.inputs['To Min'].default_value = 0.4
    mr.inputs['To Max'].default_value = 1.4
    L.new(nz.outputs[0], mr.inputs['Value'])
    mu = N.new('ShaderNodeMath')
    mu.operation = 'MULTIPLY'
    mu.inputs[1].default_value = 0.9
    L.new(mr.outputs['Result'], mu.inputs[0])
    L.new(mu.outputs[0], vol.inputs['Density'])
    L.new(vol.outputs[0], out.inputs['Volume'])
    return m


def _materials():
    return {
        "Concrete": _pbr("Concrete", (0.40, 0.41, 0.42), 0.0, 0.85, bump=0.35, scale=7.0),
        "SteelPaint": _pbr("SteelPaint", (0.55, 0.57, 0.60), 0.5, 0.5, bump=0.15, scale=5.0, frost=0.45),
        "SteelDark": _pbr("SteelDark", (0.13, 0.14, 0.15), 0.8, 0.45, bump=0.3, scale=9.0),
        "CryoWhite": _pbr("CryoWhite", (0.88, 0.90, 0.93), 0.0, 0.35, bump=0.22, scale=14.0),
        "HazardStripe": _hazard("HazardStripe"),
    }


# --------------------------------------------------------------------------
# structure
# --------------------------------------------------------------------------
def _plinth(C, S, H, D):
    """Chamfered concrete block, steel base plate, flange, anchor bolts, kerb stripe."""
    add_box(C, (0.0, 0.0, PLINTH[2] * 0.5), PLINTH, bev=0.03)
    add_box(S, (0.0, 0.0, 0.256), (0.86, 0.86, 0.012), bev=0.004)               # base wear plate
    for s in (-1.0, 1.0):                                                       # hazard kerb bands
        add_box(H, (0.0, s * 0.602, 0.19), (1.224, 0.02, 0.07), bev=0.003)
        add_box(H, (s * 0.602, 0.0, 0.19), (0.02, 1.204, 0.07), bev=0.003)
    add_lathe(S, [(0.36, 0.262), (0.36, 0.285), (0.33, 0.30), (0.27, 0.30)], cap_top=True)
    for k in range(8):                                                          # anchor bolts + nuts
        a = (k + 0.5) * math.tau / 8.0
        x, y = 0.315 * math.cos(a), 0.315 * math.sin(a)
        add_rod(D, (x, y, 0.296), (x, y, 0.326), 0.022, sides=6, smooth=False)
        add_rod(D, (x, y, 0.326), (x, y, 0.346), 0.011, sides=6, smooth=False)
    for sx in (-1.0, 1.0):                                                      # lifting eyes
        add_box(D, (sx * 0.50, 0.50, 0.268), (0.10, 0.035, 0.036), bev=0.006)
        add_box(D, (sx * 0.50, -0.50, 0.268), (0.10, 0.035, 0.036), bev=0.006)


def _riser(S, W, D):
    """20-segment riser, flanged collars with bolt circles, frost insulation bands."""
    add_lathe(S, [(RISER_R, RISER_Z0), (RISER_R, RISER_Z1)], cap_top=True)
    add_lathe(W, [(0.262, 0.30), (0.262, 0.50), (0.25, 0.52)], cap_bottom=True)   # base sleeve
    for z in COLLAR_Z:                                                          # flanged collars
        add_lathe(S, [(0.25, z - 0.05), (COLLAR_R, z - 0.045), (COLLAR_R, z - 0.025), (0.295, z - 0.025),
                      (0.295, z + 0.025), (COLLAR_R, z + 0.025), (COLLAR_R, z + 0.045), (0.25, z + 0.05)])
        for k in range(10):
            a = (k + 0.5) * math.tau / 10.0
            x, y = 0.280 * math.cos(a), 0.280 * math.sin(a)
            add_rod(D, (x, y, z - 0.058), (x, y, z + 0.058), 0.012, sides=6, smooth=False)
    for z in BAND_Z:                                                            # frost bands
        h = BAND_H * 0.5
        add_lathe(W, [(0.25, z - h - 0.01), (BAND_R, z - h), (BAND_R, z + h), (0.25, z + h + 0.01)])
        for dz in (-h + 0.03, h - 0.03):                                        # band straps
            add_lathe(S, [(BAND_R + 0.004, z + dz - 0.012), (BAND_R + 0.004, z + dz + 0.012)])
        add_box(S, (0.0, -BAND_R - 0.008, z), (0.07, 0.022, 0.05), bev=0.004)  # strap buckle
    add_lathe(D, [(0.25, 1.60), (0.258, 1.61), (0.258, 1.66), (0.25, 1.67)])    # weld seam ring
    add_box(S, (0.0, 0.262, 1.02), (0.20, 0.05, 0.24), bev=0.008)              # rear nameplate box
    add_box(D, (0.0, 0.290, 1.02), (0.14, 0.012, 0.16), bev=0.003)
    add_box(D, (-0.262, 0.0, 0.42), (0.05, 0.16, 0.20), bev=0.008)              # side junction box
    add_tube(D, [(-0.275, 0.05, 0.34), (-0.285, 0.10, 0.275), (-0.30, 0.22, 0.268)], 0.014, sides=6)


def _cap(S, D):
    """Flared louvered head: cone, 8 louver slats, top ring, struts, hub."""
    add_lathe(S, [(CAP_R0 + 0.02, CAP_Z0), (CAP_R1, CAP_Z1)])                   # flared cone
    add_lathe(S, [(CAP_R1 + 0.022, CAP_Z1 - 0.035), (CAP_R1 + 0.022, CAP_Z1 + 0.012),
                  (CAP_R1 - 0.03, CAP_Z1 + 0.03), (CAP_R1 - 0.075, CAP_Z1 + 0.03),
                  (CAP_R1 - 0.075, CAP_Z1 - 0.01)])                             # top ring
    add_lathe(D, [(CAP_R1 + 0.006, CAP_Z1 - 0.05), (CAP_R1 + 0.012, CAP_Z1 - 0.035),
                  (CAP_R1 + 0.006, CAP_Z1 - 0.02)])                             # drip edge
    for k in range(8):                                                          # 8 louver slats
        a = k * math.tau / 8.0
        rz = Matrix.Rotation(a, 3, 'Z')
        rot = rz @ Matrix.Rotation(math.radians(38.0), 3, 'X')                  # outer edge up
        add_box(S, rz @ Vector((0.0, 0.285, CAP_Z1 - 0.01)), (0.19, 0.12, 0.014), rot, bev=0.003)
        a2 = a + math.tau / 16.0                                                # rib between slats
        rz2 = Matrix.Rotation(a2, 3, 'Z')
        add_beam(D, rz2 @ Vector((0.0, 0.262, CAP_Z0 + 0.012)),
                 rz2 @ Vector((0.0, CAP_R1 + 0.012, CAP_Z1 - 0.012)), 0.03, 0.03)
        add_rod(D, rz2 @ Vector((0.0, CAP_R1 + 0.018, CAP_Z1 + 0.004)),
                rz2 @ Vector((0.0, CAP_R1 + 0.034, CAP_Z1 + 0.004)), 0.012, sides=6, smooth=False)
    add_rod(D, (0.0, 0.0, CAP_Z1 - 0.04), (0.0, 0.0, CAP_Z1 + 0.02), 0.05, sides=10)   # hub
    for k in range(4):                                                          # hub spokes
        a = k * math.tau / 4.0 + math.tau / 8.0
        add_beam(D, (0.04 * math.cos(a), 0.04 * math.sin(a), CAP_Z1 + 0.005),
                 (0.35 * math.cos(a), 0.35 * math.sin(a), CAP_Z1 + 0.012), 0.022, 0.016)


def _ladder(D):
    """Two rails + 6 rungs on the -Y face with stand-off brackets."""
    y = -0.34
    for s in (-1.0, 1.0):
        add_box(D, (s * 0.16, y, 1.125), (0.035, 0.022, 1.75), bev=0.004)       # rail
        for z in (0.45, 1.0, 1.55):
            add_beam(D, (s * 0.16, y, z), (s * 0.16, -0.245, z), 0.03, 0.012)   # stand-off
            add_box(D, (s * 0.16, -0.252, z), (0.07, 0.012, 0.07), bev=0.003)  # pad
    for i in range(6):                                                          # 6 rungs
        z = 0.42 + i * 0.29
        add_rod(D, (-0.16, y, z), (0.16, y, z), 0.014, sides=8)
        for s in (-1.0, 1.0):
            add_rod(D, (s * 0.145, y, z), (s * 0.175, y, z), 0.021, sides=8)   # rung collars
    add_box(D, (0.0, y, 0.268), (0.40, 0.05, 0.012), bev=0.003)                # rail foot plate


def _pipe(S, D, H):
    """0.09 radius pipe stub toward +X with a valve body and 8-segment wheel."""
    z = 0.46
    add_rod(S, (0.20, 0.0, z), (0.86, 0.0, z), 0.09, sides=14)
    add_rod(S, (0.245, 0.0, z), (0.295, 0.0, z), 0.118, sides=14)               # riser wall flange
    add_rod(S, (0.585, 0.0, z), (0.615, 0.0, z), 0.125, sides=14)               # valve flange pair
    add_rod(S, (0.56, 0.0, z), (0.64, 0.0, z), 0.105, sides=14)                 # valve body
    add_rod(S, (0.60, 0.0, z), (0.60, 0.0, z + 0.26), 0.035, sides=10)          # valve stem
    add_rod(S, (0.60, 0.0, z + 0.20), (0.60, 0.0, z + 0.245), 0.055, sides=10)  # bonnet
    add_rod(S, (0.80, 0.0, z), (0.86, 0.0, z), 0.115, sides=14)                 # end flange
    add_rod(D, (0.86, 0.0, z), (0.875, 0.0, z), 0.095, sides=14, smooth=False)  # blind plate
    for k in range(8):                                                          # flange bolts
        a = k * math.tau / 8.0
        y, zz = 0.103 * math.cos(a), z + 0.103 * math.sin(a)
        add_rod(D, (0.575, y, zz), (0.625, y, zz), 0.010, sides=6, smooth=False)
        add_rod(D, (0.785, y, zz), (0.885, y, zz), 0.010, sides=6, smooth=False)
    add_box(S, (0.38, 0.0, 0.315), (0.12, 0.26, 0.13), bev=0.008)               # pipe saddle
    add_tube(D, [(0.44, -0.105, 0.262), (0.44, -0.105, z), (0.44, -0.075, z + 0.068),
                 (0.44, 0.0, z + 0.098), (0.44, 0.075, z + 0.068), (0.44, 0.105, z),
                 (0.44, 0.105, 0.262)], 0.012, sides=6, up=(1.0, 0.0, 0.0))    # U-bolt strap
    wr, wz = 0.14, z + 0.27                                                     # valve wheel (8 segments)
    ring = [(0.60 + wr * math.cos(k * math.tau / 8.0), wr * math.sin(k * math.tau / 8.0), wz)
            for k in range(9)]
    add_tube(H, ring, 0.013, sides=6)
    for k in range(4):
        a = k * math.tau / 4.0
        add_rod(H, (0.60, 0.0, wz), (0.60 + wr * math.cos(a), wr * math.sin(a), wz), 0.009, sides=6)
    add_rod(D, (0.60, 0.0, wz - 0.015), (0.60, 0.0, wz + 0.02), 0.028, sides=8)
    add_tube(D, [(0.52, 0.085, z - 0.02), (0.50, 0.15, z - 0.07), (0.46, 0.21, 0.268)], 0.016, sides=6)


def _plume_mesh(ctx, name):
    """9 overlapping icospheres along a gently curving path above the cap."""
    rng = ctx.rng(0xC2)
    bm = bmesh.new()
    n = len(PLUME_R)
    for i, r in enumerate(PLUME_R):
        t = i / (n - 1)
        sway = 0.25 * t * math.sin(t * 2.4 + 0.4)
        off = Vector((sway + rng.uniform(-0.07, 0.07) * t,
                      0.16 * t * t + rng.uniform(-0.07, 0.07) * t,
                      3.20 * t - PLUME_Z))                                  # 2.15 -> 5.35 above base
        m = Matrix.Translation(off) @ Matrix.Rotation(rng.uniform(0.0, math.tau), 4, 'Z')
        bmesh.ops.create_icosphere(bm, subdivisions=2, radius=r, matrix=m)
    for f in bm.faces:
        f.smooth = True
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    return me


def _merge(bms, mats, name):
    """Join the per-material bmeshes into one mesh with material slots."""
    out = bmesh.new()
    for idx, key in enumerate(MATS):
        bm = bms[key]
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        tmp = bpy.data.meshes.new("tmp_" + key)
        bm.to_mesh(tmp)
        bm.free()
        n0 = len(out.faces)
        out.from_mesh(tmp)
        bpy.data.meshes.remove(tmp)
        out.faces.ensure_lookup_table()
        for f in out.faces[n0:]:
            f.material_index = idx
    me = bpy.data.meshes.new(name)
    out.to_mesh(me)
    out.free()
    for key in MATS:
        me.materials.append(mats[key])
    me.update()
    return me


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------
def build_cryo_vent_stack(ctx, variant=0):
    """Build the vent stack + plume at the origin (base z = 0, front on -Y)."""
    mats = _materials()
    bms = {k: bmesh.new() for k in MATS}
    _plinth(bms["Concrete"], bms["SteelPaint"], bms["HazardStripe"], bms["SteelDark"])
    _riser(bms["SteelPaint"], bms["CryoWhite"], bms["SteelDark"])
    _cap(bms["SteelPaint"], bms["SteelDark"])
    _ladder(bms["SteelDark"])
    _pipe(bms["SteelPaint"], bms["SteelDark"], bms["HazardStripe"])

    col = bpy.data.collections.new("CryoVentStack")
    solid = bpy.data.objects.new("CryoVentStack", _merge(bms, mats, "CryoVentStack"))
    col.objects.link(solid)
    solid["c3d_lod"] = "L1"
    solid["c3d_provenance"] = "observed"

    plume = bpy.data.objects.new("CryoVentStack_Plume", _plume_mesh(ctx, "CryoVentStack_Plume"))
    plume.data.materials.append(_plume_volume("CryoVentPlume"))
    col.objects.link(plume)
    plume.parent = solid
    plume.location = (0.0, 0.0, PLUME_Z)
    plume.visible_shadow = False
    plume.display_type = 'WIRE'
    plume["c3d_lod"] = "L1"
    plume["c3d_provenance"] = "observed"

    col["variant"] = variant
    assets = getattr(ctx, "assets", None)
    if isinstance(assets, dict):
        assets["cryo_vent_stack"] = col
    return col
