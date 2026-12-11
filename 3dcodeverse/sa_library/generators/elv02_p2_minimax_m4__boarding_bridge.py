"""src/assets/boarding_bridge.py - Asset `BoardingBridge` (L2, observed).

Retractable boarding catwalk, 3.6 x 1.4 x 2.3 m, built at the origin with the
deck top surface on z = 0, the long axis along X and the cabin-facing end at +X.
Everything is procedural bmesh geometry merged into ONE multi-material mesh
object `BoardingBridge`; emissive lamp faces live in the child mesh object
`BoardingBridge_Glow` and the child empty `BoardingBridge_Lamp` marks the
floodlight head position so a zone can parent a 400 W point light there.
Zones instance the collection, seat it at ctx.height_at(x, y) and may rotate it
180 deg about Z for the mirrored side (the collection carries a `mirror` flag).
"""
import math

import bmesh
import bpy
from mathutils import Matrix, Vector

X0, X1 = -1.8, 1.8
DECK_W, DECK_T = 1.4, 0.06
RAIL_Y, RAIL_H = 0.68, 1.10
POSTS = [-1.8 + 0.9 * i for i in range(5)]
MAST = (-1.45, 0.45)
LAMP_POS = (-1.30, 0.45, 1.98)
MATS = ("Grating", "HandrailYellow", "SteelDark", "HazardStripe",
        "SuitDark", "SuitArmor", "VisorGlass", "HoseBlack", "CryoWhite")
GLOW_MATS = ("LampGlow", "WarnRed")
_BOX_CACHE = {}


# --------------------------------------------------------------------------
# low level geometry emitters
# --------------------------------------------------------------------------
def _box_geo(sx, sy, sz, bev, seg):
    key = (round(sx, 4), round(sy, 4), round(sz, 4), round(bev, 4), seg)
    geo = _BOX_CACHE.get(key)
    if geo is None:
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0)
        for v in bm.verts:
            v.co = Vector((v.co.x * sx, v.co.y * sy, v.co.z * sz))
        if bev > 0.0:
            bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bev, segments=seg,
                            affect='EDGES', profile=0.5)
        bm.verts.index_update()
        geo = ([v.co.copy() for v in bm.verts],
               [[v.index for v in f.verts] for f in bm.faces])
        bm.free()
        _BOX_CACHE[key] = geo
    return geo


def add_box(dst, center, size, rot=None, bev=0.008, smooth=False, seg=1):
    """Chamfered box (cached topology) placed at `center`, optional rotation."""
    cos, faces = _box_geo(size[0], size[1], size[2], bev, seg)
    m = Matrix.Translation(Vector(center))
    if rot is not None:
        m = m @ rot.to_4x4()
    vs = [dst.verts.new(m @ c) for c in cos]
    for f in faces:
        face = dst.faces.new([vs[i] for i in f])
        face.smooth = smooth


def add_beam(dst, p0, p1, w, h, bev=0.006):
    """Box beam from p0 to p1; w = horizontal thickness, h = vertical depth."""
    p0, p1 = Vector(p0), Vector(p1)
    d = p1 - p0
    rot = d.to_track_quat('Z', 'Y').to_matrix()
    add_box(dst, (p0 + p1) * 0.5, (w, h, d.length), rot, bev)


def add_rod(dst, p0, p1, r, sides=8, smooth=True, r2=None):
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


def add_sphere(dst, center, r, u=12, v=8, scale=(1.0, 1.0, 1.0)):
    m = Matrix.Translation(Vector(center)) @ Matrix.Diagonal((scale[0], scale[1], scale[2], 1.0))
    res = bmesh.ops.create_uvsphere(dst, u_segments=u, v_segments=v, radius=r, matrix=m)
    for f in {f for vert in res["verts"] for f in vert.link_faces}:
        f.smooth = True


def add_tube(dst, pts, r, sides=8, cap=True):
    """Swept tube along a polyline using parallel-transported frames."""
    pts = [Vector(p) for p in pts]
    n = len(pts)
    tans = [(pts[min(i + 1, n - 1)] - pts[max(i - 1, 0)]).normalized() for i in range(n)]
    up = Vector((0.0, 0.0, 1.0))
    nrm = up - tans[0] * up.dot(tans[0])
    if nrm.length < 1e-4:
        nrm = Vector((0.0, 1.0, 0.0)) - tans[0] * tans[0].y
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
    if cap:
        dst.faces.new(list(reversed(rings[0])))
        dst.faces.new(rings[-1])


def smoothstep(e0, e1, v):
    t = max(0.0, min(1.0, (v - e0) / (e1 - e0)))
    return t * t * (3.0 - 2.0 * t)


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


def _pbr(name, base, metallic, rough, bump=0.25, grating=False, scale=5.0):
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
    ramp.color_ramp.elements[0].color = (0.62, 0.62, 0.62, 1.0)
    ramp.color_ramp.elements[1].position = 0.74
    ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    L.new(nz.outputs[0], ramp.inputs[0])
    mix = N.new('ShaderNodeMix')
    mix.data_type = 'RGBA'
    mix.blend_type = 'MULTIPLY'
    mix.inputs[0].default_value = 0.85
    mix.inputs[6].default_value = (base[0], base[1], base[2], 1.0)
    L.new(ramp.outputs[0], mix.inputs[7])
    L.new(mix.outputs[2], bsdf.inputs['Base Color'])
    rr = N.new('ShaderNodeMapRange')
    rr.inputs['To Min'].default_value = max(0.05, rough - 0.12)
    rr.inputs['To Max'].default_value = min(1.0, rough + 0.12)
    L.new(nz.outputs[0], rr.inputs['Value'])
    L.new(rr.outputs['Result'], bsdf.inputs['Roughness'])
    bmp = N.new('ShaderNodeBump')
    bmp.inputs['Strength'].default_value = bump
    bmp.inputs['Distance'].default_value = 0.02
    if grating:                                   # crossed bearing-bar slot pattern
        waves = []
        for axis in ('X', 'Y'):
            wv = N.new('ShaderNodeTexWave')
            wv.wave_type = 'BANDS'
            wv.bands_direction = axis
            wv.inputs['Scale'].default_value = 34.0
            L.new(tc.outputs['Object'], wv.inputs['Vector'])
            waves.append(wv)
        mx = N.new('ShaderNodeMath')
        mx.operation = 'MAXIMUM'
        L.new(waves[0].outputs[1], mx.inputs[0])
        L.new(waves[1].outputs[1], mx.inputs[1])
        L.new(mx.outputs[0], bmp.inputs['Height'])
    else:
        L.new(nz.outputs[0], bmp.inputs['Height'])
    L.new(bmp.outputs['Normal'], bsdf.inputs['Normal'])
    return m


def _emissive(name, base, color, strength, rough=0.35):
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    m, N, L, bsdf = _principled(name)
    m.diffuse_color = (base[0], base[1], base[2], 1.0)
    bsdf.inputs['Base Color'].default_value = (base[0], base[1], base[2], 1.0)
    bsdf.inputs['Roughness'].default_value = rough
    bsdf.inputs['Emission Color'].default_value = (color[0], color[1], color[2], 1.0)
    bsdf.inputs['Emission Strength'].default_value = strength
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
    div.inputs[1].default_value = 0.16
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
    nz.inputs['Detail'].default_value = 6.0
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
    bsdf.inputs['Metallic'].default_value = 0.25
    bsdf.inputs['Roughness'].default_value = 0.55
    bmp = N.new('ShaderNodeBump')
    bmp.inputs['Strength'].default_value = 0.2
    bmp.inputs['Distance'].default_value = 0.01
    L.new(nz.outputs[0], bmp.inputs['Height'])
    L.new(bmp.outputs['Normal'], bsdf.inputs['Normal'])
    return m


def _materials():
    return {
        "Grating": _pbr("Grating", (0.28, 0.29, 0.30), 0.9, 0.5, bump=0.85, grating=True),
        "HandrailYellow": _pbr("HandrailYellow", (0.78, 0.56, 0.06), 0.2, 0.5, bump=0.18),
        "SteelDark": _pbr("SteelDark", (0.13, 0.14, 0.15), 0.8, 0.45, bump=0.3),
        "HazardStripe": _hazard("HazardStripe"),
        "SuitDark": _pbr("SuitDark", (0.09, 0.10, 0.11), 0.0, 0.7, bump=0.35, scale=22.0),
        "SuitArmor": _pbr("SuitArmor", (0.30, 0.31, 0.33), 0.5, 0.42, bump=0.25, scale=14.0),
        "VisorGlass": _emissive("VisorGlass", (0.02, 0.03, 0.04), (0.25, 0.85, 1.0), 0.2, rough=0.12),
        "HoseBlack": _pbr("HoseBlack", (0.03, 0.03, 0.035), 0.0, 0.6, bump=0.3, scale=18.0),
        "CryoWhite": _pbr("CryoWhite", (0.85, 0.87, 0.90), 0.0, 0.4, bump=0.2, scale=12.0),
        "LampGlow": _emissive("LampGlow", (0.10, 0.08, 0.05), (1.0, 0.78, 0.45), 8.0),
        "WarnRed": _emissive("WarnRed", (0.25, 0.02, 0.02), (1.0, 0.1, 0.05), 4.0),
    }


# --------------------------------------------------------------------------
# structure
# --------------------------------------------------------------------------
def _deck(G, D, H, Y):
    """Grated deck plate, fascia channels, stringers, toe boards, hazard edging."""
    add_box(G, (0.0, 0.0, -DECK_T * 0.5), (3.6, DECK_W, DECK_T), bev=0.004)
    for s in (-1.0, 1.0):
        add_box(D, (0.0, s * 0.70, -0.045), (3.6, 0.025, 0.12), bev=0.004)     # fascia channel
        add_box(Y, (0.0, s * 0.69, 0.05), (3.6, 0.02, 0.10), bev=0.003)        # toe board
        add_box(D, (0.0, s * 0.22, -0.10), (3.5, 0.05, 0.08), bev=0.004)       # stringer
    add_box(H, (1.70, 0.0, 0.006), (0.20, 1.38, 0.012), bev=0.002)            # cabin-end lip plate
    add_box(H, (-0.10, -0.62, 0.006), (3.40, 0.15, 0.012), bev=0.002)          # front (-Y) band
    for i in range(7):                                                          # lip plate bolts
        y = -0.6 + 0.2 * i
        add_rod(D, (1.70, y, 0.010), (1.70, y, 0.018), 0.016, sides=6, smooth=False)
    for i in range(9):                                                          # front band bolts
        x = -1.65 + 0.4 * i
        add_rod(D, (x, -0.62, 0.010), (x, -0.62, 0.018), 0.014, sides=6, smooth=False)
    for s in (-1.0, 1.0):                                                       # docking rollers
        add_box(D, (1.74, s * 0.42, -0.10), (0.14, 0.10, 0.10), bev=0.006)
        add_rod(D, (1.76, s * 0.36, -0.12), (1.76, s * 0.48, -0.12), 0.045, sides=12)
    add_box(D, (1.72, 0.0, 0.07), (0.10, 0.9, 0.012), bev=0.002)               # threshold strip


def _rails(Y):
    """Tubular handrails: 5 posts per side at 0.9 m, top rail 1.10, mid rail 0.55."""
    for s in (-1.0, 1.0):
        y = s * RAIL_Y
        for x in POSTS:
            add_rod(Y, (x, y, 0.0), (x, y, RAIL_H), 0.04, sides=12)
            add_box(Y, (x, y, 0.012), (0.13, 0.13, 0.024), bev=0.004)
            add_sphere(Y, (x, y, RAIL_H), 0.043, 12, 8)
            for dx, dy in ((0.045, 0.045), (-0.045, 0.045), (0.045, -0.045), (-0.045, -0.045)):
                add_rod(Y, (x + dx, y + dy, 0.02), (x + dx, y + dy, 0.034), 0.010, sides=6, smooth=False)
        for z in (RAIL_H, 0.55):
            add_rod(Y, (X0, y, z), (X1, y, z), 0.035, sides=12)
        for a, b in zip(POSTS, POSTS[1:]):                                       # rail splice sleeves
            for z in (RAIL_H, 0.55):
                add_rod(Y, (a + 0.32, y, z), (a + 0.40, y, z), 0.042, sides=12)


def _truss(D):
    """Under-deck support truss: chords at y = +-0.6, z = -0.35, verticals + diagonals."""
    for s in (-1.0, 1.0):
        y = s * 0.6
        add_box(D, (0.0, y, -0.35), (3.6, 0.10, 0.10), bev=0.008)
        for i, x in enumerate(POSTS):
            add_box(D, (x, y, -0.19), (0.07, 0.07, 0.24), bev=0.005)
            add_box(D, (x, s * 0.655, -0.24), (0.22, 0.012, 0.20), bev=0.002)  # node gusset
            if i < len(POSTS) - 1:
                xn = POSTS[i + 1]
                za, zb = (-0.30, -0.10) if i % 2 == 0 else (-0.10, -0.30)
                add_beam(D, (x, y, za), (xn, y, zb), 0.05, 0.05, bev=0.004)
    for x in POSTS:
        add_box(D, (x, 0.0, -0.10), (0.06, 1.2, 0.08), bev=0.004)               # deck cross member
    for x in (X0, X1):
        add_box(D, (x, 0.0, -0.35), (0.10, 1.30, 0.10), bev=0.008)              # end cross beam
    for i in range(4):                                                           # bottom lateral bracing
        xa, xb = POSTS[i], POSTS[i + 1]
        s = 1.0 if i % 2 == 0 else -1.0
        add_rod(D, (xa, -0.6 * s, -0.35), (xb, 0.6 * s, -0.35), 0.02, sides=6)
        add_rod(D, (xa, 0.6 * s, -0.37), (xb, -0.6 * s, -0.37), 0.02, sides=6)


def _portal(D, Y):
    """Tower-side portal frame (1.4 wide x 1.9 tall) with knee braces and tie lugs."""
    x = X0
    for s in (-1.0, 1.0):
        y = s * 0.59
        add_box(D, (x, y, 0.80), (0.10, 0.10, 2.20), bev=0.008)
        add_box(D, (x, y, 0.015), (0.18, 0.16, 0.03), bev=0.004)
        add_beam(D, (x, y, 1.42), (x, s * 0.22, 1.80), 0.05, 0.05, bev=0.004)   # knee brace
        add_box(D, (x, s * 0.30, 1.80), (0.012, 0.20, 0.16), bev=0.002)         # brace gusset
        add_box(D, (x - 0.14, y, 0.95), (0.22, 0.08, 0.10), bev=0.006)          # tie arm to the tower
        add_box(D, (x - 0.25, y, 0.95), (0.02, 0.16, 0.20), bev=0.004)          # tower anchor plate
        for dz in (-0.06, 0.06):
            add_rod(D, (x - 0.25, y, 0.95 + dz), (x - 0.275, y, 0.95 + dz), 0.016, sides=6, smooth=False)
        add_box(D, (x - 0.14, y, 1.65), (0.22, 0.08, 0.10), bev=0.006)          # upper tie arm
        add_box(D, (x - 0.25, y, 1.65), (0.02, 0.16, 0.20), bev=0.004)
    add_box(D, (x, 0.0, 1.85), (0.10, 1.40, 0.10), bev=0.008)                   # header beam
    add_box(Y, (x + 0.055, 0.0, 1.85), (0.012, 0.70, 0.07), bev=0.002)         # header sign plate
    add_box(D, (x, 0.0, 1.90), (0.14, 0.34, 0.02), bev=0.004)                   # cap plate
    add_box(D, (x, 0.0, -0.02), (0.10, 1.16, 0.06), bev=0.005)                  # sill beam
    add_box(D, (x - 0.07, 0.0, -0.04), (0.16, 1.44, 0.09), bev=0.006)           # tower-side landing plate
    for i in range(5):
        add_rod(D, (x - 0.07, -0.56 + 0.28 * i, 0.004), (x - 0.07, -0.56 + 0.28 * i, 0.016),
                0.016, sides=6, smooth=False)


def _mast(D, glow):
    """Floodlight mast at (-1.45, 0.45): pole, cross arm, two aimed lamp heads."""
    mx, my = MAST
    add_rod(D, (mx, my, 0.0), (mx, my, 2.10), 0.05, sides=12)
    add_box(D, (mx, my, 0.012), (0.26, 0.26, 0.024), bev=0.004)
    add_rod(D, (mx, my, 0.02), (mx, my, 0.14), 0.075, sides=12)
    for dx, dy in ((0.09, 0.09), (-0.09, 0.09), (0.09, -0.09), (-0.09, -0.09)):
        add_rod(D, (mx + dx, my + dy, 0.02), (mx + dx, my + dy, 0.045), 0.014, sides=6, smooth=False)
    add_rod(D, (mx, my, 1.92), (mx, my, 2.02), 0.068, sides=12)                 # arm collar
    add_box(D, (mx, my, 2.05), (0.06, 0.50, 0.06), bev=0.005)                   # cross arm
    tilt = Matrix.Rotation(math.radians(35.0), 3, 'Y')                          # +X tilts down
    for s in (-1.0, 1.0):
        c = Vector((mx + 0.10, my + s * 0.15, 2.02))
        add_beam(D, (mx, my + s * 0.15, 2.05), c, 0.03, 0.03, bev=0.003)        # yoke
        add_box(D, c, (0.22, 0.16, 0.14), tilt, bev=0.012)
        add_box(D, c + tilt @ Vector((-0.118, 0.0, 0.0)), (0.02, 0.13, 0.11), tilt, bev=0.004)
        for k in (-1, 0, 1):                                                    # cooling fins
            add_box(D, c + tilt @ Vector((-0.10, 0.0, k * 0.035)), (0.07, 0.17, 0.008), tilt, bev=0.0)
        add_box(glow, c + tilt @ Vector((0.112, 0.0, 0.0)), (0.010, 0.135, 0.115), tilt, bev=0.002)
        add_box(D, c + tilt @ Vector((0.118, 0.0, 0.0)), (0.014, 0.15, 0.006), tilt, bev=0.0)
    add_rod(D, (mx, my, 1.20), (mx, my, 1.26), 0.062, sides=12)                 # cable gland
    add_tube(D, [(mx - 0.055, my, 1.23), (mx - 0.07, my + 0.03, 0.90), (mx - 0.07, my + 0.03, 0.16)],
             0.014, sides=6)


def _hose_path(t):
    """Umbilical centre line: mast base -> outside the +Y rail -> cabin end.

    The bundle leaves the mast-side manifold, drapes through the gap between
    the toe board and the mid rail, sags to z = -0.25 beside the deck and
    re-enters through the same gap near the cabin end (clear of every post).
    """
    x = -1.45 + 3.20 * t
    w = smoothstep(0.0, 0.16, t) * (1.0 - smoothstep(0.80, 1.0, t))
    y = 0.35 + 0.53 * w
    u = smoothstep(0.12, 0.95, t)
    z = (0.30 + 0.15 * t) - 0.64 * math.sin(math.pi * u)
    return Vector((x, y, z))


def _hoses(K, W, D):
    """Three sagging umbilical hoses with clamp collars and end fittings."""
    specs = ((K, 0.060, (0.0, 0.0)), (K, 0.045, (0.10, 0.03)), (W, 0.035, (-0.09, -0.05)))
    n = 24
    for i, (bm, r, off) in enumerate(specs):
        pts = []
        for k in range(n + 1):
            t = k / n
            p = _hose_path(t)
            pts.append(p + Vector((0.0, off[0], off[1])))
        add_tube(bm, pts, r, sides=8)
        add_rod(D, pts[0] - Vector((0.05, 0.0, 0.0)), pts[0] + Vector((0.03, 0.0, 0.0)), r + 0.012, sides=10)
        add_rod(D, pts[-1] - Vector((0.03, 0.0, 0.0)), pts[-1] + Vector((0.05, 0.0, 0.0)), r + 0.012, sides=10)
        add_rod(D, pts[-1] + Vector((0.05, 0.0, 0.0)), pts[-1] + Vector((0.075, 0.0, 0.0)), r + 0.03, sides=10)
    for t in (0.30, 0.50, 0.70):                                                # clamp collars
        c = _hose_path(t)
        tan = (_hose_path(t + 0.01) - _hose_path(t - 0.01)).normalized()
        add_rod(D, c - tan * 0.035, c + tan * 0.035, 0.155, sides=12)
        add_rod(D, c - tan * 0.012, c + tan * 0.012, 0.168, sides=12)
    add_box(D, (-1.45, 0.36, 0.26), (0.20, 0.30, 0.22), bev=0.01)              # mast-side manifold
    add_box(D, (-1.45, 0.42, 0.40), (0.10, 0.12, 0.20), bev=0.008)
    add_box(D, (1.76, 0.30, 0.42), (0.10, 0.34, 0.20), bev=0.012)              # cabin-side coupling box
    add_box(D, (1.76, 0.30, 0.10), (0.06, 0.10, 0.46), bev=0.006)


# --------------------------------------------------------------------------
# personnel figures (metric scale reference: exactly 1.85 m, facing +X)
# --------------------------------------------------------------------------
def _figure(S, A, V, ox, oy, pose):
    def P(x, y, z):
        return Vector((ox + x, oy + y, z))

    for s in (-1.0, 1.0):                                                       # legs
        y = s * 0.105
        add_box(S, P(0.035, y, 0.055), (0.29, 0.115, 0.11), bev=0.025, smooth=True, seg=2)   # boot
        add_box(A, P(0.135, y, 0.070), (0.07, 0.10, 0.06), bev=0.015, smooth=True)           # toe cap
        add_rod(S, P(0.0, y, 0.10), P(0.01, y, 0.52), 0.062, sides=10, r2=0.078)            # shin
        add_box(A, P(0.070, y, 0.36), (0.05, 0.11, 0.24), bev=0.018, smooth=True)           # shin guard
        add_box(A, P(0.075, y, 0.53), (0.06, 0.12, 0.11), bev=0.020, smooth=True)           # knee pad
        add_rod(S, P(0.01, y, 0.52), P(0.0, y * 0.95, 0.96), 0.082, sides=10, r2=0.098)     # thigh
        add_box(A, P(0.085, y, 0.76), (0.05, 0.13, 0.26), bev=0.020, smooth=True)           # thigh plate
    add_box(S, P(0.0, 0.0, 1.00), (0.22, 0.34, 0.20), bev=0.05, smooth=True, seg=2)         # pelvis
    add_box(A, P(0.0, 0.0, 0.93), (0.26, 0.37, 0.07), bev=0.02, smooth=True)               # belt
    add_box(S, P(0.0, 0.0, 1.30), (0.23, 0.38, 0.46), bev=0.06, smooth=True, seg=2)         # torso
    add_box(A, P(0.115, 0.0, 1.33), (0.07, 0.32, 0.30), bev=0.025, smooth=True, seg=2)     # chest plate
    add_box(A, P(0.155, 0.0, 1.25), (0.03, 0.14, 0.08), bev=0.010, smooth=True)            # chest module
    add_box(S, P(-0.205, 0.0, 1.31), (0.18, 0.30, 0.42), bev=0.035, smooth=True, seg=2)    # backpack
    add_box(A, P(-0.300, 0.0, 1.36), (0.03, 0.22, 0.26), bev=0.010, smooth=True)           # pack frame
    add_rod(S, P(-0.22, 0.09, 1.50), P(-0.22, 0.09, 1.68), 0.022, sides=8)                 # pack antenna
    for s in (-1.0, 1.0):
        add_box(A, P(0.0, s * 0.235, 1.50), (0.19, 0.14, 0.10), bev=0.035, smooth=True, seg=2)
        add_rod(A, P(0.0, s * 0.125, 1.70), P(0.0, s * 0.150, 1.70), 0.045, sides=10)      # ear pods
    add_rod(S, P(0.0, 0.0, 1.50), P(0.0, 0.0, 1.62), 0.062, sides=10)                      # neck
    add_sphere(A, P(0.0, 0.0, 1.715), 0.135, 14, 10)                                       # helmet (top = 1.85)
    add_box(V, P(0.105, 0.0, 1.725), (0.09, 0.20, 0.105), bev=0.03, smooth=True, seg=2)    # visor
    add_box(A, P(0.085, 0.0, 1.635), (0.10, 0.16, 0.06), bev=0.02, smooth=True)            # chin guard
    for side, (elbow, hand, device) in pose.items():
        sh = P(0.0, 0.235 * side, 1.455)
        add_rod(S, sh, P(*elbow), 0.058, sides=10, r2=0.050)
        add_rod(S, P(*elbow), P(*hand), 0.050, sides=10, r2=0.042)
        add_box(A, P(elbow[0] + 0.03, elbow[1], elbow[2]), (0.07, 0.09, 0.09), bev=0.02, smooth=True)
        add_box(S, P(*hand), (0.10, 0.09, 0.10), bev=0.03, smooth=True, seg=2)             # glove
        if device:
            add_box(A, P(hand[0] + 0.07, hand[1], hand[2] + 0.03), (0.12, 0.15, 0.03), bev=0.008)


# --------------------------------------------------------------------------
# small props
# --------------------------------------------------------------------------
def _props(D, Y, K, glow):
    """Junction box on the +Y rail, coiled cable, red warning lamp at the cabin end."""
    c = Vector((0.45, 0.60, 0.80))
    add_box(D, c, (0.30, 0.20, 0.40), bev=0.012)
    add_box(D, c + Vector((0.0, -0.103, 0.0)), (0.24, 0.012, 0.32), bev=0.003)            # door panel
    add_box(Y, c + Vector((0.0, -0.112, 0.10)), (0.12, 0.006, 0.05), bev=0.0)             # label plate
    add_rod(D, c + Vector((0.09, -0.112, -0.02)), c + Vector((0.09, -0.128, -0.02)), 0.016, sides=8)
    add_box(D, c + Vector((0.0, 0.03, -0.22)), (0.06, 0.06, 0.05), bev=0.004)             # gland
    add_rod(D, (0.45, 0.63, 0.60), (0.45, 0.63, 0.03), 0.018, sides=8)                    # conduit
    for dz in (-0.12, 0.12):
        add_box(D, c + Vector((0.0, 0.075, dz)), (0.34, 0.05, 0.035), bev=0.004)          # rail clamps
    cx, cy = 0.42, 0.34
    for k in range(3):                                                                    # coiled cable
        r = 0.17 - 0.012 * k
        pts = [Vector((cx + r * math.cos(a), cy + r * math.sin(a), 0.020 + 0.036 * k))
               for a in [i * math.tau / 14 for i in range(15)]]
        add_tube(K, pts, 0.018, sides=6, cap=False)
    add_tube(K, [(cx + 0.15, cy + 0.05, 0.10), (cx + 0.10, cy + 0.20, 0.14),
                 (0.45, 0.55, 0.30), (0.45, 0.62, 0.58)], 0.014, sides=6)
    add_box(Y, (X1, -RAIL_Y, 1.125), (0.09, 0.09, 0.05), bev=0.006)                       # warning lamp base
    add_rod(D, (X1, -RAIL_Y, 1.15), (X1, -RAIL_Y, 1.175), 0.036, sides=10)
    add_sphere(glow, (X1, -RAIL_Y, 1.205), 0.05, 12, 8, scale=(1.0, 1.0, 1.15))
    add_box(Y, (X1, RAIL_Y, 1.125), (0.09, 0.09, 0.05), bev=0.006)                        # end-post cap
    add_box(D, (0.95, 0.60, 0.78), (0.22, 0.14, 0.26), bev=0.010)                         # second box
    add_box(Y, (0.95, 0.527, 0.82), (0.10, 0.006, 0.05), bev=0.0)


# --------------------------------------------------------------------------
# assembly
# --------------------------------------------------------------------------
def _tag(o, lod="L2", prov="observed", emissive=False):
    o["c3d_lod"] = lod
    o["c3d_provenance"] = prov
    if emissive:
        o["c3d_emissive"] = True


def _merge(bms, names, mesh_name):
    """Merge per-material bmeshes into one mesh, preserving material slots."""
    mesh = bpy.data.meshes.new(mesh_name)
    bm = bmesh.new()
    for idx, name in enumerate(names):
        src = bms[name]
        for f in src.faces:
            f.material_index = idx
        tmp = bpy.data.meshes.new("_bb_tmp")
        src.to_mesh(tmp)
        src.free()
        bm.from_mesh(tmp)
        bpy.data.meshes.remove(tmp)
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    return mesh


def build_boarding_bridge(ctx, variant=0):
    """Build the BoardingBridge asset at the origin (deck top z = 0, cabin end +X)."""
    variant = int(variant)
    mats = _materials()
    bms = {k: bmesh.new() for k in MATS + GLOW_MATS}
    G, Y, D = bms["Grating"], bms["HandrailYellow"], bms["SteelDark"]
    H, S, A, V = bms["HazardStripe"], bms["SuitDark"], bms["SuitArmor"], bms["VisorGlass"]
    K, W, glow = bms["HoseBlack"], bms["CryoWhite"], bms["LampGlow"]

    _deck(G, D, H, Y)
    _rails(Y)
    _truss(D)
    _portal(D, Y)
    _mast(D, glow)
    _hoses(K, W, D)
    _props(D, Y, K, bms["WarnRed"])

    if variant % 2 == 0:
        _figure(S, A, V, -1.05, 0.15,
                {1: ((0.08, 0.26, 1.19), (0.26, 0.20, 1.27), True),
                 -1: ((-0.01, -0.27, 1.17), (0.04, -0.26, 0.90), False)})
        _figure(S, A, V, -0.45, -0.20,
                {-1: ((0.05, -0.42, 1.30), (0.09, -0.465, 1.135), False),
                 1: ((-0.01, 0.27, 1.17), (0.04, 0.26, 0.90), False)})
    else:                                   # mirrored-side pose set (same 1.85 m scale)
        _figure(S, A, V, -1.05, 0.15,
                {-1: ((0.08, -0.26, 1.19), (0.26, -0.20, 1.27), True),
                 1: ((-0.01, 0.27, 1.17), (0.04, 0.26, 0.90), False)})
        _figure(S, A, V, -0.45, -0.20,
                {1: ((0.05, 0.42, 1.30), (0.09, 0.465, 1.135), False),
                 -1: ((-0.01, -0.27, 1.17), (0.04, -0.26, 0.90), False)})

    coll = bpy.data.collections.new("BoardingBridge")
    mesh = _merge(bms, MATS, "BoardingBridge")
    for name in MATS:
        mesh.materials.append(mats[name])
    obj = bpy.data.objects.new("BoardingBridge", mesh)
    coll.objects.link(obj)
    _tag(obj)
    obj["c3d_mirror_hint"] = "rotate 180 deg about Z for the opposite side"
    wn = obj.modifiers.new("WeightedNormal", 'WEIGHTED_NORMAL')
    wn.keep_sharp = True
    wn.weight = 50

    gmesh = _merge({k: bms[k] for k in GLOW_MATS}, GLOW_MATS, "BoardingBridge_Glow")
    for name in GLOW_MATS:
        gmesh.materials.append(mats[name])
    gdata = bpy.data.objects.new("BoardingBridge_Glow", gmesh)
    coll.objects.link(gdata)
    gdata.parent = obj
    _tag(gdata, emissive=True)

    lamp = bpy.data.objects.new("BoardingBridge_Lamp", None)
    lamp.empty_display_size = 0.15
    coll.objects.link(lamp)
    lamp.parent = obj
    lamp.location = LAMP_POS
    _tag(lamp, emissive=True)

    coll["mirror"] = bool(getattr(ctx, "mirror", False))
    _tag(coll)
    parent = getattr(ctx, "collection", None)
    if parent is not None:
        try:
            parent.children.link(coll)
        except Exception:
            pass
    assets = getattr(ctx, "assets", None)
    if assets is not None:
        for key in ("BoardingBridge", "boarding_bridge"):
            try:
                assets[key] = coll
            except Exception:
                pass
    return coll


