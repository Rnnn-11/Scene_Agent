"""src/assets/guide_tower.py - Asset `GuideTower` (L2, observed).

Square steel lattice guide tower, 2.2 x 2.2 x 14.0 m, built at the origin with
its base on z = 0 and its front face on -Y.  Everything is procedural bmesh
geometry merged into ONE multi-material mesh object `GuideTower`; the aviation
beacon is a separate child object `GuideTower_Beacon` so zones can keyframe
its emission.  Zones seat it with `ctx.height_at(x, y)`.
"""
import math

import bmesh
import bpy
from mathutils import Matrix, Vector

HALF = 1.02            # column centre offset
TIERS = [1.75 * i for i in range(9)]   # ring-beam levels 0 .. 14.0
BEACON_Z = 14.62
MATS = ("SteelPaintWhite", "SteelDark", "Grating", "HandrailYellow", "BeaconRed")
_BOX_CACHE = {}


# --------------------------------------------------------------------------
# low level geometry emitters (all append into a per-material bmesh)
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


def add_box(dst, center, size, rot=None, bev=0.008):
    """Chamfered box (cached topology) placed at `center`, optional rotation."""
    cos, faces = _box_geo(size[0], size[1], size[2], bev)
    m = Matrix.Translation(Vector(center))
    if rot is not None:
        m = m @ rot.to_4x4()
    vs = [dst.verts.new(m @ c) for c in cos]
    for f in faces:
        dst.faces.new([vs[i] for i in f])


def add_beam(dst, p0, p1, w, h, bev=0.006):
    """Box beam from p0 to p1; w = horizontal thickness, h = vertical depth."""
    p0, p1 = Vector(p0), Vector(p1)
    d = p1 - p0
    rot = d.to_track_quat('Z', 'Y').to_matrix()
    add_box(dst, (p0 + p1) * 0.5, (w, h, d.length), rot, bev)


def add_rod(dst, p0, p1, r, sides=8, smooth=True):
    """Cylinder between two points."""
    p0, p1 = Vector(p0), Vector(p1)
    d = p1 - p0
    m = Matrix.Translation((p0 + p1) * 0.5) @ d.to_track_quat('Z', 'Y').to_matrix().to_4x4()
    res = bmesh.ops.create_cone(dst, cap_ends=True, cap_tris=False, segments=sides,
                                radius1=r, radius2=r, depth=d.length, matrix=m)
    if smooth:
        for f in {f for v in res["verts"] for f in v.link_faces}:
            f.smooth = True


def add_polyline(dst, pts, r, sides=6):
    for a, b in zip(pts, pts[1:]):
        add_rod(dst, a, b, r, sides)


def add_handrail(dst, pts, height=1.10, spacing=0.55, toe=True):
    """3-rail industrial handrail along a deck-level polyline."""
    up = Vector((0.0, 0.0, 1.0))
    for s, (a, b) in enumerate(zip(pts, pts[1:])):
        a, b = Vector(a), Vector(b)
        n = max(1, int(round((b - a).length / spacing)))
        for i in range(n + 1):
            if s > 0 and i == 0:          # corner post already placed
                continue
            p = a.lerp(b, i / n)
            add_box(dst, p + up * (height * 0.5), (0.04, 0.04, height), bev=0.004)
        for zz in (height, height * 0.5):
            add_beam(dst, a + up * zz, b + up * zz, 0.045, 0.045)
        if toe:
            add_beam(dst, a + up * 0.06, b + up * 0.06, 0.012, 0.12, bev=0.0)


# --------------------------------------------------------------------------
# procedural PBR materials (no image textures)
# --------------------------------------------------------------------------
def _material(name, base, metallic, rough, dirt=0.0, bump=0.25, slots=False, emit=None):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    nt = m.node_tree
    N, L = nt.nodes, nt.links
    bsdf = next((n for n in N if n.type == 'BSDF_PRINCIPLED'), None)
    if bsdf is None:
        N.clear()
        bsdf = N.new('ShaderNodeBsdfPrincipled')
        out = N.new('ShaderNodeOutputMaterial')
        L.new(bsdf.outputs['BSDF'], out.inputs['Surface'])
    m.diffuse_color = (base[0], base[1], base[2], 1.0)
    bsdf.inputs['Base Color'].default_value = (base[0], base[1], base[2], 1.0)
    bsdf.inputs['Metallic'].default_value = metallic
    bsdf.inputs['Roughness'].default_value = rough
    if emit is not None:
        bsdf.inputs['Emission Color'].default_value = (emit[0][0], emit[0][1], emit[0][2], 1.0)
        bsdf.inputs['Emission Strength'].default_value = emit[1]
        return m

    tc = N.new('ShaderNodeTexCoord')
    nz = N.new('ShaderNodeTexNoise')
    nz.inputs['Scale'].default_value = 3.5
    nz.inputs['Detail'].default_value = 7.0
    L.new(tc.outputs['Object'], nz.inputs['Vector'])

    ramp = N.new('ShaderNodeValToRGB')
    ramp.color_ramp.elements[0].position = 0.32
    ramp.color_ramp.elements[0].color = (0.55, 0.55, 0.55, 1.0)
    ramp.color_ramp.elements[1].position = 0.72
    ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    L.new(nz.outputs[0], ramp.inputs[0])

    mix = N.new('ShaderNodeMix')
    mix.data_type = 'RGBA'
    mix.blend_type = 'MULTIPLY'
    mix.inputs[0].default_value = 0.8
    mix.inputs[6].default_value = (base[0], base[1], base[2], 1.0)
    L.new(ramp.outputs[0], mix.inputs[7])
    col = mix.outputs[2]

    if dirt > 0.0:                      # grime gradient toward the base
        sep = N.new('ShaderNodeSeparateXYZ')
        L.new(tc.outputs['Object'], sep.inputs[0])
        mr = N.new('ShaderNodeMapRange')
        mr.inputs['From Min'].default_value = 0.0
        mr.inputs['From Max'].default_value = 4.0
        mr.inputs['To Min'].default_value = dirt
        mr.inputs['To Max'].default_value = 0.0
        L.new(sep.outputs['Z'], mr.inputs['Value'])
        mix2 = N.new('ShaderNodeMix')
        mix2.data_type = 'RGBA'
        mix2.inputs[7].default_value = (0.17, 0.16, 0.15, 1.0)
        L.new(mr.outputs['Result'], mix2.inputs[0])
        L.new(col, mix2.inputs[6])
        col = mix2.outputs[2]
    L.new(col, bsdf.inputs['Base Color'])

    rr = N.new('ShaderNodeMapRange')
    rr.inputs['To Min'].default_value = max(0.05, rough - 0.14)
    rr.inputs['To Max'].default_value = min(1.0, rough + 0.14)
    L.new(nz.outputs[0], rr.inputs['Value'])
    L.new(rr.outputs['Result'], bsdf.inputs['Roughness'])

    bmp = N.new('ShaderNodeBump')
    bmp.inputs['Strength'].default_value = bump
    bmp.inputs['Distance'].default_value = 0.02
    if slots:                           # grating slot pattern (two crossed bands)
        waves = []
        for axis in ('X', 'Y'):
            wv = N.new('ShaderNodeTexWave')
            wv.wave_type = 'BANDS'
            wv.bands_direction = axis
            wv.inputs['Scale'].default_value = 26.0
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


def _materials():
    return {
        "SteelPaintWhite": _material("SteelPaintWhite", (0.72, 0.74, 0.76), 0.35, 0.55,
                                     dirt=0.62, bump=0.22),
        "SteelDark": _material("SteelDark", (0.13, 0.14, 0.15), 0.8, 0.45, bump=0.3),
        "Grating": _material("Grating", (0.28, 0.29, 0.30), 0.9, 0.5, bump=0.85, slots=True),
        "HandrailYellow": _material("HandrailYellow", (0.78, 0.56, 0.06), 0.2, 0.5, bump=0.18),
        "BeaconRed": _material("BeaconRed", (0.30, 0.03, 0.02), 0.0, 0.4,
                               emit=((1.0, 0.05, 0.03), 6.0)),
    }


# --------------------------------------------------------------------------
# structural frame: columns, ring beams, gussets + bolts, X-bracing
# --------------------------------------------------------------------------
FACES = (
    (Vector((0.0, -1.0, 0.0)), Vector((1.0, 0.0, 0.0))),   # front (-Y)
    (Vector((0.0, 1.0, 0.0)), Vector((1.0, 0.0, 0.0))),    # back (+Y)
    (Vector((-1.0, 0.0, 0.0)), Vector((0.0, 1.0, 0.0))),   # left (-X)
    (Vector((1.0, 0.0, 0.0)), Vector((0.0, 1.0, 0.0))),    # right (+X, toward shaft)
)


def _fp(face, u, z, off=0.0):
    n, t = face
    return n * (HALF + off) + t * u + Vector((0.0, 0.0, z))


def _frame(W, D):
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            x, y = sx * HALF, sy * HALF
            add_box(W, (x, y, 7.0), (0.16, 0.16, 14.0), bev=0.014)
            add_box(D, (x, y, 0.03), (0.24, 0.24, 0.06), bev=0.006)          # gusset base plate
            add_box(D, (x, y, 0.10), (0.20, 0.20, 0.05), bev=0.005)          # base collar
            for z in (5.25, 10.5):                                            # splice flanges
                add_box(D, (x, y, z + 0.11), (0.22, 0.22, 0.05), bev=0.005)
                add_box(D, (x, y, z - 0.11), (0.22, 0.22, 0.05), bev=0.005)
    for k, z in enumerate(TIERS):
        zb = max(z, 0.05)                                                   # sill beam sits on z=0
        for face in FACES:
            add_beam(W, _fp(face, -HALF, zb), _fp(face, HALF, zb), 0.10, 0.10)
            for u in (-HALF, HALF):                                           # node gussets
                c = _fp(face, u * 0.9, max(z, 0.15), 0.09)
                size = (0.30, 0.02, 0.30) if abs(face[0].y) > 0.5 else (0.02, 0.30, 0.30)
                add_box(D, c, size, bev=0.003)
                if k < 2:                                                     # 12 bolts per gusset
                    n, t = face
                    for i in range(4):
                        for j in range(3):
                            p = c + t * (-0.105 + 0.07 * i) + Vector((0.0, 0.0, -0.09 + 0.09 * j))
                            add_rod(D, p + n * 0.01, p + n * 0.032, 0.014, sides=6, smooth=False)
    for i in range(8):
        z0, z1 = TIERS[i], TIERS[i + 1]
        for face in FACES:
            add_rod(D, _fp(face, -HALF, z0, 0.03), _fp(face, HALF, z1, 0.03), 0.035)
            add_rod(D, _fp(face, HALF, z0, -0.03), _fp(face, -HALF, z1, -0.03), 0.035)
            c = _fp(face, 0.0, (z0 + z1) * 0.5, 0.0)                         # crossing plate
            size = (0.24, 0.09, 0.24) if abs(face[0].y) > 0.5 else (0.09, 0.24, 0.24)
            add_box(D, c, size, bev=0.006)


def _rails(D):
    """Two vertical I-rails on the +X (shaft) face with roller brackets."""
    for y in (-0.45, 0.45):
        add_box(D, (1.15, y, 7.0), (0.02, 0.10, 14.0), bev=0.003)      # inner flange
        add_box(D, (1.21, y, 7.0), (0.11, 0.022, 14.0), bev=0.002)     # web
        add_box(D, (1.27, y, 7.0), (0.02, 0.10, 14.0), bev=0.003)      # outer flange
        add_box(D, (1.19, y, 0.03), (0.20, 0.18, 0.06), bev=0.006)     # rail shoe
        for z in TIERS:
            add_box(D, (1.105, y, z), (0.09, 0.20, 0.09), bev=0.006)   # bracket to ring beam
            for s in (-1.0, 1.0):
                add_rod(D, (1.21, y + s * 0.014, z + 0.0), (1.21, y + s * 0.055, z + 0.0), 0.04, sides=10)
                add_box(D, (1.21, y + s * 0.062, z), (0.07, 0.012, 0.10), bev=0.0)


def _landings(G, D, Y):
    """Cantilevered grated service landings on the -Y face with 3-rail handrails."""
    for z in (3.5, 7.0, 10.5):
        add_box(G, (0.0, -1.55, z - 0.025), (2.2, 0.9, 0.05), bev=0.004)
        for x in (-1.02, 0.0, 1.02):
            add_beam(D, (x, -1.08, z - 0.11), (x, -2.0, z - 0.11), 0.07, 0.12)
        add_beam(D, (-1.1, -1.99, z - 0.06), (1.1, -1.99, z - 0.06), 0.05, 0.13)
        for x in (-1.02, 1.02):
            add_rod(D, (x, -1.08, z - 0.80), (x, -1.92, z - 0.12), 0.03)
        add_handrail(Y, [(-1.08, -1.10, z), (-1.08, -1.97, z), (1.08, -1.97, z), (1.08, -1.10, z)])


def _stair(G, D, Y):
    """Zig-zag stairwell on the -X face: 8 flights of 1.75 m, 10 treads each."""
    xs, xo, xi = -1.44, -1.715, -1.165
    y0, rise, steps = 0.62, 1.75 / 10.0, 10
    for i in range(8):
        za, zb = TIERS[i], TIERS[i + 1]
        ya, yb = (-y0, y0) if i % 2 == 0 else (y0, -y0)
        for k in range(steps):
            y = ya + (k + 0.5) / steps * (yb - ya)
            add_box(G, (xs, y, za + (k + 1) * rise - 0.015), (0.55, 0.15, 0.03), bev=0.003)
        for x in (xo + 0.03, xi - 0.03):
            add_beam(D, (x, ya, max(za - 0.03, 0.03)), (x, yb, zb - 0.03), 0.06, 0.18)
        add_beam(Y, (xo, ya, za + 1.0), (xo, yb, zb + 1.0), 0.045, 0.045)
        add_beam(Y, (xo, ya, za + 0.5), (xo, yb, zb + 0.5), 0.035, 0.035)
        for k in range(0, steps + 1, 3):
            y = ya + k / steps * (yb - ya)
            add_box(Y, (xo, y, za + k * rise + 0.5), (0.04, 0.04, 1.0), bev=0.004)
    for k, z in enumerate(TIERS):                       # landing at every tier
        s = -1.0 if k % 2 == 0 else 1.0
        zl = max(z, 0.05)
        add_box(G, (xs, s * 0.87, zl - 0.025), (0.55, 0.50, 0.05), bev=0.004)
        add_beam(D, (xo + 0.03, s * 0.62, zl - 0.08), (xo + 0.03, s * 1.12, zl - 0.08), 0.06, 0.10)
        add_beam(D, (xi - 0.03, s * 0.62, zl - 0.08), (xi - 0.03, s * 1.12, zl - 0.08), 0.06, 0.10)
        if k > 0:
            add_handrail(Y, [(xo, s * 0.62, z), (xo, s * 1.10, z), (xi, s * 1.10, z)], toe=False)


def _anchor(D):
    """Tether cable anchor: cross-beam with 3 lugs on the +X face at z = 13.2."""
    add_box(D, (1.19, 0.0, 13.2), (0.16, 2.2, 0.16), bev=0.01)
    add_box(D, (1.19, 0.0, 13.32), (0.20, 0.30, 0.04), bev=0.005)
    for y in (-0.6, 0.0, 0.6):
        add_box(D, (1.34, y, 13.2), (0.16, 0.035, 0.18), bev=0.004)
        add_rod(D, (1.38, y - 0.045, 13.2), (1.38, y + 0.045, 13.2), 0.035, sides=10)
        add_box(D, (1.30, y, 13.2), (0.10, 0.10, 0.24), bev=0.006)
    for y in (-1.02, 1.02):
        add_rod(D, (1.19, y, 13.2), (1.07, y, 12.25), 0.03)
        add_rod(D, (1.19, y, 13.2), (1.07, y, 13.95), 0.03)


def _top(W, D, G):
    """Top cap, beacon mast, struts and the 0.20 m wire cage (beacon itself is separate)."""
    add_box(G, (0.0, 0.0, 14.075), (2.2, 2.2, 0.03), bev=0.004)
    add_rod(D, (0.0, 0.0, 14.05), (0.0, 0.0, 14.42), 0.045, sides=10)
    add_rod(D, (0.0, 0.0, 14.36), (0.0, 0.0, 14.44), 0.09, sides=12)
    for sx, sy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        add_rod(D, (sx * 1.0, sy * 1.0, 14.08), (0.0, 0.0, 14.40), 0.02)
    c = Vector((0.0, 0.0, BEACON_Z))
    R = 0.20
    for dz in (-0.13, 0.0, 0.13):
        r = math.sqrt(R * R - dz * dz)
        pts = [c + Vector((r * math.cos(a), r * math.sin(a), dz))
               for a in [i * math.tau / 12 for i in range(13)]]
        add_polyline(D, pts, 0.010)
    for i in range(4):
        a = i * math.tau / 4
        pts = [c + Vector((R * math.sin(t) * math.cos(a), R * math.sin(t) * math.sin(a), -R * math.cos(t)))
               for t in [j * math.pi / 8 for j in range(9)]]
        add_polyline(D, pts, 0.010)


def _dressing(D, Y, variant, rng):
    """Cable trays (front), ladder cages (back), junction boxes, conduits."""
    jit = (lambda a: rng.uniform(-a, a)) if rng is not None else (lambda a: 0.0)
    for x in ((-0.55, 0.30) if variant % 2 == 0 else (0.55, -0.30)):
        add_box(D, (x, -1.125, 6.7), (0.16, 0.02, 12.6), bev=0.003)
        for s in (-1.0, 1.0):
            add_box(D, (x + s * 0.08, -1.155, 6.7), (0.014, 0.06, 12.6), bev=0.0)
        for dx in (-0.045, 0.0, 0.045):
            add_rod(D, (x + dx, -1.152, 0.4), (x + dx, -1.152, 13.0), 0.016, sides=6)
        for z in TIERS[1:]:                                # stand-off brackets to ring beams
            add_box(D, (x, -1.09, z), (0.22, 0.06, 0.05), bev=0.0)
    for x in (-0.5, 0.5):                                   # ladder + safety cage (+Y)
        for s in (-1.0, 1.0):
            add_rod(D, (x + s * 0.2, 1.17, 0.15), (x + s * 0.2, 1.17, 13.6), 0.02)
            for z in TIERS[1:]:
                add_box(D, (x + s * 0.2, 1.12, z), (0.05, 0.11, 0.04), bev=0.0)
        z = 0.4
        while z < 13.5:
            add_box(D, (x, 1.17, z), (0.40, 0.022, 0.022), bev=0.0)
            z += 0.32
        z = 2.4
        while z < 13.6:
            pts = [Vector((x + 0.34 * math.cos(a), 1.19 + 0.34 * math.sin(a), z))
                   for a in [i * math.pi / 8 for i in range(9)]]
            add_polyline(D, pts, 0.014)
            for s in (-1.0, 1.0):
                add_rod(D, (x + s * 0.2, 1.17, z), (x + s * 0.34, 1.19, z), 0.014, sides=6)
            z += 0.875
        for a in (math.pi / 4, math.pi / 2, 3 * math.pi / 4):
            add_rod(D, (x + 0.34 * math.cos(a), 1.19 + 0.34 * math.sin(a), 2.4),
                    (x + 0.34 * math.cos(a), 1.19 + 0.34 * math.sin(a), 13.5), 0.012, sides=6)
    boxes = (((0.0, 1.17, 1.45), (0.30, 0.14, 0.38), 1.0), ((-1.17, 0.86, 2.65), (0.14, 0.30, 0.38), -1.0),
             ((0.62, -1.17, 5.55), (0.28, 0.14, 0.36), -1.0), ((0.85, 1.17, 8.9), (0.26, 0.14, 0.34), 1.0))
    for c, size, sy in boxes:
        c = Vector((c[0], c[1], c[2] + jit(0.06)))
        add_box(D, c, size, bev=0.01)
        add_box(Y, c + Vector((0.0, sy * (size[1] * 0.5 + 0.004), 0.08)), (0.10, 0.008, 0.06), bev=0.0)
        add_rod(D, c + Vector((0.0, 0.0, size[2] * 0.5)), c + Vector((0.0, 0.0, size[2] * 0.5 + 0.9)), 0.02, sides=6)
    add_rod(D, (-0.95, 1.13, 0.45), (0.95, 1.13, 0.45), 0.025)


# --------------------------------------------------------------------------
# assembly
# --------------------------------------------------------------------------
def _tag(o, lod="L2", prov="observed", emissive=False):
    o["c3d_lod"] = lod
    o["c3d_provenance"] = prov
    if emissive:
        o["c3d_emissive"] = True


def build_guide_tower(ctx, variant=0):
    """Build the GuideTower asset at the origin (base z = 0, front = -Y)."""
    try:
        rng = ctx.rng(4107 + int(variant))
    except Exception:
        rng = None
    mats = _materials()
    bms = {k: bmesh.new() for k in MATS}
    W, D, G, Y = bms["SteelPaintWhite"], bms["SteelDark"], bms["Grating"], bms["HandrailYellow"]

    _frame(W, D)
    _rails(D)
    _landings(G, D, Y)
    _stair(G, D, Y)
    _anchor(D)
    _top(W, D, G)
    _dressing(D, Y, int(variant), rng)

    mesh = bpy.data.meshes.new("GuideTower")
    bm = bmesh.new()
    for idx, name in enumerate(MATS):
        src = bms[name]
        if name == "BeaconRed":
            src.free()
            continue
        for f in src.faces:
            f.material_index = idx
        tmp = bpy.data.meshes.new("_gt_tmp")
        src.to_mesh(tmp)
        src.free()
        bm.from_mesh(tmp)
        bpy.data.meshes.remove(tmp)
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    for name in MATS:
        mesh.materials.append(mats[name])

    coll = bpy.data.collections.new("GuideTower")
    obj = bpy.data.objects.new("GuideTower", mesh)
    coll.objects.link(obj)
    _tag(obj)
    wn = obj.modifiers.new("WeightedNormal", 'WEIGHTED_NORMAL')
    wn.keep_sharp = True
    wn.weight = 50

    # aviation beacon: separate emissive child object (zones keyframe its emission)
    bbm = bmesh.new()
    bmesh.ops.create_uvsphere(bbm, u_segments=20, v_segments=12, radius=0.14)
    for f in bbm.faces:
        f.smooth = True
    bmesh_data = bpy.data.meshes.new("GuideTower_Beacon")
    bbm.to_mesh(bmesh_data)
    bbm.free()
    bmesh_data.materials.append(mats["BeaconRed"])
    beacon = bpy.data.objects.new("GuideTower_Beacon", bmesh_data)
    coll.objects.link(beacon)
    beacon.parent = obj
    beacon.location = (0.0, 0.0, BEACON_Z)
    _tag(beacon, emissive=True)

    anchor = bpy.data.objects.new("GuideTower_BeaconAnchor", None)
    anchor.empty_display_size = 0.25
    coll.objects.link(anchor)
    anchor.parent = obj
    anchor.location = (0.0, 0.0, BEACON_Z)
    _tag(anchor)

    _tag(coll)
    parent = getattr(ctx, "collection", None)
    if parent is not None:
        try:
            parent.children.link(coll)
        except Exception:
            pass
    assets = getattr(ctx, "assets", None)
    if assets is not None:
        for key in ("GuideTower", "guide_tower"):
            try:
                assets[key] = coll
            except Exception:
                pass
    return coll
