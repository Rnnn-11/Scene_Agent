"""Asset `ElevatorCabinELV02` — hero multi-deck orbital elevator carriage (ELV-02).

Asset-local frame == gantry frame: +X = +u (length), +Y = +v (depth), public facade on -Y.
Built at the origin, bell lips at z = 0, antenna tips at z = 2.68.  Bounding box
6.32 x 2.18 x 2.68 (x in [-3.16, 3.16], y in [-1.09, 1.09], z in [0, 2.68]).

All geometry is procedural bmesh, merged into 6 child meshes parented to one root Empty:
hull / glass / markings / roof gear / bells / interior.  No keyframes (docked, static).
"""

import math

import bmesh
import bpy
from mathutils import Vector

NAME = "ElevatorCabinELV02"

# ----------------------------------------------------------------------------- envelope
HX = 3.16          # half length
HY = 1.086         # skin outer face (markings add 0.004 -> 1.090)
CORE_Y = 0.975     # inner backing body (panel seams + window cavities read against it)
CORE_X = 3.09
Z_BELLY = 0.30
Z_SKIRT = 0.38
Z_MID = 0.86
Z_WIN0, Z_WIN1 = 1.16, 1.46
Z_UP = 1.60
Z_TOP = 2.20
CH_Y, CH_Z = 0.16, 0.16           # 45 deg roof chamfer on the -Y top edge
WIN_W, WIN_H, WIN_PITCH, WIN_N = 0.26, 0.20, 0.52, 11
DOOR_Y, DOOR_Z0, DOOR_Z1 = 0.18, 0.89, 1.43
GAP = 0.012
BELLS = (-2.10, -0.70, 0.70, 2.10)
LIT = ((1, 3, 6, 9), (2, 4, 7, 10))          # lit windows per side (4 of 11)

# material slots
M_WHITE, M_GREY, M_STEEL, M_GLASS, M_INT, M_MARK, M_HAZ, M_GLOW = range(8)


# ----------------------------------------------------------------------------- materials
def _make_material(name, rgb, metallic, rough, emit=None, strength=0.0, alpha=1.0,
                   weather=0.0, bump=0.0, scale=3.2, streak=(5.0, 5.0, 0.7)):
    """Layered PBR: object-space noise -> albedo weathering, roughness breakup, bump."""
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF") or nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (rgb[0], rgb[1], rgb[2], 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = rough
    if alpha < 1.0:
        bsdf.inputs["Alpha"].default_value = alpha
    if emit is not None:
        bsdf.inputs["Emission Color"].default_value = (emit[0], emit[1], emit[2], 1.0)
        bsdf.inputs["Emission Strength"].default_value = strength
    if weather > 0.0 or bump > 0.0:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = streak                 # vertical streaking
        nz = nt.nodes.new("ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = scale
        nz.inputs["Detail"].default_value = 5.0
        nz.inputs["Roughness"].default_value = 0.6
        nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
        nt.links.new(mp.outputs["Vector"], nz.inputs["Vector"])
        if weather > 0.0:
            mr = nt.nodes.new("ShaderNodeMapRange")
            mr.inputs["From Min"].default_value = 0.32
            mr.inputs["From Max"].default_value = 0.72
            nt.links.new(nz.outputs["Fac"], mr.inputs["Value"])
            mix = nt.nodes.new("ShaderNodeMix")
            mix.data_type = 'RGBA'
            dark = 1.0 - weather
            mix.inputs[6].default_value = (rgb[0], rgb[1], rgb[2], 1.0)
            mix.inputs[7].default_value = (rgb[0] * dark, rgb[1] * dark, rgb[2] * dark, 1.0)
            nt.links.new(mr.outputs["Result"], mix.inputs[0])
            nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])
            rv = nt.nodes.new("ShaderNodeMapRange")
            rv.inputs["To Min"].default_value = max(0.05, rough - 0.10)
            rv.inputs["To Max"].default_value = min(1.0, rough + 0.12)
            nt.links.new(nz.outputs["Fac"], rv.inputs["Value"])
            nt.links.new(rv.outputs["Result"], bsdf.inputs["Roughness"])
        if bump > 0.0:
            bp = nt.nodes.new("ShaderNodeBump")
            bp.inputs["Strength"].default_value = bump
            bp.inputs["Distance"].default_value = 0.01
            nt.links.new(nz.outputs["Fac"], bp.inputs["Height"])
            nt.links.new(bp.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def _materials():
    return [
        _make_material("M_HullWhite", (0.80, 0.81, 0.80), 0.0, 0.45, weather=0.09, bump=0.05),
        _make_material("M_HullGrey", (0.36, 0.38, 0.40), 0.1, 0.50, weather=0.07, bump=0.05),
        _make_material("M_DarkSteel", (0.07, 0.08, 0.09), 0.8, 0.45, bump=0.04, scale=9.0),
        _make_material("M_Glass", (0.03, 0.05, 0.06), 0.0, 0.08, alpha=0.55),
        _make_material("M_Interior", (0.10, 0.11, 0.12), 0.0, 0.70,
                       emit=(0.85, 0.93, 1.0), strength=0.6),
        _make_material("M_Marking", (0.05, 0.05, 0.06), 0.0, 0.60),
        _make_material("M_HazardYellow", (0.85, 0.65, 0.05), 0.0, 0.50),
        _make_material("M_WindowGlow", (0.85, 0.93, 1.0), 0.0, 0.40,
                       emit=(0.85, 0.93, 1.0), strength=2.2),
    ]


# ----------------------------------------------------------------------------- bmesh helpers
def _box(bm, x0, x1, y0, y1, z0, z1, mi, omit=()):
    """Axis-aligned box; `omit` lists face ids to skip (0 -Z, 1 +Z, 2 -Y, 3 +X, 4 +Y, 5 -X)."""
    x0, x1 = min(x0, x1), max(x0, x1)
    y0, y1 = min(y0, y1), max(y0, y1)
    z0, z1 = min(z0, z1), max(z0, z1)
    v = [bm.verts.new(p) for p in ((x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
                                   (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1))]
    quads = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))
    for k, f in enumerate(quads):
        if k not in omit:
            bm.faces.new([v[i] for i in f]).material_index = mi


def _prism(bm, pts, axis, a0, a1, mi):
    """Convex 2-D polygon extruded along `axis` ('x' or 'y')."""
    if axis == 'x':
        a = [bm.verts.new((a0, p, q)) for p, q in pts]
        b = [bm.verts.new((a1, p, q)) for p, q in pts]
    else:
        a = [bm.verts.new((p, a0, q)) for p, q in pts]
        b = [bm.verts.new((p, a1, q)) for p, q in pts]
    n = len(pts)
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new((a[i], a[j], b[j], b[i])).material_index = mi
    bm.faces.new(a).material_index = mi
    bm.faces.new(b[::-1]).material_index = mi


def _prism_generic(bm, pts_uv, point, d0, d1, mi):
    a = [bm.verts.new(point(u, v, d0)) for u, v in pts_uv]
    b = [bm.verts.new(point(u, v, d1)) for u, v in pts_uv]
    n = len(pts_uv)
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new((a[i], a[j], b[j], b[i])).material_index = mi
    bm.faces.new(a).material_index = mi
    bm.faces.new(b[::-1]).material_index = mi


def _tube(bm, p0, p1, r, n, mi, smooth=False, r1=None, caps=(True, True)):
    p0, p1 = Vector(p0), Vector(p1)
    r1 = r if r1 is None else r1
    axis = p1 - p0
    if axis.length < 1e-9:
        return
    axis.normalize()
    ref = Vector((0.0, 0.0, 1.0)) if abs(axis.z) < 0.9 else Vector((1.0, 0.0, 0.0))
    t1 = axis.cross(ref).normalized()
    t2 = axis.cross(t1).normalized()
    rings = [[bm.verts.new(p + (t1 * math.cos(2.0 * math.pi * i / n)
                                + t2 * math.sin(2.0 * math.pi * i / n)) * rr)
              for i in range(n)] for p, rr in ((p0, r), (p1, r1))]
    for i in range(n):
        j = (i + 1) % n
        f = bm.faces.new((rings[0][i], rings[0][j], rings[1][j], rings[1][i]))
        f.material_index = mi
        f.smooth = smooth
    if caps[0]:
        bm.faces.new(rings[0][::-1]).material_index = mi
    if caps[1]:
        bm.faces.new(rings[1]).material_index = mi


def _lathe(bm, cx, cy, prof, n, mi, smooth=True):
    """Revolve a (radius, z) profile about the vertical axis through (cx, cy)."""
    rings = [[bm.verts.new((cx + r * math.cos(2.0 * math.pi * i / n),
                            cy + r * math.sin(2.0 * math.pi * i / n), z))
              for i in range(n)] for r, z in prof]
    for k in range(len(rings) - 1):
        for i in range(n):
            j = (i + 1) % n
            f = bm.faces.new((rings[k][i], rings[k][j], rings[k + 1][j], rings[k + 1][i]))
            f.material_index = mi
            f.smooth = smooth
    return rings


def _rivet(bm, c, nrm, t1, t2, r, h, mi):
    c = Vector(c)
    v = [bm.verts.new(c + t1 * (r * sx) + t2 * (r * sz))
         for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    apex = bm.verts.new(c + nrm * h)
    for i in range(4):
        bm.faces.new((v[i], v[(i + 1) % 4], apex)).material_index = mi


def _rivet_row(bm, p0, p1, nrm, t1, t2, pitch, r, h, mi):
    p0, p1 = Vector(p0), Vector(p1)
    n = max(2, int((p1 - p0).length / pitch) + 1)
    for i in range(n):
        _rivet(bm, p0.lerp(p1, i / (n - 1)), nrm, t1, t2, r, h, mi)


def _rivet_rect(bm, origin, u, v, ulen, vlen, nrm, pitch, r, h, mi):
    """Rivet ring around a rectangle lying in the plane spanned by u, v."""
    origin, u, v = Vector(origin), Vector(u), Vector(v)
    inset = 0.018
    a = origin + u * inset + v * inset
    b = origin + u * (ulen - inset) + v * inset
    c = origin + u * (ulen - inset) + v * (vlen - inset)
    d = origin + u * inset + v * (vlen - inset)
    t1, t2 = u.normalized(), v.normalized()
    for p, q in ((a, b), (b, c), (c, d), (d, a)):
        _rivet_row(bm, p, q, nrm, t1, t2, pitch, r, h, mi)


def _tiles(x0, x1, n, gap=GAP):
    w = (x1 - x0) / n
    return [(x0 + i * w + gap * 0.5, x0 + (i + 1) * w - gap * 0.5) for i in range(n)]


# ----------------------------------------------------------------------------- glyphs
_GLYPHS = {
    "E": (0.62, [((0, 0), (0.18, 1)), ((0, 0.82), (0.62, 1)), ((0, 0.41), (0.52, 0.59)),
                 ((0, 0), (0.62, 0.18))]),
    "L": (0.58, [((0, 0), (0.18, 1)), ((0, 0), (0.58, 0.18))]),
    "V": (0.66, [((0, 1), (0.18, 1), (0.42, 0), (0.24, 0)),
                 ((0.48, 1), (0.66, 1), (0.42, 0), (0.24, 0))]),
    "0": (0.60, [((0, 0), (0.18, 1)), ((0.42, 0), (0.60, 1)), ((0, 0.82), (0.60, 1)),
                 ((0, 0), (0.60, 0.18))]),
    "2": (0.60, [((0, 0.82), (0.60, 1)), ((0.42, 0.41), (0.60, 1)), ((0, 0.41), (0.60, 0.59)),
                 ((0, 0), (0.18, 0.59)), ((0, 0), (0.60, 0.18))]),
    "-": (0.40, [((0, 0.42), (0.40, 0.58))]),
}


def _text(bm, text, cx, cz, h, y0, y1, mi):
    width = sum(_GLYPHS[ch][0] * h for ch in text) + 0.16 * h * (len(text) - 1)
    x = cx - width * 0.5
    for ch in text:
        w, strokes = _GLYPHS[ch]
        for st in strokes:
            _prism(bm, [(x + px * h, cz - h * 0.5 + pz * h) for px, pz in st], 'y', y0, y1, mi)
        x += (w + 0.16) * h


def _hazard(bm, point, length, width, pitch, mi_black, mi_yellow):
    """45 deg yellow/black chevron band; `point(u, v, d)` maps band coords + depth to 3D."""
    _prism_generic(bm, [(0.0, 0.0), (length, 0.0), (length, width), (0.0, width)],
                   point, 0.0, 0.003, mi_black)
    half = pitch * 0.5
    for k in range(-1, int(length / pitch) + 2):
        u0 = k * pitch
        quad = [(u0, 0.0), (u0 + half, 0.0), (u0 + half + width, width), (u0 + width, width)]
        quad = [(min(max(u, 0.0), length), v) for u, v in quad]
        if quad[1][0] - quad[0][0] < 1e-4:
            continue
        _prism_generic(bm, quad, point, 0.003, 0.004, mi_yellow)


# ----------------------------------------------------------------------------- hull
def _build_hull(bm, rand):
    # inner backing body (dark seams read against it) + chamfered belly slab
    _box(bm, -CORE_X, CORE_X, -CORE_Y, CORE_Y, Z_BELLY, 2.14, M_STEEL)
    _prism(bm, [(-1.01, Z_BELLY), (1.01, Z_BELLY), (HY, 0.376), (HY, Z_SKIRT),
                (-HY, Z_SKIRT), (-HY, 0.376)], 'x', -HX + 0.004, HX - 0.004, M_GREY)
    for x0, x1 in _tiles(-CORE_X, CORE_X, 15):          # roof deck tiles
        _box(bm, x0, x1, -HY + CH_Y, HY, 2.14, Z_TOP, M_GREY, omit=(0,))

    for side in (-1, 1):
        y_out, y_in = side * HY, side * CORE_Y
        nrm = Vector((0.0, float(side), 0.0))
        rows = [(0.38, 0.58, M_GREY), (0.58, Z_MID, M_GREY), (Z_MID, Z_WIN0, M_WHITE),
                (Z_WIN1, Z_UP, M_GREY), (Z_UP, 1.90, M_WHITE),
                (1.90, 2.04 if side < 0 else Z_TOP, M_WHITE)]
        pitch = 0.06 if side < 0 else 0.12
        for z0, z1, mi in rows:
            for x0, x1 in _tiles(-CORE_X, CORE_X, 15):
                use = M_GREY if (mi == M_WHITE and rand() < 0.07) else mi
                _box(bm, x0, x1, y_in, y_out, z0 + GAP * 0.5, z1 - GAP * 0.5, use)
                _rivet_rect(bm, (x0, y_out, z0 + GAP * 0.5), (1, 0, 0), (0, 0, 1),
                            x1 - x0, z1 - z0 - GAP, nrm, pitch, 0.008, 0.004,
                            M_STEEL if use == M_GREY else M_GREY)
        # window bays (11 per side, pitch 0.52) with recessed bezels
        x_start = -0.5 * WIN_N * WIN_PITCH
        zc = 0.5 * (Z_WIN0 + Z_WIN1)
        wz0, wz1 = zc - WIN_H * 0.5, zc + WIN_H * 0.5
        for i in range(WIN_N):
            cx = x_start + (i + 0.5) * WIN_PITCH
            bx0, bx1 = cx - WIN_PITCH * 0.5 + GAP * 0.5, cx + WIN_PITCH * 0.5 - GAP * 0.5
            wx0, wx1 = cx - WIN_W * 0.5, cx + WIN_W * 0.5
            za, zb = Z_WIN0 + GAP * 0.5, Z_WIN1 - GAP * 0.5
            _box(bm, bx0, wx0, y_in, y_out, za, zb, M_WHITE)
            _box(bm, wx1, bx1, y_in, y_out, za, zb, M_WHITE)
            _box(bm, wx0, wx1, y_in, y_out, za, wz0, M_WHITE)
            _box(bm, wx0, wx1, y_in, y_out, wz1, zb, M_WHITE)
            yb = side * (HY - 0.03)
            for a, b in ((wx0, wx0 + 0.02), (wx1 - 0.02, wx1)):
                _box(bm, a, b, yb, y_out, wz0, wz1, M_GREY)
            for a, b in ((wz0, wz0 + 0.02), (wz1 - 0.02, wz1)):
                _box(bm, wx0 + 0.02, wx1 - 0.02, yb, y_out, a, b, M_GREY)
            for zz in (Z_WIN0 + 0.03, Z_WIN1 - 0.03):
                _rivet_row(bm, (bx0 + 0.02, y_out, zz), (bx1 - 0.02, y_out, zz),
                           nrm, (1, 0, 0), (0, 0, 1), pitch, 0.008, 0.004, M_GREY)
        for x0, x1 in ((-CORE_X, x_start + GAP * 0.5), (-x_start - GAP * 0.5, CORE_X)):
            _box(bm, x0, x1, y_in, y_out, Z_WIN0 + GAP * 0.5, Z_WIN1 - GAP * 0.5, M_GREY)
        # 8 vent louvres per side
        for i in range(8):
            lx = -2.30 + i * 0.657
            _box(bm, lx - 0.13, lx + 0.13, y_out - side * 0.004, y_out + side * 0.003,
                 0.44, 0.56, M_STEEL)
            for k in range(4):
                zz = 0.455 + k * 0.027
                _box(bm, lx - 0.115, lx + 0.115, y_out, y_out + side * 0.004, zz, zz + 0.012,
                     M_GREY)
    # 45 deg chamfered roof panels on the -Y top edge
    a = Vector((0.0, -HY, Z_TOP - CH_Z))
    b = Vector((0.0, -HY + CH_Y, Z_TOP))
    d = (b - a).normalized()
    n_in = Vector((0.0, d.z, -d.y))
    for x0, x1 in _tiles(-CORE_X, CORE_X, 15):
        _prism(bm, [(a.y, a.z), (b.y, b.z), (b.y + n_in.y * 0.03, b.z + n_in.z * 0.03),
                    (a.y + n_in.y * 0.03, a.z + n_in.z * 0.03)], 'x', x0, x1, M_WHITE)
        _rivet_rect(bm, (x0, a.y, a.z), (1, 0, 0), (0.0, d.y, d.z), x1 - x0, (b - a).length,
                    Vector((0.0, -d.z, d.y)), 0.06, 0.008, 0.004, M_GREY)
    # end faces (x = +-3.156) with door frames and recessed door leaves
    for sx in (-1, 1):
        xo, xi = sx * (HX - 0.004), sx * CORE_X
        nrm = Vector((float(sx), 0.0, 0.0))
        cols = [(-HY, -0.673), (-0.673, -0.26), (0.26, 0.673), (0.673, HY)]
        rows = [(0.38, 0.58, M_GREY), (0.58, Z_MID, M_GREY), (Z_MID, Z_WIN0, M_WHITE),
                (Z_WIN0, Z_WIN1, M_WHITE), (Z_WIN1, Z_UP, M_GREY), (Z_UP, 1.90, M_WHITE),
                (1.90, Z_TOP, M_WHITE)]
        for ci, (y0, y1) in enumerate(cols):
            for z0, z1, mi in rows:
                if ci == 0 and z1 > 2.04:               # follow the roof chamfer
                    yc = -HY + CH_Y
                    _prism(bm, [(y0, z0), (y0, 2.04), (yc, z1), (yc, z0)], 'x', xi, xo, mi)
                    _box(bm, xi, xo, yc + GAP * 0.5, y1, z0 + GAP * 0.5, z1 - GAP * 0.5, mi)
                    continue
                _box(bm, xi, xo, y0 + GAP * 0.5, y1 - GAP * 0.5, z0 + GAP * 0.5,
                     z1 - GAP * 0.5, mi)
                _rivet_rect(bm, (xo, y0 + GAP * 0.5, z0 + GAP * 0.5), (0, 1, 0), (0, 0, 1),
                            y1 - y0 - GAP, z1 - z0 - GAP, nrm, 0.06, 0.008, 0.004,
                            M_STEEL if mi == M_GREY else M_GREY)
        # centre block: below/above door + jambs, lintel, sill and recessed leaf
        for z0, z1, mi in ((0.38, 0.58, M_GREY), (0.58, Z_MID, M_GREY), (Z_WIN1, Z_UP, M_GREY),
                           (Z_UP, 1.90, M_WHITE), (1.90, Z_TOP, M_WHITE)):
            _box(bm, xi, xo, -0.26 + GAP * 0.5, 0.26 - GAP * 0.5, z0 + GAP * 0.5,
                 z1 - GAP * 0.5, mi)
        for y0, y1 in ((-0.26, -DOOR_Y), (DOOR_Y, 0.26)):
            _box(bm, xi, xo, y0, y1, Z_MID, Z_WIN1, M_GREY)
        _box(bm, xi, xo, -DOOR_Y, DOOR_Y, DOOR_Z1, Z_WIN1, M_GREY)
        _box(bm, xi, xo, -DOOR_Y, DOOR_Y, Z_MID, DOOR_Z0, M_GREY)
        _box(bm, xi, sx * (HX - 0.054), -DOOR_Y, DOOR_Y, DOOR_Z0, DOOR_Z1, M_STEEL,
             omit=(0, 1, 2, 3, 4) if sx < 0 else (0, 1, 2, 4, 5))
        _box(bm, sx * (HX - 0.054), sx * (HX - 0.046), -0.06, 0.06, 1.10, 1.22, M_GREY)


# ----------------------------------------------------------------------------- glass / interior
def _build_glass(bm):
    zc = 0.5 * (Z_WIN0 + Z_WIN1)
    x_start = -0.5 * WIN_N * WIN_PITCH
    for side in (-1, 1):
        yg = side * (HY - 0.028)
        for i in range(WIN_N):
            cx = x_start + (i + 0.5) * WIN_PITCH
            x0, x1 = cx - WIN_W * 0.5 + 0.02, cx + WIN_W * 0.5 - 0.02
            z0, z1 = zc - WIN_H * 0.5 + 0.02, zc + WIN_H * 0.5 - 0.02
            v = [bm.verts.new(p) for p in ((x0, yg, z0), (x1, yg, z0), (x1, yg, z1), (x0, yg, z1))]
            bm.faces.new(v).material_index = M_GLASS


def _build_interior(bm):
    zc = 0.5 * (Z_WIN0 + Z_WIN1)
    wz0, wz1 = zc - WIN_H * 0.5, zc + WIN_H * 0.5
    x_start = -0.5 * WIN_N * WIN_PITCH
    for side in (-1, 1):
        lit = LIT[0 if side < 0 else 1]
        for i in range(WIN_N):
            cx = x_start + (i + 0.5) * WIN_PITCH
            x0, x1 = cx - WIN_W * 0.5, cx + WIN_W * 0.5
            y_l, y_f = side * CORE_Y, side * (CORE_Y + 0.010)
            _box(bm, x0, x1, y_l, y_f, wz0, wz1, M_INT)                 # cabin liner
            for fx in (cx - 0.065, cx + 0.065):                         # 2 partition fins
                _box(bm, fx - 0.007, fx + 0.007, y_f, side * (CORE_Y + 0.075), wz0, wz1, M_INT)
            _box(bm, cx - 0.11, cx + 0.11, y_f, side * (CORE_Y + 0.060),
                 wz0, wz0 + 0.085, M_INT)                              # seat-back row
            if i in lit:
                _box(bm, x0, x1, y_f, side * (CORE_Y + 0.018), wz0, wz1, M_GLOW)


# ----------------------------------------------------------------------------- markings
def _build_markings(bm):
    y0, y1 = -HY, -HY - 0.004
    _text(bm, "ELV", -1.90, 1.90, 0.22, y0, y1, M_MARK)
    _text(bm, "02", -1.35, 1.90, 0.16, y0, y1, M_MARK)
    _text(bm, "ELV", 1.55, 1.90, 0.22, y0, y1, M_MARK)
    _text(bm, "02", 2.10, 1.90, 0.16, y0, y1, M_MARK)
    _text(bm, "ELV-02", -2.60, 0.58, 0.07, y0, y1, M_MARK)
    for side in (-1, 1):                       # skirt bottom hazard band, front and rear
        yo = side * HY
        _hazard(bm, lambda u, v, d, yo=yo, s=side: Vector((-(HX - 0.004) + u, yo + s * d,
                                                          0.38 + v)),
                2.0 * (HX - 0.004), 0.05, 0.08, M_MARK, M_HAZ)
    for sx in (-1, 1):                         # door frame chevrons on both ends
        xo = sx * (HX - 0.004)
        for yv in (-0.26, 0.18):
            _hazard(bm, lambda u, v, d, xo=xo, s=sx, yv=yv: Vector((xo + s * d, yv + v,
                                                                   DOOR_Z0 + u)),
                    DOOR_Z1 - DOOR_Z0, 0.08, 0.08, M_MARK, M_HAZ)
        for zv in (DOOR_Z1, Z_MID):
            _hazard(bm, lambda u, v, d, xo=xo, s=sx, zv=zv: Vector((xo + s * d, -0.18 + u,
                                                                   zv + v)),
                    0.36, 0.03, 0.08, M_MARK, M_HAZ)


# ----------------------------------------------------------------------------- roof gear
def _build_roof(bm):
    for sx in (-1, 1):                         # gantry clamp shoes with pin
        cx = sx * 2.95
        _box(bm, cx - 0.15, cx + 0.15, -0.20, 0.20, Z_TOP, 2.38, M_STEEL)
        _box(bm, cx - 0.11, cx + 0.11, -0.23, 0.23, 2.26, 2.34, M_GREY)
        _tube(bm, (cx, -0.26, 2.30), (cx, 0.26, 2.30), 0.028, 10, M_GREY, smooth=True)
    for cx in (-1.10, 1.10):                   # roof hatches
        _box(bm, cx - 0.25, cx + 0.25, -0.25, 0.25, Z_TOP, 2.25, M_GREY)
        _box(bm, cx - 0.21, cx + 0.21, -0.21, 0.21, 2.25, 2.262, M_STEEL)
        _tube(bm, (cx + 0.16, 0.0, 2.262), (cx + 0.16, 0.0, 2.30), 0.012, 8, M_STEEL)
    for ax in (-2.60, 0.40):                   # whip antennas -> z = 2.68
        _tube(bm, (ax, 0.40, Z_TOP), (ax, 0.40, 2.27), 0.03, 10, M_GREY, smooth=True)
        _tube(bm, (ax, 0.40, 2.27), (ax, 0.40, 2.68), 0.008, 6, M_STEEL, smooth=True)
    _tube(bm, (2.30, -0.30, Z_TOP), (2.30, -0.30, 2.31), 0.02, 8, M_GREY, smooth=True)
    _lathe(bm, 2.30, -0.30, [(0.12, 2.50), (0.115, 2.505), (0.03, 2.33), (0.02, 2.30)],
           16, M_GREY)                                            # dish
    x0, x1, y0, y1 = -3.08, 3.08, -HY + CH_Y + 0.08, HY - 0.08    # crown handrail
    zr = Z_TOP + 0.06
    for p, q in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)),
                 ((x0, y1), (x0, y0))):
        _tube(bm, (p[0], p[1], zr), (q[0], q[1], zr), 0.008, 6, M_GREY, smooth=True)
    for i in range(13):
        px = x0 + (x1 - x0) * i / 12.0
        for py in (y0, y1):
            _tube(bm, (px, py, Z_TOP), (px, py, zr), 0.007, 6, M_GREY)
    for j in range(1, 4):
        py = y0 + (y1 - y0) * j / 4.0
        for px in (x0, x1):
            _tube(bm, (px, py, Z_TOP), (px, py, zr), 0.007, 6, M_GREY)


# ----------------------------------------------------------------------------- bells
def _build_bells(bm):
    prof = [(0.20, 0.0), (0.182, 0.05), (0.142, 0.14), (0.102, 0.22), (0.07, 0.30),
            (0.060, 0.30), (0.092, 0.22), (0.132, 0.14), (0.172, 0.05), (0.190, 0.0)]
    for bx in BELLS:
        rings = _lathe(bm, bx, 0.0, prof, 24, M_STEEL)
        for i in range(24):                    # close the lip ring
            j = (i + 1) % 24
            bm.faces.new((rings[-1][i], rings[-1][j], rings[0][j], rings[0][i])).material_index = M_STEEL
        cap = [bm.verts.new((bx + 0.085 * math.cos(2.0 * math.pi * i / 24),
                             0.085 * math.sin(2.0 * math.pi * i / 24), 0.255)) for i in range(24)]
        bm.faces.new(cap).material_index = M_STEEL        # dark inner nozzle throat
        ring = _lathe(bm, bx, 0.0, [(0.24, 0.272), (0.24, Z_BELLY)], 24, M_GREY)  # gimbal ring
        bm.faces.new(ring[0][::-1]).material_index = M_GREY
        _tube(bm, (bx, 0.0, 0.255), (bx, 0.0, Z_BELLY), 0.05, 12, M_GREY, smooth=True,
              caps=(True, False))
    _box(bm, -0.60, 0.60, -0.30, 0.30, 0.20, Z_BELLY, M_GREY, omit=(1,))   # manifold
    for py, r in ((-0.30, 0.022), (-0.24, 0.018), (0.24, 0.018), (0.30, 0.022)):
        _tube(bm, (-2.35, py, 0.255), (2.35, py, 0.255), r, 8, M_STEEL, smooth=True)
    for px in (-1.40, 1.40):
        _tube(bm, (px, -0.32, 0.245), (px, 0.32, 0.245), 0.02, 8, M_GREY, smooth=True)


# ----------------------------------------------------------------------------- assembly
def _finish(bm, name, mats, root, col, emissive=False):
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for m in mats:
        me.materials.append(m)
    ob = bpy.data.objects.new(name, me)
    col.objects.link(ob)
    ob.parent = root
    ob["c3d_lod"] = "L2"
    ob["c3d_provenance"] = "observed"
    if emissive:
        ob["c3d_emissive"] = True
    return ob


def _rng(ctx, seed):
    """Deterministic RNG handle (`ctx.rng(seed)` returns a random.Random instance)."""
    fn = getattr(ctx, "rng", None)
    if fn is None:
        return None
    try:
        r = fn(seed)
    except Exception:
        return None
    return r if hasattr(r, "random") else None


def build_elevator_cabin_elv02(ctx, variant=0):
    """Build the docked ELV-02 cabin at the origin and return its (unlinked) collection."""
    mats = _materials()
    col = bpy.data.collections.new(NAME)
    col["c3d_lod"] = "L2"
    col["c3d_provenance"] = "observed"
    col["c3d_bbox"] = (-3.16, 3.16, -1.09, 1.09, 0.0, 2.68)
    root = bpy.data.objects.new(NAME, None)
    root.empty_display_size = 0.3
    col.objects.link(root)
    root["c3d_lod"] = "L2"
    root["c3d_provenance"] = "observed"

    rng = _rng(ctx, 20202)
    rand = rng.random if rng is not None else (lambda: 0.5)

    bm = bmesh.new()
    _build_hull(bm, rand)
    _finish(bm, "ElevatorCabinHull", mats, root, col)

    bm = bmesh.new()
    _build_glass(bm)
    _finish(bm, "ElevatorCabinGlass", mats, root, col)

    bm = bmesh.new()
    _build_markings(bm)
    _finish(bm, "ElevatorCabinMarkings", mats, root, col)

    bm = bmesh.new()
    _build_roof(bm)
    _finish(bm, "ElevatorCabinRoofGear", mats, root, col)

    bm = bmesh.new()
    _build_bells(bm)
    _finish(bm, "ElevatorCabinBells", mats, root, col)

    bm = bmesh.new()
    _build_interior(bm)
    _finish(bm, "ElevatorCabinInterior", mats, root, col, emissive=True)

    if col.users == 0:
        col.use_fake_user = True
    return col
