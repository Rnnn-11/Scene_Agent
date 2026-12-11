"""src/assets/elevator_cabin.py - Asset `ElevatorCabin` (L2, observed).

Orbital-elevator cabin ELV-02, 6.4 x 3.4 x 3.6 m, built at the origin with the
hull bottom center on z = 0 and the stencilled front face on -Y.  Everything is
procedural bmesh geometry merged into ONE multi-material object `ElevatorCabin`
plus ONE child `ElevatorCabin_Glow` (window interior strips + nozzle glow) so
zones can tune emission.  Nozzles reach 0.45 m below the hull bottom.
"""
import math

import bmesh
import bpy
from mathutils import Matrix, Vector

HX, HY = 3.20, 1.70                  # hull half extents
Z_SKIRT, Z_MID, Z_WALL, Z_TOP = 0.90, 2.30, 3.20, 3.60
SHOULDER = Z_TOP - Z_WALL            # 45 deg roof shoulder inset
PLATE = 0.07                         # armor plate thickness (window recess depth)
SEAM = 0.02
WIN_Z0, WIN_Z1, WIN_W = 1.45, 1.85, 0.42
WIN_XS = [-2.80 + 0.60 * i for i in range(9)]
DOOR_HW, DOOR_Z0, DOOR_Z1 = 0.45, 1.37, 2.97
COLUMN = (2.38, -1.85)
MATS = ("HullWhite", "HullGrey", "HeatShield", "NozzleBell", "GlassDark",
        "StencilCharcoal", "StripeOrange", "HazardYellow")
GLOW_MATS = ("InteriorGlow", "NozzleGlow")
UP = Vector((0.0, 0.0, 1.0))
_BOX_CACHE = {}


# --------------------------------------------------------------------------
# low level emitters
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
    """Chamfered box (cached topology) placed at `center`, optional 3x3 rotation."""
    cos, faces = _box_geo(size[0], size[1], size[2], bev)
    m = Matrix.Translation(Vector(center))
    if rot is not None:
        m = m @ rot.to_4x4()
    vs = [dst.verts.new(m @ c) for c in cos]
    for f in faces:
        dst.faces.new([vs[i] for i in f])


def add_rod(dst, p0, p1, r, sides=8, smooth=True, r2=None):
    """Cylinder (or cone when r2 is given) between two points."""
    p0, p1 = Vector(p0), Vector(p1)
    d = p1 - p0
    m = Matrix.Translation((p0 + p1) * 0.5) @ d.to_track_quat('Z', 'Y').to_matrix().to_4x4()
    res = bmesh.ops.create_cone(dst, cap_ends=True, cap_tris=False, segments=sides,
                                radius1=r, radius2=r if r2 is None else r2, depth=d.length, matrix=m)
    if smooth:
        for f in {f for v in res["verts"] for f in v.link_faces}:
            f.smooth = True


def add_polyline(dst, pts, r, sides=6):
    for a, b in zip(pts, pts[1:]):
        add_rod(dst, a, b, r, sides)


def add_frustum(dst, z0, z1, hx0, hy0, hx1, hy1):
    """Closed tapered box (bottom rect at z0, top rect at z1)."""
    lo = [dst.verts.new((sx * hx0, sy * hy0, z0)) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    hi = [dst.verts.new((sx * hx1, sy * hy1, z1)) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    dst.faces.new(list(reversed(lo)))
    dst.faces.new(hi)
    for i in range(4):
        j = (i + 1) % 4
        dst.faces.new([lo[i], lo[j], hi[j], hi[i]])


def add_slab(dst, pts, n, thick, lift=0.0):
    """Thin prism: outer polygon `pts` (CCW seen from `n`), extruded inward."""
    n = Vector(n).normalized()
    out = [dst.verts.new(Vector(p) + n * lift) for p in pts]
    inn = [dst.verts.new(Vector(p) + n * (lift - thick)) for p in pts]
    dst.faces.new(out)
    dst.faces.new(list(reversed(inn)))
    k = len(pts)
    for i in range(k):
        j = (i + 1) % k
        dst.faces.new([out[i], inn[i], inn[j], out[j]])


def add_bell(dst, glow, x, y, z_top, r_mouth, h, segs=24, throat=0.34):
    """Parabolic rocket nozzle.

    `dst` gets a closed shell (outer wall, exit lip, inner wall, throat cap);
    `glow` gets a slightly inset emissive liner + injector disc.  Each mesh only
    ever uses its own verts (bmesh faces cannot span two meshes).
    """
    ang = [i * math.tau / segs for i in range(segs)]
    wall = 0.014 if r_mouth > 0.2 else 0.008
    ro, ri, rg = [], [], []
    for k in range(7):
        t = k / 6.0
        r = r_mouth * (throat + (1.0 - throat) * (t ** 0.55))
        z = z_top - h * t
        ro.append([dst.verts.new((x + r * math.cos(a), y + r * math.sin(a), z)) for a in ang])
        if k >= 1:                                             # inner wall starts at the throat
            ri.append([dst.verts.new((x + (r - wall) * math.cos(a), y + (r - wall) * math.sin(a), z))
                       for a in ang])
            rg.append([glow.verts.new((x + (r - wall - 0.004) * math.cos(a),
                                       y + (r - wall - 0.004) * math.sin(a), z)) for a in ang])
    for k in range(6):
        for i in range(segs):
            j = (i + 1) % segs
            f = dst.faces.new([ro[k][i], ro[k + 1][i], ro[k + 1][j], ro[k][j]])
            f.smooth = True
    for k in range(5):
        for i in range(segs):
            j = (i + 1) % segs
            f = dst.faces.new([ri[k][j], ri[k + 1][j], ri[k + 1][i], ri[k][i]])
            f.smooth = True
            f = glow.faces.new([rg[k][j], rg[k + 1][j], rg[k + 1][i], rg[k][i]])
            f.smooth = True
    for i in range(segs):                                       # exit lip
        j = (i + 1) % segs
        dst.faces.new([ro[6][i], ri[5][i], ri[5][j], ro[6][j]])
    dst.faces.new(ro[0])                                        # top closure
    dst.faces.new(list(reversed(ri[0])))                        # throat cap
    glow.faces.new(list(reversed(rg[0])))                       # injector face glow
    add_rod(dst, (x, y, z_top - 0.03), (x, y, z_top + 0.05), r_mouth * 0.52, sides=16)
    add_rod(dst, (x, y, z_top - 0.10), (x, y, z_top - 0.02), r_mouth * 0.62, sides=16)


def _frame(n, t):
    """3x3 rotation whose columns are (tangent, up, outward normal)."""
    return Matrix((Vector(t), UP, Vector(n))).transposed()


def _rivet_geo():
    r, pts = 0.035, []
    for i in range(8):
        a = i * math.tau / 8
        pts.append((r * math.cos(a), r * math.sin(a), 0.0))
    for i in range(8):
        a = i * math.tau / 8
        pts.append((0.70 * r * math.cos(a), 0.70 * r * math.sin(a), 0.55 * r))
    pts.append((0.0, 0.0, 0.78 * r))
    return pts


_RIVET = _rivet_geo()


def add_rivet(dst, p, n):
    rot = Vector(n).to_track_quat('Z', 'Y').to_matrix()
    m = Matrix.Translation(Vector(p)) @ rot.to_4x4()
    vs = [dst.verts.new(m @ Vector(c)) for c in _RIVET]
    for i in range(8):
        j = (i + 1) % 8
        dst.faces.new([vs[i], vs[j], vs[8 + j], vs[8 + i]])
        dst.faces.new([vs[8 + i], vs[8 + j], vs[16]])


# --------------------------------------------------------------------------
# faces: (outward normal, tangent, plane distance)
# --------------------------------------------------------------------------
FACES = {
    "F": (Vector((0, -1, 0)), Vector((1, 0, 0)), HY),
    "B": (Vector((0, 1, 0)), Vector((-1, 0, 0)), HY),
    "L": (Vector((-1, 0, 0)), Vector((0, -1, 0)), HX),
    "R": (Vector((1, 0, 0)), Vector((0, 1, 0)), HX),
}


def fp(face, u, z, out=0.0):
    n, t, d = FACES[face]
    return n * (d + out) + t * u + UP * z


def plate(bm, face, u0, u1, z0, z1, gap=SEAM, thick=PLATE, lift=0.0, bev=0.008):
    n, t, d = FACES[face]
    if u1 - u0 <= gap + 0.01 or z1 - z0 <= gap + 0.01:
        return
    add_box(bm, fp(face, (u0 + u1) * 0.5, (z0 + z1) * 0.5, lift - thick * 0.5),
            (u1 - u0 - gap, z1 - z0 - gap, thick), _frame(n, t), bev)


def rivet_line(bm, face, ua, za, ub, zb, step=0.20, skip=None, out=0.0):
    n, t, d = FACES[face]
    length = math.hypot(ub - ua, zb - za)
    k = max(1, int(round(length / step)))
    for i in range(k + 1):
        u, z = ua + (ub - ua) * i / k, za + (zb - za) * i / k
        if skip is not None and skip(u, z):
            continue
        add_rivet(bm, fp(face, u, z, out), n)


# --------------------------------------------------------------------------
# image-free stencil font (5 x 7 cells, merged into horizontal runs)
# --------------------------------------------------------------------------
GLYPHS = {
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "0": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "2": ("01110", "10001", "00001", "00010", "00100", "01000", "11111"),
}


def stencil(bm, text, center, t, up, n, cap=0.34, thick=0.008, gap=0.35):
    """Extruded box stencil; `center` lies on the surface, text reads along `t`."""
    t, up, n = Vector(t), Vector(up), Vector(n)
    cell = cap / 7.0
    pitch = 5 * cell + 3 * cell * gap
    rot = Matrix((t, up, n)).transposed()
    x0 = -pitch * len(text) / 2.0 + 1.5 * cell
    for ci, ch in enumerate(text):
        rows = GLYPHS[ch]
        for r, row in enumerate(rows):
            c = 0
            while c < 5:
                if row[c] == "1":
                    c1 = c
                    while c1 < 5 and row[c1] == "1":
                        c1 += 1
                    w = (c1 - c) * cell
                    p = (Vector(center) + t * (x0 + ci * pitch + (c + c1) * 0.5 * cell)
                         + up * ((3.5 - r - 0.5) * cell) + n * (thick * 0.5 + 0.002))
                    add_box(bm, p, (w, cell, thick), rot, bev=0.0)
                    c = c1
                else:
                    c += 1


# --------------------------------------------------------------------------
# procedural PBR materials
# --------------------------------------------------------------------------
def _pbr(name, base, metallic, rough, wear=0.0, streak=False, bump=0.2, emit=None):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    nt = m.node_tree
    N, L = nt.nodes, nt.links
    N.clear()
    out = N.new('ShaderNodeOutputMaterial')
    bsdf = N.new('ShaderNodeBsdfPrincipled')
    L.new(bsdf.outputs['BSDF'], out.inputs['Surface'])
    m.diffuse_color = (base[0], base[1], base[2], 1.0)
    bsdf.inputs['Metallic'].default_value = metallic
    bsdf.inputs['Roughness'].default_value = rough
    if emit is not None:
        bsdf.inputs['Base Color'].default_value = (base[0], base[1], base[2], 1.0)
        bsdf.inputs['Emission Color'].default_value = (emit[0][0], emit[0][1], emit[0][2], 1.0)
        bsdf.inputs['Emission Strength'].default_value = emit[1]
        return m
    tc = N.new('ShaderNodeTexCoord')
    nz = N.new('ShaderNodeTexNoise')
    nz.inputs['Scale'].default_value = 2.6
    nz.inputs['Detail'].default_value = 8.0
    L.new(tc.outputs['Object'], nz.inputs['Vector'])
    fac = N.new('ShaderNodeMix')
    fac.data_type = 'RGBA'
    fac.blend_type = 'MULTIPLY'
    fac.inputs[0].default_value = 0.75
    fac.inputs[6].default_value = (base[0], base[1], base[2], 1.0)
    ramp = N.new('ShaderNodeValToRGB')
    ramp.color_ramp.elements[0].position = 0.30
    ramp.color_ramp.elements[0].color = (0.62, 0.62, 0.62, 1.0)
    ramp.color_ramp.elements[1].position = 0.70
    ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    L.new(nz.outputs[0], ramp.inputs[0])
    L.new(ramp.outputs[0], fac.inputs[7])
    col = fac.outputs[2]
    if streak:                                   # vertical rain / soot streaks
        mp = N.new('ShaderNodeMapping')
        mp.inputs['Scale'].default_value = (7.0, 7.0, 0.35)
        L.new(tc.outputs['Object'], mp.inputs['Vector'])
        sn = N.new('ShaderNodeTexNoise')
        sn.inputs['Scale'].default_value = 1.6
        sn.inputs['Detail'].default_value = 6.0
        L.new(mp.outputs[0], sn.inputs['Vector'])
        sr = N.new('ShaderNodeMapRange')
        sr.inputs['From Min'].default_value = 0.52
        sr.inputs['From Max'].default_value = 0.80
        sr.inputs['To Min'].default_value = 0.0
        sr.inputs['To Max'].default_value = wear
        L.new(sn.outputs[0], sr.inputs['Value'])
        sm = N.new('ShaderNodeMix')
        sm.data_type = 'RGBA'
        sm.inputs[7].default_value = (0.10, 0.10, 0.10, 1.0)
        L.new(sr.outputs['Result'], sm.inputs[0])
        L.new(col, sm.inputs[6])
        col = sm.outputs[2]
    elif wear > 0.0:
        wr = N.new('ShaderNodeMapRange')
        wr.inputs['From Min'].default_value = 0.45
        wr.inputs['From Max'].default_value = 0.80
        wr.inputs['To Max'].default_value = wear
        L.new(nz.outputs[0], wr.inputs['Value'])
        wm = N.new('ShaderNodeMix')
        wm.data_type = 'RGBA'
        wm.inputs[7].default_value = (0.09, 0.085, 0.08, 1.0)
        L.new(wr.outputs['Result'], wm.inputs[0])
        L.new(col, wm.inputs[6])
        col = wm.outputs[2]
    L.new(col, bsdf.inputs['Base Color'])
    rr = N.new('ShaderNodeMapRange')
    rr.inputs['To Min'].default_value = max(0.04, rough - 0.12)
    rr.inputs['To Max'].default_value = min(1.0, rough + 0.12)
    L.new(nz.outputs[0], rr.inputs['Value'])
    L.new(rr.outputs['Result'], bsdf.inputs['Roughness'])
    bp = N.new('ShaderNodeBump')
    bp.inputs['Strength'].default_value = bump
    bp.inputs['Distance'].default_value = 0.015
    L.new(nz.outputs[0], bp.inputs['Height'])
    L.new(bp.outputs['Normal'], bsdf.inputs['Normal'])
    return m


def _materials():
    return {
        "HullWhite": _pbr("HullWhite", (0.78, 0.80, 0.82), 0.25, 0.45, wear=0.2, streak=True, bump=0.18),
        "HullGrey": _pbr("HullGrey", (0.38, 0.40, 0.43), 0.40, 0.50, wear=0.25, streak=True, bump=0.22),
        "HeatShield": _pbr("HeatShield", (0.07, 0.07, 0.08), 0.60, 0.65, wear=0.2, bump=0.45),
        "NozzleBell": _pbr("NozzleBell", (0.18, 0.17, 0.16), 1.0, 0.35, wear=0.3, bump=0.12),
        "GlassDark": _pbr("GlassDark", (0.02, 0.03, 0.04), 0.0, 0.08, bump=0.0),
        "StencilCharcoal": _pbr("StencilCharcoal", (0.05, 0.06, 0.07), 0.1, 0.6, bump=0.0),
        "StripeOrange": _pbr("StripeOrange", (0.75, 0.16, 0.06), 0.1, 0.5, wear=0.15, bump=0.0),
        "HazardYellow": _pbr("HazardYellow", (0.80, 0.58, 0.05), 0.1, 0.5, wear=0.2, bump=0.1),
        "InteriorGlow": _pbr("InteriorGlow", (0.30, 0.26, 0.18), 0.0, 0.6,
                             emit=((1.0, 0.85, 0.6), 1.5)),
        "NozzleGlow": _pbr("NozzleGlow", (0.20, 0.08, 0.02), 0.4, 0.6,
                           emit=((0.9, 0.35, 0.08), 0.4)),
    }


# --------------------------------------------------------------------------
# lower booster deck: tapered heat-shield skirt + rocket bells
# --------------------------------------------------------------------------
def _skirt_pt(face, u, z):
    n, t, d = FACES[face]
    return n * (d - 0.25 * (1.0 - z / Z_SKIRT)) + t * u + UP * z


def _lower(bms, glow):
    H, G, NB = bms["HeatShield"], bms["HullGrey"], bms["NozzleBell"]
    add_frustum(H, 0.0, Z_SKIRT, HX - 0.25, HY - 0.25, HX, HY)
    for face in "FBLR":
        n, t, d = FACES[face]
        add_box(G, fp(face, 0.0, Z_SKIRT - 0.03, 0.02), (2 * d + 0.10, 0.10, 0.07), _frame(n, t), 0.01)
        sn = (n * Z_SKIRT - UP * 0.25).normalized()
        lim = (HX if face in "FB" else HY) - 0.30
        k = max(2, int(round(2 * lim / 0.8)))
        for i in range(k + 1):                                   # vertical stiffener ribs
            u = -lim + 2 * lim * i / k
            pts = [_skirt_pt(face, u - 0.035, 0.05), _skirt_pt(face, u + 0.035, 0.05),
                   _skirt_pt(face, u + 0.035, 0.80), _skirt_pt(face, u - 0.035, 0.80)]
            add_slab(H, pts, sn, 0.03, lift=0.03)
        za, zb = 0.40, 0.50                                       # horizontal girth band
        la, lb = (HX if face in "FB" else HY) - 0.25 * (1 - za / Z_SKIRT) - 0.04, \
                 (HX if face in "FB" else HY) - 0.25 * (1 - zb / Z_SKIRT) - 0.04
        add_slab(G, [_skirt_pt(face, -la, za), _skirt_pt(face, la, za),
                     _skirt_pt(face, lb, zb), _skirt_pt(face, -lb, zb)], sn, 0.03, lift=0.02)
    for sx in (-1.45, 1.45):
        for sy in (-0.75, 0.75):
            add_bell(NB, glow, sx, sy, 0.0, 0.275, 0.45)
            for dx in (-0.34, 0.34):                             # gimbal struts
                add_rod(NB, (sx + dx, sy, 0.0), (sx + dx * 0.62, sy, -0.16), 0.022, sides=6)
    for sx in (-2.6, 2.6):
        add_bell(NB, glow, sx, 0.0, 0.0, 0.11, 0.24, segs=16, throat=0.45)
    for sy in (-0.75, 0.75):                                     # thrust-frame beams
        add_box(NB, (0.0, sy, -0.035), (2.2, 0.08, 0.07), bev=0.01)
    for sx in (-1.45, 1.45):
        add_box(NB, (sx, 0.0, -0.035), (0.08, 1.0, 0.07), bev=0.01)


def _core(bms):
    """Dark inner hull: shows through the 0.02 m panel seams and window recesses."""
    H = bms["HeatShield"]
    add_frustum(H, Z_SKIRT - 0.02, Z_WALL, HX - PLATE, HY - PLATE, HX - PLATE, HY - PLATE)
    add_frustum(H, Z_WALL, Z_TOP - 0.03, HX - PLATE, HY - PLATE,
                HX - SHOULDER - 0.02, HY - SHOULDER - 0.02)


# --------------------------------------------------------------------------
# mid deck: armor plates, window band, doors
# --------------------------------------------------------------------------
def _plates_long(bms):
    W, G = bms["HullWhite"], bms["HullGrey"]
    for face in "FB":
        for k in range(8):
            u0, u1 = -HX + 0.8 * k, -HX + 0.8 * (k + 1)
            plate(G, face, u0, u1, Z_SKIRT, 1.30)
            plate(G, face, u0, u1, 1.30, WIN_Z0)
            plate(G, face, u0, u1, WIN_Z1, 1.90)
            plate(G, face, u0, u1, 1.90, 2.30)
            plate(W, face, u0, u1, 2.30, Z_WALL)
        us = sorted(wx if face == "F" else -wx for wx in WIN_XS)
        edges = [-HX]
        for u in us:
            edges += [u - WIN_W * 0.5, u + WIN_W * 0.5]
        edges.append(HX)
        for a, b in zip(edges[0::2], edges[1::2]):                # mullions between windows
            plate(G, face, a, b, WIN_Z0, WIN_Z1)


def _hazard_bar(bms, face, u0, u1, z0, z1, vertical, lift=0.02, thick=0.09):
    Y, K = bms["HazardYellow"], bms["HeatShield"]
    length = (z1 - z0) if vertical else (u1 - u0)
    k = max(2, int(round(length / 0.16)))
    for i in range(k):
        bm = Y if i % 2 == 0 else K
        a, b = i / k, (i + 1) / k
        if vertical:
            plate(bm, face, u0, u1, z0 + a * length, z0 + b * length, gap=0.0, thick=thick, lift=lift, bev=0.004)
        else:
            plate(bm, face, u0 + a * length, u0 + b * length, z0, z1, gap=0.0, thick=thick, lift=lift, bev=0.004)


def _plates_ends(bms):
    W, G, NB, K = bms["HullWhite"], bms["HullGrey"], bms["NozzleBell"], bms["HeatShield"]
    for face in "LR":
        n, t, d = FACES[face]
        rot = _frame(n, t)
        for a, b in ((-1.70, -1.125), (-1.125, -0.55), (0.55, 1.125), (1.125, 1.70)):
            plate(G, face, a, b, Z_SKIRT, 1.30)
            plate(G, face, a, b, 1.30, 1.90)
            plate(G, face, a, b, 1.90, 2.30)
            plate(W, face, a, b, 2.30, Z_WALL)
        for a, b in ((-0.55, 0.0), (0.0, 0.55)):
            plate(G, face, a, b, Z_SKIRT, 1.30)
        plate(W, face, -0.55, 0.55, DOOR_Z1 + 0.10, Z_WALL)
        # hazard door frame (jambs + header) and sill
        for s in (-1.0, 1.0):
            _hazard_bar(bms, face, s * 0.45 if s > 0 else -0.55, 0.55 if s > 0 else -0.45,
                        DOOR_Z0, DOOR_Z1, True)
        _hazard_bar(bms, face, -0.55, 0.55, DOOR_Z1, DOOR_Z1 + 0.10, False)
        _hazard_bar(bms, face, -0.62, 0.62, DOOR_Z0 - 0.06, DOOR_Z0, False, lift=0.17, thick=0.25)
        # sliding leaves, vision panels, grab bars
        for a, b in ((-0.45, 0.0), (0.0, 0.45)):
            plate(G, face, a, b, DOOR_Z0, DOOR_Z1, gap=0.012, thick=0.04, lift=-0.012)
            uc = (a + b) * 0.5
            add_box(bms["GlassDark"], fp(face, uc, 2.35, 0.003), (0.22, 0.34, 0.012), rot, 0.0)
            add_box(K, fp(face, uc, 2.35, -0.002), (0.27, 0.39, 0.012), rot, 0.004)
            add_rod(K, fp(face, uc + (0.12 if a < 0 else -0.12), 1.75, 0.02),
                    fp(face, uc + (0.12 if a < 0 else -0.12), 2.05, 0.02), 0.014, sides=6)
            for zz in (1.55, 1.95):
                add_box(K, fp(face, uc, zz, -0.006), (0.40, 0.05, 0.014), rot, 0.003)
        add_box(NB, fp(face, 0.0, DOOR_Z0 - 0.075, -0.03), (1.10, 0.03, 0.10), rot, 0.004)


def _windows(bms, glow):
    G, K, GL = bms["HullGrey"], bms["HeatShield"], bms["GlassDark"]
    zc = (WIN_Z0 + WIN_Z1) * 0.5
    for face in "FB":
        n, t, d = FACES[face]
        rot = _frame(n, t)
        for wx in WIN_XS:
            u = wx if face == "F" else -wx
            hw = WIN_W * 0.5
            for a0, a1, b0, b1 in ((-hw - 0.04, hw + 0.04, WIN_Z0 - 0.04, WIN_Z0),
                                   (-hw - 0.04, hw + 0.04, WIN_Z1, WIN_Z1 + 0.03),
                                   (-hw - 0.04, -hw, WIN_Z0, WIN_Z1), (hw, hw + 0.04, WIN_Z0, WIN_Z1)):
                add_box(K, fp(face, u + (a0 + a1) * 0.5, (b0 + b1) * 0.5, -0.003),
                        (a1 - a0, b1 - b0, 0.03), rot, 0.005)
            add_box(GL, fp(face, u, zc, -0.058), (WIN_W, WIN_Z1 - WIN_Z0, 0.008), rot, 0.0)
            add_box(glow, fp(face, u, 1.725, -0.050), (WIN_W - 0.02, 0.21, 0.004), rot, 0.0)
            for du in (-0.11, 0.0, 0.11):
                add_box(K, fp(face, u + du, zc, -0.040), (0.03, WIN_Z1 - WIN_Z0, 0.014), rot, 0.0)
            for zz in (1.56, 1.72):
                add_box(K, fp(face, u, zz, -0.042), (WIN_W, 0.03, 0.012), rot, 0.0)


def _rivets(bms):
    R = bms["HullGrey"]

    def skip_long(u, z):
        if WIN_Z0 - 0.06 < z < WIN_Z1 + 0.06:
            return True
        if 1.80 < z < 2.24:                       # keep the ELV / 02 stencils clean
            return abs(u + 2.0) < 0.48 or abs(u - 1.9) < 0.34
        return False

    def skip_end(u, z):
        if abs(u) < 0.62 and DOOR_Z0 - 0.08 < z < DOOR_Z1 + 0.14:
            return True
        return 1.68 < z < 2.12 and 0.70 < abs(u) < 1.54

    for face in "FB":
        for k in range(9):
            u = -HX + 0.8 * k
            for s in (-0.05, 0.05):
                if abs(u + s) > HX - 0.04:
                    continue
                rivet_line(R, face, u + s, Z_SKIRT + 0.09, u + s, Z_WALL - 0.09, skip=skip_long)
        for z in (Z_SKIRT, 1.30, 1.90, 2.30):
            for s in (-0.05, 0.05):
                rivet_line(R, face, -HX + 0.09, z + s, HX - 0.09, z + s, skip=skip_long)
        rivet_line(R, face, -HX + 0.12, Z_SKIRT - 0.03, HX - 0.12, Z_SKIRT - 0.03, step=0.25, out=0.055)
    for face in "LR":
        for u in (-1.64, -1.175, -1.075, 1.075, 1.175, 1.64):
            rivet_line(R, face, u, Z_SKIRT + 0.09, u, Z_WALL - 0.09, skip=skip_end)
        for z in (Z_SKIRT, 1.30, 1.90, 2.30):
            for s in (-0.05, 0.05):
                rivet_line(R, face, -HY + 0.09, z + s, HY - 0.09, z + s, skip=skip_end)
        rivet_line(R, face, -HY + 0.12, Z_SKIRT - 0.03, HY - 0.12, Z_SKIRT - 0.03, step=0.25, out=0.055)


# --------------------------------------------------------------------------
# upper deck: chamfered roof, clamp rails, antennas, hatches, docking ring
# --------------------------------------------------------------------------
def _roof(bms, variant):
    W, G, K = bms["HullWhite"], bms["HullGrey"], bms["HeatShield"]
    for face in "FBLR":
        n, t, d = FACES[face]
        lim = HX if face in "FB" else HY
        # half-panel offset: seams line up with the flat roof panels and leave the
        # centre of the front shoulder clear for the "02" stencil
        cuts = [-lim] + ([-2.8 + 0.8 * i for i in range(8)] if face in "FB" else [-0.8, 0.0, 0.8]) + [lim]
        sn = (n + UP).normalized()
        f = (lim - SHOULDER) / lim
        for a, b in zip(cuts, cuts[1:]):
            u0, u1 = a + SEAM * 0.5, b - SEAM * 0.5
            add_slab(W, [fp(face, u0, Z_WALL), fp(face, u1, Z_WALL),
                         fp(face, u1 * f, Z_TOP), fp(face, u0 * f, Z_TOP)], sn, 0.035)
    for i in range(7):
        for j in range(3):
            add_box(W, (-2.8 + 0.8 * i + 0.4, -1.3 + (2.6 / 3) * (j + 0.5), Z_TOP - 0.015),
                    (0.78, 2.6 / 3 - 0.02, 0.03), bev=0.006)
    for sy in (-1.35, 1.35):                                     # roof-edge drip trim
        add_box(G, (0.0, sy, Z_TOP - 0.012), (5.76, 0.08, 0.034), bev=0.006)
    for sx in (-2.85, 2.85):
        add_box(G, (sx, 0.0, Z_TOP - 0.012), (0.08, 2.62, 0.034), bev=0.006)
    for sy in (-1.10, 1.10):                                     # gantry clamp rails
        add_box(K, (0.0, sy, 3.62), (5.6, 0.12, 0.12), bev=0.012)
        for x in (-2.6, -1.3, 0.0, 1.3, 2.6):
            add_box(G, (x, sy, 3.615), (0.18, 0.22, 0.07), bev=0.006)
            add_rod(K, (x, sy - 0.13, 3.64), (x, sy + 0.13, 3.64), 0.02, sides=6)
        for x in (-2.72, 2.72):                                  # tether anchor lugs
            add_box(G, (x, sy, 3.70), (0.12, 0.16, 0.18), bev=0.01)
            add_rod(K, (x, sy - 0.10, 3.74), (x, sy + 0.10, 3.74), 0.03, sides=8)
    for x, y in ((-2.2, 0.9), (-1.4, 0.9)):                      # whip antennas
        add_rod(K, (x, y, Z_TOP), (x, y, Z_TOP + 0.10), 0.045, sides=10)
        add_rod(K, (x, y, Z_TOP + 0.10), (x, y, Z_TOP + 0.30), 0.02, sides=8, r2=0.014)
        add_rod(K, (x, y, Z_TOP + 0.30), (x + (0.05 if x < -2 else -0.05), y, Z_TOP + 1.20), 0.012,
                sides=6, r2=0.006)
    for x, y, w in ((-2.0, -0.45, 0.6), (1.2, -0.45, 0.6), (1.2, 0.45, 0.6)):   # roof hatch boxes
        add_box(G, (x, y, Z_TOP + 0.09), (w, 0.5, 0.18), bev=0.015)
        add_box(K, (x, y, Z_TOP + 0.185), (w - 0.10, 0.40, 0.012), bev=0.003)
        for dx in (-0.2, 0.2):
            add_rod(K, (x + dx, y - 0.17, Z_TOP + 0.19), (x + dx, y + 0.17, Z_TOP + 0.19), 0.014, sides=6)
    for k in range(24):                                          # roof docking ring
        a, b = k * math.tau / 24, (k + 1) * math.tau / 24
        add_rod(K, (0.25 * math.cos(a), 0.25 * math.sin(a), Z_TOP + 0.03),
                (0.25 * math.cos(b), 0.25 * math.sin(b), Z_TOP + 0.03), 0.035, sides=8)
    add_rod(G, (0.0, 0.0, Z_TOP - 0.01), (0.0, 0.0, Z_TOP + 0.02), 0.31, sides=24)
    for k in range(4):
        a = k * math.tau / 4 + math.tau / 8
        add_box(K, (0.33 * math.cos(a), 0.33 * math.sin(a), Z_TOP + 0.025), (0.10, 0.07, 0.05), bev=0.006)
    for x in (-2.2, 2.2):                                        # roof handrail along the rear edge
        add_rod(G, (x, 1.30, Z_TOP + 0.02), (x, 1.30, Z_TOP + 0.40), 0.018, sides=6)
    add_rod(G, (-2.2, 1.30, Z_TOP + 0.40), (2.2, 1.30, Z_TOP + 0.40), 0.018, sides=6)


def _column(bms):
    """Front-right hydraulic / umbilical machinery column (the bright column in f047)."""
    W, G, K, NB = bms["HullWhite"], bms["HullGrey"], bms["HeatShield"], bms["NozzleBell"]
    cx, cy = COLUMN
    add_box(W, (cx, cy, 1.95), (0.35, 0.30, 2.70), bev=0.02)                       # z 0.6 .. 3.3
    add_box(G, (cx, cy - 0.155, 1.95), (0.20, 0.02, 2.50), bev=0.004)              # service cover
    for z in (0.95, 1.60, 2.25, 2.90):                                             # 4 ring clamps
        add_box(K, (cx, cy, z), (0.41, 0.36, 0.07), bev=0.01)
        for sx in (-1.0, 1.0):
            add_rod(NB, (cx + sx * 0.215, cy - 0.10, z), (cx + sx * 0.215, cy + 0.10, z), 0.016, sides=6)
    for z in (1.25, 2.55):                                                         # 2 hose stubs
        add_rod(K, (cx, cy - 0.15, z), (cx, cy - 0.30, z), 0.055, sides=10)
        add_rod(NB, (cx, cy - 0.28, z), (cx, cy - 0.32, z), 0.075, sides=10)
        add_polyline(K, [(cx, cy - 0.31, z), (cx - 0.03, cy - 0.42, z - 0.06),
                         (cx - 0.08, cy - 0.44, z - 0.22), (cx - 0.10, cy - 0.40, z - 0.42)], 0.04, sides=8)
    add_box(K, (cx, cy, 0.62), (0.46, 0.42, 0.08), bev=0.012)                      # foot bracket
    add_box(K, (cx, cy, 3.31), (0.43, 0.38, 0.06), bev=0.012)                      # cap
    add_box(G, (cx, cy + 0.17, 1.95), (0.24, 0.06, 2.40), bev=0.006)               # hull stand-off web


def _markings(bms):
    S, O = bms["StencilCharcoal"], bms["StripeOrange"]
    for face in "FB":
        n, t, d = FACES[face]
        stencil(S, "ELV", fp(face, -2.0, 2.02), t, UP, n)
        stencil(S, "02", fp(face, 1.90, 2.02), t, UP, n)      # clear of the column at x = 2.2
        add_box(O, fp(face, 0.0, 1.28, 0.003), (2 * HX - 0.02, 0.06, 0.006), _frame(n, t), 0.0)
    for face, text in (("L", "ELV"), ("R", "02")):
        n, t, d = FACES[face]
        stencil(S, text, fp(face, 1.12 if face == "L" else -1.12, 1.90), t, UP, n, cap=0.30)
        add_box(O, fp(face, 0.0, 1.28, 0.003), (2 * HY - 0.02, 0.06, 0.006), _frame(n, t), 0.0)
    # "02" on the front roof-edge bevel (45 deg shoulder), text upright on the slope
    n = Vector((0.0, -1.0, 1.0)).normalized()
    up = Vector((0.0, 1.0, 1.0)).normalized()
    stencil(S, "02", Vector((0.0, -(HY - SHOULDER * 0.5), Z_WALL + SHOULDER * 0.5)), (1, 0, 0), up, n,
            cap=0.30)


def _details(bms):
    """Layered mid-deck dressing: grab rails, lamps, vents, valve wheels, junction boxes."""
    G, K, NB, W, Y = (bms["HullGrey"], bms["HeatShield"], bms["NozzleBell"],
                      bms["HullWhite"], bms["HazardYellow"])
    for face in "FB":
        n, t, d = FACES[face]
        rot = _frame(n, t)
        for u in (-2.4, -0.8, 0.8, 2.4):                                  # under-window grab rail
            add_rod(NB, fp(face, u - 0.22, 1.36, 0.05), fp(face, u + 0.22, 1.36, 0.05), 0.014, sides=6)
            for du in (-0.22, 0.22):
                add_rod(NB, fp(face, u + du, 1.36, 0.0), fp(face, u + du, 1.36, 0.05), 0.012, sides=6)
        for u in (-3.0, 3.0):                                             # louvered vent grilles
            for k in range(5):
                add_box(K, fp(face, u, 1.00 + 0.045 * k, 0.012), (0.34, 0.022, 0.03), rot, 0.003)
            add_box(G, fp(face, u, 1.09, 0.004), (0.40, 0.28, 0.012), rot, 0.004)
        for u in (-1.2, 1.2):                                             # valve wheels + junction box
            c = fp(face, u, 1.10, 0.045)
            for k in range(8):
                a, b = k * math.tau / 8, (k + 1) * math.tau / 8
                add_rod(Y, c + t * 0.085 * math.cos(a) + UP * 0.085 * math.sin(a),
                        c + t * 0.085 * math.cos(b) + UP * 0.085 * math.sin(b), 0.011, sides=6)
            for k in range(4):
                a = k * math.tau / 4
                add_rod(Y, c, c + t * 0.085 * math.cos(a) + UP * 0.085 * math.sin(a), 0.008, sides=6)
            add_rod(NB, fp(face, u, 1.10, 0.0), c, 0.016, sides=6)
            add_box(G, fp(face, u + 0.30, 1.10, 0.02), (0.22, 0.20, 0.05), rot, 0.008)
            add_polyline(K, [fp(face, u + 0.30, 1.00, 0.02), fp(face, u + 0.30, 0.93, 0.03),
                             fp(face, u + 0.18, 0.92, 0.02)], 0.014, sides=6)
        for u in (-2.0, 0.0, 2.0):                                        # upper marker lamps
            add_box(K, fp(face, u, 2.66, 0.012), (0.16, 0.09, 0.03), rot, 0.006)
            add_box(W, fp(face, u, 2.66, 0.03), (0.11, 0.05, 0.012), rot, 0.003)
    for face in "LR":
        n, t, d = FACES[face]
        rot = _frame(n, t)
        for u in (-1.40, 1.40):                                           # end-cap corner gussets
            add_box(K, fp(face, u, 2.75, 0.006), (0.30, 0.42, 0.012), rot, 0.004)
            for dz in (-0.14, 0.0, 0.14):
                add_box(G, fp(face, u, 2.75 + dz, 0.016), (0.24, 0.05, 0.012), rot, 0.003)


# --------------------------------------------------------------------------
# assembly
# --------------------------------------------------------------------------
def _merge(bms, keys, mats, name, recalc=True):
    out = bmesh.new()
    for idx, key in enumerate(keys):
        bm = bms[key]
        if recalc:
            bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        tmp = bpy.data.meshes.new("_ec_tmp_" + key)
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
    for key in keys:
        me.materials.append(mats[key])
    me.update()
    return me


def build_elevator_cabin(ctx, variant=0):
    """Build ELV-02 at the origin (hull bottom center z = 0, front face on -Y)."""
    mats = _materials()
    bms = {k: bmesh.new() for k in MATS}
    glow = {k: bmesh.new() for k in GLOW_MATS}
    _lower(bms, glow["NozzleGlow"])
    _core(bms)
    _plates_long(bms)
    _plates_ends(bms)
    _windows(bms, glow["InteriorGlow"])
    _rivets(bms)
    _roof(bms, variant)
    _column(bms)
    _markings(bms)
    _details(bms)

    col = bpy.data.collections.new("ElevatorCabin")
    solid = bpy.data.objects.new("ElevatorCabin", _merge(bms, MATS, mats, "ElevatorCabin"))
    col.objects.link(solid)
    solid["c3d_lod"] = "L2"
    solid["c3d_provenance"] = "observed"

    g = bpy.data.objects.new("ElevatorCabin_Glow", _merge(glow, GLOW_MATS, mats, "ElevatorCabin_Glow", False))
    col.objects.link(g)
    g.parent = solid
    g["c3d_lod"] = "L2"
    g["c3d_provenance"] = "observed"
    g["c3d_emissive"] = True

    col["variant"] = variant
    assets = getattr(ctx, "assets", None)
    if isinstance(assets, dict):
        assets["elevator_cabin"] = col
    return col
