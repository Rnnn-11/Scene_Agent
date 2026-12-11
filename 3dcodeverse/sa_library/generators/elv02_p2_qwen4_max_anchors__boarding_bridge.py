"""ELV-02 Ground Launch Complex — elevated crew boarding bridge (asset).

Built at origin: deck TOP at local z=0, span +X 0..1.52 (inner/cabin end at
x=0, outer/tower end at x=1.52), width Y -0.175..+0.175. Facing -Y.
Zone owns placement / retraction animation. Hoses live in a separate child
mesh named ``hoses`` so the zone can hide them at t=3.4s independently.

Meshes (4): deck_truss (deck + hazard strips + Warren truss + rollers +
bellows collar + hose connector hardware), rails, hoses, mast.
"""

import math
import bpy
import bmesh
from mathutils import Vector, Matrix

SPAN = 1.52
HALF_W = 0.175
RAIL_TOP = 0.154          # EXACT calibration reference above deck top
TRUSS_BOT = -0.15


# ---------------------------------------------------------------- materials
def _base_mat(name, color, metallic, rough):
    m = bpy.data.materials.new(name)
    b = m.node_tree.nodes.get("Principled BSDF")
    b.inputs["Base Color"].default_value = (color[0], color[1], color[2], 1.0)
    b.inputs["Metallic"].default_value = metallic
    b.inputs["Roughness"].default_value = rough
    return m, b


def _noise_bump(m, b, scale=45.0, dist=0.0015, rough_var=0.08):
    nt = m.node_tree
    n = nt.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = scale
    n.inputs["Detail"].default_value = 3.0
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.6
    bump.inputs["Distance"].default_value = dist
    nt.links.new(n.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["To Min"].default_value = b.inputs["Roughness"].default_value - rough_var
    mr.inputs["To Max"].default_value = b.inputs["Roughness"].default_value + rough_var
    nt.links.new(n.outputs["Fac"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], b.inputs["Roughness"])


def _grating_bump(m, b):
    """Bar grating: triangle-wave bars every 0.03 m in X and Y, depth 0.004."""
    nt = m.node_tree
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])
    outs = []
    for axis in ("X", "Y"):
        mul = nt.nodes.new("ShaderNodeMath"); mul.operation = 'MULTIPLY'
        mul.inputs[1].default_value = 1.0 / 0.03
        nt.links.new(sep.outputs[axis], mul.inputs[0])
        pp = nt.nodes.new("ShaderNodeMath"); pp.operation = 'PINGPONG'
        pp.inputs[1].default_value = 0.5
        nt.links.new(mul.outputs[0], pp.inputs[0])
        outs.append(pp.outputs[0])
    mx = nt.nodes.new("ShaderNodeMath"); mx.operation = 'MAXIMUM'
    nt.links.new(outs[0], mx.inputs[0]); nt.links.new(outs[1], mx.inputs[1])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 1.0
    bump.inputs["Distance"].default_value = 0.004
    nt.links.new(mx.outputs[0], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])


def _spiral_bump(m, b):
    """Spiral wrap on cryo hose: phase = x*freq + atan2(z, y)."""
    nt = m.node_tree
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])
    ang = nt.nodes.new("ShaderNodeMath"); ang.operation = 'ARCTAN2'
    nt.links.new(sep.outputs["Z"], ang.inputs[0])
    nt.links.new(sep.outputs["Y"], ang.inputs[1])
    mul = nt.nodes.new("ShaderNodeMath"); mul.operation = 'MULTIPLY'
    mul.inputs[1].default_value = 140.0
    nt.links.new(sep.outputs["X"], mul.inputs[0])
    add = nt.nodes.new("ShaderNodeMath"); add.operation = 'ADD'
    nt.links.new(mul.outputs[0], add.inputs[0]); nt.links.new(ang.outputs[0], add.inputs[1])
    sine = nt.nodes.new("ShaderNodeMath"); sine.operation = 'SINE'
    nt.links.new(add.outputs[0], sine.inputs[0])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.8
    bump.inputs["Distance"].default_value = 0.0025
    nt.links.new(sine.outputs[0], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])


def _materials():
    mats = {}
    m, b = _base_mat("bb_steel", (0.30, 0.31, 0.33), 0.8, 0.5)
    _noise_bump(m, b); mats["steel"] = m
    m, b = _base_mat("bb_deck_grate", (0.30, 0.31, 0.33), 0.8, 0.5)
    _grating_bump(m, b); mats["deck"] = m
    m, b = _base_mat("bb_hazard", (0.65, 0.50, 0.06), 0.1, 0.55)
    _noise_bump(m, b, scale=30.0, dist=0.001, rough_var=0.1); mats["hazard"] = m
    m, b = _base_mat("bb_rubber", (0.06, 0.06, 0.065), 0.0, 0.8)
    _noise_bump(m, b, scale=18.0, dist=0.002, rough_var=0.06); mats["rubber"] = m
    m, b = _base_mat("bb_cryo_hose", (0.75, 0.77, 0.79), 0.05, 0.6)
    _spiral_bump(m, b); mats["cryo"] = m
    m, b = _base_mat("bb_power_hose", (0.45, 0.35, 0.06), 0.05, 0.65)
    _noise_bump(m, b, scale=60.0, dist=0.0015); mats["power"] = m
    m, b = _base_mat("bb_lamp_warm", (1.0, 0.62, 0.25), 0.0, 0.4)
    b.inputs["Emission Color"].default_value = (1.0, 0.62, 0.25, 1.0)
    b.inputs["Emission Strength"].default_value = 6.0
    mats["lamp"] = m
    return mats


# ---------------------------------------------------------------- bmesh helpers
def _box(bm, cx, cy, cz, sx, sy, sz, mi):
    res = bmesh.ops.create_cube(bm, size=1.0)
    verts = res["verts"]
    mtx = Matrix.Translation((cx, cy, cz)) @ Matrix.Diagonal((sx, sy, sz, 1.0))
    bmesh.ops.transform(bm, matrix=mtx, verts=verts)
    for f in bm.faces:
        if all(v in verts for v in f.verts):
            f.material_index = mi
    return verts


def _tube(bm, pts, radius, segs, mi, caps=True):
    """Sweep a circle along a polyline; bridge rings, optional end caps."""
    rings = []
    n = len(pts)
    for i, p in enumerate(pts):
        t = (pts[min(i + 1, n - 1)] - pts[max(i - 1, 0)]).normalized()
        up = Vector((0.0, 0.0, 1.0))
        if abs(t.dot(up)) > 0.9:
            up = Vector((1.0, 0.0, 0.0))
        nx = t.cross(up).normalized()
        ny = t.cross(nx).normalized()
        ring = []
        for k in range(segs):
            a = 2.0 * math.pi * k / segs
            ring.append(bm.verts.new(p + radius * (math.cos(a) * nx + math.sin(a) * ny)))
        rings.append(ring)
    for i in range(n - 1):
        for k in range(segs):
            k2 = (k + 1) % segs
            f = bm.faces.new((rings[i][k], rings[i][k2], rings[i + 1][k2], rings[i + 1][k]))
            f.material_index = mi
    if caps:
        f = bm.faces.new(tuple(reversed(rings[0]))); f.material_index = mi
        f = bm.faces.new(tuple(rings[-1])); f.material_index = mi


def _cyl(bm, p0, p1, radius, segs, mi):
    _tube(bm, [Vector(p0), Vector(p1)], radius, segs, mi)


def _finish(bm, name, mats, col, lod="L1"):
    bm.normal_update()
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for m in mats:
        me.materials.append(m)
    obj = bpy.data.objects.new(name, me)
    obj["c3d_lod"] = lod
    obj["c3d_provenance"] = "observed"
    col.objects.link(obj)
    return obj


# ---------------------------------------------------------------- components
def _deck_truss(col, M):
    bm = bmesh.new()
    steel, deck, haz, rub = (M["steel"], M["deck"], M["hazard"], M["rubber"])
    mats = [steel, deck, haz, rub]
    S, D, H, R = 0, 1, 2, 3
    # grated deck plate, top exactly z=0
    _box(bm, SPAN / 2, 0.0, -0.015, SPAN, 2 * HALF_W, 0.03, D)
    # yellow hazard edge strips along both long edges
    for sy in (-1, 1):
        _box(bm, SPAN / 2, sy * (HALF_W - 0.015), 0.001, SPAN, 0.03, 0.002, H)
    # under-deck cross slats every 0.19
    for i in range(9):
        x = 0.02 + i * 0.185
        _box(bm, x, 0.0, -0.036, 0.02, 0.33, 0.012, S)
    # Warren truss: 0.12 deep, chords 0.025 sq at y=+-0.15
    for sy in (-1, 1):
        y = sy * 0.15
        _box(bm, SPAN / 2, y, -0.0425, SPAN, 0.025, 0.025, S)   # top chord
        _box(bm, SPAN / 2, y, -0.1375, SPAN, 0.025, 0.025, S)   # bottom chord
        nodes = [i * 0.19 for i in range(8)] + [SPAN]
        for i in range(len(nodes) - 1):
            x0, x1 = nodes[i], nodes[i + 1]
            if i % 2 == 0:
                p0, p1 = (x0, y, -0.1375), (x1, y, -0.0425)
            else:
                p0, p1 = (x0, y, -0.0425), (x1, y, -0.1375)
            _cyl(bm, p0, p1, 0.010, 8, S)
        # end verticals + node gusset plates
        for x in (0.0125, SPAN - 0.0125):
            _box(bm, x, y, -0.09, 0.025, 0.025, 0.12, S)
        for x in nodes[1:-1]:
            _box(bm, x, y + sy * 0.016, -0.0425, 0.035, 0.006, 0.045, S)
    # support rollers at outer end (axis along Y) + brackets
    for sy in (-1, 1):
        y = sy * 0.10
        _cyl(bm, (1.45, y - 0.022, -0.18), (1.45, y + 0.022, -0.18), 0.03, 14, S)
        _box(bm, 1.45, y + sy * 0.030, -0.165, 0.05, 0.012, 0.06, S)
    # hose connector hardware blocks (hose endpoints embed into these)
    for sy in (-1, 1):
        y = sy * 0.09
        _box(bm, 0.06, y, -0.10, 0.09, 0.085, 0.085, S)   # inner connector
        _box(bm, 1.40, y, -0.10, 0.07, 0.08, 0.08, S)     # outer anchor
        _cyl(bm, (0.06, y, -0.055), (0.06, y, -0.045), 0.02, 8, H)  # coupling ring
    # accordion bellows collar at inner end: 5 ribs, 0.40 x 0.42, depth 0.10
    cz = 0.06
    rings = []
    for i in range(6):
        x = -0.02 * i
        sc = 1.0 if i % 2 == 0 else 0.86
        hy, hz = 0.20 * sc, 0.21 * sc
        ring = [bm.verts.new((x, -hy, cz - hz)), bm.verts.new((x, hy, cz - hz)),
                bm.verts.new((x, hy, cz + hz)), bm.verts.new((x, -hy, cz + hz))]
        rings.append(ring)
    for i in range(5):
        for k in range(4):
            k2 = (k + 1) % 4
            f = bm.faces.new((rings[i][k], rings[i][k2], rings[i + 1][k2], rings[i + 1][k]))
            f.material_index = R
    f = bm.faces.new(tuple(rings[-1])); f.material_index = R   # sealed far cap
    # mounting flange frame + bolt heads at x=0
    _box(bm, 0.004, 0.0, cz - 0.225, 0.016, 0.46, 0.03, S)
    _box(bm, 0.004, 0.0, cz + 0.225, 0.016, 0.46, 0.03, S)
    for sy in (-1, 1):
        _box(bm, 0.004, sy * 0.215, cz, 0.016, 0.03, 0.42, S)
    for by, bz in ((-0.215, cz - 0.225), (0.215, cz - 0.225), (-0.215, cz + 0.225),
                   (0.215, cz + 0.225), (0.0, cz - 0.225), (0.0, cz + 0.225),
                   (-0.215, cz), (0.215, cz)):
        _cyl(bm, (0.012, by, bz), (0.020, by, bz), 0.008, 6, S)
    return _finish(bm, "deck_truss", mats, col)


def _rails(col, M):
    bm = bmesh.new()
    mats = [M["steel"], M["hazard"]]
    S = 0
    for sy in (-1, 1):
        y = sy * 0.169
        # 6 posts per side, every 0.30, tops meet rail underside
        for i in range(6):
            x = 0.01 + i * 0.30
            _box(bm, x, y, (RAIL_TOP - 0.010) / 2, 0.012, 0.012, RAIL_TOP - 0.010, S)
            _box(bm, x, y, 0.003, 0.026, 0.026, 0.006, S)      # base plate
        # top rail: top surface EXACTLY z=0.154 (calibration reference)
        _cyl(bm, (0.0, y, RAIL_TOP - 0.010), (SPAN, y, RAIL_TOP - 0.010), 0.010, 10, S)
        _cyl(bm, (0.0, y, 0.077), (SPAN, y, 0.077), 0.007, 8, S)  # mid rail
        _box(bm, SPAN / 2, sy * 0.172, 0.010, SPAN, 0.004, 0.020, S)  # toe plate
        # hazard kick band on toe plate outer face
        _box(bm, SPAN / 2, sy * 0.1745, 0.016, SPAN, 0.001, 0.006, 1)
    return _finish(bm, "rails", mats, col)


def _hoses(col, M, parent):
    bm = bmesh.new()
    mats = [M["cryo"], M["power"]]
    # catenary-style sag: outer anchor -> midspan low point -> inner connector
    for idx, (y, r, sag, segs) in enumerate(((-0.09, 0.035, -0.435, 10),
                                             (0.09, 0.030, -0.35, 10))):
        pts = []
        n = 36
        for i in range(n + 1):
            t = i / n
            x = 1.40 + (0.06 - 1.40) * t
            z = -0.10 + (sag - (-0.10)) * 4.0 * t * (1.0 - t)
            pts.append(Vector((x, y, z)))
        _tube(bm, pts, r, segs, idx)
        # midspan coupling clamp on cryo hose (reaches z=-0.47 envelope)
        if idx == 0:
            _box(bm, 0.73, y, sag - 0.012, 0.05, 0.085, 0.05, idx)
    obj = _finish(bm, "hoses", mats, col)
    obj.parent = parent
    return obj


def _mast(col, M, rng):
    bm = bmesh.new()
    mats = [M["steel"], M["lamp"], M["hazard"]]
    S, L, H = 0, 1, 2
    x, y = 1.45, 0.12
    _box(bm, x, y, 0.006, 0.07, 0.07, 0.012, S)                 # foot plate
    _cyl(bm, (x, y, 0.0), (x, y, 0.50), 0.02, 10, S)            # pole
    _cyl(bm, (x, y, 0.495), (x, y, 0.505), 0.026, 10, S)        # collar
    _box(bm, x, y, 0.505, 0.16, 0.03, 0.016, S)                 # crossarm
    tilt = 0.10 + 0.04 * rng.random()                           # deterministic variant
    for sx in (-1, 1):
        hx = x + sx * 0.055
        hz = 0.515
        _box(bm, hx, y - 0.005, hz, 0.06, 0.045, 0.048, S)      # housing
        _box(bm, hx, y - 0.030, hz - 0.002, 0.05, 0.004, 0.036, L)  # emissive lens, -Y
        _box(bm, hx, y - 0.012, hz + 0.020 + tilt * 0.01, 0.064, 0.055, 0.006, S)  # visor
        _cyl(bm, (hx, y + 0.018, hz), (hx, y + 0.030, hz), 0.010, 8, S)  # gland
    _box(bm, x, y + 0.032, 0.22, 0.05, 0.035, 0.07, S)          # junction box
    _box(bm, x, y + 0.051, 0.22, 0.03, 0.004, 0.045, H)         # warning label
    _cyl(bm, (x, y + 0.032, 0.185), (x, y + 0.032, 0.02), 0.006, 6, S)  # conduit
    obj = _finish(bm, "mast", mats, col)
    obj["c3d_emissive"] = True
    return obj


# ---------------------------------------------------------------- entry point
def build_boarding_bridge(ctx, variant=0) -> bpy.types.Collection:
    rng = ctx.rng(710 + int(variant))
    col = bpy.data.collections.new("BoardingBridge")
    M = _materials()
    deck = _deck_truss(col, M)
    _rails(col, M)
    _hoses(col, M, deck)
    _mast(col, M, rng)
    return col
