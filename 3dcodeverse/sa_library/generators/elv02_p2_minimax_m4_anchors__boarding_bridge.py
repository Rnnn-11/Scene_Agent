"""Asset `BoardingBridge` — elevated crew boarding catwalk (ELV-02 gantry).

Built at the origin: walking deck top at z = 0, length along X in [-0.76, +0.76]
(+X = bellows / cabin end, -X = tower / roller end), width 0.35, z in [-0.20, +0.42].

One root Empty `BoardingBridge` with 3 child meshes (structure, hoses, lamps) inside a
dedicated (unlinked) collection that zones instance.  All geometry is procedural bmesh.
"""

import math

import bmesh
import bpy
from mathutils import Vector

NAME = "BoardingBridge"

# ----------------------------------------------------------------------------- envelope
HX = 0.76            # half length
HY = 0.175           # half width
DECK_T = 0.035       # deck plate thickness
STR_Y = 0.150        # stringer centre line
STR_W = 0.05
STR_Z0, STR_Z1 = -0.135, -0.035
CHORD_Z = -0.160     # bottom chord axis
RAIL_Y = 0.168
RAIL_Z = 0.154       # exact 1.10 m guardrail
MID_Z = 0.080
POST_PITCH = 0.30
RIB_X = (-0.70, -0.35, 0.0, 0.35, 0.70)
BEL_X0, BEL_X1 = 0.70, 0.76
BEL_Z1 = 0.42
OPEN_HY = 0.13       # bellows opening 0.26 wide
MAST_X, MAST_Y, MAST_Z = -0.70, 0.19, 0.40

# material slots (structure mesh)
M_STEEL, M_GRATE, M_HAZ, M_DARK, M_RAIL = range(5)
# hose mesh slots
H_DARK, H_CRYO, H_CLAMP = range(3)
# lamp mesh slots
L_EMIT, L_HOUSING = range(2)


# ----------------------------------------------------------------------------- materials
def _principled(mat):
    nt = mat.node_tree
    node = nt.nodes.get("Principled BSDF")
    if node is None:
        node = nt.nodes.new("ShaderNodeBsdfPrincipled")
    return nt, node


def _make_material(name, rgb, metallic, rough, emit=None, strength=0.0, weather=0.0,
                   bump=0.0, rough_var=0.10, scale=14.0, stripes=False):
    """Layered PBR: object-space noise -> albedo weathering, roughness breakup, bump."""
    mat = bpy.data.materials.new(name)
    nt, bsdf = _principled(mat)
    bsdf.inputs["Base Color"].default_value = (rgb[0], rgb[1], rgb[2], 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = rough
    if emit is not None:
        bsdf.inputs["Emission Color"].default_value = (emit[0], emit[1], emit[2], 1.0)
        bsdf.inputs["Emission Strength"].default_value = strength
    if stripes:                                   # 45 deg yellow / black hazard band
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        add = nt.nodes.new("ShaderNodeMath")
        add.operation = 'ADD'
        div = nt.nodes.new("ShaderNodeMath")
        div.operation = 'DIVIDE'
        div.inputs[1].default_value = 0.045
        fr = nt.nodes.new("ShaderNodeMath")
        fr.operation = 'FRACT'
        lt = nt.nodes.new("ShaderNodeMath")
        lt.operation = 'LESS_THAN'
        lt.inputs[1].default_value = 0.5
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = 'RGBA'
        mix.inputs[6].default_value = (0.035, 0.035, 0.04, 1.0)
        mix.inputs[7].default_value = (rgb[0], rgb[1], rgb[2], 1.0)
        nt.links.new(tc.outputs["Object"], sep.inputs[0])
        nt.links.new(sep.outputs[0], add.inputs[0])
        nt.links.new(sep.outputs[2], add.inputs[1])
        nt.links.new(add.outputs[0], div.inputs[0])
        nt.links.new(div.outputs[0], fr.inputs[0])
        nt.links.new(fr.outputs[0], lt.inputs[0])
        nt.links.new(lt.outputs[0], mix.inputs[0])
        nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])
    if weather > 0.0 or bump > 0.0 or rough_var > 0.0:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        nz = nt.nodes.new("ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = scale
        nz.inputs["Detail"].default_value = 5.0
        nz.inputs["Roughness"].default_value = 0.6
        nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
        if weather > 0.0:
            mr = nt.nodes.new("ShaderNodeMapRange")
            mr.inputs["From Min"].default_value = 0.34
            mr.inputs["From Max"].default_value = 0.70
            nt.links.new(nz.outputs["Fac"], mr.inputs["Value"])
            mix = nt.nodes.new("ShaderNodeMix")
            mix.data_type = 'RGBA'
            k = 1.0 - weather
            mix.inputs[6].default_value = (rgb[0], rgb[1], rgb[2], 1.0)
            mix.inputs[7].default_value = (rgb[0] * k, rgb[1] * k, rgb[2] * k, 1.0)
            nt.links.new(mr.outputs["Result"], mix.inputs[0])
            nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])
        if rough_var > 0.0:
            mr2 = nt.nodes.new("ShaderNodeMapRange")
            mr2.inputs["From Min"].default_value = 0.30
            mr2.inputs["From Max"].default_value = 0.70
            mr2.inputs["To Min"].default_value = max(0.05, rough - rough_var)
            mr2.inputs["To Max"].default_value = min(1.0, rough + rough_var)
            nt.links.new(nz.outputs["Fac"], mr2.inputs["Value"])
            nt.links.new(mr2.outputs["Result"], bsdf.inputs["Roughness"])
        if bump > 0.0:
            bp = nt.nodes.new("ShaderNodeBump")
            bp.inputs["Strength"].default_value = bump
            bp.inputs["Distance"].default_value = 0.004
            nt.links.new(nz.outputs["Fac"], bp.inputs["Height"])
            nt.links.new(bp.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def _materials():
    return {
        "steel": _make_material("M_BridgeSteel", (0.38, 0.40, 0.42), 0.8, 0.45,
                                weather=0.22, bump=0.10),
        "grate": _make_material("M_Grate", (0.14, 0.15, 0.16), 0.6, 0.6,
                                weather=0.18, bump=0.25, scale=60.0),
        "hazard": _make_material("M_HazardYellow", (0.85, 0.65, 0.05), 0.0, 0.5,
                                 bump=0.05, stripes=True),
        "dark": _make_material("M_BridgeDark", (0.09, 0.10, 0.11), 0.7, 0.5,
                               weather=0.15, bump=0.08),
        "rail": _make_material("M_BridgeRail", (0.52, 0.54, 0.56), 0.9, 0.34,
                               weather=0.10, bump=0.04),
        "hose_dark": _make_material("M_HoseDark", (0.06, 0.06, 0.07), 0.0, 0.7,
                                    weather=0.10, bump=0.20, scale=30.0),
        "hose_cryo": _make_material("M_HoseCryo", (0.75, 0.78, 0.80), 0.0, 0.5,
                                    weather=0.10, bump=0.20, scale=30.0),
        "lamp": _make_material("M_FloodLamp", (0.10, 0.08, 0.05), 0.0, 0.4,
                               emit=(1.0, 0.72, 0.38), strength=9.0, rough_var=0.0),
        "lamp_housing": _make_material("M_LampHousing", (0.20, 0.21, 0.22), 0.8, 0.42,
                                       weather=0.15, bump=0.06),
    }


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
        if k in omit:
            continue
        bm.faces.new([v[i] for i in f]).material_index = mi


def _ibeam_x(bm, yc, x0, x1, z0, z1, w, mi, tf=0.008, tw=0.006):
    """I-beam along X (three plates) so the web/flange silhouette reads from below."""
    hw = w * 0.5
    _box(bm, x0, x1, yc - hw, yc + hw, z1 - tf, z1, mi)
    _box(bm, x0, x1, yc - hw, yc + hw, z0, z0 + tf, mi)
    _box(bm, x0, x1, yc - tw * 0.5, yc + tw * 0.5, z0 + tf, z1 - tf, mi)


def _tube(bm, p0, p1, r, n, mi, smooth=True, r1=None, caps=(True, True)):
    p0, p1 = Vector(p0), Vector(p1)
    r1 = r if r1 is None else r1
    axis = p1 - p0
    if axis.length < 1e-9:
        return
    axis.normalize()
    ref = Vector((0.0, 0.0, 1.0)) if abs(axis.z) < 0.9 else Vector((1.0, 0.0, 0.0))
    t1 = axis.cross(ref).normalized()
    t2 = axis.cross(t1).normalized()
    ring0, ring1 = [], []
    for i in range(n):
        a = 2.0 * math.pi * i / n
        d = t1 * math.cos(a) + t2 * math.sin(a)
        ring0.append(bm.verts.new(p0 + d * r))
        ring1.append(bm.verts.new(p1 + d * r1))
    for i in range(n):
        j = (i + 1) % n
        f = bm.faces.new((ring0[i], ring0[j], ring1[j], ring1[i]))
        f.material_index = mi
        f.smooth = smooth
    if caps[0]:
        bm.faces.new(ring0[::-1]).material_index = mi
    if caps[1]:
        bm.faces.new(ring1).material_index = mi


def _sweep(bm, pts, r, n, mi):
    """Tube swept along a polyline with mitred rings (hoses, cables)."""
    pts = [Vector(p) for p in pts]
    rings = []
    for i, p in enumerate(pts):
        if i == 0:
            t = pts[1] - pts[0]
        elif i == len(pts) - 1:
            t = pts[-1] - pts[-2]
        else:
            t = (pts[i + 1] - p).normalized() + (p - pts[i - 1]).normalized()
        t.normalize()
        ref = Vector((0.0, 1.0, 0.0)) if abs(t.y) < 0.9 else Vector((0.0, 0.0, 1.0))
        t1 = t.cross(ref).normalized()
        t2 = t.cross(t1).normalized()
        rings.append([bm.verts.new(p + (t1 * math.cos(2.0 * math.pi * k / n)
                                        + t2 * math.sin(2.0 * math.pi * k / n)) * r)
                      for k in range(n)])
    for a, b in zip(rings[:-1], rings[1:]):
        for k in range(n):
            j = (k + 1) % n
            f = bm.faces.new((a[k], a[j], b[j], b[k]))
            f.material_index = mi
            f.smooth = True
    bm.faces.new(rings[0][::-1]).material_index = mi
    bm.faces.new(rings[-1]).material_index = mi


def _bolt(bm, c, nrm, r, h, mi):
    """Square-head bolt / rivet pyramid on a surface."""
    c, nrm = Vector(c), Vector(nrm).normalized()
    t1 = nrm.cross(Vector((0.0, 0.0, 1.0)))
    if t1.length < 1e-6:
        t1 = Vector((1.0, 0.0, 0.0))
    t1.normalize()
    t2 = nrm.cross(t1).normalized()
    v = [bm.verts.new(c + t1 * (r * sx) + t2 * (r * sz))
         for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    apex = bm.verts.new(c + nrm * h)
    for i in range(4):
        bm.faces.new((v[i], v[(i + 1) % 4], apex)).material_index = mi


def _bolt_row(bm, p0, p1, nrm, count, r, h, mi):
    p0, p1 = Vector(p0), Vector(p1)
    for i in range(count):
        _bolt(bm, p0.lerp(p1, i / (count - 1)), nrm, r, h, mi)


# ----------------------------------------------------------------------------- structure
def _build_structure(bm):
    # ---- grated deck: 12 transverse bearing bars + 5 longitudinal tie bars + edge frame
    _box(bm, -HX, HX, -HY + 0.004, HY - 0.004, -0.004, 0.0, M_GRATE, omit=(0,))
    n_bars = 12
    for i in range(n_bars):
        cx = -HX + (i + 0.5) * (2.0 * HX / n_bars)
        _box(bm, cx - 0.012, cx + 0.012, -HY + 0.004, HY - 0.004, -DECK_T, -0.004, M_GRATE)
    for cy in (-0.105, -0.035, 0.035, 0.105):
        _box(bm, -HX, HX, cy - 0.004, cy + 0.004, -0.016, -0.004, M_GRATE, omit=(1,))
    for sy in (-1, 1):                                  # edge angle frame
        _box(bm, -HX, HX, sy * (HY - 0.004), sy * HY, -DECK_T, 0.0, M_STEEL)
        _box(bm, -HX, HX, sy * (HY - 0.016), sy * (HY - 0.004), -DECK_T - 0.010, -DECK_T, M_STEEL)
    # ---- stringers (I-beams) with web stiffeners
    for sy in (-1, 1):
        yc = sy * STR_Y
        _ibeam_x(bm, yc, -HX, HX, STR_Z0, STR_Z1, STR_W, M_STEEL)
        for x in RIB_X:
            for off in (-0.017, 0.017):
                _box(bm, x + off - 0.003, x + off + 0.003, yc - STR_W * 0.5 + 0.002,
                     yc + STR_W * 0.5 - 0.002, STR_Z0 + 0.008, STR_Z1 - 0.008, M_STEEL)
    # ---- cross ribs (5) with end gusset plates
    for x in RIB_X:
        _box(bm, x - 0.015, x + 0.015, -HY, HY, -0.100, -DECK_T, M_STEEL)
        _box(bm, x - 0.024, x + 0.024, -HY, HY, -0.100, -0.094, M_STEEL)
        for sy in (-1, 1):
            _bolt(bm, (x, sy * 0.168, -0.068), (0, sy, 0), 0.007, 0.004, M_DARK)
    # ---- bottom chord + truss (6 diagonals per side) + gusset plates
    for sy in (-1, 1):
        yc = sy * STR_Y
        _tube(bm, (-0.70, yc, CHORD_Z), (0.70, yc, CHORD_Z), 0.012, 8, M_STEEL)
        n = 6
        span = 1.40 / n
        for i in range(n):
            xa = -0.70 + i * span
            xb = xa + span
            up = (i % 2 == 0)
            p0 = (xa, yc, CHORD_Z) if up else (xa, yc, STR_Z0 + 0.006)
            p1 = (xb, yc, STR_Z0 + 0.006) if up else (xb, yc, CHORD_Z)
            _tube(bm, p0, p1, 0.012, 8, M_STEEL, caps=(False, False))
        for i in range(n + 1):
            x = -0.70 + i * span
            _box(bm, x - 0.022, x + 0.022, yc - 0.003, yc + 0.003, CHORD_Z - 0.014,
                 CHORD_Z + 0.030, M_STEEL)
            _bolt(bm, (x, yc + sy * 0.003, CHORD_Z + 0.008), (0, sy, 0), 0.006, 0.004, M_DARK)
    for x in (-0.70, 0.0, 0.70):                         # bottom lateral ties
        _tube(bm, (x, -STR_Y, CHORD_Z), (x, STR_Y, CHORD_Z), 0.008, 6, M_STEEL, caps=(False, False))
    # ---- kick plates (hazard striped) with bolted segments
    for sy in (-1, 1):
        for i in range(4):
            x0 = -HX + i * (2.0 * HX / 4.0)
            x1 = x0 + 2.0 * HX / 4.0 - 0.004
            _box(bm, x0, x1, sy * 0.166, sy * 0.174, 0.0, 0.030, M_HAZ)
            for xb in (x0 + 0.02, x1 - 0.02):
                _bolt(bm, (xb, sy * 0.174, 0.016), (0, sy, 0), 0.005, 0.003, M_DARK)
    # ---- handrails: posts with base flanges touching the deck, top + mid rails
    for sy in (-1, 1):
        y = sy * RAIL_Y
        n_posts = int(round(2.0 * HX / POST_PITCH)) + 1
        for i in range(n_posts):
            x = -HX + 0.006 + i * POST_PITCH
            x = min(x, HX - 0.006)
            _tube(bm, (x, y, 0.0), (x, y, RAIL_Z), 0.010, 8, M_RAIL)
            _box(bm, x - 0.016, x + 0.016, y - 0.012, y + 0.012, 0.0, 0.006, M_STEEL)
        _tube(bm, (-HX, y, RAIL_Z), (HX, y, RAIL_Z), 0.010, 10, M_RAIL)
        _tube(bm, (-HX + 0.004, y, MID_Z), (HX - 0.004, y, MID_Z), 0.008, 8, M_RAIL)
        for i in range(n_posts - 1):                     # rail splice sleeves
            x = -HX + 0.006 + (i + 0.5) * POST_PITCH
            _tube(bm, (x - 0.018, y, RAIL_Z), (x + 0.018, y, RAIL_Z), 0.0125, 10, M_STEEL)
    # ---- roller carriage at the tower end: bogie beam, 2 rollers, hydraulic ram, guide shoes
    _box(bm, -0.76, -0.62, -0.15, 0.15, -0.060, 0.0, M_STEEL)
    _box(bm, -0.755, -0.625, -0.145, 0.145, -0.066, -0.060, M_DARK)
    for y in (-0.095, 0.095):                           # rollers (axis along Y)
        _tube(bm, (-0.69, y - 0.022, -0.14), (-0.69, y + 0.022, -0.14), 0.04, 16, M_DARK)
        _tube(bm, (-0.69, y - 0.026, -0.14), (-0.69, y + 0.026, -0.14), 0.016, 10, M_STEEL)
    for sy in (-1, 1):                                   # roller fork plates
        for yo in (0.060, 0.130):
            _box(bm, -0.735, -0.645, sy * yo - 0.004, sy * yo + 0.004, -0.165, -0.060, M_STEEL)
        _box(bm, -0.735, -0.645, sy * 0.060, sy * 0.130, -0.172, -0.165, M_STEEL)
    # hydraulic ram: cylinder + rod + clevis
    _tube(bm, (-0.74, 0.0, -0.105), (-0.675, 0.0, -0.105), 0.022, 12, M_STEEL)
    _tube(bm, (-0.675, 0.0, -0.105), (-0.635, 0.0, -0.105), 0.011, 10, M_RAIL)
    _box(bm, -0.645, -0.625, -0.018, 0.018, -0.125, -0.085, M_DARK)
    _box(bm, -0.752, -0.732, -0.018, 0.018, -0.125, -0.085, M_DARK)
    _tube(bm, (-0.745, 0.0, -0.085), (-0.745, 0.0, -0.060), 0.010, 8, M_DARK)   # oil line
    # ---- vestibule bellows (accordion frame) at the cabin end
    n_folds = 4
    for i in range(n_folds):
        x0 = BEL_X0 + i * (BEL_X1 - BEL_X0) / n_folds
        x1 = x0 + (BEL_X1 - BEL_X0) / n_folds
        out = 0.006 if i % 2 else 0.0                  # alternating pleat depth (inward)
        yi = OPEN_HY + (0.012 if i % 2 else 0.0)
        for sy in (-1, 1):                               # side pleats
            _box(bm, x0, x1 - 0.001, sy * yi, sy * (HY - 0.004 - out), 0.0, BEL_Z1 - 0.004, M_DARK)
        _box(bm, x0, x1 - 0.001, -OPEN_HY - 0.012, OPEN_HY + 0.012, 0.0, 0.030, M_DARK)  # sill
        _box(bm, x0, x1 - 0.001, -HY + 0.004, HY - 0.004, BEL_Z1 - 0.040 - out,
             BEL_Z1 - 0.006 - out, M_DARK)
    # rigid steel portal frame hugging the bellows + hazard face band
    for sy in (-1, 1):
        _box(bm, BEL_X0 - 0.012, BEL_X1, sy * (HY - 0.012), sy * HY, 0.0, BEL_Z1, M_STEEL)
        _box(bm, BEL_X0 - 0.012, BEL_X1, sy * OPEN_HY, sy * (HY - 0.012), 0.0, 0.050, M_HAZ)
        _bolt_row(bm, (BEL_X1, sy * 0.158, 0.07), (BEL_X1, sy * 0.158, BEL_Z1 - 0.05), (1, 0, 0),
                  5, 0.006, 0.004, M_DARK)
    _box(bm, BEL_X0 - 0.012, BEL_X1, -HY, HY, BEL_Z1 - 0.012, BEL_Z1, M_STEEL)
    _box(bm, BEL_X0 - 0.012, BEL_X1, -OPEN_HY, OPEN_HY, BEL_Z1 - 0.050, BEL_Z1 - 0.012, M_HAZ)
    _box(bm, BEL_X0 - 0.020, BEL_X0 - 0.012, -HY, HY, 0.0, 0.006, M_STEEL)   # deck-level flange
    # ---- floodlight mast base bracket (pole itself lives in the lamp mesh)
    _box(bm, MAST_X - 0.030, MAST_X + 0.030, HY - 0.004, MAST_Y + 0.018, -0.012, 0.004, M_STEEL)
    _box(bm, MAST_X - 0.018, MAST_X + 0.018, MAST_Y - 0.018, MAST_Y + 0.018, 0.004, 0.012, M_DARK)
    # ---- cable tray on the +Y side with brackets and cable runs
    ty = 0.20
    _box(bm, -0.70, 0.70, ty - 0.020, ty + 0.020, -0.070, -0.066, M_STEEL)
    for yo in (-0.020, 0.016):
        _box(bm, -0.70, 0.70, ty + yo, ty + yo + 0.004, -0.066, -0.050, M_STEEL)
    for i in range(6):
        x = -0.70 + (i + 0.5) * (1.40 / 6.0)
        _box(bm, x - 0.008, x + 0.008, ty - 0.020, ty + 0.020, -0.076, -0.070, M_STEEL)
        _box(bm, x - 0.006, x + 0.006, HY - 0.002, ty - 0.020, -0.084, -0.076, M_STEEL)
        _box(bm, x - 0.006, x + 0.006, HY - 0.002, ty + 0.020, -0.076, -0.066, M_STEEL)
    for k, (yo, r) in enumerate(((-0.011, 0.005), (0.0, 0.006), (0.010, 0.004))):
        _sweep(bm, [(-0.70, ty + yo, -0.066 + r), (0.70, ty + yo, -0.066 + r)], r, 6,
               M_DARK if k != 1 else M_RAIL)
    # ---- hose hangers on the -Y side (support the umbilical catenaries)
    for x in (-0.70, -0.235, 0.235, 0.66):
        _box(bm, x - 0.008, x + 0.008, -0.222, -HY + 0.004, 0.016, 0.024, M_STEEL)
        _box(bm, x - 0.008, x + 0.008, -0.222, -0.214, -0.030, 0.024, M_STEEL)
        _box(bm, x - 0.008, x + 0.008, -HY + 0.004, -HY + 0.012, 0.0, 0.024, M_STEEL)


# ----------------------------------------------------------------------------- hoses
def _hose_points(x0, x1, y, z_hi, sag, n=14):
    pts = []
    for i in range(n + 1):
        t = i / n
        pts.append((x0 + (x1 - x0) * t, y, z_hi - sag * 4.0 * t * (1.0 - t)))
    return pts


def _build_hoses(bm):
    y = -0.200
    spans = ((-0.76, -0.235), (-0.235, 0.235), (0.235, 0.70))
    for k, (yo, mi, r) in enumerate(((-0.004, H_DARK, 0.022), (0.016, H_CRYO, 0.022))):
        for si, (xa, xb) in enumerate(spans):
            z_hi = 0.0 if k == 0 else -0.040
            pts = _hose_points(xa, xb, y + yo, z_hi, 0.08)
            if si == 0:
                pts[0] = (-0.76, y + yo, -0.060)      # rises into the tower carriage
            if si == len(spans) - 1:
                pts[-1] = (0.70, y + yo, -0.030)     # dives under the bellows sill
            _sweep(bm, pts, r, 10, mi)
        for x in (-0.235, 0.235):                     # clamp bands at the hangers
            zc = 0.0 if k == 0 else -0.040
            _tube(bm, (x - 0.012, y + yo, zc), (x + 0.012, y + yo, zc), r + 0.004, 10, H_CLAMP)
    for x in (-0.76, 0.70):                            # end couplings
        _tube(bm, (x - 0.012, y, -0.060 if x < 0 else -0.030),
              (x + 0.012, y, -0.060 if x < 0 else -0.030), 0.030, 12, H_CLAMP)


# ----------------------------------------------------------------------------- lamps
def _build_lamps(bm):
    # mast pole + base flange + crossarm
    _tube(bm, (MAST_X, MAST_Y, 0.0), (MAST_X, MAST_Y, MAST_Z), 0.012, 10, L_HOUSING)
    _tube(bm, (MAST_X, MAST_Y, 0.0), (MAST_X, MAST_Y, 0.014), 0.020, 10, L_HOUSING)
    _tube(bm, (MAST_X, MAST_Y - 0.062, MAST_Z - 0.012), (MAST_X, MAST_Y + 0.062, MAST_Z - 0.012),
          0.008, 8, L_HOUSING)
    _tube(bm, (MAST_X, MAST_Y, 0.20), (MAST_X, HY - 0.004, 0.20), 0.006, 6, L_HOUSING)  # strut
    _box(bm, MAST_X - 0.020, MAST_X + 0.020, MAST_Y - 0.020, MAST_Y + 0.020, 0.014, 0.040,
         L_HOUSING)                                     # junction box
    for sy in (-1, 1):                                  # 2 sodium heads, tilted toward deck
        yc = MAST_Y + sy * 0.050
        zc = MAST_Z - 0.030
        _box(bm, MAST_X - 0.030, MAST_X + 0.030, yc - 0.025, yc + 0.025, zc - 0.016, zc + 0.020,
             L_HOUSING)
        _box(bm, MAST_X - 0.034, MAST_X + 0.034, yc - 0.027, yc + 0.027, zc + 0.020, zc + 0.026,
             L_HOUSING)                                 # cooling fin cap
        _box(bm, MAST_X - 0.026, MAST_X + 0.026, yc - 0.021, yc + 0.021, zc - 0.022, zc - 0.016,
             L_EMIT)                                    # emissive lens (underside)
        _box(bm, MAST_X + 0.030, MAST_X + 0.034, yc - 0.021, yc + 0.021, zc - 0.012, zc + 0.016,
             L_EMIT)                                    # emissive lens (cabin-facing side)
        _tube(bm, (MAST_X, yc, zc + 0.020), (MAST_X, MAST_Y + sy * 0.020, MAST_Z - 0.012), 0.005,
              6, L_HOUSING)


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


def build_boarding_bridge(ctx, variant=0):
    """Build the boarding bridge at the origin and return its (unlinked) asset collection."""
    mats = _materials()
    col = bpy.data.collections.new(NAME)
    col["c3d_lod"] = "L2"
    col["c3d_provenance"] = "observed"
    root = bpy.data.objects.new(NAME, None)
    root.empty_display_size = 0.2
    col.objects.link(root)
    root["c3d_lod"] = "L2"
    root["c3d_provenance"] = "observed"

    bm = bmesh.new()
    _build_structure(bm)
    _finish(bm, "BoardingBridgeStructure",
            [mats["steel"], mats["grate"], mats["hazard"], mats["dark"], mats["rail"]], root, col)

    bm = bmesh.new()
    _build_hoses(bm)
    _finish(bm, "BoardingBridgeHoses",
            [mats["hose_dark"], mats["hose_cryo"], mats["steel"]], root, col)

    bm = bmesh.new()
    _build_lamps(bm)
    _finish(bm, "BoardingBridgeLamps", [mats["lamp"], mats["lamp_housing"]], root, col,
            emissive=True)

    # keep the asset alive for instancing even if no zone references it yet
    if col.users == 0:
        col.use_fake_user = True
    return col
