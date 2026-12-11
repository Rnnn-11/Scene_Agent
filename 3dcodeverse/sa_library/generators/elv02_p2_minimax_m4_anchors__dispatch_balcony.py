"""Asset `DispatchBalcony` -- circular dispatch / observation balcony (ELV-02 foreground).

Built at the origin: walking deck top at z = 0, deck radius 0.46, guardrail top z = 0.154,
central column down to z = -0.72 (the zone extends it to the apron).  Local axes = world
axes: +Y toward the gantry (gangway side), -Y toward the camera, console on the +X side.

One root Empty `DispatchBalcony` with 3 child meshes (structure, rails, console) inside an
unlinked collection that zones instance.  All geometry is procedural bmesh, no animation.
variant = 1 mirrors the console to the -X side.
"""

import math

import bmesh
import bpy
from mathutils import Vector

NAME = "DispatchBalcony"
TAU = 2.0 * math.pi

# ----------------------------------------------------------------------------- envelope
R_DECK = 0.46
R_RAIL = 0.44
RAIL_Z = 0.154                 # exact 1.10 m guardrail at 0.14 units/m
MID_Z = 0.080
FOOT_Z = 0.030
R_FOOT = 0.40
TOE_R = 0.445
COL_R = 0.07
COL_Z0 = -0.72
GW_HX, GW_Y0, GW_Y1 = 0.17, 0.44, 0.99
A0, A1 = math.radians(112.5), math.radians(427.5)      # rail ring arc (gate posts at 67.5 / 112.5)
GATE = math.degrees(math.asin(0.11 / TOE_R))            # 0.22 wide toe-board gate gap at +Y
TA0, TA1 = math.radians(90.0 + GATE), math.radians(450.0 - GATE)

# material slots
S_STEEL, S_GRATE, S_HAZ, S_DARK = range(4)
R_RAILM, R_STEEL, R_HAZ = range(3)
C_CON, C_SCREEN, C_STEEL = range(3)


# ----------------------------------------------------------------------------- shader helpers
class _NT:
    def __init__(self, tree):
        self.t, self.nodes, self.links = tree, tree.nodes, tree.links

    def node(self, typ, **props):
        n = self.nodes.new(typ)
        for k, v in props.items():
            setattr(n, k, v)
        return n

    def set(self, sock, v):
        """Link a socket or assign a constant; None leaves the socket untouched."""
        if v is None:
            return
        if isinstance(v, bpy.types.NodeSocket):
            self.links.new(v, sock)
        else:
            sock.default_value = v

    def sock(self, node, ident, index=None, output=False):
        for s in list(node.inputs) + list(node.outputs):
            if s.identifier == ident:
                return s
        if index is not None:                      # positional fallback (Mix node layout)
            return (node.outputs if output else node.inputs)[index]
        raise KeyError(ident)

    def math(self, op, a, b=None, c=None):
        """Math node; operands left as None keep their defaults (unary ops: SQRT, FRACT)."""
        n = self.node('ShaderNodeMath', operation=op)
        for i, v in enumerate((a, b, c)):
            if v is not None:
                self.set(n.inputs[i], v)
        return n.outputs[0]

    def mix(self, fac, a, b):
        n = self.node('ShaderNodeMix', data_type='RGBA')
        self.set(self.sock(n, 'Factor_Float', 0), fac)
        self.set(self.sock(n, 'A_Color', 6), a)
        self.set(self.sock(n, 'B_Color', 7), b)
        return self.sock(n, 'Result_Color', 2, output=True)

    def maprange(self, v, a, b, c=0.0, d=1.0):
        n = self.node('ShaderNodeMapRange')
        for name, val in (('Value', v), ('From Min', a), ('From Max', b), ('To Min', c), ('To Max', d)):
            self.set(n.inputs[name], val)
        return n.outputs['Result']

    def noise(self, vec, scale, detail=4.0, rough=0.55):
        n = self.node('ShaderNodeTexNoise')
        self.set(n.inputs['Vector'], vec)
        n.inputs['Scale'].default_value = scale
        n.inputs['Detail'].default_value = detail
        n.inputs['Roughness'].default_value = rough
        return n.outputs[0]

    def bump(self, height, strength, distance=0.004):
        n = self.node('ShaderNodeBump')
        self.set(n.inputs['Height'], height)
        n.inputs['Strength'].default_value = strength
        n.inputs['Distance'].default_value = distance
        return n.outputs['Normal']

    def surf(self, bsdf):
        out = self.node('ShaderNodeOutputMaterial')
        self.links.new(bsdf.outputs[0], out.inputs['Surface'])
        return bsdf


def _new_mat(name):
    """Materials always carry a node tree in Blender 5.2 -- never touch use_nodes."""
    m = bpy.data.materials.new(name)
    nt = _NT(m.node_tree)
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    return m, nt


def _rgba(r, g, b):
    return (r, g, b, 1.0)


def _pbr(name, rgb, metallic, rough, weather=0.25, bump=0.10, scale=12.0, rvar=0.10):
    """Layered PBR: object-space noise -> albedo weathering, roughness breakup, bump."""
    m, nt = _new_mat(name)
    P = nt.node('ShaderNodeTexCoord').outputs['Object']
    n1 = nt.noise(P, scale, 5.0)
    n2 = nt.noise(P, scale * 6.0, 3.0, 0.65)
    hi = tuple(min(c * 1.10, 0.90) for c in rgb)
    col = nt.mix(nt.maprange(n1, 0.36, 0.66), _rgba(*[c * 0.82 for c in rgb]), _rgba(*hi))
    col = nt.mix(nt.math('MULTIPLY', nt.maprange(n1, 0.55, 0.80), weather), col,
                 _rgba(0.10, 0.085, 0.07))
    bsdf = nt.node('ShaderNodeBsdfPrincipled')
    nt.set(bsdf.inputs['Base Color'], col)
    nt.set(bsdf.inputs['Roughness'], nt.math('MULTIPLY_ADD', n1, 2.0 * rvar, rough - rvar))
    bsdf.inputs['Metallic'].default_value = metallic
    nt.set(bsdf.inputs['Normal'], nt.bump(n2, bump))
    return nt.surf(bsdf)


def _mat_grate():
    """Radial open-bar grating: concentric rings (pitch 0.03) + 64 spokes, linear on the gangway."""
    m, nt = _new_mat("M_Grate")
    P = nt.node('ShaderNodeTexCoord').outputs['Object']
    sep = nt.node('ShaderNodeSeparateXYZ')
    nt.links.new(P, sep.inputs[0])
    x, y = sep.outputs[0], sep.outputs[1]
    r = nt.math('SQRT', nt.math('ADD', nt.math('MULTIPLY', x, x), nt.math('MULTIPLY', y, y)))

    def bar(coord, pitch, frac):
        return nt.math('LESS_THAN', nt.math('FRACT', nt.math('DIVIDE', coord, pitch)), frac)

    rings = bar(r, 0.030, 0.42)
    spokes = nt.math('LESS_THAN', nt.math('FRACT', nt.math(
        'MULTIPLY_ADD', nt.math('ARCTAN2', y, x), 64.0 / TAU, 0.5)), 0.26)
    radial = nt.math('MAXIMUM', rings, spokes)
    linear = nt.math('MAXIMUM', bar(x, 0.030, 0.42), bar(y, 0.100, 0.30))
    inside = nt.math('LESS_THAN', r, 0.47)
    grid = nt.math('MAXIMUM', nt.math('MULTIPLY', radial, inside),
                   nt.math('MULTIPLY', linear, nt.math('SUBTRACT', 1.0, inside)))
    grid = nt.math('MAXIMUM', grid, nt.math('GREATER_THAN', r, 0.452))      # solid kerb ring
    n1 = nt.noise(P, 9.0, 4.0)
    col = nt.mix(grid, _rgba(0.030, 0.032, 0.035), _rgba(0.150, 0.160, 0.170))
    col = nt.mix(nt.math('MULTIPLY', nt.maprange(n1, 0.40, 0.75), 0.30), col, _rgba(0.10, 0.085, 0.07))
    bsdf = nt.node('ShaderNodeBsdfPrincipled')
    nt.set(bsdf.inputs['Base Color'], col)
    nt.set(bsdf.inputs['Roughness'], nt.math('MULTIPLY_ADD', grid, -0.35, 0.90))
    bsdf.inputs['Metallic'].default_value = 0.6
    nt.set(bsdf.inputs['Normal'], nt.bump(grid, 0.65, 0.008))
    return nt.surf(bsdf)


def _mat_hazard():
    """Hazard yellow with black diagonal bands following the arc length of the rings."""
    m, nt = _new_mat("M_HazardYellow")
    P = nt.node('ShaderNodeTexCoord').outputs['Object']
    sep = nt.node('ShaderNodeSeparateXYZ')
    nt.links.new(P, sep.inputs[0])
    s = nt.math('ADD', nt.math('MULTIPLY', nt.math('ARCTAN2', sep.outputs[1], sep.outputs[0]), TOE_R),
                nt.math('MULTIPLY_ADD', sep.outputs[1], 0.8, sep.outputs[2]))
    stripe = nt.math('LESS_THAN', nt.math('FRACT', nt.math('DIVIDE', s, 0.060)), 0.42)
    wear = nt.maprange(nt.noise(P, 14.0, 4.0), 0.34, 0.62)
    col = nt.mix(stripe, _rgba(0.045, 0.045, 0.050), _rgba(0.85, 0.65, 0.05))
    col = nt.mix(nt.math('MULTIPLY', wear, 0.40), col, _rgba(0.20, 0.19, 0.17))
    bsdf = nt.node('ShaderNodeBsdfPrincipled')
    nt.set(bsdf.inputs['Base Color'], col)
    nt.set(bsdf.inputs['Roughness'], nt.math('MULTIPLY_ADD', wear, 0.18, 0.46))
    bsdf.inputs['Metallic'].default_value = 0.0
    return nt.surf(bsdf)


def _mat_screen():
    m, nt = _new_mat("M_ScreenCyan")
    bsdf = nt.node('ShaderNodeBsdfPrincipled')
    bsdf.inputs['Base Color'].default_value = _rgba(0.02, 0.05, 0.06)
    bsdf.inputs['Roughness'].default_value = 0.25
    bsdf.inputs['Emission Color'].default_value = _rgba(0.30, 0.85, 1.00)
    bsdf.inputs['Emission Strength'].default_value = 2.0
    return nt.surf(bsdf)


def _materials():
    return {
        "steel": _pbr("M_BalconySteel", (0.36, 0.38, 0.40), 0.8, 0.45, weather=0.30, bump=0.12),
        "grate": _mat_grate(),
        "rail": _pbr("M_Rail", (0.55, 0.57, 0.58), 0.9, 0.35, weather=0.12, bump=0.04, rvar=0.06),
        "hazard": _mat_hazard(),
        "console": _pbr("M_Console", (0.12, 0.13, 0.14), 0.3, 0.5, weather=0.15, bump=0.06, scale=20.0),
        "screen": _mat_screen(),
        "dark": _pbr("M_BalconyDark", (0.10, 0.11, 0.12), 0.7, 0.5, weather=0.15, bump=0.08),
    }


# ----------------------------------------------------------------------------- bmesh helpers
def _pol(r, deg, z):
    a = math.radians(deg)
    return Vector((r * math.cos(a), r * math.sin(a), z))


def _basis(d):
    d = Vector(d).normalized()
    side = d.cross(Vector((0.0, 0.0, 1.0)))
    if side.length < 1e-5:
        side = Vector((1.0, 0.0, 0.0))
    side.normalize()
    return d, side, side.cross(d).normalized()


def _box(bm, c, s, mi):
    v = [bm.verts.new((c[0] + sx * s[0] * 0.5, c[1] + sy * s[1] * 0.5, c[2] + sz * s[2] * 0.5))
         for sz in (-1, 1) for sy in (-1, 1) for sx in (-1, 1)]
    for q in ((0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (1, 3, 7, 5), (3, 2, 6, 7), (2, 0, 4, 6)):
        bm.faces.new([v[i] for i in q]).material_index = mi


def _beam(bm, p0, p1, w, h, mi):
    """Rectangular bar p0 -> p1 (w across, h along the up-ish axis)."""
    p0, p1 = Vector(p0), Vector(p1)
    _, side, up = _basis(p1 - p0)
    rings = [[bm.verts.new(p + side * (sx * w * 0.5) + up * (sz * h * 0.5))
              for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))] for p in (p0, p1)]
    a, b = rings
    for i in range(4):
        j = (i + 1) % 4
        bm.faces.new([a[i], a[j], b[j], b[i]]).material_index = mi
    bm.faces.new(a[::-1]).material_index = mi
    bm.faces.new(b).material_index = mi


def _tube(bm, p0, p1, r, n, mi, smooth=True, caps=(True, True)):
    p0, p1 = Vector(p0), Vector(p1)
    _, t1, t2 = _basis(p1 - p0)
    rings = [[bm.verts.new(p + (t1 * math.cos(TAU * i / n) + t2 * math.sin(TAU * i / n)) * r)
              for i in range(n)] for p in (p0, p1)]
    a, b = rings
    for i in range(n):
        j = (i + 1) % n
        f = bm.faces.new([a[i], a[j], b[j], b[i]])
        f.material_index = mi
        f.smooth = smooth
    if caps[0]:
        bm.faces.new(a[::-1]).material_index = mi
    if caps[1]:
        bm.faces.new(b).material_index = mi


def _ring(bm, prof, a0, a1, seg, mi, smooth=False):
    """Sweep a closed (r, z) profile around +Z from a0 to a1 (radians); full ring if 2*pi."""
    full = abs((a1 - a0) - TAU) < 1e-6
    n = seg if full else seg + 1
    rings = []
    for i in range(n):
        a = a0 + (a1 - a0) * i / seg
        ca, sa = math.cos(a), math.sin(a)
        rings.append([bm.verts.new((r * ca, r * sa, z)) for r, z in prof])
    m = len(prof)
    for i in range(seg):
        A, B = rings[i], rings[(i + 1) % n]
        for k in range(m):
            j = (k + 1) % m
            f = bm.faces.new([A[k], A[j], B[j], B[k]])
            f.material_index = mi
            f.smooth = smooth
    if not full:
        bm.faces.new(rings[0]).material_index = mi
        bm.faces.new(rings[-1][::-1]).material_index = mi


def _arc_tube(bm, R, z, r, a0, a1, seg, n, mi):
    prof = [(R + r * math.cos(TAU * k / n), z + r * math.sin(TAU * k / n)) for k in range(n)]
    _ring(bm, prof, a0, a1, seg, mi, smooth=True)


def _disc(bm, r, z0, z1, n, mi_top, mi_side, mi_bot):
    top = [_pol(r, 360.0 * i / n, z1) for i in range(n)]
    bot = [_pol(r, 360.0 * i / n, z0) for i in range(n)]
    vt = [bm.verts.new(p) for p in top]
    vb = [bm.verts.new(p) for p in bot]
    bm.faces.new(vt).material_index = mi_top
    bm.faces.new(vb[::-1]).material_index = mi_bot
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new([vb[i], vb[j], vt[j], vt[i]]).material_index = mi_side


def _bolt(bm, c, nrm, r, h, mi):
    c, nrm = Vector(c), Vector(nrm).normalized()
    _, t1, t2 = _basis(nrm)
    v = [bm.verts.new(c + t1 * (r * sx) + t2 * (r * sz))
         for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    apex = bm.verts.new(c + nrm * h)
    for i in range(4):
        bm.faces.new((v[i], v[(i + 1) % 4], apex)).material_index = mi


def _iprofile(R, z0, z1, w, tf, tw):
    hw, hweb = w * 0.5, tw * 0.5
    return [(R - hw, z0), (R + hw, z0), (R + hw, z0 + tf), (R + hweb, z0 + tf),
            (R + hweb, z1 - tf), (R + hw, z1 - tf), (R + hw, z1), (R - hw, z1),
            (R - hw, z1 - tf), (R - hweb, z1 - tf), (R - hweb, z0 + tf), (R - hw, z0 + tf)]


# ----------------------------------------------------------------------------- structure
def _build_structure(bm):
    # deck plate (24-gon) + kerb band + hub + 8 radial joists
    _disc(bm, R_DECK, -0.04, 0.0, 24, S_GRATE, S_STEEL, S_GRATE)
    _ring(bm, [(0.452, -0.046), (0.466, -0.046), (0.466, -0.002), (0.452, -0.002)], 0.0, TAU, 48,
          S_STEEL)
    _tube(bm, (0, 0, -0.075), (0, 0, -0.040), 0.135, 16, S_STEEL)
    for k in range(8):
        a = 22.5 + 45.0 * k
        _beam(bm, _pol(0.11, a, -0.065), _pol(0.425, a, -0.065), 0.012, 0.05, S_STEEL)
        _bolt(bm, _pol(0.458, a, -0.002), (0, 0, 1), 0.006, 0.004, S_DARK)
    # rim I-beam ring with 16 web stiffeners
    _ring(bm, _iprofile(R_RAIL, -0.09, -0.01, 0.05, 0.008, 0.006), 0.0, TAU, 48, S_STEEL)
    for k in range(16):
        a = 11.25 + 22.5 * k
        _beam(bm, _pol(0.418, a, -0.05), _pol(0.462, a, -0.05), 0.005, 0.064, S_DARK)
    # central column, base flange, brace collar, stiffener ring, gussets + anchor bolts
    _tube(bm, (0, 0, COL_Z0), (0, 0, -0.04), COL_R, 20, S_STEEL)
    _tube(bm, (0, 0, COL_Z0), (0, 0, COL_Z0 + 0.03), 0.12, 20, S_STEEL)
    _tube(bm, (0, 0, -0.415), (0, 0, -0.385), 0.082, 20, S_DARK)
    _tube(bm, (0, 0, -0.215), (0, 0, -0.200), 0.076, 20, S_DARK)
    for k in range(8):
        a = 22.5 + 45.0 * k
        _beam(bm, _pol(0.068, a, -0.655), _pol(0.115, a, -0.655), 0.006, 0.07, S_STEEL)
        _bolt(bm, _pol(0.100, a, COL_Z0 + 0.03), (0, 0, 1), 0.008, 0.006, S_DARK)
    # 4 knee braces from the rim beam to the column collar, with gusset plates
    for k in range(4):
        a = 45.0 + 90.0 * k
        _tube(bm, _pol(0.42, a, -0.09), _pol(0.07, a, -0.40), 0.018, 10, S_STEEL)
        _beam(bm, _pol(0.395, a, -0.095), _pol(0.432, a, -0.095), 0.006, 0.05, S_DARK)
        _beam(bm, _pol(0.066, a, -0.40), _pol(0.105, a, -0.40), 0.006, 0.045, S_DARK)
    # access gangway: plate, threshold saddle, stringers, cross bars, end sill
    yc, ln = 0.5 * (GW_Y0 + GW_Y1), GW_Y1 - GW_Y0
    _box(bm, (0, yc, -0.015), (2 * GW_HX, ln, 0.03), S_GRATE)
    _box(bm, (0, 0.4325, -0.014), (2 * GW_HX + 0.01, 0.03, 0.032), S_STEEL)
    for sx in (-1, 1):
        _box(bm, (sx * (GW_HX + 0.004), yc, -0.037), (0.012, ln, 0.07), S_STEEL)
        _box(bm, (sx * (GW_HX + 0.004), yc, -0.069), (0.030, ln, 0.006), S_STEEL)
        _bolt(bm, (sx * 0.12, 0.4325, 0.002), (0, 0, 1), 0.006, 0.004, S_DARK)
    for i in range(6):
        _box(bm, (0, GW_Y0 + 0.05 + i * 0.09, -0.045), (2 * GW_HX, 0.012, 0.03), S_DARK)
    _box(bm, (0, GW_Y1 - 0.012, -0.012), (2 * GW_HX + 0.02, 0.024, 0.03), S_HAZ)
    # 2 gangway knee braces back to the column
    for sx in (-1, 1):
        _tube(bm, (sx * 0.10, 0.80, -0.03), (sx * 0.03, 0.063, -0.30), 0.012, 8, S_STEEL)
        _box(bm, (sx * 0.10, 0.80, -0.05), (0.03, 0.04, 0.04), S_DARK)


# ----------------------------------------------------------------------------- rails
def _build_rails(bm):
    # 16 posts at 22.5 deg pitch (the 90 deg post is omitted: gangway gate), base plates
    for k in range(16):
        if k == 4:
            continue
        a = 22.5 * k
        _tube(bm, _pol(R_RAIL, a, 0.0), _pol(R_RAIL, a, RAIL_Z), 0.011 if k in (3, 5) else 0.009, 8,
              R_RAILM)
        _box(bm, _pol(R_RAIL, a, 0.003), (0.030, 0.030, 0.006), R_STEEL)
        _tube(bm, _pol(R_RAIL, a, FOOT_Z), _pol(R_FOOT, a, FOOT_Z), 0.005, 6, R_STEEL,
              caps=(False, False))
    _arc_tube(bm, R_RAIL, RAIL_Z, 0.010, A0, A1, 105, 8, R_RAILM)
    _arc_tube(bm, R_RAIL, MID_Z, 0.008, A0, A1, 105, 8, R_RAILM)
    _arc_tube(bm, R_FOOT, FOOT_Z, 0.006, A0, A1, 105, 6, R_RAILM)
    for a in (22.5, 157.5, 247.5, 337.5):                       # splice sleeves on the top rail
        _arc_tube(bm, R_RAIL, RAIL_Z, 0.0125, math.radians(a - 2.2), math.radians(a + 2.2), 2, 8,
                  R_STEEL)
    # hazard toe board with the 0.22 gate gap at +Y, end plates at the gap
    _ring(bm, [(TOE_R - 0.003, 0.0), (TOE_R + 0.003, 0.0), (TOE_R + 0.003, 0.025),
               (TOE_R - 0.003, 0.025)], TA0, TA1, 96, R_HAZ)
    for a in (TA0, TA1):
        _box(bm, _pol(TOE_R, math.degrees(a), 0.0125), (0.012, 0.012, 0.025), R_STEEL)
    # gangway guardrails (continue the ring to the far end), toe boards, junction sleeves
    for sx in (-1, 1):
        x = sx * R_RAIL * math.cos(math.radians(67.5))
        y0 = R_RAIL * math.sin(math.radians(67.5))
        for y in (0.60, 0.80, 0.985):
            _tube(bm, (x, y, 0.0), (x, y, RAIL_Z), 0.009, 8, R_RAILM)
            _box(bm, (x, y, 0.003), (0.026, 0.026, 0.006), R_STEEL)
        _tube(bm, (x, y0, RAIL_Z), (x, GW_Y1, RAIL_Z), 0.010, 8, R_RAILM)
        _tube(bm, (x, y0, MID_Z), (x, 0.985, MID_Z), 0.008, 8, R_RAILM)
        _box(bm, (x, 0.715, 0.0125), (0.006, 0.55, 0.025), R_HAZ)
        _tube(bm, (x, y0 - 0.012, RAIL_Z), (x, y0 + 0.018, RAIL_Z), 0.0125, 8, R_STEEL)


# ----------------------------------------------------------------------------- console
def _prism(bm, prof, y0, y1, mi):
    """Extrude an (x, z) polygon along Y."""
    a = [bm.verts.new((x, y0, z)) for x, z in prof]
    b = [bm.verts.new((x, y1, z)) for x, z in prof]
    n = len(prof)
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new([a[i], a[j], b[j], b[i]]).material_index = mi
    bm.faces.new(a[::-1]).material_index = mi
    bm.faces.new(b).material_index = mi


def _slab(bm, c, s, yv, n, hs, hy, t0, t1, mi):
    """Thin box on the slanted console top: half sizes hs (along slope) / hy (along Y)."""
    v = [bm.verts.new(c + s * (sx * hs) + yv * (sy * hy) + n * t)
         for t in (t0, t1) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    for q in ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)):
        bm.faces.new([v[i] for i in q]).material_index = mi


def _build_console(bm):
    x0, x1 = 0.25, 0.35                      # radial depth 0.10, centred on radius 0.30 (+X)
    tilt = math.radians(30.0)
    zl = 0.055
    zh = zl + (x1 - x0) * math.tan(tilt)     # 0.1127 -> desk height 0.12 with the top lip
    s = Vector((math.cos(tilt), 0.0, math.sin(tilt)))
    n = Vector((-math.sin(tilt), 0.0, math.cos(tilt)))
    yv = Vector((0.0, 1.0, 0.0))
    _prism(bm, [(x0, 0.0), (x1, 0.0), (x1, zh), (x0, zl)], -0.11, 0.11, C_CON)
    for sy in (-1, 1):                       # steel end cheeks + outer vent louvres
        _prism(bm, [(x0 - 0.012, 0.0), (x1 + 0.004, 0.0), (x1 + 0.004, 0.120), (x0 - 0.012, 0.062)],
               sy * 0.11, sy * 0.118, C_STEEL)
    for i in range(4):
        _box(bm, (x1 + 0.003, 0.0, 0.030 + i * 0.018), (0.006, 0.16, 0.007), C_STEEL)
    _box(bm, (0.353, 0.0, 0.1165), (0.014, 0.236, 0.007), C_STEEL)         # top lip / visor
    _box(bm, (0.244, 0.0, 0.022), (0.006, 0.20, 0.040), C_STEEL)           # kick panel
    mid = Vector((x0, 0.0, zl)) + s * 0.055                                 # slope midpoint
    _slab(bm, mid + yv * 0.028, s, yv, n, 0.041, 0.066, 0.0, 0.003, C_CON)       # screen bezel
    _slab(bm, mid + yv * 0.028, s, yv, n, 0.035, 0.060, 0.003, 0.0045, C_SCREEN)  # 0.12 x 0.07
    kp = mid + yv * -0.068
    _slab(bm, kp, s, yv, n, 0.024, 0.030, 0.0, 0.006, C_CON)                     # keypad block
    for i in range(3):
        for j in range(3):
            _slab(bm, kp + s * ((i - 1) * 0.012) + yv * ((j - 1) * 0.016), s, yv, n,
                  0.004, 0.005, 0.006, 0.008, C_STEEL)
    _box(bm, (0.30, -0.124, 0.070), (0.05, 0.012, 0.030), C_CON)           # handset cradle
    _box(bm, (0.30, -0.134, 0.076), (0.045, 0.012, 0.020), C_STEEL)        # handset
    for p0, p1 in (((0.30, -0.112, 0.03), (0.30, -0.135, 0.008)),
                   ((0.30, -0.135, 0.008), (0.14, -0.105, 0.008)),
                   ((0.14, -0.105, 0.008), (0.085, -0.062, 0.008))):       # cable conduit
        _tube(bm, p0, p1, 0.006, 6, C_CON)


# ----------------------------------------------------------------------------- assembly
def _finish(bm, name, mats, root, col, emissive=False):
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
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


_ROOTS = {}


class _BalconyCollection(bpy.types.Collection):
    """Collection that is additionally dict-like: result["root"] -> parent Empty."""

    def __getitem__(self, key):
        if key == "root":
            ob = _ROOTS.get(self.name)
            if ob is not None:
                return ob
        raise KeyError(key)

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default

    def keys(self):
        return ("root",)

    def __contains__(self, key):
        return key == "root"


def build_dispatch_balcony(ctx, variant=0):
    """Build the dispatch balcony at the origin (deck top z = 0, gangway toward +Y).

    Returns the asset Collection (instanced by the zone); it is also dict-like, so
    result["root"] yields the 'DispatchBalcony' parent Empty.
    """
    mats = _materials()
    col = bpy.data.collections.new(NAME)
    col["c3d_lod"] = "L2"
    col["c3d_provenance"] = "observed"
    root = bpy.data.objects.new(NAME, None)
    root.empty_display_type = 'PLAIN_AXES'
    root.empty_display_size = 0.2
    col.objects.link(root)
    root["c3d_lod"] = "L2"
    root["c3d_provenance"] = "observed"
    _ROOTS[col.name] = root

    bm = bmesh.new()
    _build_structure(bm)
    _finish(bm, "DispatchBalconyStructure",
            [mats["steel"], mats["grate"], mats["hazard"], mats["dark"]], root, col)

    bm = bmesh.new()
    _build_rails(bm)
    _finish(bm, "DispatchBalconyRails", [mats["rail"], mats["steel"], mats["hazard"]], root, col)

    bm = bmesh.new()
    _build_console(bm)
    if int(variant) % 2:
        bmesh.ops.scale(bm, vec=(-1.0, 1.0, 1.0), verts=list(bm.verts))
    _finish(bm, "DispatchBalconyConsole", [mats["console"], mats["screen"], mats["steel"]], root,
            col, emissive=True)

    if col.users == 0:
        col.use_fake_user = True
    try:                                    # make the returned Collection dict-like too
        col.__class__ = _BalconyCollection
    except Exception:
        pass
    return col
