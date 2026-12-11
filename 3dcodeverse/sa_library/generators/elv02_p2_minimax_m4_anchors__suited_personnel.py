"""Asset `SuitedPersonnel` — armored boarding / dispatch crew figure (ELV-02 gantry).

Built at the origin, feet at z = 0, facing local -Y (visor on the -Y side), exactly
0.252 units tall (1.80 m at 0.14 units/m).  ONE merged mesh object per pose, no
children, no floating parts, so the figure seats cleanly on any deck.

`build_suited_personnel(ctx, variant=0, pose=None)`:
    pose in {"stand", "signal", "walk"}; when omitted `variant % 3` selects it
    (0 = stand, 1 = signal, 2 = walk).  Returns the (unlinked) asset collection
    holding the single root mesh `SuitedPersonnel_<pose>`.
"""

import math

import bmesh
import bpy
from mathutils import Matrix, Vector

NAME = "SuitedPersonnel"
POSES = ("stand", "signal", "walk")
HEIGHT = 0.252

# material slots
ARM, JNT, VIS, STR, PCK = range(5)

# ----------------------------------------------------------------------------- proportions
BOOT_Z = 0.030
HIP_Z = 0.118
HIP_X = 0.015
SHO_Z = 0.190
SHO_X = 0.0300
HELM_C = (0.0, 0.0, 0.226)
HELM_R = 0.026


# ----------------------------------------------------------------------------- materials
def _mat(name, rgb, metallic, rough, weather=0.0, bump=0.0, rough_var=0.0, scale=60.0):
    """Layered PBR: object-space noise -> albedo grime, roughness breakup, fine bump."""
    mat = bpy.data.materials.get(name)
    if mat is not None:
        return mat
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf is None:
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        out = nt.nodes.get("Material Output") or nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(bsdf.outputs[0], out.inputs["Surface"])
    bsdf.inputs["Base Color"].default_value = (rgb[0], rgb[1], rgb[2], 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = rough
    if weather <= 0.0 and bump <= 0.0 and rough_var <= 0.0:
        return mat
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = scale
    nz.inputs["Detail"].default_value = 5.0
    nz.inputs["Roughness"].default_value = 0.6
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    if weather > 0.0:
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.inputs["From Min"].default_value = 0.36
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
        mr2.inputs["To Min"].default_value = max(0.04, rough - rough_var)
        mr2.inputs["To Max"].default_value = min(1.0, rough + rough_var)
        nt.links.new(nz.outputs["Fac"], mr2.inputs["Value"])
        nt.links.new(mr2.outputs["Result"], bsdf.inputs["Roughness"])
    if bump > 0.0:
        bp = nt.nodes.new("ShaderNodeBump")
        bp.inputs["Strength"].default_value = bump
        bp.inputs["Distance"].default_value = 0.0015
        nt.links.new(nz.outputs["Fac"], bp.inputs["Height"])
        nt.links.new(bp.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def _materials():
    return [
        _mat("M_SuitArmor", (0.78, 0.79, 0.78), 0.0, 0.55, weather=0.14, bump=0.06,
             rough_var=0.10, scale=70.0),
        _mat("M_SuitJoint", (0.20, 0.21, 0.22), 0.0, 0.65, weather=0.18, bump=0.18,
             rough_var=0.08, scale=160.0),
        _mat("M_Visor", (0.02, 0.03, 0.04), 0.2, 0.15),
        _mat("M_SuitStripe", (0.85, 0.32, 0.05), 0.0, 0.5, weather=0.10, bump=0.04,
             scale=90.0),
        _mat("M_SuitPack", (0.30, 0.31, 0.32), 0.3, 0.5, weather=0.16, bump=0.08,
             rough_var=0.10, scale=80.0),
    ]


# ----------------------------------------------------------------------------- bmesh helpers
def _v(bm, M, p):
    return bm.verts.new(M @ Vector(p))


def _face(bm, verts, mi, smooth=False):
    f = bm.faces.new(verts)
    f.material_index = mi
    f.smooth = smooth
    return f


def _box(bm, M, lo, hi, mi, top=(1.0, 1.0), bot=(1.0, 1.0)):
    """Axis-aligned (in frame M) box with optional top / bottom face taper."""
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    x0, x1 = min(x0, x1), max(x0, x1)
    y0, y1 = min(y0, y1), max(y0, y1)
    z0, z1 = min(z0, z1), max(z0, z1)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)

    def ring(z, s):
        return [_v(bm, M, (cx + (x - cx) * s[0], cy + (y - cy) * s[1], z))
                for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]

    vb, vt = ring(z0, bot), ring(z1, top)
    _face(bm, vb[::-1], mi)
    _face(bm, vt, mi)
    for i in range(4):
        j = (i + 1) % 4
        _face(bm, (vb[i], vb[j], vt[j], vt[i]), mi)


def _loft(bm, M, rings, mi, ch=0.30):
    """Chamfered-rectangle (8-gon) loft; rings = (z, half_x, half_y, y_centre)."""
    R = []
    for z, hx, hy, yc in rings:
        c = min(hx, hy) * ch
        pts = ((-hx + c, -hy), (hx - c, -hy), (hx, -hy + c), (hx, hy - c),
               (hx - c, hy), (-hx + c, hy), (-hx, hy - c), (-hx, -hy + c))
        R.append([_v(bm, M, (x, y + yc, z)) for x, y in pts])
    for a, b in zip(R[:-1], R[1:]):
        for i in range(8):
            j = (i + 1) % 8
            _face(bm, (a[i], a[j], b[j], b[i]), mi)
    _face(bm, R[0][::-1], mi)
    _face(bm, R[-1], mi)


def _cyl(bm, M, p0, p1, r0, r1, n, mi, smooth=True):
    """Tapered n-gon cylinder between two points (both ends capped)."""
    p0, p1 = Vector(p0), Vector(p1)
    ax = (p1 - p0).normalized()
    ref = Vector((0.0, 0.0, 1.0)) if abs(ax.z) < 0.9 else Vector((1.0, 0.0, 0.0))
    t1 = ax.cross(ref).normalized()
    t2 = ax.cross(t1).normalized()
    a, b = [], []
    for i in range(n):
        ang = 2.0 * math.pi * i / n
        d = t1 * math.cos(ang) + t2 * math.sin(ang)
        a.append(_v(bm, M, p0 + d * r0))
        b.append(_v(bm, M, p1 + d * r1))
    for i in range(n):
        j = (i + 1) % n
        _face(bm, (a[i], a[j], b[j], b[i]), mi, smooth)
    _face(bm, a[::-1], mi)
    _face(bm, b, mi)


def _ball(bm, M, c, r, mi, seg=16, rings=8, s=(1.0, 1.0, 1.0)):
    """UV ellipsoid (pole vertices on the Z axis of frame M)."""
    c = Vector(c)
    top = _v(bm, M, (c.x, c.y, c.z + r * s[2]))
    bot = _v(bm, M, (c.x, c.y, c.z - r * s[2]))
    loops = []
    for k in range(1, rings):
        el = 0.5 * math.pi - math.pi * k / rings
        z = math.sin(el) * r * s[2]
        rr = math.cos(el) * r
        loops.append([_v(bm, M, (c.x + rr * s[0] * math.cos(2.0 * math.pi * i / seg),
                                 c.y + rr * s[1] * math.sin(2.0 * math.pi * i / seg),
                                 c.z + z)) for i in range(seg)])
    for i in range(seg):
        j = (i + 1) % seg
        _face(bm, (top, loops[0][i], loops[0][j]), mi, True)
        _face(bm, (bot, loops[-1][j], loops[-1][i]), mi, True)
        for k in range(len(loops) - 1):
            _face(bm, (loops[k][i], loops[k + 1][i], loops[k + 1][j], loops[k][j]), mi, True)


def _patch(bm, c, r, az0, az1, el0, el1, mi, naz, nel, rin, wrap=False, s=(1.0, 1.0, 1.0),
           M=None):
    """Closed shell patch of an ellipsoid between azimuth / elevation limits (radians).

    `M` optionally places the patch in a local frame (identity when omitted).
    """
    c = Vector(c)

    def P(az, el, rr):
        return (c.x + rr * s[0] * math.cos(el) * math.cos(az),
                c.y + rr * s[1] * math.cos(el) * math.sin(az),
                c.z + rr * s[2] * math.sin(el))

    def V(p):
        return bm.verts.new(M @ Vector(p)) if M is not None else bm.verts.new(p)

    cols = naz if wrap else naz + 1
    o = [[V(P(az0 + (az1 - az0) * i / naz, el0 + (el1 - el0) * k / nel, r))
          for k in range(nel + 1)] for i in range(cols)]
    n = [[V(P(az0 + (az1 - az0) * i / naz, el0 + (el1 - el0) * k / nel, rin))
          for k in range(nel + 1)] for i in range(cols)]
    for i in range(naz):
        j = (i + 1) % cols
        for k in range(nel):
            _face(bm, (o[i][k], o[j][k], o[j][k + 1], o[i][k + 1]), mi, True)
            _face(bm, (n[i][k], n[i][k + 1], n[j][k + 1], n[j][k]), mi)
        _face(bm, (o[i][0], n[i][0], n[j][0], o[j][0]), mi)
        _face(bm, (o[i][nel], o[j][nel], n[j][nel], n[i][nel]), mi)
    if not wrap:
        for k in range(nel):
            _face(bm, (o[0][k], o[0][k + 1], n[0][k + 1], n[0][k]), mi)
            _face(bm, (o[naz][k], n[naz][k], n[naz][k + 1], o[naz][k + 1]), mi)


# ----------------------------------------------------------------------------- body parts
def _leg(bm, M, s):
    """Leg + boot of side s (+1 = figure's left = +X), built in the hip-pivot frame M."""
    hx = s * HIP_X
    ax = s * 0.016
    knee = (hx + s * 0.0005, -0.001, 0.074)
    # under-suit leg: thigh (hip -> knee) + shin (knee -> ankle) with joint rings
    _cyl(bm, M, (hx, 0.0, HIP_Z), knee, 0.019, 0.0165, 12, JNT)
    _cyl(bm, M, knee, (ax, 0.0, BOOT_Z - 0.002), 0.0165, 0.016, 12, JNT)
    _ball(bm, M, knee, 0.0172, JNT, 12, 6)
    _cyl(bm, M, (ax, 0.0, 0.026), (ax, 0.0, 0.037), 0.0178, 0.0172, 12, JNT)      # ankle cuff
    # armor: thigh plate, knee pad, shin guard, hip guard
    _box(bm, M, (hx - 0.014, -0.0235, 0.086), (hx + 0.014, -0.014, 0.113), ARM,
         top=(0.86, 1.0), bot=(0.80, 1.0))
    _box(bm, M, (hx - 0.0105, -0.0262, 0.065), (hx + 0.0105, -0.014, 0.085), ARM,
         top=(0.82, 1.0), bot=(0.82, 1.0))
    _box(bm, M, (ax - 0.0125, -0.0215, 0.036), (ax + 0.0125, -0.012, 0.063), ARM,
         top=(0.92, 1.0), bot=(0.80, 1.0))
    _box(bm, M, (hx + s * 0.012, -0.012, 0.098), (hx + s * 0.0205, 0.012, 0.118), ARM,
         top=(1.0, 0.8))
    # boot: sole, upper, toe cap, heel block, ankle collar
    _box(bm, M, (ax - 0.014, -0.0325, 0.0), (ax + 0.014, 0.023, 0.006), JNT)
    _box(bm, M, (ax - 0.0135, -0.0315, 0.006), (ax + 0.0135, 0.022, 0.024), ARM,
         top=(0.90, 0.88))
    _box(bm, M, (ax - 0.014, -0.0325, 0.006), (ax + 0.014, -0.017, 0.018), ARM,
         top=(0.92, 0.85))
    _box(bm, M, (ax - 0.0135, 0.012, 0.006), (ax + 0.0135, 0.023, 0.030), PCK)
    _cyl(bm, M, (ax, 0.0, 0.022), (ax, 0.0, 0.034), 0.0175, 0.0165, 12, ARM)


def _torso(bm):
    I = Matrix.Identity(4)
    # under-suit abdomen (recessed) + armored chest loft (max width 0.078, depth 0.046)
    _loft(bm, I, [(0.128, 0.029, 0.0185, 0.0), (0.140, 0.030, 0.0195, 0.0),
                  (0.152, 0.033, 0.0215, -0.001)], JNT)
    _loft(bm, I, [(0.150, 0.033, 0.0215, -0.001), (0.168, 0.039, 0.023, -0.001),
                  (0.186, 0.034, 0.022, 0.0), (0.198, 0.025, 0.018, 0.001)], ARM)
    # chest plate + central ridge + abdomen lames
    _box(bm, I, (-0.027, -0.0268, 0.153), (0.027, -0.019, 0.193), ARM,
         top=(0.78, 1.0), bot=(0.84, 1.0))
    _box(bm, I, (-0.0035, -0.0298, 0.157), (0.0035, -0.0262, 0.189), ARM, top=(0.7, 1.0))
    _box(bm, I, (-0.023, -0.0228, 0.136), (0.023, -0.017, 0.150), ARM, bot=(0.9, 1.0))
    _box(bm, I, (-0.019, -0.0215, 0.123), (0.019, -0.016, 0.135), ARM, bot=(0.85, 1.0))
    # chest control unit (left) + orange ID tab (right) + shoulder straps
    _box(bm, I, (0.007, -0.0290, 0.171), (0.022, -0.0262, 0.186), PCK)
    _box(bm, I, (-0.022, -0.0284, 0.176), (-0.009, -0.0264, 0.182), STR)
    for s in (-1, 1):
        _box(bm, I, (s * 0.014, -0.0272, 0.186), (s * 0.023, -0.019, 0.1985), PCK)
        _box(bm, I, (s * 0.012, 0.016, 0.186), (s * 0.022, 0.026, 0.1985), PCK)
    # pelvis block + belt + buckle + pouches + codpiece
    _box(bm, I, (-0.035, -0.020, 0.110), (0.035, 0.020, 0.132), JNT, bot=(0.82, 0.86))
    _box(bm, I, (-0.036, -0.0215, 0.1235), (0.036, 0.0215, 0.132), PCK)
    _box(bm, I, (-0.008, -0.0250, 0.1225), (0.008, -0.0210, 0.133), ARM)
    _box(bm, I, (-0.011, -0.0235, 0.107), (0.011, -0.017, 0.123), ARM, bot=(0.6, 1.0))
    for s in (-1, 1):
        _box(bm, I, (s * 0.026, -0.0275, 0.113), (s * 0.035, -0.0205, 0.129), PCK)
        _box(bm, I, (s * 0.034, -0.012, 0.112), (s * 0.0405, 0.012, 0.128), PCK)
    _box(bm, I, (-0.014, 0.019, 0.112), (0.014, 0.0245, 0.128), PCK)          # rear pouch
    # collar flange, neck ring, helmet neck seal
    _cyl(bm, I, (0.0, 0.0, 0.196), (0.0, 0.0, 0.2005), 0.022, 0.0205, 12, ARM)
    _cyl(bm, I, (0.0, 0.0, 0.198), (0.0, 0.0, 0.206), 0.018, 0.018, 12, JNT)
    _cyl(bm, I, (0.0, 0.0, 0.205), (0.0, 0.0, 0.2105), 0.0195, 0.0185, 12, JNT)


def _arm(bm, s, a_upper, a_fore):
    """Arm of side s; angles (deg) swing forward (-Y) from straight down."""
    S = Vector((s * SHO_X, 0.0, SHO_Z))
    ru, rf = math.radians(a_upper), math.radians(a_fore)
    du = Vector((0.0, -math.sin(ru), -math.cos(ru)))
    df = Vector((0.0, -math.sin(rf), -math.cos(rf)))
    E = S + du * 0.040
    H = E + df * 0.038
    hand = H + df * 0.004
    _cyl(bm, Matrix.Identity(4), S, E, 0.0125, 0.0115, 12, ARM)
    _ball(bm, Matrix.Identity(4), E, 0.0120, JNT, 12, 6)
    _cyl(bm, Matrix.Identity(4), E, H, 0.0108, 0.0100, 12, JNT)
    _cyl(bm, Matrix.Identity(4), E.lerp(H, 0.38), H, 0.0120, 0.0115, 12, ARM)   # gauntlet
    _cyl(bm, Matrix.Identity(4), E.lerp(H, 0.36), E.lerp(H, 0.46), 0.0124, 0.0124, 12, PCK)
    _ball(bm, Matrix.Identity(4), hand, 0.0120, JNT, 12, 6)                      # glove
    # pauldron (flattened ellipsoid) + lower rim band; total shoulder width stays <= 0.085
    pc = (s * 0.0260, 0.0, 0.1885)
    ps = (0.98, 1.05, 0.72)
    _ball(bm, Matrix.Identity(4), pc, 0.016, ARM, 16, 6, ps)
    _patch(bm, pc, 0.0166, 0.0, 2.0 * math.pi, math.radians(-62.0), math.radians(-38.0),
           STR if s > 0 else PCK, 16, 1, 0.0135, wrap=True, s=ps)


def _head(bm):
    I = Matrix.Identity(4)
    _ball(bm, I, HELM_C, HELM_R, ARM, 16, 10)
    # visor band (z 0.220 .. 0.236 on -Y), brow ridge, chin guard
    r = HELM_R + 0.0008
    a0, a1 = math.radians(270.0 - 40.0), math.radians(270.0 + 40.0)
    e0 = math.asin((0.220 - HELM_C[2]) / r)
    e1 = math.asin((0.236 - HELM_C[2]) / r)
    _patch(bm, HELM_C, r, a0, a1, e0, e1, VIS, 8, 3, HELM_R - 0.002)
    _patch(bm, HELM_C, r + 0.0012, a0 - 0.08, a1 + 0.08, e1 + 0.01, e1 + 0.17, ARM, 8, 1,
           HELM_R - 0.001)
    _box(bm, I, (-0.013, -0.0268, 0.2035), (0.013, -0.015, 0.2185), ARM,
         top=(0.92, 1.0), bot=(0.72, 1.0))
    # side comm pods + rear vent block + rear crest strip
    for s in (-1, 1):
        _cyl(bm, I, (s * 0.0225, 0.001, 0.2245), (s * 0.0290, 0.001, 0.2245), 0.0075, 0.0062,
             12, JNT)
    _box(bm, I, (-0.010, 0.0205, 0.2135), (0.010, 0.0272, 0.2265), PCK, top=(0.85, 1.0))
    _box(bm, I, (-0.004, 0.0175, 0.236), (0.004, 0.0245, 0.2465), ARM, top=(0.8, 0.8))


def _pack(bm):
    I = Matrix.Identity(4)
    # main block (narrower than the shoulders; its hidden front edge sits inside the torso so
    # the pack is never a loose part) + top cap + bottom skirt
    _box(bm, I, (-0.025, 0.018, 0.130), (0.025, 0.0455, 0.200), PCK, top=(0.90, 0.84))
    _box(bm, I, (-0.019, 0.022, 0.198), (0.019, 0.041, 0.2065), PCK, top=(0.85, 0.8))
    _box(bm, I, (-0.022, 0.022, 0.127), (0.022, 0.043, 0.134), PCK)
    # two life-support tanks (rear face) + straps + valve caps
    for s in (-1, 1):
        _cyl(bm, I, (s * 0.0135, 0.0425, 0.136), (s * 0.0135, 0.0425, 0.194), 0.0075, 0.0075,
             12, ARM)
        _cyl(bm, I, (s * 0.0135, 0.0425, 0.194), (s * 0.0135, 0.0425, 0.199), 0.0045, 0.0035,
             8, JNT)
        _box(bm, I, (s * 0.0135 - 0.0085, 0.040, 0.158), (s * 0.0135 + 0.0085, 0.0500, 0.164),
             PCK)
    # central vent strip with 4 louvre ribs
    _box(bm, I, (-0.0045, 0.043, 0.138), (0.0045, 0.0492, 0.192), JNT)
    for k in range(4):
        z = 0.144 + k * 0.012
        _box(bm, I, (-0.0040, 0.0485, z), (0.0040, 0.0500, z + 0.006), ARM)
    # air hoses from the pack top to the helmet rear
    for s in (-1, 1):
        p0 = Vector((s * 0.012, 0.031, 0.204))
        p1 = Vector((s * 0.012, 0.030, 0.2135))
        p2 = Vector((s * 0.009, 0.022, 0.2200))
        _cyl(bm, I, p0, p1, 0.0036, 0.0036, 8, JNT)
        _cyl(bm, I, p1, p2, 0.0036, 0.0036, 8, JNT)
        _ball(bm, I, p1, 0.0038, JNT, 8, 4)


# ----------------------------------------------------------------------------- assembly
def _build(pose):
    bm = bmesh.new()
    I = Matrix.Identity(4)
    split = 10.0 if pose == "walk" else 0.0
    for s in (-1, 1):
        ang = math.radians(-split * s)            # left leg forward, right leg back
        hip = Vector((s * HIP_X, 0.0, HIP_Z))
        M = (Matrix.Translation(hip) @ Matrix.Rotation(ang, 4, 'X')
             @ Matrix.Translation(-hip))
        _leg(bm, M, s)
    _torso(bm)
    if pose == "signal":
        arms = ((-1, 60.0, 78.0), (1, 3.0, 13.0))
    elif pose == "walk":
        arms = ((-1, -12.0, -4.0), (1, 18.0, 28.0))
    else:
        arms = ((-1, 3.0, 13.0), (1, 3.0, 13.0))
    for s, au, af in arms:
        _arm(bm, s, au, af)
    _head(bm)
    _pack(bm)
    # seat the soles exactly on z = 0 (the walk pose pitches the boots)
    for v in bm.verts:
        if v.co.z < 0.002:
            v.co.z = 0.0
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    return bm


def build_suited_personnel(ctx, variant=0, pose=None):
    """Build one suited figure at the origin and return its (unlinked) asset collection.

    The returned Collection holds the single merged root mesh `SuitedPersonnel_<pose>`;
    it is also dict-like through the custom property `result["root"]` (the mesh object).
    """
    if pose not in POSES:
        if variant in POSES:
            pose = variant
        else:
            try:
                pose = POSES[int(variant) % len(POSES)]
            except (TypeError, ValueError):
                pose = POSES[0]

    col = _BUILT.get(pose)
    if col is not None:
        try:
            if col.name:                       # still a live ID -> reuse (zones may re-request)
                return col
        except Exception:
            pass

    name = "%s_%s" % (NAME, pose)
    mats = _materials()

    bm = _build(pose)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for m in mats:
        me.materials.append(m)

    ob = bpy.data.objects.new(name, me)
    ob["c3d_lod"] = "L2"
    ob["c3d_provenance"] = "observed"
    ob["c3d_pose"] = pose

    col = bpy.data.collections.new(name)
    col["c3d_lod"] = "L2"
    col["c3d_provenance"] = "observed"
    col["c3d_root"] = ob.name
    col.objects.link(ob)
    try:
        col["root"] = ob                     # ID pointer -> result["root"] is the mesh object
    except Exception:
        col["root"] = ob.name
    if col.users == 0:
        col.use_fake_user = True
    _BUILT[pose] = col
    return col
