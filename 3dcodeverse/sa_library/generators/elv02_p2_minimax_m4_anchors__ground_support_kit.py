"""Asset `GroundSupportKit` — reusable ground-support props for the ELV-02 apron.

Four variants, each ONE merged mesh object built at the origin (base z = 0, front toward
local -Y, long axis along local X), no children, no loose parts:

    crane      mobile gantry crane          2.35 x 1.07 x 2.41
    tank       horizontal cryo tank         2.20 x 0.94 x 1.20
    container  ISO cargo container          1.50 x 0.62 x 0.66   (color_idx 0..3)
    floodmast  lattice LED floodlight mast  0.66 x 0.60 x 2.60

`build_ground_support_kit(ctx, variant=0, color_idx=0) -> bpy.types.Collection`

    variant = 0 / None            -> kit collection holding ALL four variants
    variant = "crane" | "tank" | "container" | "floodmast"  (or 0..3)
                                  -> a collection holding ONLY that variant

The kit collection links the four meshes directly AND exposes one child collection per
variant (`GroundSupportKit_<variant>`), so a zone may either instance a child collection
(`empty.instance_type = 'COLLECTION'`, `empty.instance_collection = kit.children[...]`)
or duplicate a mesh object by name (`kit.objects["GroundSupportKit_crane"].copy()`).
Each variant is also reachable as an ID custom property on the kit: `kit["crane"]`.
Containers in other colours: `build_ground_support_kit(ctx, "container", color_idx=2)`.
"""

import math

import bmesh
import bpy
from mathutils import Matrix, Vector

NAME = "GroundSupportKit"
VARIANTS = ("crane", "tank", "container", "floodmast")
CONTAINER_COLORS = ((0.35, 0.10, 0.07), (0.07, 0.28, 0.30), (0.33, 0.34, 0.35), (0.78, 0.79, 0.78))


# ----------------------------------------------------------------------------- materials
def _mat(name, rgb, metallic, rough, weather=0.0, bump=0.0, rough_var=0.0, scale=30.0,
         emit=None, strength=0.0, stripes=False):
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
        div.inputs[1].default_value = 0.05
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
        bp.inputs["Distance"].default_value = 0.004
        nt.links.new(nz.outputs["Fac"], bp.inputs["Height"])
        nt.links.new(bp.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def _materials(color_idx=0):
    c = CONTAINER_COLORS[int(color_idx) % len(CONTAINER_COLORS)]
    return {
        "yellow": _mat("M_CraneYellow", (0.80, 0.58, 0.06), 0.1, 0.5, weather=0.20, bump=0.08,
                       rough_var=0.12, scale=18.0),
        "dark": _mat("M_DarkSteel", (0.08, 0.09, 0.10), 0.7, 0.5, weather=0.20, bump=0.10,
                     rough_var=0.10, scale=40.0),
        "steel": _mat("M_KitSteel", (0.42, 0.44, 0.46), 0.85, 0.42, weather=0.18, bump=0.06,
                      rough_var=0.10, scale=30.0),
        "glass": _mat("M_Glass", (0.03, 0.05, 0.06), 0.2, 0.10),
        "hazard": _mat("M_KitHazard", (0.85, 0.65, 0.05), 0.0, 0.5, bump=0.05, stripes=True),
        "beacon": _mat("M_KitBeacon", (0.20, 0.03, 0.02), 0.0, 0.3, emit=(1.0, 0.06, 0.03),
                       strength=18.0),
        "white": _mat("M_TankWhite", (0.82, 0.83, 0.84), 0.1, 0.4, weather=0.12, bump=0.05,
                      rough_var=0.10, scale=14.0),
        "band": _mat("M_TankBand", (0.10, 0.25, 0.55), 0.1, 0.4, weather=0.15, bump=0.05,
                     scale=14.0),
        "frost": _mat("M_TankFrost", (0.86, 0.88, 0.90), 0.0, 0.75, weather=0.10, bump=0.25,
                      scale=45.0),
        "grate": _mat("M_Grate", (0.14, 0.15, 0.16), 0.6, 0.6, weather=0.18, bump=0.25,
                      scale=60.0),
        "paint": _mat("M_ContainerPaint%d" % (int(color_idx) % 4), c, 0.15, 0.6, weather=0.24,
                      bump=0.10, rough_var=0.12, scale=12.0),
        "concrete": _mat("M_MastConcrete", (0.36, 0.37, 0.38), 0.0, 0.85, weather=0.22,
                         bump=0.30, scale=22.0),
        "led": _mat("M_FloodLED", (0.10, 0.10, 0.10), 0.0, 0.3, emit=(0.95, 0.97, 1.00),
                    strength=6.0),
    }


# ----------------------------------------------------------------------------- bmesh helpers
def _box(bm, x0, x1, y0, y1, z0, z1, mi, M=None):
    x0, x1 = min(x0, x1), max(x0, x1)
    y0, y1 = min(y0, y1), max(y0, y1)
    z0, z1 = min(z0, z1), max(z0, z1)
    v = [bm.verts.new(p) for p in ((x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
                                   (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1))]
    if M is not None:
        for vert in v:
            vert.co = M @ vert.co
    for f in ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)):
        bm.faces.new([v[i] for i in f]).material_index = mi


def _tube(bm, p0, p1, r, n, mi, r1=None, caps=(True, True), smooth=True):
    p0, p1 = Vector(p0), Vector(p1)
    r1 = r if r1 is None else r1
    ax = p1 - p0
    if ax.length < 1e-9:
        return
    ax.normalize()
    ref = Vector((0.0, 0.0, 1.0)) if abs(ax.z) < 0.9 else Vector((1.0, 0.0, 0.0))
    t1 = ax.cross(ref).normalized()
    t2 = ax.cross(t1).normalized()
    a, b = [], []
    for i in range(n):
        ang = 2.0 * math.pi * i / n
        d = t1 * math.cos(ang) + t2 * math.sin(ang)
        a.append(bm.verts.new(p0 + d * r))
        b.append(bm.verts.new(p1 + d * r1))
    for i in range(n):
        j = (i + 1) % n
        f = bm.faces.new((a[i], a[j], b[j], b[i]))
        f.material_index = mi
        f.smooth = smooth
    if caps[0]:
        bm.faces.new(a[::-1]).material_index = mi
    if caps[1]:
        bm.faces.new(b).material_index = mi


def _beam(bm, p0, p1, w, h, mi, up=(0.0, 0.0, 1.0)):
    """Box-section strut between two points (w across, h along the `up` reference)."""
    p0, p1 = Vector(p0), Vector(p1)
    t = (p1 - p0).normalized()
    ref = Vector(up)
    if abs(t.dot(ref)) > 0.95:
        ref = Vector((1.0, 0.0, 0.0))
    s = t.cross(ref).normalized()
    u = s.cross(t).normalized()
    ring = lambda p: [bm.verts.new(p + s * (w * 0.5 * a) + u * (h * 0.5 * b))
                      for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    a, b = ring(p0), ring(p1)
    for i in range(4):
        j = (i + 1) % 4
        bm.faces.new((a[i], a[j], b[j], b[i])).material_index = mi
    bm.faces.new(a[::-1]).material_index = mi
    bm.faces.new(b).material_index = mi


def _bolt(bm, c, nrm, r, h, mi):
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


def _lathe_x(bm, prof, zc, n, mats):
    """Revolve profile [(x, r)] about the X axis at height zc; mats per profile segment."""
    rings = []
    for x, r in prof:
        if r < 1e-6:
            rings.append([bm.verts.new((x, 0.0, zc))])
        else:
            rings.append([bm.verts.new((x, r * math.cos(2.0 * math.pi * i / n),
                                        zc + r * math.sin(2.0 * math.pi * i / n)))
                          for i in range(n)])
    for k in range(len(prof) - 1):
        a, b = rings[k], rings[k + 1]
        for i in range(n):
            j = (i + 1) % n
            if len(a) == 1 and len(b) == 1:
                continue
            if len(a) == 1:
                vs = (a[0], b[i], b[j])
            elif len(b) == 1:
                vs = (a[i], a[j], b[0])
            else:
                vs = (a[i], a[j], b[j], b[i])
            f = bm.faces.new(vs)
            f.material_index = mats[k]
            f.smooth = True


def _sweep(bm, pts, r, n, mi):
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


# ----------------------------------------------------------------------------- crane
def _build_crane(bm):
    YEL, DRK, GLS, HAZ, BCN, STL = range(6)
    # ---- wheel bogies: tyre + hub + axle block + bogie yoke
    for sx in (-1, 1):
        for sy in (-1, 1):
            x, y = sx * 0.95, sy * 0.50
            _tube(bm, (x, y - 0.035, 0.11), (x, y + 0.035, 0.11), 0.11, 20, DRK)
            _tube(bm, (x, y - 0.040, 0.11), (x, y + 0.040, 0.11), 0.055, 14, STL)
            _tube(bm, (x, y - 0.046, 0.11), (x, y + 0.046, 0.11), 0.018, 8, DRK)
            _box(bm, x - 0.07, x + 0.07, sy * 0.40, sy * 0.455, 0.06, 0.20, YEL)     # axle block
            _box(bm, x - 0.10, x + 0.10, sy * 0.42, sy * 0.46, 0.17, 0.23, YEL)      # bogie yoke
            _box(bm, x - 0.11, x + 0.11, sy * 0.465, sy * 0.545, 0.215, 0.235, HAZ)  # mud guard
    # ---- chassis frame: deck, side rails, cross members, end bumpers
    _box(bm, -1.05, 1.05, -0.45, 0.45, 0.16, 0.30, YEL)
    for sy in (-1, 1):
        _box(bm, -1.05, 1.05, sy * 0.45, sy * 0.47, 0.17, 0.29, DRK)
        for xb in (-0.60, -0.20, 0.20, 0.60):
            _bolt(bm, (xb, sy * 0.47, 0.23), (0, sy, 0), 0.012, 0.008, STL)
    for xb in (-0.85, -0.30, 0.30, 0.85):
        _box(bm, xb - 0.03, xb + 0.03, -0.45, 0.45, 0.15, 0.17, DRK)
    for sx in (-1, 1):                                    # hazard bumpers + tow lugs
        _box(bm, sx * 1.05, sx * 1.15, -0.47, 0.47, 0.15, 0.29, HAZ)
        _box(bm, sx * 1.15, sx * 1.165, -0.30, 0.30, 0.18, 0.26, DRK)
        for sy in (-1, 1):
            _tube(bm, (sx * 1.13, sy * 0.36, 0.30), (sx * 1.13, sy * 0.36, 0.34), 0.022, 8, DRK)
    # ---- machinery deck: power pack, exhaust, handrails
    _box(bm, -0.30, 0.30, -0.26, 0.26, 0.30, 0.52, YEL)
    _box(bm, -0.28, 0.28, -0.28, 0.28, 0.52, 0.54, DRK)
    for k in range(5):
        _box(bm, -0.24 + k * 0.10, -0.18 + k * 0.10, -0.275, -0.26, 0.33, 0.49, DRK)   # louvres
    _tube(bm, (0.22, 0.16, 0.54), (0.22, 0.16, 0.70), 0.022, 8, DRK)
    _box(bm, 0.34, 0.62, -0.20, 0.20, 0.30, 0.44, DRK)     # hydraulic tank
    _tube(bm, (0.48, 0.0, 0.44), (0.48, 0.0, 0.50), 0.03, 10, STL)
    # ---- A-frame legs + gussets + ties
    for sx in (-1, 1):
        for sy in (-1, 1):
            p0 = Vector((sx * 0.85, sy * 0.42, 0.30))
            p1 = Vector((sx * 0.55, sy * 0.20, 1.95))
            _beam(bm, p0, p1, 0.08, 0.08, YEL)
            _box(bm, p0.x - 0.08, p0.x + 0.08, p0.y - 0.08, p0.y + 0.08, 0.30, 0.33, DRK)   # foot plate
            for dx, dy in ((-0.055, -0.055), (0.055, -0.055), (0.055, 0.055), (-0.055, 0.055)):
                _bolt(bm, (p0.x + dx, p0.y + dy, 0.33), (0, 0, 1), 0.009, 0.007, STL)
            pm = p0.lerp(p1, 0.50)
            _box(bm, pm.x - 0.055, pm.x + 0.055, pm.y - 0.055, pm.y + 0.055,
                 pm.z - 0.05, pm.z + 0.05, DRK)                                          # splice
            _box(bm, p1.x - 0.07, p1.x + 0.07, p1.y - 0.07, p1.y + 0.07, 1.90, 1.95, DRK)  # head plate
        # end-frame tie beam + X bracing (in the end plane)
        for t in (0.34, 0.72):
            a = Vector((sx * 0.85, -0.42, 0.30)).lerp(Vector((sx * 0.55, -0.20, 1.95)), t)
            b = Vector((sx * 0.85, 0.42, 0.30)).lerp(Vector((sx * 0.55, 0.20, 1.95)), t)
            _beam(bm, a, b, 0.05, 0.05, YEL)
        a0 = Vector((sx * 0.85, -0.42, 0.30)).lerp(Vector((sx * 0.55, -0.20, 1.95)), 0.34)
        b0 = Vector((sx * 0.85, 0.42, 0.30)).lerp(Vector((sx * 0.55, 0.20, 1.95)), 0.34)
        a1 = Vector((sx * 0.85, -0.42, 0.30)).lerp(Vector((sx * 0.55, -0.20, 1.95)), 0.72)
        b1 = Vector((sx * 0.85, 0.42, 0.30)).lerp(Vector((sx * 0.55, 0.20, 1.95)), 0.72)
        _tube(bm, a0, b1, 0.014, 8, DRK, caps=(False, False))
        _tube(bm, b0, a1, 0.014, 8, DRK, caps=(False, False))
    for sy in (-1, 1):                                    # longitudinal ties
        a = Vector((-0.85, sy * 0.42, 0.30)).lerp(Vector((-0.55, sy * 0.20, 1.95)), 0.34)
        b = Vector((0.85, sy * 0.42, 0.30)).lerp(Vector((0.55, sy * 0.20, 1.95)), 0.34)
        _tube(bm, a, b, 0.016, 8, DRK, caps=(False, False))
    # ---- boom box girder with stiffeners, rails and end plates
    _box(bm, -1.15, 1.15, -0.15, 0.15, 1.95, 2.21, YEL)
    for sy in (-1, 1):
        _box(bm, -1.15, 1.15, sy * 0.15, sy * 0.162, 2.14, 2.21, DRK)      # trolley rail
        _box(bm, -1.15, 1.15, sy * 0.15, sy * 0.156, 1.95, 1.985, DRK)    # bottom flange
        for k in range(12):
            x = -1.05 + k * 0.19
            _box(bm, x - 0.008, x + 0.008, sy * 0.15, sy * 0.158, 1.99, 2.13, YEL)
            _bolt(bm, (x, sy * 0.158, 2.06), (0, sy, 0), 0.007, 0.005, STL)
    for sx in (-1, 1):
        _box(bm, sx * 1.15, sx * 1.168, -0.16, 0.16, 1.94, 2.22, HAZ)     # end plates
    _box(bm, 0.80, 1.15, -0.155, 0.155, 2.21, 2.225, HAZ)                 # tip warning band
    # ---- trolley, sheaves, hoist cables, hook block
    _box(bm, 0.25, 0.55, -0.17, 0.17, 1.83, 1.95, DRK)
    _box(bm, 0.23, 0.57, -0.19, 0.19, 1.815, 1.83, STL)
    for sy in (-1, 1):
        _box(bm, 0.26, 0.54, sy * 0.165, sy * 0.20, 1.95, 2.24, YEL)     # side cheek plates
        for xw in (0.31, 0.49):
            _tube(bm, (xw, sy * 0.155, 2.235), (xw, sy * 0.185, 2.235), 0.03, 12, DRK)
    _tube(bm, (0.33, -0.06, 1.80), (0.33, 0.06, 1.80), 0.04, 14, STL)
    _tube(bm, (0.47, -0.06, 1.80), (0.47, 0.06, 1.80), 0.04, 14, STL)
    for dx in (-0.06, 0.06):
        for dy in (-0.04, 0.04):
            _tube(bm, (0.40 + dx, dy, 1.83), (0.40 + dx * 0.5, dy * 0.5, 1.36), 0.006, 6, DRK,
                  caps=(False, False))
    _box(bm, 0.35, 0.45, -0.03, 0.03, 1.24, 1.36, HAZ)                   # hook block
    _tube(bm, (0.40, -0.036, 1.31), (0.40, 0.036, 1.31), 0.035, 12, DRK)
    _tube(bm, (0.40, 0.0, 1.24), (0.40, 0.0, 1.19), 0.014, 8, DRK)
    _sweep(bm, [(0.40, 0.0, 1.19), (0.385, 0.0, 1.15), (0.40, 0.0, 1.115), (0.425, 0.0, 1.13),
                (0.43, 0.0, 1.16)], 0.012, 8, STL)
    # ---- operator cab (under the boom, glass on -Y and both ends) + hangers
    _box(bm, -0.76, -0.34, -0.17, 0.17, 1.55, 1.89, YEL)
    _box(bm, -0.775, -0.325, -0.185, 0.185, 1.53, 1.56, DRK)             # floor skirt
    _box(bm, -0.77, -0.33, -0.18, 0.18, 1.88, 1.90, DRK)                 # roof cap
    _box(bm, -0.72, -0.38, -0.178, -0.165, 1.62, 1.84, GLS)              # front glazing
    _box(bm, -0.768, -0.755, -0.13, 0.13, 1.62, 1.84, GLS)               # -X glazing
    _box(bm, -0.345, -0.332, -0.13, 0.13, 1.62, 1.84, GLS)               # +X glazing
    for xm in (-0.55,):
        _box(bm, xm - 0.008, xm + 0.008, -0.181, -0.170, 1.60, 1.86, YEL)  # mullion
    _box(bm, -0.74, -0.36, -0.176, -0.168, 1.60, 1.62, HAZ)              # sill stripe
    for xh in (-0.70, -0.40):
        for yh in (-0.12, 0.12):
            _box(bm, xh - 0.015, xh + 0.015, yh - 0.015, yh + 0.015, 1.89, 1.955, DRK)
    _tube(bm, (-0.55, -0.17, 1.90), (-0.55, -0.17, 1.99), 0.008, 6, DRK)   # antenna
    # ---- counterweight stack with lifting lugs + boom-tip beacon
    _box(bm, -1.20, -0.80, -0.18, 0.18, 2.21, 2.41, DRK)
    for k in range(3):
        z = 2.245 + k * 0.06
        _box(bm, -1.205, -0.795, -0.185, 0.185, z, z + 0.012, STL)      # plate seams
    for sy in (-1, 1):
        _box(bm, -1.10, -0.90, sy * 0.10, sy * 0.13, 2.41, 2.44, YEL)   # lugs
    _box(bm, -1.16, -0.84, -0.14, 0.14, 2.41, 2.42, HAZ)
    _tube(bm, (1.08, 0.0, 2.21), (1.08, 0.0, 2.235), 0.04, 12, DRK)
    _tube(bm, (1.08, 0.0, 2.235), (1.08, 0.0, 2.30), 0.03, 12, BCN)
    _tube(bm, (1.08, 0.0, 2.30), (1.08, 0.0, 2.315), 0.022, 10, DRK)
    # ---- access ladder on the +Y side of the -X end frame
    _box(bm, -1.03, -0.95, 0.44, 0.56, 0.25, 0.30, DRK)                 # ladder foot bracket
    for sy in (-0.06, 0.06):
        _tube(bm, (-0.99, sy + 0.47, 0.29), (-0.99, sy + 0.47, 1.90), 0.008, 6, STL)
    for k in range(14):
        z = 0.38 + k * 0.11
        _tube(bm, (-0.99, 0.41, z), (-0.99, 0.53, z), 0.006, 6, STL, caps=(False, False))
    for z in (0.55, 1.10, 1.65):
        x = -0.85 + 0.30 * ((z - 0.30) / 1.65)
        _tube(bm, (x, 0.36, z), (-0.99, 0.47, z), 0.007, 6, STL, caps=(False, False))


# ----------------------------------------------------------------------------- tank
def _build_tank(bm):
    WHT, BND, DRK, GRT, FRS, STL = range(6)
    R, ZC, HL, DOME = 0.42, 0.62, 0.85, 0.25
    # ---- base plate + saddles + anchor bolts
    _box(bm, -1.00, 1.00, -0.45, 0.45, 0.0, 0.04, DRK)
    for sx in (-1, 1):
        x = sx * 0.55
        _box(bm, x - 0.07, x + 0.07, -0.40, 0.40, 0.04, 0.34, DRK)
        _box(bm, x - 0.10, x + 0.10, -0.42, 0.42, 0.04, 0.07, STL)       # saddle foot
        for sy in (-1, 1):
            _box(bm, x - 0.085, x + 0.085, sy * 0.36, sy * 0.40, 0.07, 0.44, STL)   # web
            for dx in (-0.07, 0.07):
                _bolt(bm, (x + dx, sy * 0.43, 0.04), (0, 0, 1), 0.012, 0.010, STL)
    # ---- shell (frost end caps, blue band, weld seams)
    prof, mats = [(-HL - DOME, 0.0)], []
    steps = 6
    for k in range(1, steps + 1):
        a = 0.5 * math.pi * k / steps
        prof.append((-HL - DOME * math.cos(a), R * math.sin(a)))
        mats.append(FRS)
    for x in (-0.62, -0.30, -0.10, 0.10, 0.30, 0.62):
        prof.append((x, R))
        mats.append(BND if abs(x) < 0.11 else WHT)
    for k in range(steps - 1, -1, -1):
        a = 0.5 * math.pi * k / steps
        prof.append((HL + DOME * math.cos(a), R * math.sin(a)))
        mats.append(FRS)
    _lathe_x(bm, prof, ZC, 28, mats)
    for x in (-0.62, -0.30, 0.30, 0.62):                                # weld seam rings
        _tube(bm, (x - 0.008, 0.0, ZC), (x + 0.008, 0.0, ZC), R + 0.006, 28, STL, caps=(False, False))
    _tube(bm, (-HL - 0.004, 0.0, ZC), (-HL + 0.012, 0.0, ZC), R + 0.006, 28, STL, caps=(False, False))
    _tube(bm, (HL - 0.012, 0.0, ZC), (HL + 0.004, 0.0, ZC), R + 0.006, 28, STL, caps=(False, False))
    _tube(bm, (1.09, 0.0, ZC), (1.12, 0.0, ZC), 0.07, 12, DRK)          # end manway
    _tube(bm, (1.12, 0.0, ZC), (1.125, 0.0, ZC), 0.085, 12, STL)
    # ---- top walkway (grated) on brackets, handrails, ladder + landing
    _box(bm, -0.80, 0.80, -0.20, 0.20, 1.05, 1.08, GRT)
    for k in range(9):
        x = -0.76 + k * 0.19
        _box(bm, x - 0.008, x + 0.008, -0.20, 0.20, 1.035, 1.05, STL)
    for sy in (-1, 1):
        _box(bm, -0.80, 0.80, sy * 0.20, sy * 0.215, 1.04, 1.085, STL)
    for x in (-0.70, -0.25, 0.25, 0.70):
        for sy in (-1, 1):
            _beam(bm, (x, sy * 0.20, 1.05), (x, sy * 0.30, 0.92), 0.03, 0.02, DRK)
    for sy, x0, x1 in ((1, -0.78, 0.78), (-1, -0.48, 0.78)):
        y = sy * 0.205
        n = max(2, int(round((x1 - x0) / 0.26)) + 1)
        for i in range(n):
            x = x0 + (x1 - x0) * i / (n - 1)
            _tube(bm, (x, y, 1.08), (x, y, 1.234), 0.009, 8, STL)
        _tube(bm, (x0, y, 1.234), (x1, y, 1.234), 0.010, 8, STL)
        _tube(bm, (x0, y, 1.160), (x1, y, 1.160), 0.007, 6, STL, caps=(False, False))
        _box(bm, x0, x1, sy * 0.212, sy * 0.220, 1.08, 1.115, BND)      # kick plate
    # ladder at x = -0.95 on the -Y side, with landing to the walkway
    for xr in (-1.01, -0.89):
        _tube(bm, (xr, -0.47, 0.0), (xr, -0.47, 1.234), 0.010, 8, STL)
    for k in range(11):
        z = 0.10 + k * 0.10
        _tube(bm, (-1.01, -0.47, z), (-0.89, -0.47, z), 0.007, 6, STL, caps=(False, False))
    _box(bm, -1.03, -0.87, -0.49, -0.45, 0.0, 0.03, DRK)                 # ladder foot
    _box(bm, -1.03, -0.50, -0.48, -0.20, 1.05, 1.08, GRT)               # landing
    _box(bm, -1.03, -0.50, -0.48, -0.47, 1.04, 1.085, STL)
    for xl in (-1.02, -0.88, -0.60):
        _beam(bm, (xl, -0.47, 0.90), (xl, -0.30, 0.80), 0.02, 0.02, DRK)
    for xg in (-1.03, -0.50):
        _tube(bm, (xg, -0.47, 1.234), (xg, -0.22, 1.234), 0.010, 8, STL)
        _tube(bm, (xg, -0.22, 1.08), (xg, -0.22, 1.234), 0.009, 8, STL)
    # ---- vent stack, valves, pipe run on the +Y shoulder
    _tube(bm, (-0.38, 0.28, 0.90), (-0.38, 0.28, 1.15), 0.05, 14, WHT)
    _tube(bm, (-0.38, 0.28, 1.15), (-0.38, 0.28, 1.17), 0.062, 14, STL)
    _tube(bm, (-0.38, 0.28, 0.98), (-0.38, 0.28, 1.00), 0.06, 14, STL)
    for xv in (0.22, 0.56):
        _tube(bm, (xv, 0.28, 0.90), (xv, 0.28, 1.00), 0.03, 10, WHT)
        _box(bm, xv - 0.035, xv + 0.035, 0.245, 0.345, 1.00, 1.05, DRK)
        _tube(bm, (xv, 0.28, 1.05), (xv, 0.28, 1.085), 0.012, 8, STL)
        _tube(bm, (xv, 0.28, 1.085), (xv, 0.28, 1.095), 0.055, 14, BND)   # hand wheel
    _tube(bm, (-0.38, 0.33, 0.96), (0.60, 0.33, 0.96), 0.022, 8, STL)
    for xc in (-0.15, 0.05, 0.39):
        _box(bm, xc - 0.012, xc + 0.012, 0.30, 0.35, 0.86, 0.98, DRK)
    # ---- nameplate + level gauge on the -Y side
    _box(bm, -0.14, 0.14, -0.428, -0.418, 0.56, 0.68, BND)
    _tube(bm, (0.40, -0.43, 0.40), (0.40, -0.43, 0.84), 0.012, 8, STL)
    for z in (0.40, 0.84):
        _tube(bm, (0.40, -0.33, z), (0.40, -0.43, z), 0.012, 8, STL)


# ----------------------------------------------------------------------------- container
def _build_container(bm):
    PNT, DRK, STL = range(3)
    HX, HY, H = 0.75, 0.31, 0.66
    _box(bm, -HX + 0.012, HX - 0.012, -HY + 0.016, HY - 0.016, 0.02, 0.645, PNT)   # core shell
    # ---- corner castings, posts, top / bottom rails
    for sx in (-1, 1):
        for sy in (-1, 1):
            for z0, z1 in ((0.0, 0.06), (H - 0.06, H)):
                _box(bm, sx * (HX - 0.06), sx * HX, sy * (HY - 0.06), sy * HY, z0, z1, STL)
            _box(bm, sx * (HX - 0.05), sx * (HX - 0.012), sy * (HY - 0.05), sy * (HY - 0.012),
                 0.06, H - 0.06, PNT)
    for sy in (-1, 1):
        _box(bm, -HX + 0.06, HX - 0.06, sy * (HY - 0.016), sy * HY, 0.0, 0.07, PNT)     # bottom rail
        _box(bm, -HX + 0.06, HX - 0.06, sy * (HY - 0.016), sy * HY, H - 0.075, H - 0.005, PNT)
        for xp in (-0.36, 0.36):                                                        # forklift pockets
            _box(bm, xp - 0.09, xp + 0.09, sy * (HY - 0.004), sy * (HY + 0.002), 0.012, 0.058, DRK)
            _box(bm, xp - 0.10, xp + 0.10, sy * (HY - 0.002), sy * (HY + 0.004), 0.052, 0.062, STL)
    for sx in (-1, 1):
        _box(bm, sx * (HX - 0.016), sx * HX, -HY + 0.06, HY - 0.06, 0.0, 0.07, PNT)
        _box(bm, sx * (HX - 0.016), sx * HX, -HY + 0.06, HY - 0.06, H - 0.075, H - 0.005, PNT)
    # ---- corrugated long sides (16 corrugations, 0.015 deep)
    n = 16
    x0, x1 = -HX + 0.05, HX - 0.05
    p = (x1 - x0) / n
    for sy in (-1, 1):
        pts = []
        for i in range(n):
            for f, ins in ((0.0, 0), (0.30, 0), (0.42, 1), (0.88, 1)):
                pts.append((x0 + (i + f) * p, sy * (HY - (0.015 if ins else 0.0))))
        pts.append((x1, sy * HY))
        lo = [bm.verts.new((x, y, 0.07)) for x, y in pts]
        hi = [bm.verts.new((x, y, H - 0.075)) for x, y in pts]
        for a in range(len(pts) - 1):
            bm.faces.new((lo[a], lo[a + 1], hi[a + 1], hi[a])).material_index = PNT
    # ---- corrugated roof with transverse ribs
    _box(bm, -HX + 0.02, HX - 0.02, -HY + 0.02, HY - 0.02, 0.645, 0.652, PNT)
    for k in range(11):
        x = -0.66 + k * 0.132
        _box(bm, x - 0.022, x + 0.022, -HY + 0.03, HY - 0.03, 0.652, 0.66, PNT)
    # ---- door end at +X: 2 panels, 4 lock bars, handles, hinges, gasket frame
    for sy in (-1, 1):
        _box(bm, HX - 0.014, HX - 0.004, sy * 0.012, sy * (HY - 0.05), 0.075, H - 0.08, PNT)
        for k in range(3):
            z = 0.16 + k * 0.16
            _box(bm, HX - 0.006, HX - 0.001, sy * 0.03, sy * (HY - 0.07), z, z + 0.10, PNT)
        for yb in (0.075, 0.205):
            _tube(bm, (HX - 0.004, sy * yb, 0.06), (HX - 0.004, sy * yb, H - 0.06), 0.008, 8, STL)
            for z in (0.10, H - 0.10):
                _box(bm, HX - 0.014, HX + 0.004, sy * yb - 0.016, sy * yb + 0.016, z - 0.012,
                     z + 0.012, DRK)                                       # bar guides
            _box(bm, HX - 0.004, HX + 0.004, sy * yb - 0.05 * sy, sy * yb + 0.02 * sy, 0.30, 0.325,
                 DRK)                                                      # handle
        for z in (0.12, 0.30, 0.48, H - 0.14):
            _tube(bm, (HX - 0.004, sy * (HY - 0.045), z - 0.02), (HX - 0.004, sy * (HY - 0.045),
                                                                 z + 0.02), 0.008, 6, STL)
    _box(bm, HX - 0.016, HX - 0.006, -0.012, 0.012, 0.075, H - 0.08, DRK)   # centre gasket
    # ---- blind end (-X) corrugation ribs + data plate
    for k in range(7):
        y = -0.24 + k * 0.08
        _box(bm, -HX - 0.002, -HX + 0.012, y - 0.022, y + 0.022, 0.075, H - 0.08, PNT)
    _box(bm, HX - 0.002, HX + 0.003, 0.08, 0.20, 0.44, 0.52, STL)           # CSC plate


# ----------------------------------------------------------------------------- floodmast
def _build_floodmast(bm):
    CON, STL, DRK, LED = range(4)
    # ---- concrete base with chamfer skirt and anchor bolts
    _box(bm, -0.30, 0.30, -0.30, 0.30, 0.0, 0.12, CON)
    _box(bm, -0.27, 0.27, -0.27, 0.27, 0.12, 0.135, CON)
    _box(bm, -0.13, 0.13, -0.13, 0.13, 0.12, 0.15, DRK)                     # base plate
    for sx in (-1, 1):
        for sy in (-1, 1):
            _bolt(bm, (sx * 0.10, sy * 0.10, 0.15), (0, 0, 1), 0.012, 0.012, STL)
    # ---- cable reel standing on the base beside the mast
    rx, ry, rz = 0.20, 0.19, 0.135 + 0.16
    for yo in (-0.05, 0.05):
        _tube(bm, (rx, ry + yo - 0.006, rz), (rx, ry + yo + 0.006, rz), 0.16, 20, STL)
    _tube(bm, (rx, ry - 0.045, rz), (rx, ry + 0.045, rz), 0.11, 18, DRK)
    _tube(bm, (rx, ry - 0.065, rz), (rx, ry + 0.065, rz), 0.022, 8, STL)
    for sy in (-1, 1):
        _box(bm, rx - 0.02, rx + 0.02, ry + sy * 0.058 - 0.006, ry + sy * 0.058 + 0.006, 0.135, rz + 0.03,
             STL)                                                          # reel A-stand
    _sweep(bm, [(rx - 0.05, ry - 0.03, rz + 0.10), (rx - 0.12, ry - 0.06, 0.20),
                (rx - 0.16, ry - 0.10, 0.145), (rx - 0.10, ry - 0.16, 0.135)], 0.010, 6, DRK)
    # ---- triangular lattice mast (3 legs, X bracing every 0.35)
    leg_r = 0.105
    legs = [(leg_r * math.cos(math.radians(90 + 120 * i)),
             leg_r * math.sin(math.radians(90 + 120 * i))) for i in range(3)]
    z0, z1 = 0.15, 2.35
    for lx, ly in legs:
        _tube(bm, (lx, ly, z0), (lx, ly, z1), 0.014, 8, STL)
        _box(bm, lx - 0.025, lx + 0.025, ly - 0.025, ly + 0.025, z0 - 0.03, z0, DRK)
    nlev = 6
    dz = (z1 - z0) / nlev
    for k in range(nlev):
        za, zb = z0 + k * dz, z0 + (k + 1) * dz
        for i in range(3):
            ax, ay = legs[i]
            bx, by = legs[(i + 1) % 3]
            _tube(bm, (ax, ay, zb), (bx, by, zb), 0.007, 6, STL, caps=(False, False))
            _tube(bm, (ax, ay, za), (bx, by, zb), 0.006, 6, DRK, caps=(False, False))
            _tube(bm, (bx, by, za), (ax, ay, zb), 0.006, 6, DRK, caps=(False, False))
    # ---- junction box, feeder cable, climbing rungs
    _box(bm, -0.19, -0.11, -0.03, 0.03, 0.135, 0.27, DRK)
    _box(bm, -0.195, -0.185, -0.02, 0.02, 0.16, 0.25, STL)
    _sweep(bm, [(-0.15, 0.0, 0.27), (-0.13, 0.0, 0.40), (-0.06, 0.02, 0.62), (-0.02, 0.05, 0.80),
                (-0.02, 0.05, 1.90), (-0.04, 0.03, 2.30), (-0.02, 0.0, 2.36)], 0.008, 6, DRK)
    for k in range(10):
        z = 0.55 + k * 0.18
        _tube(bm, (legs[1][0], legs[1][1], z), (legs[2][0], legs[2][1], z), 0.005, 6, STL,
              caps=(False, False))
    # ---- head frame: crossarm, yoke, 4 LED panels tilted 35 deg toward -Y
    _box(bm, -0.06, 0.06, -0.06, 0.06, 2.33, 2.38, DRK)
    _box(bm, -0.30, 0.30, -0.035, 0.035, 2.38, 2.42, STL)
    _box(bm, -0.03, 0.03, -0.22, 0.06, 2.38, 2.42, STL)
    for sy, lg in ((1, legs[2]), (-1, legs[1])):
        _beam(bm, (sy * 0.22, 0.0, 2.40), (lg[0], lg[1], 2.15), 0.016, 0.016, STL)
    rot = Matrix.Rotation(math.radians(35.0), 4, 'X')
    for ix, px in enumerate((-0.20, 0.20)):
        for iz, pz in enumerate((2.47, 2.57)):
            M = Matrix.Translation((px, -0.10, pz)) @ rot
            _box(bm, -0.08, 0.08, -0.025, 0.025, -0.06, 0.06, DRK, M)      # housing
            _box(bm, -0.072, 0.072, -0.030, -0.025, -0.052, 0.052, LED, M)  # lens
            for k in range(4):                                             # cooling fins (rear)
                fx = -0.06 + k * 0.04
                _box(bm, fx - 0.006, fx + 0.006, 0.025, 0.040, -0.05, 0.05, STL, M)
            _box(bm, -0.02, 0.02, 0.020, 0.055, -0.012, 0.012, STL, M)     # tilt yoke
    for pz in (2.47, 2.57):                                                # panel crossbars
        _box(bm, -0.27, 0.27, -0.075, -0.045, pz + 0.005, pz + 0.03, STL)
    _box(bm, -0.03, 0.03, -0.20, -0.05, 2.42, 2.60, STL)                   # vertical spine
    _tube(bm, (0.0, 0.05, 2.42), (0.0, 0.05, 2.52), 0.008, 6, DRK)


# ----------------------------------------------------------------------------- assembly
def _finish(bm, name, mats, col):
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for m in mats:
        me.materials.append(m)
    ob = bpy.data.objects.new(name, me)
    col.objects.link(ob)
    ob["c3d_lod"] = "L1"
    ob["c3d_provenance"] = "inferred"
    return ob


def _variant(bm, key, mats, col):
    ob = _finish(bm, "%s_%s" % (NAME, key), mats, col)
    ob["c3d_variant"] = key
    if key in ("crane", "floodmast"):
        ob["c3d_emissive"] = True
    return ob


def _slots(m, key, color_idx=0):
    if key == "crane":
        return [m["yellow"], m["dark"], m["glass"], m["hazard"], m["beacon"], m["steel"]]
    if key == "tank":
        return [m["white"], m["band"], m["dark"], m["grate"], m["frost"], m["steel"]]
    if key == "container":
        return [m["paint"], m["dark"], m["steel"]]
    return [m["concrete"], m["steel"], m["dark"], m["led"]]


def _build_variant(key, mats, col, color_idx=0):
    bm = bmesh.new()
    {"crane": _build_crane, "tank": _build_tank, "container": _build_container,
     "floodmast": _build_floodmast}[key](bm)
    return _variant(bm, key, _slots(mats, key, color_idx), col)


def build_ground_support_kit(ctx, variant=0, color_idx=0):
    """Build the ground-support kit at the origin and return its (unlinked) collection."""
    mats = _materials(color_idx)
    if isinstance(variant, str) and variant in VARIANTS:
        keys = (variant,)
    elif isinstance(variant, int) and 0 < variant <= len(VARIANTS):
        keys = (VARIANTS[variant - 1],)
    else:
        keys = VARIANTS
    col = bpy.data.collections.new(NAME if len(keys) > 1 else "%s_%s" % (NAME, keys[0]))
    col["c3d_lod"] = "L1"
    col["c3d_provenance"] = "inferred"
    col["c3d_variants"] = ",".join(keys)
    for key in keys:
        sub = bpy.data.collections.new("%s_%s" % (NAME, key))
        sub["c3d_lod"] = "L1"
        sub["c3d_provenance"] = "inferred"
        col.children.link(sub)
        ob = _build_variant(key, mats, sub, color_idx)
        col.objects.link(ob)                      # also directly in the kit for name lookup
        try:
            col[key] = ob                         # ID custom property -> variant mesh
        except Exception:
            pass
    if col.users == 0:
        col.use_fake_user = True
    return col
