# ELV-02 Space Elevator Ground Launch Complex — hero asset: ElevatorCabin (L2, observed)
# Built at origin: hull base center, base z=0, facing -Y (front face y=-3.2).
# Footprint 11.0 x 6.4 m, hull 6.2 m, roof gear to 7.6, booster bells to -0.9.
# Pure bpy/bmesh, deterministic, no ops. Zone seats hull base at (0.5, 13.6, 1.35).
import math
import bpy
import bmesh
from mathutils import Matrix, Vector

# ---------------------------------------------------------------- materials
def _mat(name, color, rough, metal, grime=False, ior=1.45, emit=None, estr=0.0, w=0.0):
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    b = nt.nodes.get("Principled BSDF")
    b.inputs["Base Color"].default_value = (*color, 1.0)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    if "IOR" in b.inputs:
        b.inputs["IOR"].default_value = ior
    if emit is not None:
        b.inputs["Emission Color"].default_value = (*emit, 1.0)
        b.inputs["Emission Strength"].default_value = estr
    if grime:  # vertical noise streaks multiply albedo by ~0.85 + micro bump
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (2.0, 2.0, 0.35)
        nz = nt.nodes.new("ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = 7.0
        nz.inputs["Detail"].default_value = 6.0
        # Blender 5.2: 'W' socket only exists in 4D noise mode — enable it first.
        nz.noise_dimensions = '4D'
        if "W" in nz.inputs:
            nz.inputs["W"].default_value = w
        # Blender 5.2: legacy ShaderNodeMixRGB is gone — ramp emits the 0.85..1.0
        # multiplier directly, then VectorMath MULTIPLY tints the base color.
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].position = 0.35
        ramp.color_ramp.elements[0].color = (0.85, 0.85, 0.85, 1.0)
        ramp.color_ramp.elements[1].position = 0.75
        ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
        mul = nt.nodes.new("ShaderNodeVectorMath")
        mul.operation = 'MULTIPLY'
        # VectorMath input 0 is a 3-D Vector socket — no alpha component.
        mul.inputs[0].default_value = (color[0], color[1], color[2])
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.06
        nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
        nt.links.new(mp.outputs["Vector"], nz.inputs["Vector"])
        nt.links.new(nz.outputs["Fac"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], mul.inputs[1])
        nt.links.new(mul.outputs["Vector"], b.inputs["Base Color"])
        nt.links.new(nz.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])
    return m

# ---------------------------------------------------------------- bmesh helpers
def _loft(bm, pa, pb):
    va = [bm.verts.new(p) for p in pa]
    vb = [bm.verts.new(p) for p in pb]
    n = len(pa)
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new((va[i], va[j], vb[j], vb[i]))
    bm.faces.new(va[::-1])
    bm.faces.new(vb)

def _rect(x0, x1, y0, y1, z):
    return [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)]

def _box(bm, x0, x1, y0, y1, z0, z1):
    _loft(bm, _rect(x0, x1, y0, y1, z0), _rect(x0, x1, y0, y1, z1))

def _octo(hw, hd, ch, z, exp=0.0):
    w, d = hw + exp, hd + exp
    return [(-w + ch, -d, z), (w - ch, -d, z), (w, -d + ch, z), (w, d - ch, z),
            (w - ch, d, z), (-w + ch, d, z), (-w, d - ch, z), (-w, -d + ch, z)]

def _cuboid(bm, center, size, rot=None):
    M = Matrix.Translation(Vector(center))
    if rot is not None:
        M = M @ rot
    M = M @ Matrix.Diagonal(Vector((size[0], size[1], size[2], 1.0)))
    bmesh.ops.create_cube(bm, size=1.0, matrix=M)

def _cyl(bm, r1, r2, depth, center, rot=None, seg=16, caps=True):
    M = Matrix.Translation(Vector(center))
    if rot is not None:
        M = M @ rot
    bmesh.ops.create_cone(bm, cap_ends=caps, cap_tris=False, segments=seg,
                          radius1=r1, radius2=r2, depth=depth, matrix=M)

def _torus(bm, R, r, cx, cy, cz, maj=16, mnr=6):
    rings = []
    for i in range(maj):
        a = 2 * math.pi * i / maj
        ca, sa = math.cos(a), math.sin(a)
        ring = []
        for j in range(mnr):
            b = 2 * math.pi * j / mnr
            rr = R + r * math.cos(b)
            ring.append((cx + rr * ca, cy + rr * sa, cz + r * math.sin(b)))
        rings.append(ring)
    for i in range(maj):
        for j in range(mnr):
            i2, j2 = (i + 1) % maj, (j + 1) % mnr
            bm.faces.new([bm.verts.new(p) for p in
                          (rings[i][j], rings[i2][j], rings[i2][j2], rings[i][j2])])
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)

# face-plane mapping: face = (axis, sign, c, slope, zref); off>0 = outward
def _fp(f, u, z, off):
    v = f[2] + f[3] * (z - f[4]) + off
    return (u, f[1] * v, z) if f[0] == 'Y' else (f[1] * v, u, z)

def _plate(bm, f, u0, u1, z0, z1, o0, o1):
    _loft(bm, [_fp(f, u, z, o0) for u, z in ((u0, z0), (u1, z0), (u1, z1), (u0, z1))],
              [_fp(f, u, z, o1) for u, z in ((u0, z0), (u1, z0), (u1, z1), (u0, z1))])

def _bar(bm, f, u0, z0, u1, z1, w, o0, o1):
    du, dz = u1 - u0, z1 - z0
    L = math.hypot(du, dz) or 1.0
    pu, pz = -dz / L * w * 0.5, du / L * w * 0.5
    cs = [(u0 + pu, z0 + pz), (u1 + pu, z1 + pz), (u1 - pu, z1 - pz), (u0 - pu, z0 - pz)]
    _loft(bm, [_fp(f, u, z, o0) for u, z in cs], [_fp(f, u, z, o1) for u, z in cs])

# block letters from extruded box strokes (no fonts)
_GLYPH = {
    'E': [(0.08, 0, 0.08, 1), (0.08, 0.92, 0.60, 0.92), (0.08, 0.50, 0.52, 0.50), (0.08, 0.08, 0.60, 0.08)],
    'L': [(0.08, 0, 0.08, 1), (0.08, 0.08, 0.60, 0.08)],
    'V': [(0.06, 1, 0.31, 0.05), (0.56, 1, 0.31, 0.05)],
    '0': [(0.08, 0.08, 0.08, 0.92), (0.54, 0.08, 0.54, 0.92), (0.08, 0.92, 0.54, 0.92), (0.08, 0.08, 0.54, 0.08)],
    '2': [(0.08, 0.92, 0.54, 0.92), (0.54, 0.50, 0.54, 0.92), (0.08, 0.50, 0.54, 0.50),
          (0.08, 0.08, 0.08, 0.50), (0.08, 0.08, 0.54, 0.08)],
}

def _text(bm, f, s, u, zb, h, o0=0.026, o1=0.031):
    for ch in s:
        for a, b, c, d in _GLYPH.get(ch, []):
            _bar(bm, f, u + a * h, zb + b * h, u + c * h, zb + d * h, 0.15 * h, o0, o1)
        u += 0.72 * h

def _panelize(bm, f, u0, u1, z0, z1, rivets, rng):
    nx = max(1, round((u1 - u0) / 1.35))
    nz = max(1, round((z1 - z0) / 1.2))
    pw, ph = (u1 - u0) / nx, (z1 - z0) / nz
    for i in range(nx):
        for k in range(nz):
            a, b = u0 + i * pw + 0.01, u0 + (i + 1) * pw - 0.01
            c, d = z0 + k * ph + 0.01, z0 + (k + 1) * ph - 0.01
            _plate(bm, f, a, b, c, d, 0.0, 0.025)  # 0.02 m recessed seams
            for uu, zz in ([(a + t * 0.18, c) for t in range(int((b - a) / 0.18) + 1)] +
                           [(a + t * 0.18, d) for t in range(int((b - a) / 0.18) + 1)] +
                           [(a, c + t * 0.18) for t in range(1, int((d - c) / 0.18))] +
                           [(b, c + t * 0.18) for t in range(1, int((d - c) / 0.18))]):
                if rng.random() > 0.04:
                    rivets.append(_fp(f, uu, zz, 0.030))

def _wall(bm_w, bm_f, bm_g, bm_b, bm_s, f, u0, u1, centers):
    """Upper-deck wall with a real recessed window row at z=4.55."""
    zb0, zb1 = 4.33, 4.77
    _plate(bm_w, f, u0, u1, 2.78, zb0 - 0.05, -0.08, 0.0)
    _plate(bm_w, f, u0, u1, zb1 + 0.05, 5.32, -0.08, 0.0)
    edges = [u0] + [c + s for c in centers for s in (-0.31, 0.31)] + [u1]
    for i in range(0, len(edges), 2):  # mullions between openings
        _plate(bm_w, f, edges[i], edges[i + 1], zb0 - 0.05, zb1 + 0.05, -0.08, 0.0)
    for c in centers:
        for a, b in ((c - 0.36, c - 0.31), (c + 0.31, c + 0.36)):  # reveals + frame
            _plate(bm_f, f, a, b, zb0 - 0.05, zb1 + 0.05, -0.12, 0.0)
            _plate(bm_f, f, a, b, zb0 - 0.05, zb1 + 0.05, 0.0, 0.05)
        for a, b in ((zb0 - 0.05, zb0), (zb1, zb1 + 0.05)):
            _plate(bm_f, f, c - 0.36, c + 0.36, a, b, -0.12, 0.0)
            _plate(bm_f, f, c - 0.36, c + 0.36, a, b, 0.0, 0.05)
        _plate(bm_g, f, c - 0.31, c + 0.31, zb0, zb1, -0.125, -0.115)  # glass, 0.12 recess
        _plate(bm_b, f, c - 0.34, c + 0.34, 4.25, 4.85, -0.45, -0.35)  # bulkhead silhouette
        _plate(bm_s, f, c - 0.25, c + 0.25, 4.66, 4.72, -0.34, -0.32)  # faint warm strip

def _obj(col, name, bm, mat, prov="observed", emissive=False, smooth=False, flip=False):
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    if flip:
        for fc in bm.faces:
            fc.normal_flip()
    if smooth:
        for fc in bm.faces:
            fc.smooth = True
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    col.objects.link(ob)
    ob["c3d_lod"] = "L2"
    ob["c3d_provenance"] = prov
    if emissive:
        ob["c3d_emissive"] = True
    return ob

# ---------------------------------------------------------------- build
def build_elevator_cabin(ctx, variant=0) -> bpy.types.Collection:
    rng = ctx.rng(102 + variant)
    col = bpy.data.collections.new("ElevatorCabin")
    col["c3d_lod"] = "L2"
    col["c3d_provenance"] = "observed"
    w = rng.random() * 10.0
    m_white = _mat("ELV_HullWhite", (0.78, 0.79, 0.80), 0.45, 0.15, grime=True, w=w)
    m_grey = _mat("ELV_SkirtGrey", (0.42, 0.44, 0.47), 0.50, 0.30, grime=True, w=w + 3.0)
    m_dark = _mat("ELV_DarkMetal", (0.12, 0.12, 0.13), 0.40, 0.80)
    m_mark = _mat("ELV_Marking", (0.08, 0.08, 0.09), 0.50, 0.20)
    m_glass = _mat("ELV_Glass", (0.02, 0.03, 0.04), 0.08, 0.0, ior=1.45)
    m_bulk = _mat("ELV_Bulkhead", (0.05, 0.05, 0.055), 0.80, 0.10)
    m_strip = _mat("ELV_InteriorStrip", (0.20, 0.15, 0.09), 0.6, 0.0, emit=(1.0, 0.75, 0.45), estr=0.6)
    m_inc = _mat("ELV_Inconel", (0.10, 0.09, 0.08), 0.35, 1.0)
    m_ember = _mat("ELV_Ember", (0.10, 0.05, 0.03), 0.5, 0.6, emit=(1.0, 0.3, 0.08), estr=0.15)
    m_under = _mat("ELV_UnderPlate", (0.22, 0.22, 0.24), 0.50, 0.60, grime=True, w=w + 6.0)
    m_grate = _mat("ELV_Grate", (0.15, 0.15, 0.16), 0.55, 0.70)

    SLOPE = -math.tan(math.radians(4.0))  # front upper deck leans back 4 deg
    F_FL = ('Y', -1, 3.2, 0.0, 0.0)
    F_FU = ('Y', -1, 3.2, SLOPE, 2.7)
    F_RL = ('Y', 1, 3.2, 0.0, 0.0)
    F_RU = ('Y', 1, 3.2, 0.0, 2.7)
    F_SR = ('X', 1, 5.5, 0.0, 0.0)
    F_SL = ('X', -1, 5.5, 0.0, 0.0)
    rivets = []

    # ---- lower deck: chamfered armored skirt + belt rails + cheatline
    bm = bmesh.new()
    _loft(bm, _octo(5.5, 3.2, 0.25, 0.0), _octo(5.5, 3.2, 0.25, 2.7))
    for z in (2.70, 5.40):  # horizontal belt rails, 0.15 proud
        _loft(bm, _octo(5.5, 3.2, 0.25, z - 0.08, 0.15), _octo(5.5, 3.2, 0.25, z + 0.08, 0.15))
    _obj(col, "Cabin_HullLower", bm, m_grey)
    bm = bmesh.new()
    _loft(bm, _octo(5.5, 3.2, 0.25, 2.80, 0.04), _octo(5.5, 3.2, 0.25, 2.90, 0.04))
    _obj(col, "Cabin_Cheatline", bm, m_mark)
    bm = bmesh.new()
    for f, u0, u1 in ((F_FL, -5.25, 5.25), (F_RL, -5.25, 5.25), (F_SR, -2.95, 2.95), (F_SL, -2.95, 2.95)):
        _panelize(bm, f, u0, u1, 0.15, 2.55, rivets, rng)
    _obj(col, "Cabin_PanelsLower", bm, m_grey)

    # ---- upper deck walls with recessed window rows (front 9 / sides 5 / rear 6)
    bmw, bmf, bmg, bmb, bms = (bmesh.new() for _ in range(5))
    bmp = bmesh.new()
    front_c = [-4.2 + 1.05 * i for i in range(9)]
    side_c = [-2.1 + 1.05 * i for i in range(5)]
    rear_c = [-2.625 + 1.05 * i for i in range(6)]
    for f, u0, u1, cs in ((F_FU, -5.25, 5.25, front_c), (F_SR, -2.95, 2.95, side_c),
                          (F_SL, -2.95, 2.95, side_c)):
        _wall(bmw, bmf, bmg, bmb, bms, f, u0, u1, cs)
        _panelize(bmp, f, u0, u1, 2.78, 4.28, rivets, rng)
        _panelize(bmp, f, u0, u1, 4.82, 5.32, rivets, rng)
    for sx in (-1, 1):  # chamfer corner columns
        for sy in (-1, 1):
            _cuboid(bmw, (sx * 5.32, sy * 3.02, 4.05), (0.42, 0.42, 2.7), Matrix.Rotation(math.radians(45), 4, 'Z'))
    _loft(bmw, _octo(5.45, 3.15, 0.25, 5.40), _octo(5.45, 3.15, 0.25, 5.55))  # roof slab
    _obj(col, "Cabin_HullUpper", bmw, m_white)
    _obj(col, "Cabin_PanelsUpper", bmp, m_white)
    _obj(col, "Cabin_WindowFrames", bmf, m_dark)
    _obj(col, "Cabin_Glass", bmg, m_glass)
    _obj(col, "Cabin_Bulkheads", bmb, m_bulk, prov="inferred")
    _obj(col, "Cabin_InteriorStrips", bms, m_strip, prov="inferred", emissive=True)
    # rear wall (inferred — not in locked frames)
    bmr = bmesh.new()
    bmf2, bmg2, bmb2, bms2 = (bmesh.new() for _ in range(4))
    _wall(bmr, bmf2, bmg2, bmb2, bms2, F_RU, -5.25, 5.25, rear_c)
    _panelize(bmr, F_RU, -5.25, 5.25, 2.78, 4.28, rivets, rng)
    _panelize(bmr, F_RU, -5.25, 5.25, 4.82, 5.32, rivets, rng)
    _obj(col, "Cabin_RearWall", bmr, m_white, prov="inferred")
    _obj(col, "Cabin_RearFrames", bmf2, m_dark, prov="inferred")
    _obj(col, "Cabin_RearGlass", bmg2, m_glass, prov="inferred")
    _obj(col, "Cabin_RearBulk", bmb2, m_bulk, prov="inferred")
    _obj(col, "Cabin_RearStrips", bms2, m_strip, prov="inferred", emissive=True)

    # ---- rivets: one octahedron mesh, dupli-vert instancing (~3k points)
    me = bpy.data.meshes.new("Cabin_RivetPoints")
    me.from_pydata(rivets, [], [])
    pts = bpy.data.objects.new("Cabin_RivetPoints", me)
    pts.instance_type = 'VERTS'
    pts.show_instancer_for_render = False
    pts.show_instancer_for_viewport = False
    col.objects.link(pts)
    bmr8 = bmesh.new()
    r = 0.012
    rv = [bmr8.verts.new(p) for p in ((r, 0, 0), (-r, 0, 0), (0, r, 0), (0, -r, 0), (0, 0, r), (0, 0, -r))]
    for a, b, c in ((0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4), (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)):
        bmr8.faces.new((rv[a], rv[b], rv[c]))
    riv = _obj(col, "Cabin_Rivet", bmr8, m_dark)
    riv.parent = pts
    pts["c3d_lod"] = "L2"
    pts["c3d_provenance"] = "observed"

    # ---- markings (geometry decals, 0.005 proud of panels)
    bm = bmesh.new()
    _text(bm, F_FU, "ELV", -4.6, 3.4, 0.9)          # front upper-left (kept clear of window row)
    _text(bm, F_FU, "02", -5.35, 4.82, 0.5)
    _text(bm, F_FU, "02", 4.55, 4.82, 0.5)
    for f in (F_SR, F_SL):
        _text(bm, f, "ELV", -2.6, 3.35, 0.6)
        _text(bm, f, "02", -0.35, 3.0, 0.35)       # hatch header
    for a, b, c, d in ((-1.5, 0.2, 1.5, 0.2), (-1.5, 2.4, 1.5, 2.4),
                       (-1.5, 0.2, -1.5, 2.4), (1.5, 0.2, 1.5, 2.4), (0.0, 0.2, 0.0, 2.4)):
        _bar(bm, F_FL, a, b, c, d, 0.03, 0.026, 0.032)  # cargo ramp seam outline 3.0 x 2.2
    _obj(col, "Cabin_Markings", bm, m_mark)
    bm = bmesh.new()
    _text(bm, F_RU, "ELV", -5.0, 3.35, 0.6)
    _text(bm, F_RL, "02", 3.6, 1.6, 0.5)
    for i in range(2):  # rear service panel grid with louvers
        for k in range(2):
            u0, z0 = 3.2 + i * 1.0, 0.6 + k * 0.9
            _plate(bm, F_RL, u0, u0 + 0.85, z0, z0 + 0.75, 0.026, 0.045)
            for t in range(3):
                _plate(bm, F_RL, u0 + 0.1, u0 + 0.75, z0 + 0.15 + t * 0.2, z0 + 0.22 + t * 0.2, 0.045, 0.06)
    _obj(col, "Cabin_RearService", bm, m_mark, prov="inferred")

    # ---- side boarding hatches (recessed door, frame, port, handle)
    bm = bmesh.new()
    for f in (F_SR, F_SL):
        _plate(bm, f, -0.55, 0.55, 0.65, 2.75, 0.030, 0.050)   # door (recessed vs frame)
        for a, b in ((-0.63, -0.55), (0.55, 0.63)):
            _plate(bm, f, a, b, 0.57, 2.83, 0.030, 0.110)
        for a, b in ((0.57, 0.65), (2.75, 2.83)):
            _plate(bm, f, -0.63, 0.63, a, b, 0.030, 0.110)
        s = f[1]
        _cyl(bm, 0.12, 0.12, 0.05, (s * 5.56, 0.0, 2.25), Matrix.Rotation(math.radians(90), 4, 'Y'), seg=16)
        _plate(bm, f, 0.30, 0.42, 1.45, 1.95, 0.050, 0.085)    # handle bar
    _obj(col, "Cabin_Hatches", bm, m_dark)

    # ---- roof plant, walkway grating, railing, clamp jaws, antennas
    bm = bmesh.new()
    _box(bm, -4.6, 4.6, -2.5, 2.5, 5.55, 6.20)
    for t in range(6):  # plant louvers on front
        _box(bm, -3.8 + t * 1.3, -2.9 + t * 1.3, -2.56, -2.50, 5.70, 6.05)
    _box(bm, -5.3, 5.3, -0.4, 0.4, 6.20, 6.24)                 # walkway base
    for i in range(41):                                        # grating slats
        x = -5.2 + i * 0.26
        _box(bm, x, x + 0.05, -0.4, 0.4, 6.24, 6.265)
    for z in (6.60, 6.95):                                     # roof railing rails
        _box(bm, -4.6, 4.6, -2.53, -2.47, z, z + 0.035)
        _box(bm, -4.6, 4.6, 2.47, 2.53, z, z + 0.035)
        _box(bm, -4.63, -4.57, -2.5, 2.5, z, z + 0.035)
        _box(bm, 4.57, 4.63, -2.5, 2.5, z, z + 0.035)
    for i in range(9):
        for sy in (-2.5, 2.5):
            _box(bm, -4.6 + i * 1.15 - 0.017, -4.6 + i * 1.15 + 0.017, sy - 0.017, sy + 0.017, 6.2, 6.95)
    for i in range(5):
        for sx in (-4.6, 4.6):
            _box(bm, sx - 0.017, sx + 0.017, -2.5 + i * 1.25 - 0.017, -2.5 + i * 1.25 + 0.017, 6.2, 6.95)
    for sx in (-1, 1):                                         # 4 gantry clamp jaws, 15 deg inward
        for sy in (-1, 1):
            cx, cy = sx * 3.6, sy * 1.8
            rl = math.hypot(cx, cy)
            rot = Matrix.Rotation(math.radians(15), 4, Vector((cy / rl, -cx / rl, 0.0)))
            _cuboid(bm, (cx, cy, 6.45), (1.2, 0.8, 0.5), rot)
            for fx in (-0.475, 0.475):
                p = rot @ Vector((fx, 0.0, 0.45))
                _cuboid(bm, (cx + p.x, cy + p.y, 6.45 + p.z), (0.25, 0.8, 0.4), rot)
            _cyl(bm, 0.06, 0.06, 0.75, (cx * 0.78, cy * 0.78, 6.55), rot, seg=10)  # hydraulic
    for ax, ay in ((-2.0, 1.5), (2.5, -1.0)):                   # whip antennas to z=7.6
        _cyl(bm, 0.015, 0.008, 1.4, (ax, ay, 6.9), seg=8)
        _box(bm, ax - 0.06, ax + 0.06, ay - 0.06, ay + 0.06, 6.20, 6.32)  # cable saddle
    _obj(col, "Cabin_RoofGear", bm, m_grate)

    # ---- underside: plate, pipe runs, gimbal rings, 6 booster bells
    bm = bmesh.new()
    _box(bm, -5.3, 5.3, -3.0, 3.0, -0.14, 0.0)
    ry = Matrix.Rotation(math.radians(90), 4, 'Y')
    rx = Matrix.Rotation(math.radians(90), 4, 'X')
    for sy in (-1.6, 1.6):
        _cyl(bm, 0.05, 0.05, 8.6, (0.5, sy, -0.28), ry, seg=10)
    for bx in (-3.4, 0.5, 4.4):
        _cyl(bm, 0.05, 0.05, 3.2, (bx, 0.0, -0.28), rx, seg=10)
    _obj(col, "Cabin_Underside", bm, m_under)
    bm = bmesh.new()
    bme = bmesh.new()
    for bx in (-3.4, 0.5, 4.4):
        for sy in (-1.6, 1.6):
            _cyl(bm, 0.55, 0.28, 0.9, (bx, sy, -0.45), seg=20, caps=False)  # bell shell
            _cyl(bme, 0.53, 0.26, 0.88, (bx, sy, -0.45), seg=20, caps=True)  # ember inner
            _torus(bm, 0.32, 0.045, bx, sy, -0.06)                          # gimbal ring
            for k in range(12):                                             # stiffener ribs
                a = 2 * math.pi * k / 12
                dx, dy = math.cos(a), math.sin(a)
                tx, ty = -dy, dx
                ends = []
                for rr, zz in ((0.30, -0.02), (0.57, -0.88)):
                    ends.append([(bx + dx * (rr + o) + tx * t, sy + dy * (rr + o) + ty * t, zz)
                                 for o, t in ((0.0, -0.0125), (0.0, 0.0125), (0.05, 0.0125), (0.05, -0.0125))])
                _loft(bm, ends[0], ends[1])
    _obj(col, "Cabin_BoosterBells", bm, m_inc, smooth=True)
    _obj(col, "Cabin_BellEmber", bme, m_ember, emissive=True, smooth=True, flip=True)
    return col
