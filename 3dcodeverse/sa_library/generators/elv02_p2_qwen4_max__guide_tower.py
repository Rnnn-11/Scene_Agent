# ELV-02 Ground Launch Complex — Guide Tower family generator (L2, observed)
# Canonical build: origin, base z=0, facing -Y, guide rails on +X face.
# Overall envelope 3.6 x 3.6 x 92.0 m. Pure bmesh, no ops primitives in loops.
import math
import bpy
import bmesh
from mathutils import Vector, Matrix

C = 1.64          # corner column center offset
H = 92.0          # steel top
Z0 = 0.4          # plinth top / steel start
TIERS = [Z0] + [6.0 * i for i in range(1, 16)]   # 0.4, 6, 12 ... 90 (16 lines, 15 bays)
LANDINGS = [12.0, 24.0, 36.0, 48.0, 60.0, 72.0, 84.0]


# ---------------------------------------------------------------- helpers
def _box(bm, cx, cy, cz, sx, sy, sz):
    M = Matrix.Translation((cx, cy, cz)) @ Matrix.Diagonal((sx, sy, sz, 1.0))
    bmesh.ops.create_cube(bm, size=1.0, matrix=M)


def _beam(bm, p0, p1, w, h=None):
    p0, p1 = Vector(p0), Vector(p1)
    d = p1 - p0
    L = d.length
    if L < 1e-6:
        return
    q = d.to_track_quat('Z', 'Y').to_matrix().to_4x4()
    M = Matrix.Translation((p0 + p1) * 0.5) @ q @ Matrix.Diagonal((w, h if h else w, L, 1.0))
    bmesh.ops.create_cube(bm, size=1.0, matrix=M)


def _cyl(bm, p0, p1, r, segs=8):
    p0, p1 = Vector(p0), Vector(p1)
    d = p1 - p0
    L = d.length
    if L < 1e-6:
        return
    q = d.to_track_quat('Z', 'Y').to_matrix().to_4x4()
    M = Matrix.Translation((p0 + p1) * 0.5) @ q
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segs,
                          radius1=r, radius2=r, depth=L, matrix=M)


def _sphere(bm, center, r, u=16, v=8):
    bmesh.ops.create_uvsphere(bm, u_segments=u, v_segments=v, radius=r,
                              matrix=Matrix.Translation(center))


def _column(bm, cx, cy):
    """Tapered lofted box column: 0.32 m up to z=60, lerp to 0.26 m at z=92."""
    rings = []
    for z, w in ((Z0, 0.32), (60.0, 0.32), (H, 0.26)):
        hw = w * 0.5
        rings.append([bm.verts.new((cx + sx * hw, cy + sy * hw, z))
                      for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    for a, b in zip(rings, rings[1:]):
        for i in range(4):
            bm.faces.new((a[i], a[(i + 1) % 4], b[(i + 1) % 4], b[i]))
    bm.faces.new(tuple(reversed(rings[0])))
    bm.faces.new(rings[-1])


def _finish(col, name, bm, mat, emissive=False):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    ob.data.materials.append(mat)
    ob["c3d_lod"] = "L2"
    ob["c3d_provenance"] = "observed"
    if emissive:
        ob["c3d_emissive"] = True
    col.objects.link(ob)
    return ob


# ---------------------------------------------------------------- materials
def _pbr(name, color, metallic, rough, wear=False, bump_scale=18.0, bump_str=0.08):
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    b = nt.nodes.get("Principled BSDF")
    b.inputs["Base Color"].default_value = (*color, 1.0)
    b.inputs["Metallic"].default_value = metallic
    b.inputs["Roughness"].default_value = rough
    if wear:
        geo = nt.nodes.new("ShaderNodeNewGeometry")
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.inputs["From Min"].default_value = 0.52
        mr.inputs["From Max"].default_value = 0.70
        mix = nt.nodes.new("ShaderNodeMixRGB")
        mix.inputs["Color1"].default_value = (*color, 1.0)
        mix.inputs["Color2"].default_value = (0.45, 0.46, 0.48, 1.0)
        nt.links.new(geo.outputs["Pointiness"], mr.inputs["Value"])
        nt.links.new(mr.outputs["Result"], mix.inputs["Fac"])
        nt.links.new(mix.outputs["Color"], b.inputs["Base Color"])
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = bump_scale
    noise.inputs["Detail"].default_value = 4.0
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = bump_str
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])
    return m


def _emit(name, color, ecolor, strength):
    m = _pbr(name, color, 0.0, 0.4)
    b = m.node_tree.nodes.get("Principled BSDF")
    b.inputs["Emission Color"].default_value = (*ecolor, 1.0)
    b.inputs["Emission Strength"].default_value = strength
    return m


def _hazard_mat():
    m = bpy.data.materials.new("GT_HazardChevron")
    nt = m.node_tree
    b = nt.nodes.get("Principled BSDF")
    b.inputs["Metallic"].default_value = 0.2
    b.inputs["Roughness"].default_value = 0.6
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Rotation"].default_value = (0.0, math.radians(45.0), math.radians(45.0))
    wv = nt.nodes.new("ShaderNodeTexWave")
    wv.wave_type = 'BANDS'
    wv.bands_direction = 'X'
    wv.inputs["Scale"].default_value = 0.52   # ~0.6 m period -> 0.3 m stripes @45 deg
    wv.inputs["Distortion"].default_value = 0.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = 'CONSTANT'
    ramp.color_ramp.elements[0].color = (0.75, 0.55, 0.08, 1.0)
    ramp.color_ramp.elements[1].position = 0.5
    ramp.color_ramp.elements[1].color = (0.03, 0.03, 0.03, 1.0)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], wv.inputs["Vector"])
    nt.links.new(wv.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    return m


# ---------------------------------------------------------------- builder
def build_guide_tower(ctx, variant=0):
    rng = ctx.rng(20402 + 97 * int(variant))
    col = bpy.data.collections.new("GuideTower")

    m_steel = _pbr("GT_SteelGrey", (0.28, 0.30, 0.33), 0.85, 0.55, wear=True)
    m_rail = _pbr("GT_RailSteel", (0.55, 0.56, 0.58), 1.0, 0.30, bump_str=0.04)
    m_grate = _pbr("GT_Grating", (0.18, 0.19, 0.20), 0.8, 0.60, bump_str=0.05)
    m_conc = _pbr("GT_Concrete", (0.34, 0.34, 0.33), 0.0, 0.85, bump_scale=6.0, bump_str=0.18)
    m_haz = _hazard_mat()
    m_amber = _emit("GT_Worklight", (0.85, 0.60, 0.28), (1.0, 0.62, 0.25), 18.0)
    m_beacon = _emit("GT_BeaconRed", (0.4, 0.02, 0.02), (1.0, 0.05, 0.03), 40.0)

    steel = bmesh.new()
    rails = bmesh.new()
    grate = bmesh.new()
    haz = bmesh.new()
    conc = bmesh.new()
    amber = bmesh.new()

    # ---- 8. base: plinth, pedestals, hazard chevron band -----------------
    _box(conc, 0.0, 0.0, 0.2, 4.2, 4.2, 0.4)
    _box(conc, 0.0, 0.0, 0.415, 4.3, 4.3, 0.03)          # drip edge trim
    for sx in (-1, 1):
        for sy in (-1, 1):
            _box(conc, sx * C, sy * C, 0.44, 0.6, 0.6, 0.08)
            _box(haz, sx * 1.83, sy * 1.83, 1.4, 0.1, 0.1, 2.0)  # corner trim
    for s in (-1, 1):
        _box(haz, 0.0, s * 1.83, 1.4, 3.66, 0.04, 2.0)   # band z 0.4..2.4
        _box(haz, s * 1.83, 0.0, 1.4, 0.04, 3.66, 2.0)

    # ---- 1. corner columns ----------------------------------------------
    for sx in (-1, 1):
        for sy in (-1, 1):
            _column(steel, sx * C, sy * C)

    # ---- 2. tiers: ring beams, X-braces, gussets, bolt bands -------------
    for z in TIERS + [91.85]:
        for s in (-1, 1):
            _beam(steel, (-C, s * C, z), (C, s * C, z), 0.22)
            _beam(steel, (s * C, -C, z), (s * C, C, z), 0.22)
    for za, zb in zip(TIERS, TIERS[1:]):
        for s in (-1, 1):
            _beam(steel, (-C, s * C, za), (C, s * C, zb), 0.14)
            _beam(steel, (C, s * C, za), (-C, s * C, zb), 0.14)
            _beam(steel, (s * C, -C, za), (s * C, C, zb), 0.14)
            _beam(steel, (s * C, C, za), (s * C, -C, zb), 0.14)
    for z in TIERS:
        for sx in (-1, 1):
            for sy in (-1, 1):
                _box(steel, sx * (C + 0.175), sy * C, z, 0.03, 0.4, 0.4)
                _box(steel, sx * C, sy * (C + 0.175), z, 0.4, 0.03, 0.4)
        if z > 1.0 and int(round(z)) % 12 == 0:          # bolt heads on columns
            for sx in (-1, 1):
                for sy in (-1, 1):
                    for off in (-0.1, 0.1):
                        _cyl(steel, (sx * (C + 0.16), sy * C + off, z),
                             (sx * (C + 0.19), sy * C + off, z), 0.025, 6)

    # ---- 3. guide rails on +X face ---------------------------------------
    for sy in (-1, 1):
        _box(rails, 1.89, sy * 0.9, (Z0 + H) * 0.5, 0.18, 0.30, H - Z0)
        z = Z0 + 1.0
        while z < H - 0.5:                               # foot brackets @3 m
            _box(steel, 1.77, sy * 0.9, z, 0.16, 0.24, 0.12)
            z += 3.0
    z = Z0 + 0.75
    while z < H - 0.4:                                   # ladder rungs @1.5 m
        _cyl(rails, (2.0, -0.9, z), (2.0, 0.9, z), 0.02, 6)
        z += 1.5
    # service conduit + clamps + junction boxes on -X face (rear detail)
    _cyl(rails, (-1.86, 0.6, Z0), (-1.86, 0.6, 90.0), 0.06, 8)
    for z in TIERS[1:]:
        _box(steel, -1.80, 0.6, z, 0.14, 0.18, 0.08)
    for z in (12.0, 36.0, 60.0):
        _box(steel, -1.88, -0.7, z + 0.6, 0.16, 0.30 + rng.uniform(-0.04, 0.04), 0.42)
        _box(steel, -1.90, -0.7, z + 0.95, 0.10, 0.20, 0.06)

    # ---- 4. service landings (+X, cantilever 1.8 -> 3.2) ------------------
    for z in LANDINGS:
        _beam(steel, (1.8, -1.7, z - 0.06), (3.2, -1.7, z - 0.06), 0.08)
        _beam(steel, (1.8, 1.7, z - 0.06), (3.2, 1.7, z - 0.06), 0.08)
        _beam(steel, (3.2, -1.7, z - 0.06), (3.2, 1.7, z - 0.06), 0.08)
        _beam(steel, (1.8, -1.7, z - 0.06), (1.8, 1.7, z - 0.06), 0.08)
        for sy in (-1, 1):                               # knee struts
            _beam(steel, (1.8, sy * 1.5, z - 1.2), (3.12, sy * 1.5, z - 0.10), 0.09)
        y = -1.68
        while y <= 1.681:                                # grating bars @0.06
            if not (z == 48.0 and abs(y) < 0.22):        # beacon pass-through
                _box(grate, 2.5, y, z - 0.025, 1.36, 0.03, 0.05)
            y += 0.06
        posts = [(3.2, yy) for yy in (-1.7, -0.85, 0.0, 0.85, 1.7)]
        posts += [(1.8, -1.7), (2.65, -1.7), (1.8, 1.7), (2.65, 1.7)]
        for px, py in posts:
            _beam(steel, (px, py, z), (px, py, z + 1.1), 0.05)
        for hgt in (1.1, 0.55):
            _beam(steel, (3.2, -1.7, z + hgt), (3.2, 1.7, z + hgt), 0.04)
            _beam(steel, (1.8, -1.7, z + hgt), (3.2, -1.7, z + hgt), 0.04)
            _beam(steel, (1.8, 1.7, z + hgt), (3.2, 1.7, z + hgt), 0.04)
        _box(steel, 3.19, 0.0, z + 0.06, 0.02, 3.4, 0.12)  # toe boards
        _box(steel, 2.5, -1.69, z + 0.06, 1.4, 0.02, 0.12)
        _box(steel, 2.5, 1.69, z + 0.06, 1.4, 0.02, 0.12)
        _box(steel, 2.5, 0.0, z - 0.12, 0.31, 0.21, 0.03)  # light hood
        _box(amber, 2.5, 0.0, z - 0.21, 0.25, 0.15, 0.15)  # sodium worklight

    # ---- 5. stairwell on -Y face (switchback, 3 m flights) ----------------
    lane = (-2.25, -3.15)                                # flight lane centers
    for k in range(28):
        za = Z0 + 3.0 * k
        zb = za + 3.0
        ln = lane[k % 2]
        d = 1.0 if k % 2 == 0 else -1.0
        x0 = -2.08 * d
        for i in range(16):                              # treads
            xc = x0 + d * (i + 0.5) * 0.26
            _box(grate, xc, ln, za + (i + 1) * 0.1875 - 0.02, 0.26, 0.9, 0.04)
        for sy in (-0.45, 0.45):                         # stringers 0.08 x 0.25
            _beam(steel, (x0, ln + sy, za - 0.1), (x0 + d * 4.16, ln + sy, zb - 0.1),
                  0.08, 0.25)
        yr = -1.82 if k % 2 == 0 else -3.58              # outer handrail
        for t in (0.0, 0.25, 0.5, 0.75, 1.0):
            px, pz = x0 + d * 4.16 * t, za + 3.0 * t
            _beam(steel, (px, yr, pz), (px, yr, pz + 1.0), 0.04)
        _beam(steel, (x0, yr, za + 1.0), (x0 + d * 4.16, yr, zb + 1.0), 0.04)
        _beam(steel, (x0, yr, za + 0.5), (x0 + d * 4.16, yr, zb + 0.5), 0.03)
    for k in range(29):                                  # crossover end platforms
        z = Z0 + 3.0 * k
        side = 1.0 if k % 2 == 1 else -1.0
        xi, xo = side * 2.08, side * 2.68
        xc = (xi + xo) * 0.5
        _beam(steel, (xi, -3.6, z - 0.05), (xi, -1.8, z - 0.05), 0.07)
        _beam(steel, (xo, -3.6, z - 0.05), (xo, -1.8, z - 0.05), 0.07)
        _beam(steel, (xi, -3.6, z - 0.05), (xo, -3.6, z - 0.05), 0.07)
        _beam(steel, (xi, -1.8, z - 0.05), (xo, -1.8, z - 0.05), 0.07)
        x = min(xi, xo) + 0.03
        while x < max(xi, xo):
            _box(grate, x, -2.7, z - 0.02, 0.03, 1.76, 0.04)
            x += 0.06
        for px, py in ((xo, -3.6), (xo, -1.8), (xo, -2.7), (xi, -3.6)):
            _beam(steel, (px, py, z), (px, py, z + 1.0), 0.04)
        _beam(steel, (xo, -3.6, z + 1.0), (xo, -1.8, z + 1.0), 0.04)
        _beam(steel, (xi, -3.6, z + 1.0), (xo, -3.6, z + 1.0), 0.04)
        _beam(steel, (xo, -3.6, z + 0.5), (xo, -1.8, z + 0.5), 0.03)
    for sx in (-1, 1):                                   # stair support posts + ties
        _box(steel, sx * 2.55, -3.5, (Z0 + 85.6) * 0.5, 0.12, 0.12, 85.6 - Z0)
        for z in LANDINGS:
            _beam(steel, (sx * 2.55, -3.5, z), (sx * C, -C, z), 0.08)
    for z in LANDINGS:                                   # tower door platforms (-Y)
        _box(grate, 0.0, -2.15, z - 0.02, 0.9, 0.66, 0.04)
        _beam(steel, (-0.45, -2.48, z - 0.05), (0.45, -2.48, z - 0.05), 0.06)
        for px in (-0.45, 0.45):
            _beam(steel, (px, -2.48, z), (px, -2.48, z + 1.0), 0.04)
        _beam(steel, (-0.45, -2.48, z + 1.0), (0.45, -2.48, z + 1.0), 0.04)

    # ---- 6. tether cable anchors @ z=90 -----------------------------------
    for sx in (-1, 1):
        for sy in (-1, 1):
            cx, cy = sx * 1.78, sy * 1.78
            n = Vector((sx, sy, 0.0)).normalized()
            t = Vector((-n.y, n.x, 0.0))
            pts = [Vector((cx, cy, 90.0)) + t * (0.12 * math.cos(a)) +
                   Vector((0, 0, 0.12 * math.sin(a)))
                   for a in [i * math.tau / 8 for i in range(8)]]
            for i in range(8):                           # eyebolt octagon ring
                _beam(steel, pts[i], pts[(i + 1) % 8], 0.035)
            _box(steel, cx, cy, 90.0, 0.16, 0.16, 0.16)
            d = Vector((n.x * math.cos(math.radians(35)),
                        n.y * math.cos(math.radians(35)),
                        -math.sin(math.radians(35))))
            p0 = Vector((cx, cy, 90.0))
            _cyl(rails, p0, p0 + d * 1.5, 0.025, 8)      # cable stub (zone extends)

    # ---- 7. beacons --------------------------------------------------------
    _cyl(steel, (0.0, 0.0, 91.55), (0.0, 0.0, 92.15), 0.05, 8)   # 0.6 m mast
    _box(steel, 0.0, 0.0, 91.6, 0.3, 0.3, 0.06)
    _beam(steel, (1.72, 0.0, 47.7), (1.9, 0.0, 47.86), 0.05)    # mid bracket
    btop = bmesh.new()
    _sphere(btop, (0.0, 0.0, 92.3), 0.18)
    bmid = bmesh.new()
    _sphere(bmid, (1.9, 0.0, 48.0), 0.18)

    # ---- finalize ------------------------------------------------------------
    _finish(col, "Tower_Steel", steel, m_steel)
    _finish(col, "Tower_Rails", rails, m_rail)
    _finish(col, "Tower_Grating", grate, m_grate)
    _finish(col, "Tower_HazardBand", haz, m_haz)
    _finish(col, "Tower_Plinth", conc, m_conc)
    _finish(col, "Tower_Worklights", amber, m_amber, emissive=True)
    _finish(col, "Beacon_Top", btop, m_beacon, emissive=True)
    _finish(col, "Beacon_Mid", bmid, m_beacon, emissive=True)
    return col
