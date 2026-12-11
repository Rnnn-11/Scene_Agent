"""CryoTank — vertical cryogenic propellant tank (LOX / LH2).

SceneVerse-SA asset for ELV-02 Ground Launch Complex.
Built at origin, base flush on z=0, facing -Y (ladder + stencil on -Y).
Diameter 4.2 m, total height 9.0 m.  Static, L1, inferred provenance.
Pure procedural bmesh — no primitive ops, no image textures.
"""

import math

import bpy
import bmesh
from mathutils import Matrix, Vector

TAU = math.pi * 2.0


# ----------------------------------------------------------------------------
# bmesh geometry helpers (all operate on a shared bmesh, local frame Z-up)
# ----------------------------------------------------------------------------
def _box(bm, center, size, rot=None):
    m = Matrix.Translation(Vector(center))
    if rot is not None:
        m = m @ rot
    m = m @ Matrix.Diagonal(Vector((size[0], size[1], size[2], 1.0)))
    bmesh.ops.create_cube(bm, size=1.0, matrix=m)


def _cyl(bm, center, r, depth, seg=12, rot=None, r2=None):
    m = Matrix.Translation(Vector(center))
    if rot is not None:
        m = m @ rot
    bmesh.ops.create_cone(
        bm, cap_ends=True, cap_tris=True, segments=seg,
        radius1=r, radius2=r if r2 is None else r2, depth=depth, matrix=m)


def _torus(bm, R, r, seg=32, sides=6, mat=None, t0=0.0, t1=TAU):
    """Torus (or arc) in local XY plane, transformed by mat (incl. translation)."""
    closed = (t1 - t0) >= TAU - 1e-5
    n = seg if closed else seg + 1
    grid = []
    for i in range(n):
        t = t0 + (t1 - t0) * i / seg
        ct, st = math.cos(t), math.sin(t)
        ring = []
        for j in range(sides):
            a = TAU * j / sides
            rr = R + r * math.cos(a)
            ring.append(bm.verts.new((rr * ct, rr * st, r * math.sin(a))))
        grid.append(ring)
    for i in range(seg):
        i2 = (i + 1) % n
        for j in range(sides):
            j2 = (j + 1) % sides
            bm.faces.new((grid[i][j], grid[i2][j], grid[i2][j2], grid[i][j2]))
    if not closed:
        bm.faces.new(tuple(reversed(grid[0])))
        bm.faces.new(tuple(grid[-1]))
    if mat is not None:
        for ring in grid:
            for v in ring:
                v.co = mat @ v.co


def _dome(bm, z0, r, sz, up=True, seg=48, rings=5):
    """Squashed hemisphere, equator at z0, pole at z0 +/- r*sz. Equator open."""
    sign = 1.0 if up else -1.0
    grid = []
    for i in range(rings):
        phi = (math.pi / 2.0) * i / rings
        rr = r * math.cos(phi)
        zz = z0 + sign * r * sz * math.sin(phi)
        grid.append([bm.verts.new((rr * math.cos(TAU * k / seg),
                                   rr * math.sin(TAU * k / seg), zz))
                     for k in range(seg)])
    pole = bm.verts.new((0.0, 0.0, z0 + sign * r * sz))
    for i in range(rings - 1):
        for k in range(seg):
            k2 = (k + 1) % seg
            bm.faces.new((grid[i][k], grid[i][k2], grid[i + 1][k2], grid[i + 1][k]))
    for k in range(seg):
        k2 = (k + 1) % seg
        bm.faces.new((grid[-1][k], grid[-1][k2], pole))


def _stroke(bm, p1, p2, y, width, depth):
    """Box-stroke segment in the XZ plane at depth y (for stencil letters)."""
    dx, dz = p2[0] - p1[0], p2[1] - p1[1]
    length = math.hypot(dx, dz)
    ang = math.atan2(dx, dz)
    cx, cz = (p1[0] + p2[0]) * 0.5, (p1[1] + p2[1]) * 0.5
    _box(bm, (cx, y, cz), (width, depth, length + width),
         rot=Matrix.Rotation(ang, 4, 'Y'))


_LETTERS = {
    'L': [((0, 0), (0, 1)), ((0, 0), (0.7, 0))],
    'O': [((0, 0), (0, 1)), ((0.7, 0), (0.7, 1)),
          ((0, 1), (0.7, 1)), ((0, 0), (0.7, 0))],
    'X': [((0, 0), (0.7, 1)), ((0, 1), (0.7, 0))],
    'H': [((0, 0), (0, 1)), ((0.7, 0), (0.7, 1)), ((0, 0.5), (0.7, 0.5))],
    '2': [((0, 1), (0.7, 1)), ((0.7, 1), (0.7, 0.5)), ((0.7, 0.5), (0, 0.5)),
          ((0, 0.5), (0, 0)), ((0, 0), (0.7, 0))],
}


def _handwheel(bm, center, orient):
    """Valve handwheel: torus + hub + 3 cross bars, local plane XY -> orient."""
    m = Matrix.Translation(Vector(center)) @ orient
    _torus(bm, 0.14, 0.02, seg=16, sides=5, mat=m)
    _cyl(bm, center, 0.03, 0.05, seg=8, rot=orient)
    for k in range(3):
        rot = orient @ Matrix.Rotation(math.pi * k / 3.0, 4, 'Z')
        _box(bm, center, (0.27, 0.018, 0.018), rot=rot)


# ----------------------------------------------------------------------------
# materials — layered PBR, procedural noise only
# ----------------------------------------------------------------------------
def _base_mat(name, color, rough, metal):
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    return m, nt, bsdf


def _paint_mat(rng):
    """Frost-white paint with vertical condensation streaks (noise stretched Z)."""
    m, nt, b = _base_mat("CryoTank_Paint", (0.82, 0.84, 0.86), 0.35, 0.1)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (5.0, 5.0, 0.42)   # stretch along Z
    mp.inputs["Location"].default_value = (rng.uniform(0, 9), rng.uniform(0, 9), 0.0)
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 2.3
    nz.inputs["Detail"].default_value = 5.0
    nz.inputs["Roughness"].default_value = 0.6
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.34
    ramp.color_ramp.elements[0].color = (0.738, 0.756, 0.774, 1.0)  # base * 0.9
    ramp.color_ramp.elements[1].position = 0.66
    ramp.color_ramp.elements[1].color = (0.82, 0.84, 0.86, 1.0)
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.05
    bump.inputs["Distance"].default_value = 0.02
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], nz.inputs["Vector"])
    nt.links.new(nz.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    nt.links.new(nz.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])
    return m


def _steel_mat(name, color=(0.55, 0.56, 0.58), rough=0.3):
    m, nt, b = _base_mat(name, color, rough, 1.0)
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 9.0
    nz.inputs["Detail"].default_value = 4.0
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["To Min"].default_value = max(rough - 0.08, 0.05)
    mr.inputs["To Max"].default_value = min(rough + 0.12, 1.0)
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.03
    bump.inputs["Distance"].default_value = 0.01
    nt.links.new(nz.outputs["Fac"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], b.inputs["Roughness"])
    nt.links.new(nz.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])
    return m


def _frost_mat():
    m, nt, b = _base_mat("CryoTank_Frost", (0.9, 0.93, 0.96), 0.7, 0.0)
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 22.0
    nz.inputs["Detail"].default_value = 6.0
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.25
    bump.inputs["Distance"].default_value = 0.01
    nt.links.new(nz.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])
    return m


def _lamp_mat():
    m, nt, b = _base_mat("CryoTank_Lamp", (0.05, 0.08, 0.10), 0.4, 0.0)
    b.inputs["Emission Color"].default_value = (0.35, 0.85, 1.0, 1.0)
    b.inputs["Emission Strength"].default_value = 6.0
    return m


# ----------------------------------------------------------------------------
# build
# ----------------------------------------------------------------------------
def build_cryo_tank(ctx, variant=0) -> bpy.types.Collection:
    rng = ctx.rng(9107 + int(variant))
    label = 'LOX' if int(variant) % 2 == 0 else 'LH2'

    coll = bpy.data.collections.new("CryoTank")
    coll["c3d_lod"] = "L1"
    coll["c3d_provenance"] = "inferred"
    coll["label"] = label
    parent = getattr(ctx, "collection", None)
    try:
        if parent is not None:
            parent.children.link(coll)
        else:
            bpy.context.scene.collection.children.link(coll)
    except Exception:
        pass

    mat_paint = _paint_mat(rng)
    mat_steel = _steel_mat("CryoTank_Steel")
    mat_dark = _steel_mat("CryoTank_DarkSteel", (0.30, 0.31, 0.33), 0.45)
    mat_band = _steel_mat("CryoTank_Band", (0.10, 0.10, 0.11), 0.5)
    mat_frost = _frost_mat()
    mat_lamp = _lamp_mat()
    mat_stencil = _base_mat("CryoTank_Stencil", (0.86, 0.87, 0.89), 0.45, 0.0)[0]

    def emit(name, bm, mat, emissive=False):
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        sharp = [e for e in bm.edges
                 if len(e.link_faces) == 2 and e.calc_face_angle() > math.radians(75.0)]
        if sharp:
            bmesh.ops.split_edges(bm, edges=sharp)
        for f in bm.faces:
            f.smooth = True
        me = bpy.data.meshes.new(name)
        bm.to_mesh(me)
        bm.free()
        me.materials.append(mat)
        ob = bpy.data.objects.new(name, me)
        ob["c3d_lod"] = "L1"
        ob["c3d_provenance"] = "inferred"
        if emissive:
            ob["c3d_emissive"] = True
        coll.objects.link(ob)
        return ob

    # -- 1. skirt / legs ------------------------------------------------------
    bm = bmesh.new()
    for ang in (45.0, 135.0, 225.0, 315.0):
        a = math.radians(ang)
        x, y = 1.7 * math.cos(a), 1.7 * math.sin(a)
        _box(bm, (x, y, 0.4), (0.25, 0.25, 0.8))
        _box(bm, (x, y, 0.025), (0.5, 0.5, 0.05))
        # gusset plate facing tank centre
        _box(bm, (x * 0.9, y * 0.9, 0.62), (0.30, 0.04, 0.32),
             rot=Matrix.Rotation(a, 4, 'Z'))
        for sx in (-0.18, 0.18):  # anchor bolts
            _cyl(bm, (x + sx, y + 0.18, 0.06), 0.025, 0.04, seg=6)
    emit("CryoTank_Legs", bm, mat_dark)

    # -- 2. shell + torispherical caps ---------------------------------------
    bm = bmesh.new()
    _cyl(bm, (0, 0, 4.1), 2.1, 6.6, seg=48, rot=None)  # z 0.8..7.4 (caps hidden by domes)
    _dome(bm, 0.8, 2.1, 0.35, up=False, seg=48, rings=5)   # bottom cap -> z~0.065
    _dome(bm, 7.4, 2.1, 0.38, up=True, seg=48, rings=5)    # top cap -> z~8.2
    # thin weld seam strips between stiffener zones
    for z in (2.4, 5.6):
        _torus(bm, 2.102, 0.012, seg=48, sides=4,
               mat=Matrix.Translation((0, 0, z)))
    emit("CryoTank_Shell", bm, mat_paint)

    # -- 3. stiffener rings ---------------------------------------------------
    bm = bmesh.new()
    for z in (1.6, 3.2, 4.8, 6.4):
        _torus(bm, 2.13, 0.06, seg=48, sides=5, mat=Matrix.Translation((0, 0, z)))
    emit("CryoTank_Stiffeners", bm, mat_steel)

    # -- 4. ladder + safety cage on -Y ----------------------------------------
    bm = bmesh.new()
    ly = -2.30
    for sx in (-0.25, 0.25):
        _box(bm, (sx, ly, 3.95), (0.05, 0.05, 7.3))       # rails z 0.3..7.6
    rz = 0.45
    while rz <= 7.51:
        _cyl(bm, (0, ly, rz), 0.02, 0.46, seg=6, rot=Matrix.Rotation(math.pi / 2, 4, 'Y'))
        rz += 0.3
    for z in (1.0, 3.4, 5.8, 7.4):                        # standoff brackets
        for sx in (-0.25, 0.25):
            _box(bm, (sx, -2.19, z), (0.05, 0.24, 0.05))
    for i in range(5):                                    # cage hoops every 1.2 above 2.5
        z = 2.5 + 1.2 * i
        _torus(bm, 0.4, 0.025, seg=12, sides=4,
               t0=math.radians(150), t1=math.radians(390),
               mat=Matrix.Translation((0, ly, z)))
    for px, py in ((-0.4, ly), (0.0, ly - 0.4), (0.4, ly)):  # vertical cage straps
        _box(bm, (px, py, 4.9), (0.03, 0.03, 4.8))
    emit("CryoTank_Ladder", bm, mat_steel)

    # -- 5. top fittings: platform, relief stack, vent + elbow -----------------
    bm = bmesh.new()
    pz = 8.15
    _torus(bm, 0.9, 0.03, seg=32, sides=5, mat=Matrix.Translation((0, 0, pz)))
    _torus(bm, 0.3, 0.025, seg=16, sides=4, mat=Matrix.Translation((0, 0, pz)))
    for k in range(16):                                   # radial grating bars
        a = TAU * k / 16.0
        w = 0.04 + rng.uniform(-0.005, 0.005)
        _box(bm, (0.6 * math.cos(a), 0.6 * math.sin(a), pz), (0.6, w, 0.03),
             rot=Matrix.Rotation(a, 4, 'Z'))
    for k in range(8):                                    # railing posts + rails
        a = TAU * k / 8.0 + 0.2
        _box(bm, (0.87 * math.cos(a), 0.87 * math.sin(a), pz + 0.35), (0.035, 0.035, 0.7))
    _torus(bm, 0.87, 0.02, seg=32, sides=4, mat=Matrix.Translation((0, 0, pz + 0.7)))
    _torus(bm, 0.87, 0.015, seg=32, sides=4, mat=Matrix.Translation((0, 0, pz + 0.38)))
    for k in range(4):                                    # platform support legs onto dome
        a = TAU * k / 4.0 + 0.4
        _box(bm, (0.6 * math.cos(a), 0.6 * math.sin(a), 8.0), (0.05, 0.05, 0.34))
    # relief valve stack (dia 0.15, to z = 9.0)
    _cyl(bm, (0.45, 0.25, 8.55), 0.075, 0.8, seg=12)
    _cyl(bm, (0.45, 0.25, 8.2), 0.12, 0.05, seg=12)
    _cyl(bm, (0.45, 0.25, 8.96), 0.11, 0.08, seg=12, r2=0.06)
    _cyl(bm, (0.56, 0.25, 8.75), 0.05, 0.18, seg=8, rot=Matrix.Rotation(math.pi / 2, 4, 'Y'))
    # vent pipe dia 0.12 with 90 deg elbow pointing +Y
    _cyl(bm, (-0.45, 0.15, 8.32), 0.06, 0.46, seg=10)
    elbow_m = Matrix(((0, 0, 1, -0.45), (1, 0, 0, 0.33), (0, 1, 0, 8.55), (0, 0, 0, 1)))
    _torus(bm, 0.18, 0.06, seg=6, sides=8, t0=math.pi / 2, t1=math.pi, mat=elbow_m)
    _cyl(bm, (-0.45, 0.56, 8.73), 0.06, 0.46, seg=10, rot=Matrix.Rotation(math.pi / 2, 4, 'X'))
    _cyl(bm, (-0.45, 0.80, 8.73), 0.09, 0.04, seg=10, rot=Matrix.Rotation(math.pi / 2, 4, 'X'))
    emit("CryoTank_TopFittings", bm, mat_steel)

    # -- 6. side pipework + manifold + handwheels ------------------------------
    bm = bmesh.new()
    rot_x = Matrix.Rotation(math.pi / 2, 4, 'Y')          # cylinder axis -> X
    _cyl(bm, (2.2, 0, 1.2), 0.09, 0.5, seg=10, rot=rot_x)          # shell stub
    _cyl(bm, (1.98, 0, 1.2), 0.13, 0.06, seg=10, rot=rot_x)        # shell flange
    elbow_m = Matrix(((1, 0, 0, 2.4), (0, 0, -1, 0.0), (0, 1, 0, 1.0), (0, 0, 0, 1)))
    _torus(bm, 0.2, 0.09, seg=6, sides=8, t0=0.0, t1=math.pi / 2, mat=elbow_m)
    _cyl(bm, (2.6, 0, 0.78), 0.09, 0.46, seg=10)                   # drop pipe
    _box(bm, (2.6, 0, 0.3), (0.8, 0.5, 0.6))                       # ground manifold
    _box(bm, (2.6, 0, 0.62), (0.84, 0.54, 0.05))                   # manifold lid
    _box(bm, (2.6, 0, 0.03), (0.9, 0.6, 0.06))                     # manifold foot
    for sx in (-0.3, 0.3):                                         # lid bolts
        for sy in (-0.18, 0.18):
            _cyl(bm, (2.6 + sx, sy, 0.66), 0.022, 0.03, seg=6)
    _cyl(bm, (3.06, 0, 0.35), 0.03, 0.14, seg=8, rot=rot_x)        # valve stem 1
    _handwheel(bm, (3.16, 0, 0.35), Matrix.Rotation(math.pi / 2, 4, 'Y'))
    _cyl(bm, (2.6, -0.08, 0.92), 0.03, 0.16, seg=8, rot=Matrix.Rotation(math.pi / 2, 4, 'X'))
    _handwheel(bm, (2.6, -0.17, 0.92), Matrix.Rotation(math.pi / 2, 4, 'X'))
    emit("CryoTank_Pipework", bm, mat_steel)

    # frost sleeve on lower ~1 m of pipe + frost collar at shell exit
    bm = bmesh.new()
    _cyl(bm, (2.6, 0, 0.82), 0.125, 0.72, seg=12)
    _cyl(bm, (2.08, 0, 1.2), 0.13, 0.26, seg=12, rot=rot_x)
    _torus(bm, 0.125, 0.02, seg=12, sides=4, mat=Matrix.Translation((2.6, 0, 1.18)))
    emit("CryoTank_FrostSleeve", bm, mat_frost)

    # -- 7. status lamp (cyan, emissive) ---------------------------------------
    bm = bmesh.new()
    _box(bm, (0, -2.09, 2.0), (0.15, 0.06, 0.15))
    emit("CryoTank_LampHousing", bm, mat_dark)
    bm = bmesh.new()
    _box(bm, (0, -2.13, 2.0), (0.1, 0.035, 0.1))
    emit("CryoTank_StatusLamp", bm, mat_lamp, emissive=True)

    # -- 8. stencil band + box-stroke letters ----------------------------------
    bm = bmesh.new()
    _cyl(bm, (0, 0, 4.0), 2.115, 0.5, seg=48)
    emit("CryoTank_StencilBand", bm, mat_band)

    bm = bmesh.new()
    h = 0.35
    advance = 0.33
    x0 = -0.5 * advance * (len(label) - 1) - 0.5 * 0.7 * h
    for i, ch in enumerate(label):
        for p1, p2 in _LETTERS[ch]:
            a = (x0 + i * advance + p1[0] * h, 4.0 - h * 0.5 + p1[1] * h)
            b = (x0 + i * advance + p2[0] * h, 4.0 - h * 0.5 + p2[1] * h)
            _stroke(bm, a, b, -2.10, 0.055, 0.10)
    emit("CryoTank_Label_%s" % label, bm, mat_stencil)

    return coll
