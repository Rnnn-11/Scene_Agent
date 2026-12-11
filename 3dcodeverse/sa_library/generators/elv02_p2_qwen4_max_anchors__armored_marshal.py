"""ArmoredMarshal — armored boarding/dispatch personnel (L1, observed).

ELV-02 Ground Launch Complex. Locked calibration: EXACT height 0.252 units
(1.80 m x 0.14 scale). Built at origin, feet soles exactly z=0, facing -Y.

Pose variants (build-time rigid bmesh transforms, no armatures):
    variant 0 -> "dispatch" : right arm raised 120 deg with emissive light wand
    variant 1 -> "at_ease"  : arms down, 5 deg elbow bend
    variant 2 -> "walk"     : 12 deg leg split, counter-swinging arms

One merged mesh per instance, ~1.8k tris. Blender 5.2 LTS safe.
"""

import math

import bpy
import bmesh
from mathutils import Matrix, Vector

# --------------------------------------------------------------------------
# material indices (fixed order)
M_ARMOR, M_DARK, M_GREY, M_ORANGE, M_VISOR, M_PANEL, M_DOT, M_WAND, M_PATCH = range(9)


def _get_mat(name, color, rough, metal, emis=None, strength=0.0, bump=False):
    mat = bpy.data.materials.get(name)
    if mat is not None:
        return mat
    mat = bpy.data.materials.new(name)  # nodes exist by default in 5.2 — never assign use_nodes
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (color[0], color[1], color[2], 1.0)
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    if emis is not None:
        bsdf.inputs["Emission Color"].default_value = (emis[0], emis[1], emis[2], 1.0)
        bsdf.inputs["Emission Strength"].default_value = strength
    if bump:
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 220.0
        noise.inputs["Detail"].default_value = 3.0
        noise.inputs["Roughness"].default_value = 0.55
        bump_n = nt.nodes.new("ShaderNodeBump")
        bump_n.inputs["Strength"].default_value = 0.18
        bump_n.inputs["Distance"].default_value = 0.0006
        nt.links.new(noise.outputs["Fac"], bump_n.inputs["Height"])
        nt.links.new(bump_n.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def _materials():
    return [
        _get_mat("AM_Armor", (0.62, 0.63, 0.64), 0.50, 0.10, bump=True),
        _get_mat("AM_Dark", (0.07, 0.07, 0.075), 0.60, 0.05),
        _get_mat("AM_Grey", (0.45, 0.45, 0.46), 0.55, 0.15, bump=True),
        _get_mat("AM_Orange", (0.80, 0.30, 0.05), 0.45, 0.05),
        _get_mat("AM_Visor", (0.02, 0.02, 0.025), 0.15, 0.40),
        _get_mat("AM_Panel", (0.05, 0.055, 0.06), 0.35, 0.30),
        _get_mat("AM_Dot", (0.02, 0.05, 0.06), 0.30, 0.0, emis=(0.2, 0.8, 1.0), strength=2.0),
        _get_mat("AM_Wand", (0.10, 0.04, 0.01), 0.30, 0.0, emis=(1.0, 0.45, 0.1), strength=4.0),
        _get_mat("AM_Patch", (0.80, 0.80, 0.78), 0.55, 0.0),
    ]


# --------------------------------------------------------------------------
# bmesh part helpers — every part is created, tagged, then rigid-transformed
def _finish(bm, prev_v, prev_f, mat, smooth, matrix):
    nv = [v for v in bm.verts if v not in prev_v]
    nf = [f for f in bm.faces if f not in prev_f]
    for f in nf:
        f.material_index = mat
        f.smooth = smooth
    if matrix is not None:
        bmesh.ops.transform(bm, matrix=matrix, verts=nv)


def _box(bm, mat, size, center, matrix=None, bevel=0.0):
    pv, pf = set(bm.verts), set(bm.faces)
    r = bmesh.ops.create_cube(bm, size=1.0)
    verts = r["verts"]
    bmesh.ops.scale(bm, vec=Vector(size), verts=verts)
    bmesh.ops.translate(bm, vec=Vector(center), verts=verts)
    if bevel > 0.0:
        nv = [v for v in bm.verts if v not in pv]
        edges = list({e for v in nv for e in v.link_edges})
        bmesh.ops.bevel(bm, geom=edges, offset=bevel, segments=1,
                        affect='EDGES', profile=0.7, clamp_overlap=True)
    _finish(bm, pv, pf, mat, False, matrix)


def _capsule(bm, mat, r, total_len, matrix=None, segs=8, rings=2):
    """Capsule along local Z, centered on origin, overall length total_len."""
    pv, pf = set(bm.verts), set(bm.faces)
    zc = max(total_len * 0.5 - r, 0.0005)
    rows = []
    bot = bm.verts.new((0.0, 0.0, -zc - r))
    lats = [-math.pi / 2 + (math.pi / 2) * i / (rings + 1) for i in range(1, rings + 1)]
    ring_spec = [(-zc + r * math.sin(a), r * math.cos(a)) for a in lats]
    ring_spec += [(-zc, r), (zc, r)]
    ring_spec += [(zc - r * math.sin(a), r * math.cos(a)) for a in reversed(lats)]
    for z, rad in ring_spec:
        rows.append([bm.verts.new((rad * math.cos(2 * math.pi * k / segs),
                                   rad * math.sin(2 * math.pi * k / segs), z))
                     for k in range(segs)])
    top = bm.verts.new((0.0, 0.0, zc + r))
    for k in range(segs):
        bm.faces.new((bot, rows[0][(k + 1) % segs], rows[0][k]))
    for a, b in zip(rows[:-1], rows[1:]):
        for k in range(segs):
            k2 = (k + 1) % segs
            bm.faces.new((a[k], a[k2], b[k2], b[k]))
    for k in range(segs):
        bm.faces.new((top, rows[-1][k], rows[-1][(k + 1) % segs]))
    _finish(bm, pv, pf, mat, True, matrix)


def _sphere(bm, mat, radius, center, scale=(1, 1, 1), matrix=None, u=10, v=8):
    pv, pf = set(bm.verts), set(bm.faces)
    r = bmesh.ops.create_uvsphere(bm, u_segments=u, v_segments=v, radius=radius)
    bmesh.ops.scale(bm, vec=Vector(scale), verts=r["verts"])
    bmesh.ops.translate(bm, vec=Vector(center), verts=r["verts"])
    _finish(bm, pv, pf, mat, True, matrix)


def _cone(bm, mat, r1, r2, depth, center, matrix=None, segs=8, smooth=True):
    pv, pf = set(bm.verts), set(bm.faces)
    r = bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=True, segments=segs,
                              radius1=r1, radius2=r2, depth=depth)
    bmesh.ops.translate(bm, vec=Vector(center), verts=r["verts"])
    _finish(bm, pv, pf, mat, smooth, matrix)


def _quad(bm, mat, pts, matrix=None):
    pv, pf = set(bm.verts), set(bm.faces)
    vs = [bm.verts.new(p) for p in pts]
    bm.faces.new(vs)
    _finish(bm, pv, pf, mat, False, matrix)


def _visor(bm, mat, radius, cz):
    """Dark visor band covering front (-Y) 120 deg of the helmet."""
    pv, pf = set(bm.verts), set(bm.faces)
    az_steps, lat_steps = 6, 3
    lats = [math.radians(-12 + 44 * i / lat_steps) for i in range(lat_steps + 1)]
    grid = []
    for lat in lats:
        row = []
        for j in range(az_steps + 1):
            az = math.radians(-60 + 120 * j / az_steps)
            row.append(bm.verts.new((radius * math.cos(lat) * math.sin(az),
                                     -radius * math.cos(lat) * math.cos(az),
                                     cz + radius * math.sin(lat))))
        grid.append(row)
    for a, b in zip(grid[:-1], grid[1:]):
        for j in range(az_steps):
            bm.faces.new((a[j], a[j + 1], b[j + 1], b[j]))
    _finish(bm, pv, pf, mat, True, None)


def _rx(deg):
    return Matrix.Rotation(math.radians(deg), 4, 'X')


def _t(x, y, z):
    return Matrix.Translation(Vector((x, y, z)))


# --------------------------------------------------------------------------
def build_armored_marshal(ctx, variant=0) -> bpy.types.Collection:
    poses = ("dispatch", "at_ease", "walk")
    pose = variant if isinstance(variant, str) and variant in poses else poses[int(variant) % 3]
    rng = ctx.rng(4100 + poses.index(pose))

    bm = bmesh.new()

    # ---------------- legs + boots (soles exactly z=0) ----------------
    leg_len = 0.085  # hip -> ankle
    swing = math.radians(12.0) if pose == "walk" else 0.0
    hip_z = 0.115 - leg_len * (1.0 - math.cos(swing))  # keep ankles at z=0.030 in walk
    for side, sgn in ((-1, -1.0), (1, 1.0)):  # side -1 = right(-X), +1 = left(+X)
        ang = sgn * math.degrees(swing)  # right leg forward (-Y) on walk
        m_hip = _t(side * 0.020, 0.0, hip_z) @ _rx(ang)
        _capsule(bm, M_ARMOR, 0.014, 0.043, m_hip @ _t(0, 0, -0.0215))
        m_knee = m_hip @ _t(0.0, 0.0, -0.043)
        _capsule(bm, M_ARMOR, 0.014, 0.042, m_knee @ _t(0, 0, -0.021))
        # orange shin stripe (follows leg pose)
        _box(bm, M_ORANGE, (0.017, 0.004, 0.020), (0, 0, 0),
             m_knee @ _t(0.0, -0.0132, -0.020))
        # boot stays flat on the deck: sole bottom exactly z=0
        ankle = (m_hip @ _t(0.0, 0.0, -leg_len)).translation
        m_boot = _t(ankle.x, ankle.y, 0.0)
        _box(bm, M_DARK, (0.032, 0.046, 0.024), (0, -0.007, 0.018), m_boot, bevel=0.004)
        _box(bm, M_DARK, (0.034, 0.050, 0.006), (0, -0.007, 0.003), m_boot)

    # ---------------- pelvis / belt / torso ----------------
    _box(bm, M_GREY, (0.058, 0.038, 0.022), (0, 0, 0.125), bevel=0.003)
    _box(bm, M_DARK, (0.062, 0.042, 0.006), (0, 0, 0.134))
    _box(bm, M_ARMOR, (0.075, 0.045, 0.070), (0, 0, 0.170), bevel=0.005)
    # abdomen greeble vents
    for gx in (-0.016, 0.016):
        _box(bm, M_PANEL, (0.012, 0.003, 0.008), (gx, -0.0235, 0.146))

    # chest control panel + 2 emissive status dots
    px = 0.013 + 0.001 * (rng.random() - 0.5)
    _box(bm, M_PANEL, (0.020, 0.004, 0.015), (px, -0.0235, 0.176))
    for dz in (-0.0035, 0.0035):
        _box(bm, M_DOT, (0.003, 0.002, 0.003), (px - 0.004, -0.0258, 0.176 + dz))

    # 'UEG' chest patch: plate + tiny dark letter strokes (U, E, G)
    pcx, pcz, py = -0.016, 0.186, -0.0232
    _box(bm, M_PATCH, (0.017, 0.0016, 0.008), (pcx, py, pcz))
    fy = py - 0.0011
    th = 0.0008  # stroke thickness
    lw, lh = 0.0034, 0.0046

    def stroke(cx, cz, w, h):
        _quad(bm, M_PANEL, [(cx - w / 2, fy, cz - h / 2), (cx + w / 2, fy, cz - h / 2),
                            (cx + w / 2, fy, cz + h / 2), (cx - w / 2, fy, cz + h / 2)])

    for li, strokes in ((0, [(0, 0, th, lh), (1, -1, lw, th), (1, 0, th, lh)]),          # U
                        (1, [(0, 0, th, lh), (0.5, 1, lw, th), (0.5, 0, lw, th),
                             (0.5, -1, lw, th)]),                                        # E
                        (2, [(0, 0, th, lh), (0.5, 1, lw, th), (0.5, -1, lw, th),
                             (1, -0.5, th, lh * 0.55), (0.7, 0, lw * 0.6, th)])):        # G
        lx = pcx - 0.0052 + li * 0.0052
        for sx, sz, w, h in strokes:
            stroke(lx + (sx - 0.5) * lw, pcz + sz * (lh / 2 - th / 2), w, h)

    # ---------------- backpack (+Y) with vent slats + antenna ----------------
    _box(bm, M_GREY, (0.050, 0.030, 0.060), (0, 0.0375, 0.170), bevel=0.003)
    for sz in (0.153, 0.168, 0.183):
        _box(bm, M_DARK, (0.040, 0.003, 0.0045), (0, 0.0535, sz))
    _box(bm, M_ORANGE, (0.052, 0.006, 0.005), (0, 0.049, 0.196))
    _cone(bm, M_DARK, 0.0016, 0.0009, 0.045, (0.018, 0.040, 0.222), segs=6)

    # ---------------- neck + helmet (top EXACTLY 0.252) ----------------
    _cone(bm, M_DARK, 0.012, 0.010, 0.012, (0, 0, 0.208))
    _sphere(bm, M_ARMOR, 0.021, (0, 0, 0.231), u=12, v=8)  # 0.231 + 0.021 = 0.252
    _visor(bm, M_VISOR, 0.0216, 0.231)
    _box(bm, M_GREY, (0.010, 0.008, 0.006), (0, 0.0195, 0.226))  # helmet rear comm block

    # ---------------- shoulder pads + orange bands ----------------
    for side in (-1, 1):
        _sphere(bm, M_ARMOR, 0.018, (side * 0.0475, 0, 0.198), scale=(1, 1, 0.75), u=8, v=6)
        _box(bm, M_ORANGE, (0.0375, 0.018, 0.005), (side * 0.0475, 0, 0.2005))

    # ---------------- arms (rigid joint-pivot transforms per pose) ----------------
    if pose == "dispatch":
        arm_pose = {1: (0.0, -5.0), -1: (-120.0, -12.0)}   # right arm raised 120 deg
    elif pose == "walk":
        arm_pose = {1: (-8.0, -6.0), -1: (8.0, -6.0)}
    else:
        arm_pose = {1: (0.0, -5.0), -1: (0.0, -5.0)}

    for side, (raise_deg, bend_deg) in arm_pose.items():
        m_sh = _t(side * 0.0475, 0.0, 0.196) @ _rx(raise_deg)
        _capsule(bm, M_ARMOR, 0.011, 0.045, m_sh @ _t(0, 0, -0.0225))
        m_el = m_sh @ _t(0.0, 0.0, -0.045) @ _rx(bend_deg)
        _capsule(bm, M_GREY, 0.010, 0.040, m_el @ _t(0, 0, -0.020))
        _sphere(bm, M_DARK, 0.0115, (0, 0, 0), scale=(1, 1, 1.2),
                matrix=m_el @ _t(0, 0, -0.042), u=8, v=5)
        if pose == "dispatch" and side == -1:
            # signal light wand: dark grip + emissive orange tube
            _cone(bm, M_DARK, 0.005, 0.005, 0.014, (0, 0, 0),
                  matrix=m_el @ _t(0, 0, -0.050), segs=8)
            _cone(bm, M_WAND, 0.004, 0.004, 0.050, (0, 0, 0),
                  matrix=m_el @ _t(0, 0, -0.082), segs=8)

    # ---------------- finalize: ONE merged rigid mesh ----------------
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    me = bpy.data.meshes.new(f"ArmoredMarshal_{pose}_mesh")
    bm.to_mesh(me)
    bm.free()
    me.update()
    for mat in _materials():
        me.materials.append(mat)

    obj = bpy.data.objects.new(f"ArmoredMarshal_{pose}", me)
    obj["c3d_lod"] = "L1"
    obj["c3d_provenance"] = "observed"
    obj["c3d_emissive"] = True  # chest status dots + dispatch signal wand

    col = bpy.data.collections.new(f"ArmoredMarshal_{pose}")
    col.objects.link(obj)
    return col
