"""ELV-02 Ground Launch Complex — Mobile Heavy Gantry Crane (L1, inferred).

Pure procedural bpy/bmesh asset. Built at origin, base flush z=0, facing -Y.
Footprint 14.0(x) x 8.0(y), height 12.0 m.
Exposes named objects: Trolley (local-x traverse), HookBlock, Beacon_Cab.
"""
import math
import bpy
import bmesh
from mathutils import Vector, Matrix

LEAN = math.radians(3.0)
TAN_LEAN = math.tan(LEAN)


# ---------------------------------------------------------------- materials
def _make_mat(name, color, metallic, roughness, bump=0.15, nscale=9.0,
              emis=None, estr=0.0):
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if bump > 0.0:
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = nscale
        noise.inputs["Detail"].default_value = 4.0
        noise.inputs["Roughness"].default_value = 0.6
        bmp = nt.nodes.new("ShaderNodeBump")
        bmp.inputs["Strength"].default_value = bump
        nt.links.new(noise.outputs["Fac"], bmp.inputs["Height"])
        nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.inputs["To Min"].default_value = max(roughness * 0.7, 0.02)
        mr.inputs["To Max"].default_value = min(roughness * 1.3, 1.0)
        nt.links.new(noise.outputs["Fac"], mr.inputs["Value"])
        nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])
    if emis is not None:
        bsdf.inputs["Emission Color"].default_value = (*emis, 1.0)
        bsdf.inputs["Emission Strength"].default_value = estr
    return m, bsdf


# ---------------------------------------------------------------- bmesh prims
def _box(bm, center, size, bevel=0.0, rot=None):
    M = Matrix.Translation(Vector(center))
    if rot is not None:
        M = M @ rot
    M = M @ Matrix.Diagonal(Vector((size[0], size[1], size[2], 1.0)))
    ret = bmesh.ops.create_cube(bm, size=1.0, matrix=M)
    if bevel > 0.0:
        bmesh.ops.bevel(bm, geom=ret["verts"], offset=bevel, segments=1,
                        affect="EDGES", clamp_overlap=True)


def _cyl(bm, p1, p2, r, seg=12):
    p1, p2 = Vector(p1), Vector(p2)
    d = p2 - p1
    if d.length < 1e-6:
        return
    quat = Vector((0, 0, 1)).rotation_difference(d.normalized())
    M = Matrix.Translation((p1 + p2) * 0.5) @ quat.to_matrix().to_4x4()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=seg,
                          radius1=r, radius2=r, depth=d.length, matrix=M)


def _torus(bm, center, R, r, segs=22, ring=8, rot=None):
    M = Matrix.Translation(Vector(center))
    if rot is not None:
        M = M @ rot
    grid = []
    for i in range(segs):
        u = 2.0 * math.pi * i / segs
        row = []
        for j in range(ring):
            v = 2.0 * math.pi * j / ring
            p = Vector(((R + r * math.cos(v)) * math.cos(u),
                        (R + r * math.cos(v)) * math.sin(u),
                        r * math.sin(v)))
            row.append(bm.verts.new(M @ p))
        grid.append(row)
    for i in range(segs):
        for j in range(ring):
            a, b = grid[i][j], grid[(i + 1) % segs][j]
            c, d = grid[(i + 1) % segs][(j + 1) % ring], grid[i][(j + 1) % ring]
            bm.faces.new((a, b, c, d))


def _sphere(bm, center, r, u=20, v=10):
    bmesh.ops.create_uvsphere(bm, u_segments=u, v_segments=v, radius=r,
                              matrix=Matrix.Translation(Vector(center)))


def leg_y(sy, z):
    """Y of a leaning leg centreline at height z (sy = +/-1)."""
    return sy * (3.2 - TAN_LEAN * max(z - 1.1, 0.0))


# ---------------------------------------------------------------- build
def build_gantry_crane(ctx, variant=0) -> bpy.types.Collection:
    rng = ctx.rng(710 + int(variant))
    col = bpy.data.collections.new("GantryCrane")
    parent = getattr(ctx, "collection", None)
    if parent is not None:
        parent.children.link(col)
    else:
        bpy.context.scene.collection.children.link(col)
    col["c3d_lod"] = "L1"
    col["c3d_provenance"] = "inferred"

    mats = {}
    mats["teal"], _ = _make_mat("GC_TealSteel", (0.22, 0.30, 0.32), 0.6, 0.5, 0.18, 7.0)
    mats["wear"], _ = _make_mat("GC_WornEdge", (0.40, 0.46, 0.47), 0.7, 0.45, 0.12, 12.0)
    mats["tyre"], _ = _make_mat("GC_Tyre", (0.02, 0.02, 0.02), 0.0, 0.9, 0.35, 22.0)
    mats["hub"], _ = _make_mat("GC_Hub", (0.35, 0.35, 0.37), 0.9, 0.35, 0.08, 15.0)
    mats["cable"], _ = _make_mat("GC_Cable", (0.08, 0.08, 0.09), 1.0, 0.4, 0.05, 30.0)
    mats["yellow"], _ = _make_mat("GC_HazardYellow", (0.75, 0.55, 0.08), 0.2, 0.55, 0.15, 10.0)
    mats["black"], _ = _make_mat("GC_HazardBlack", (0.03, 0.03, 0.03), 0.1, 0.8, 0.1, 10.0)
    mats["grate"], _ = _make_mat("GC_Grating", (0.10, 0.11, 0.12), 0.6, 0.7, 0.5, 40.0)
    mats["glass"], _ = _make_mat("GC_CabGlass", (0.06, 0.07, 0.08), 0.8, 0.12, 0.0,
                                 emis=(1.0, 0.75, 0.45), estr=3.0)
    mats["amber"], amber_bsdf = _make_mat("GC_AmberBeacon", (0.30, 0.18, 0.06), 0.0, 0.4, 0.0,
                                          emis=(1.0, 0.62, 0.25), estr=18.0)
    mats["lamp"], _ = _make_mat("GC_FloodLens", (0.30, 0.20, 0.08), 0.0, 0.3, 0.0,
                                emis=(1.0, 0.62, 0.25), estr=18.0)

    def add(name, bm, mat, loc=(0, 0, 0), parent_obj=None, emissive=False):
        me = bpy.data.meshes.new(name)
        bm.to_mesh(me)
        bm.free()
        ob = bpy.data.objects.new(name, me)
        ob.location = loc
        ob["c3d_lod"] = "L1"
        ob["c3d_provenance"] = "inferred"
        if emissive:
            ob["c3d_emissive"] = True
        if mat is not None:
            ob.data.materials.append(mat)
        col.objects.link(ob)
        if parent_obj is not None:
            ob.parent = parent_obj
        return ob

    def new_bm():
        return bmesh.new()

    # ------------------------------------------------ 1. bogies (4 groups)
    bm_t, bm_h, bm_f = new_bm(), new_bm(), new_bm()
    for sx in (-1, 1):
        for sy in (-1, 1):
            cx, cy = sx * 6.2, sy * 3.2
            _box(bm_f, (cx, cy, 0.7), (2.4, 1.0, 0.4), bevel=0.04)
            _box(bm_f, (cx, cy, 1.05), (0.7, 0.7, 0.35), bevel=0.03)  # pedestal
            for ox in (-0.75, 0.75):
                wx = cx + ox
                _cyl(bm_t, (wx, cy - 0.25, 0.7), (wx, cy + 0.25, 0.7), 0.7, seg=32)
                for ty in (-0.15, 0.15):  # tread rings
                    _torus(bm_t, (wx, cy + ty, 0.7), 0.68, 0.035, segs=26, ring=6,
                           rot=Matrix.Rotation(math.pi / 2, 4, "X"))
                _cyl(bm_h, (wx, cy - 0.28, 0.7), (wx, cy + 0.28, 0.7), 0.25, seg=16)
                _cyl(bm_h, (wx, cy - 0.31, 0.7), (wx, cy + 0.31, 0.7), 0.09, seg=10)
    add("Bogie_Tyres", bm_t, mats["tyre"])
    add("Bogie_Hubs", bm_h, mats["hub"])
    add("Bogie_Frames", bm_f, mats["teal"])

    # ------------------------------------------------ 2. portal legs + bracing
    bm_l, bm_b = new_bm(), new_bm()
    for sx in (-1, 1):
        for sy in (-1, 1):
            # leg leaned 3 deg inward about its base pivot at z=1.1
            rot = Matrix.Rotation(sy * LEAN, 4, "X")
            M = Matrix.Translation(Vector((sx * 6.2, sy * 3.2, 1.1))) @ rot
            Mc = M @ Matrix.Translation(Vector((0, 0, 4.2)))
            ret = bmesh.ops.create_cube(
                bm_l, size=1.0,
                matrix=Mc @ Matrix.Diagonal(Vector((0.6, 0.6, 8.4, 1.0))))
            bmesh.ops.bevel(bm_l, geom=ret["verts"], offset=0.03, segments=1,
                            affect="EDGES", clamp_overlap=True)
            for zj in (3.4, 6.4):  # bolt plate bands
                yj = leg_y(sy, zj)
                _box(bm_l, (sx * 6.2, yj, zj), (0.68, 0.68, 0.16), bevel=0.02)
        # X cross bracing between the leg pair on this side
        x = sx * 6.2
        _cyl(bm_b, (x, leg_y(-1, 2.2), 2.2), (x, leg_y(1, 8.8), 8.8), 0.05, seg=8)
        _cyl(bm_b, (x, leg_y(1, 2.2), 2.2), (x, leg_y(-1, 8.8), 8.8), 0.05, seg=8)
        _cyl(bm_b, (x, leg_y(-1, 5.5), 5.5), (x, leg_y(1, 5.5), 5.5), 0.05, seg=8)
        # portal header beam tying legs to girders
        _box(bm_l, (x, 0.0, 9.25), (0.8, 6.6, 0.5), bevel=0.03)
    add("Portal_Legs", bm_l, mats["teal"])
    add("Portal_Bracing", bm_b, mats["wear"])

    # ------------------------------------------------ 3. twin top girders
    bm_g, bm_r, bm_w, bm_rl = new_bm(), new_bm(), new_bm(), new_bm()
    for sy in (-1, 1):
        gy = sy * 1.2
        _box(bm_g, (0, gy, 9.95), (14.0, 0.7, 0.9), bevel=0.04)
        for i in range(9):  # stiffener ribs every 1.4 m
            rx = -5.6 + i * 1.4 + rng.uniform(-0.02, 0.02)
            _box(bm_r, (rx, gy, 9.95), (0.1, 0.82, 0.98))
        for sx in (-1, 1):  # end caps + bolt heads
            ex = sx * 7.05
            _box(bm_r, (ex, gy, 9.95), (0.12, 0.86, 1.02), bevel=0.02)
            for bz in (9.65, 9.95, 10.25):
                for by in (-0.24, 0.24):
                    _cyl(bm_r, (ex, gy + by, bz), (ex + sx * 0.09, gy + by, bz), 0.035, seg=6)
        # outboard walkway grating + toe board
        wy = sy * 1.8
        _box(bm_w, (0, wy, 10.43), (13.6, 0.5, 0.06))
        _box(bm_w, (0, sy * 2.03, 10.53), (13.6, 0.04, 0.16))
        # railing: posts + top/mid rails (1.0 m)
        for i in range(7):
            px = -6.5 + i * (13.0 / 6.0)
            _cyl(bm_rl, (px, sy * 2.0, 10.46), (px, sy * 2.0, 11.45), 0.025, seg=6)
        _cyl(bm_rl, (-6.6, sy * 2.0, 11.45), (6.6, sy * 2.0, 11.45), 0.028, seg=8)
        _cyl(bm_rl, (-6.6, sy * 2.0, 10.95), (6.6, sy * 2.0, 10.95), 0.02, seg=6)
    add("Top_Girders", bm_g, mats["teal"])
    add("Girder_Ribs", bm_r, mats["wear"])
    add("Walkways", bm_w, mats["grate"])
    add("Railings", bm_rl, mats["yellow"])

    # ------------------------------------------------ 4/5. trolley + hook
    # Trolley local origin at world (0,0,10.8); children share local frame.
    bm_tf = new_bm()
    _box(bm_tf, (0, 0, 0), (1.6, 2.6, 0.8), bevel=0.06)
    for i in range(4):  # side louvers on +Y face
        _box(bm_tf, (0.0, 1.32, -0.2 + i * 0.14), (1.1, 0.05, 0.07))
    trolley = add("Trolley", bm_tf, mats["teal"], loc=(0, 0, 10.8))

    bm_tw = new_bm()
    for sx in (-1, 1):
        for sy in (-1, 1):
            wx, wy = sx * 0.55, sy * 1.2
            _cyl(bm_tw, (wx, wy - 0.08, -0.25), (wx, wy + 0.08, -0.25), 0.15, seg=16)
            _box(bm_tw, (wx, sy * 1.42, -0.25), (0.42, 0.08, 0.44), bevel=0.02)
    add("Trolley_Wheels", bm_tw, mats["hub"], parent_obj=trolley)

    bm_td = new_bm()
    _cyl(bm_td, (-0.55, 0, 0.62), (0.55, 0, 0.62), 0.2, seg=28)   # hoist drum
    for sx in (-1, 1):
        _cyl(bm_td, (sx * 0.55, 0, 0.62), (sx * 0.61, 0, 0.62), 0.27, seg=28)
    _box(bm_td, (0.85, 0, 0.62), (0.4, 0.5, 0.4), bevel=0.03)     # gear motor
    _cyl(bm_td, (-0.6, 0.9, 0.4), (-0.6, 0.9, 1.2), 0.02, seg=6)  # antenna -> z=12.0
    add("Trolley_Drum", bm_td, mats["wear"], parent_obj=trolley)

    bm_cb = new_bm()
    for sx in (-1, 1):
        for sy in (-1, 1):
            _cyl(bm_cb, (sx * 0.18, sy * 0.14, -0.4), (sx * 0.18, sy * 0.14, -7.0), 0.015, seg=6)
    add("Hoist_Cables", bm_cb, mats["cable"], parent_obj=trolley)

    bm_hb = new_bm()
    _box(bm_hb, (0, 0, 0), (0.5, 0.4, 0.6), bevel=0.04)
    _cyl(bm_hb, (0, -0.22, 0.15), (0, 0.22, 0.15), 0.18, seg=16)  # sheave
    hook = add("HookBlock", bm_hb, mats["yellow"], loc=(0, 0, -7.3), parent_obj=trolley)
    bm_hk = new_bm()
    _torus(bm_hk, (0, 0, -0.55), 0.25, 0.055, segs=28, ring=10,
           rot=Matrix.Rotation(math.pi / 2, 4, "X"))
    _cyl(bm_hk, (0, 0, -0.3), (0, 0, -0.42), 0.06, seg=10)
    add("Hook", bm_hk, mats["hub"], parent_obj=hook)

    # ------------------------------------------------ 6. operator cab
    cx, cy = -6.2, -3.2
    bm_cs, bm_cg = new_bm(), new_bm()
    _box(bm_cs, (cx, cy, 8.25), (1.8, 1.6, 0.1), bevel=0.02)      # floor rim
    _box(bm_cs, (cx, cy, 9.96), (1.9, 1.7, 0.1), bevel=0.02)      # roof
    for sx in (-1, 1):
        for sy in (-1, 1):
            _box(bm_cs, (cx + sx * 0.85, cy + sy * 0.75, 9.1), (0.1, 0.1, 1.6))
    _box(bm_cs, (cx, cy + 0.78, 9.1), (1.7, 0.06, 1.6))           # rear panel
    for sx in (-1, 1):
        _box(bm_cs, (cx + sx * 0.88, cy, 9.1), (0.06, 1.5, 1.6))  # side panels
    _box(bm_cg, (cx, cy - 0.79, 9.15), (1.6, 0.04, 1.4))          # front window (-Y)
    _box(bm_cg, (cx, cy, 8.22), (1.2, 1.0, 0.04))                 # floor window
    for mx in (-0.4, 0.4):                                        # mullions
        _box(bm_cs, (cx + mx, cy - 0.81, 9.15), (0.06, 0.05, 1.4))
    add("Cab_Shell", bm_cs, mats["teal"])
    add("Cab_Glass", bm_cg, mats["glass"], emissive=True)

    bm_bc = new_bm()
    _cyl(bm_bc, (cx, cy, 10.0), (cx, cy, 10.06), 0.07, seg=10)
    _sphere(bm_bc, (cx, cy, 10.14), 0.1, u=20, v=10)
    beacon = add("Beacon_Cab", bm_bc, mats["amber"], emissive=True)
    # blink: 1.6 s period (38.4 frames @ 24 fps) via simple frame driver
    drv = amber_bsdf.inputs["Emission Strength"].driver_add("default_value").driver
    drv.type = "SCRIPTED"
    drv.expression = "0.5 + 17.5 * (0.5 + 0.5 * sin(frame * 0.16362))"

    # ------------------------------------------------ 7. details
    # ladder + safety cage on front-right leg
    bm_ld, bm_cage = new_bm(), new_bm()
    lx, ly = 6.2, -3.78
    for ox in (-0.2, 0.2):
        _cyl(bm_ld, (lx + ox, ly, 1.0), (lx + ox, ly, 9.3), 0.03, seg=8)
    for i in range(24):
        rz = 1.2 + i * 0.35
        _cyl(bm_ld, (lx - 0.2, ly, rz), (lx + 0.2, ly, rz), 0.02, seg=6)
    for i in range(4):  # standoffs to leaning leg face
        sz = 2.0 + i * 2.2
        _cyl(bm_ld, (lx, ly + 0.05, sz), (lx, leg_y(-1, sz) - 0.3, sz), 0.03, seg=6)
    for i in range(7):  # cage hoops
        _torus(bm_cage, (lx, ly, 3.0 + i * 1.0), 0.38, 0.02, segs=22, ring=6)
    for ox in (-0.36, 0.36):  # cage vertical straps
        _cyl(bm_cage, (lx + ox, ly, 3.0), (lx + ox, ly, 9.0), 0.015, seg=6)
    add("Ladder", bm_ld, mats["wear"])
    add("Ladder_Cage", bm_cage, mats["yellow"])

    # hazard chevron bands z~0.9..2.1 on leg faces (+/-Y)
    bm_hy, bm_hk2 = new_bm(), new_bm()
    for sx in (-1, 1):
        for sy in (-1, 1):
            for face in (-1, 1):
                fy = sy * 3.2 + face * 0.33
                _box(bm_hy, (sx * 6.2, fy, 1.5), (0.66, 0.05, 1.2))
                for k in (-1, 0, 1):
                    ang = math.radians(45 + rng.uniform(-2, 2))
                    _box(bm_hk2, (sx * 6.2 + k * 0.17, fy + face * 0.03, 1.5),
                         (0.1, 0.03, 0.5), rot=Matrix.Rotation(ang, 4, "Y"))
    add("Hazard_Bands", bm_hy, mats["yellow"])
    add("Hazard_Chevrons", bm_hk2, mats["black"])

    # floodlight pairs under each girder end (aimed down / forward -Y)
    bm_fh, bm_fl = new_bm(), new_bm()
    aim = Vector((0.0, -0.5, -0.86)).normalized()
    for sx in (-1, 1):
        for sy in (-1, 1):
            for oy in (-0.18, 0.18):
                p = Vector((sx * 6.5, sy * 1.2 + oy, 9.42))
                q = p + aim * 0.26
                _cyl(bm_fh, p, q, 0.12, seg=12)
                _cyl(bm_fl, q, q + aim * 0.03, 0.1, seg=12)
                _cyl(bm_fh, p + Vector((0, 0, 0.12)), p, 0.03, seg=6)
    add("Floodlight_Housings", bm_fh, mats["wear"])
    add("Floodlight_Lenses", bm_fl, mats["lamp"], emissive=True)

    # ------------------------------------------------ trolley traverse keys
    f0, f1 = ctx.frame(0.0), ctx.frame(7.8333)
    trolley.location.x = -4.0
    trolley.keyframe_insert(data_path="location", frame=f0)
    trolley.location.x = 4.0
    trolley.keyframe_insert(data_path="location", frame=f1)
    if trolley.animation_data and trolley.animation_data.action:
        fcurves = getattr(trolley.animation_data.action, "fcurves", None) or []
        for fc in fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"

    return col
