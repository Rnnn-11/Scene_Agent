"""BoardingBridge — reusable retracting catwalk module (ELV-02 ground complex).

Author contract (author_asset_boarding_bridge.md):
  * Origin at DECK-TOP center (deck walking surface exactly z = 0).
  * Long axis X, length 3.2 m, width 1.6 m (y in [-0.8, 0.8]), facing -Y.
  * Structure hangs down to z ~ -0.4; optional floodlight mast tops out z = 2.4.
  * variant = 0 -> plain module 'BoardingBridge'
    variant truthy (mast=True) -> 'BoardingBridgeMast' with twin amber floodheads.
  * No internal animation: zones key retraction on side instances.
  * Pure bmesh / bpy.data construction, deterministic, ~4-8k tris per module.
"""

import math

import bpy
import bmesh
from mathutils import Matrix, Vector

LOD = "L1"


# --------------------------------------------------------------------------- #
# Materials (Blender 5.2: node tree always exists — never set use_nodes)
# --------------------------------------------------------------------------- #
def _mat(name, color, metallic, roughness, bump=0.0, noise_scale=16.0,
         emission=None, emission_strength=0.0):
    mat = bpy.data.materials.get(name)
    if mat is not None:
        return mat
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (color[0], color[1], color[2], 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if emission is not None:
        bsdf.inputs["Emission Color"].default_value = (emission[0], emission[1], emission[2], 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    if bump > 0.0:
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = noise_scale
        noise.inputs["Detail"].default_value = 6.0
        noise.inputs["Roughness"].default_value = 0.62
        bump_n = nt.nodes.new("ShaderNodeBump")
        bump_n.inputs["Strength"].default_value = bump
        bump_n.inputs["Distance"].default_value = 0.015
        nt.links.new(noise.outputs["Fac"], bump_n.inputs["Height"])
        nt.links.new(bump_n.outputs["Normal"], bsdf.inputs["Normal"])
        # subtle roughness variation so steel reads weathered, not plastic
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.inputs["From Min"].default_value = 0.0
        mr.inputs["From Max"].default_value = 1.0
        mr.inputs["To Min"].default_value = max(0.05, roughness * 0.78)
        mr.inputs["To Max"].default_value = min(1.0, roughness * 1.22)
        nt.links.new(noise.outputs["Fac"], mr.inputs["Value"])
        nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])
    return mat


# --------------------------------------------------------------------------- #
# bmesh primitives (no bpy.ops anywhere)
# --------------------------------------------------------------------------- #
def _box(bm, center, size):
    m = Matrix.Translation(Vector(center)) @ Matrix.Diagonal(Vector((size[0], size[1], size[2], 1.0)))
    bmesh.ops.create_cube(bm, size=1.0, matrix=m, calc_uvs=False)


def _cyl(bm, center, radius, depth, axis='Z', segments=16, rot=None):
    r = Matrix.Identity(4)
    if axis == 'X':
        r = Matrix.Rotation(math.pi * 0.5, 4, 'Y')
    elif axis == 'Y':
        r = Matrix.Rotation(math.pi * 0.5, 4, 'X')
    if rot is not None:
        r = rot @ r
    m = Matrix.Translation(Vector(center)) @ r
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segments,
                          radius1=radius, radius2=radius, depth=depth,
                          matrix=m, calc_uvs=False)


def _bar_between(bm, p1, p2, w, t):
    """Rectangular strut spanning p1->p2 (local Z along the span)."""
    a, b = Vector(p1), Vector(p2)
    d = b - a
    length = d.length
    if length < 1e-6:
        return
    quat = d.to_track_quat('Z', 'Y')
    m = (Matrix.Translation((a + b) * 0.5) @ quat.to_matrix().to_4x4()
         @ Matrix.Diagonal(Vector((w, t, length, 1.0))))
    bmesh.ops.create_cube(bm, size=1.0, matrix=m, calc_uvs=False)


def _mesh_obj(name, bm, mat, col, provenance="observed"):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    if mat is not None:
        obj.data.materials.append(mat)
    col.objects.link(obj)
    obj["c3d_lod"] = LOD
    obj["c3d_provenance"] = provenance
    return obj


# --------------------------------------------------------------------------- #
# Main builder
# --------------------------------------------------------------------------- #
def build_boarding_bridge(ctx, variant=0) -> bpy.types.Collection:
    mast = bool(variant)
    rng = ctx.rng(4021 + (1 if mast else 0))
    col_name = "BoardingBridgeMast" if mast else "BoardingBridge"
    col = bpy.data.collections.new(col_name)
    col.use_fake_user = True  # zones instance it; keep it alive unlinked
    col["c3d_lod"] = LOD
    col["c3d_provenance"] = "observed"
    col["mast"] = mast

    steel = _mat("BB_Steel", (0.30, 0.32, 0.35), 0.8, 0.5, bump=0.18, noise_scale=22.0)
    grate = _mat("BB_Grating", (0.18, 0.19, 0.20), 0.75, 0.55, bump=0.25, noise_scale=40.0)
    yellow = _mat("BB_SafetyYellow", (0.75, 0.55, 0.08), 0.4, 0.5, bump=0.12, noise_scale=18.0)
    dark = _mat("BB_DarkHousing", (0.10, 0.105, 0.115), 0.6, 0.45, bump=0.10)
    hose_black = _mat("BB_HosePower", (0.03, 0.03, 0.03), 0.0, 0.55, bump=0.30, noise_scale=60.0)
    hose_cryo = _mat("BB_HoseCryo", (0.75, 0.80, 0.85), 0.05, 0.6, bump=0.35, noise_scale=48.0)
    hose_data = _mat("BB_HoseData", (0.70, 0.28, 0.05), 0.0, 0.5, bump=0.25, noise_scale=55.0)
    amber = _mat("BB_FloodAmber", (0.25, 0.16, 0.06), 0.0, 0.4,
                 emission=(1.0, 0.62, 0.25), emission_strength=18.0)

    xs = (-1.6, -0.8, 0.0, 0.8, 1.6)

    # ------------------------------------------------------------------ #
    # 1) Deck frame + flanges + under-deck truss + tray + sockets  (steel)
    # ------------------------------------------------------------------ #
    bm = bmesh.new()
    for sy in (-0.77, 0.77):                       # side beams 3.2 x .06 x .12
        _box(bm, (0.0, sy, -0.06), (3.2, 0.06, 0.12))
    for x in xs:                                   # 5 cross beams
        _box(bm, (x, 0.0, -0.07), (0.08, 1.5, 0.10))
    for ex in (-1.6, 1.6):                         # end flanges (butt-chain)
        _box(bm, (ex, 0.0, -0.075), (0.10, 1.6, 0.25))
        _box(bm, (ex, 0.0, 0.055), (0.12, 1.6, 0.012))   # top lip / wear strip
    # under-deck X-bracing between cross beams, both sides
    for sy in (-0.70, 0.70):
        _box(bm, (0.0, sy, -0.27), (3.16, 0.04, 0.04))   # lower chord
        for i in range(4):
            x0, x1 = xs[i], xs[i + 1]
            if i % 2 == 0:
                _bar_between(bm, (x0, sy, -0.12), (x1, sy, -0.26), 0.04, 0.02)
            else:
                _bar_between(bm, (x0, sy, -0.26), (x1, sy, -0.12), 0.04, 0.02)
    # umbilical tray channel (base + two lips), y=0.35, z=-0.28
    _box(bm, (0.0, 0.35, -0.31), (3.2, 0.30, 0.02))
    for ly in (0.21, 0.49):
        _box(bm, (0.0, ly, -0.28), (3.2, 0.02, 0.08))
    for hx in (-1.2, -0.4, 0.4, 1.2):              # tray hanger straps
        _box(bm, (hx, 0.35, -0.20), (0.03, 0.34, 0.10))
    # 4 support-leg sockets under corners (zones add full legs)
    for cx in (-1.45, 1.45):
        for cy in (-0.65, 0.65):
            _cyl(bm, (cx, cy, -0.17), 0.075, 0.10, segments=16)
            _box(bm, (cx, cy, -0.125), (0.20, 0.20, 0.012))  # socket pad plate
    # hose end couplings, dia 0.13, axis X
    for hx in (-1.58, 1.58):
        for hy in (0.26, 0.35, 0.44):
            _cyl(bm, (hx, hy, -0.27), 0.065, 0.10, axis='X', segments=16)
            _cyl(bm, (hx + (0.055 if hx > 0 else -0.055), hy, -0.27),
                 0.072, 0.018, axis='X', segments=16)       # coupling collar
    _mesh_obj("BB_DeckFrame", bm, steel, col)

    # ------------------------------------------------------------------ #
    # 2) Grating — one bar mesh + Array modifier (53 bars, pitch 0.06)
    # ------------------------------------------------------------------ #
    bm = bmesh.new()
    _box(bm, (0.0, 0.0, 0.0), (0.03, 1.5, 0.02))    # top exactly z=0 after offset
    bar = _mesh_obj("BB_Grating", bm, grate, col)
    bar.location = (-1.56, 0.0, -0.01)
    arr = bar.modifiers.new("GrateArray", 'ARRAY')
    arr.count = 53
    arr.use_relative_offset = False
    arr.use_constant_offset = True
    arr.constant_offset_displace = (0.06, 0.0, 0.0)

    # ------------------------------------------------------------------ #
    # 3) Handrails both sides — safety yellow
    # ------------------------------------------------------------------ #
    bm = bmesh.new()
    for sy in (-0.8, 0.8):
        for x in xs:                               # posts dia .04, h 1.1
            _cyl(bm, (x, sy, 0.55), 0.02, 1.10, segments=12)
            _box(bm, (x, sy, 0.006), (0.09, 0.09, 0.012))   # base plate
            _cyl(bm, (x, sy, 1.10), 0.026, 0.02, segments=12)  # post cap
        _cyl(bm, (0.0, sy, 1.10), 0.0225, 3.20, axis='X', segments=12)  # top rail
        _cyl(bm, (0.0, sy, 0.55), 0.0175, 3.20, axis='X', segments=10)  # mid rail
        _box(bm, (0.0, sy * 0.9875, 0.06), (3.2, 0.02, 0.12))           # toe board
        for ex in (-1.6, 1.6):                     # rail end return bends
            _cyl(bm, (ex, sy * 0.94, 1.10), 0.0225, 0.10, axis='Y', segments=10)
    _mesh_obj("BB_Handrails", bm, yellow, col)

    # ------------------------------------------------------------------ #
    # 4) Flange bolt heads — 4 per end, hex, deterministic jitter
    # ------------------------------------------------------------------ #
    bm = bmesh.new()
    for ex in (-1.665, 1.665):
        for by in (-0.55, 0.55):
            for bz in (-0.14, -0.01):
                jitter = Matrix.Rotation(rng.uniform(0.0, math.pi / 3.0), 4, 'X')
                _cyl(bm, (ex, by, bz), 0.030, 0.030, axis='X', segments=6, rot=jitter)
                _cyl(bm, (ex + (-0.012 if ex < 0 else 0.012), by, bz),
                     0.040, 0.008, axis='X', segments=12)   # washer
    _mesh_obj("BB_FlangeBolts", bm, dark, col)

    # ------------------------------------------------------------------ #
    # 5) Umbilical hoses — beveled bezier curves with 0.12 m mid-span sag
    # ------------------------------------------------------------------ #
    hose_specs = (("BB_HosePowerCurve", hose_black, 0.26),
                  ("BB_HoseCryoCurve", hose_cryo, 0.35),
                  ("BB_HoseDataCurve", hose_data, 0.44))
    for name, hmat, hy in hose_specs:
        cu = bpy.data.curves.new(name, 'CURVE')
        cu.dimensions = '3D'
        cu.resolution_u = 10
        cu.bevel_depth = 0.045
        cu.bevel_resolution = 3
        cu.use_fill_caps = True
        sp = cu.splines.new('BEZIER')
        sp.bezier_points.add(2)
        pts = ((-1.56, hy, -0.27), (0.0, hy, -0.39), (1.56, hy, -0.27))
        for bp, co in zip(sp.bezier_points, pts):
            bp.co = Vector(co)
            bp.handle_left_type = 'AUTO'
            bp.handle_right_type = 'AUTO'
        obj = bpy.data.objects.new(name, cu)
        obj.data.materials.append(hmat)
        col.objects.link(obj)
        obj["c3d_lod"] = LOD
        obj["c3d_provenance"] = "inferred"   # underside umbilicals, not in plate

    # ------------------------------------------------------------------ #
    # 6) Floodlight mast (variant) — pole, crossbar, 2 tilted amber heads
    # ------------------------------------------------------------------ #
    if mast:
        bm = bmesh.new()
        px, py = -1.5, -0.75
        _cyl(bm, (px, py, 1.20), 0.03, 2.40, segments=16)          # pole to z=2.4
        _box(bm, (px, py, 0.015), (0.16, 0.16, 0.03))              # foot plate
        _box(bm, (px, py, 2.34), (0.50, 0.05, 0.05))               # crossbar
        _bar_between(bm, (px, py, 1.90), (px + 0.20, py, 2.32), 0.025, 0.02)
        _bar_between(bm, (px, py, 1.90), (px - 0.20, py, 2.32), 0.025, 0.02)
        _mesh_obj("BB_MastPole", bm, steel, col)

        tilt = Matrix.Rotation(math.radians(38.0), 4, 'X')  # aim down-forward (-Y)
        bm_h = bmesh.new()
        bm_g = bmesh.new()
        for hx in (px - 0.18, px + 0.18):
            hm = Matrix.Translation(Vector((hx, py, 2.26))) @ tilt
            bmesh.ops.create_cube(bm_h, size=1.0, calc_uvs=False,
                                  matrix=hm @ Matrix.Diagonal(Vector((0.22, 0.16, 0.12, 1.0))))
            bmesh.ops.create_cube(bm_h, size=1.0, calc_uvs=False,   # rear heat sink
                                  matrix=hm @ Matrix.Translation(Vector((0.0, 0.09, 0.0)))
                                  @ Matrix.Diagonal(Vector((0.18, 0.03, 0.10, 1.0))))
            bmesh.ops.create_cube(bm_g, size=1.0, calc_uvs=False,   # emissive lens
                                  matrix=hm @ Matrix.Translation(Vector((0.0, -0.082, 0.0)))
                                  @ Matrix.Diagonal(Vector((0.18, 0.012, 0.09, 1.0))))
        _mesh_obj("BB_MastHousings", bm_h, dark, col)
        glow = _mesh_obj("BB_MastGlow", bm_g, amber, col)
        glow["c3d_emissive"] = True

    return col
