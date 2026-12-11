"""ELV-02 Lattice Guide Tower — pure procedural bmesh asset (Blender 5.2 LTS).

ONE tower at origin, base z=0, footprint centered on XY, guide-rail face toward -Y.
Bounding box (LOCKED): X -0.65..0.65, Y -0.97..0.97, Z 0..16.80.
Merged into 5 meshes: frame (columns+beams+feet), bracing, guide rails,
access (landings/stairs/cable tray), crown (sheave/lugs/beacon).
The zone mirrors/instances this collection; no placement here, no animation.
"""

import math

import bpy
import bmesh
from mathutils import Matrix, Vector

# ---------------------------------------------------------------- constants
CX, CY = 0.605, 0.925          # corner column centers
COL = 0.09                     # column square section
TIER = 1.40
NTIER = 12
TOP = TIER * NTIER             # 16.80
RAIL_X = 0.30
RAIL_Y = -0.92                 # rail body center; outer face at -0.97
LANDINGS = (2.8, 5.6, 8.4, 11.2, 14.0)


# ---------------------------------------------------------------- materials
def _base_mat(name, color, metallic, rough):
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = rough
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat, nt, bsdf


def _noise_rough(nt, bsdf, scale, lo, hi, w=0.0):
    tex = nt.nodes.new("ShaderNodeTexNoise")
    tex.noise_dimensions = "4D"  # 4D mode exposes the "W" socket (5.2-safe)
    tex.inputs["Scale"].default_value = scale
    tex.inputs["Detail"].default_value = 4.0
    tex.inputs["Roughness"].default_value = 0.55
    if "W" in tex.inputs:
        tex.inputs["W"].default_value = w
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["To Min"].default_value = lo
    mr.inputs["To Max"].default_value = hi
    nt.links.new(tex.outputs["Fac"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])
    return tex


def _mat_steel(w):
    """Dark blue-grey structural steel, pointiness arris wear + noise rough."""
    mat, nt, bsdf = _base_mat("LGT_Steel", (0.09, 0.10, 0.12), 0.85, 0.45)
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.52
    ramp.color_ramp.elements[1].position = 0.68
    mix = nt.nodes.new("ShaderNodeMix")  # modern Mix node (RGBA), 5.x-safe
    mix.data_type = "RGBA"
    mix.inputs[0].default_value = 0.0                      # Factor (float)
    mix.inputs[6].default_value = (0.09, 0.10, 0.12, 1.0)  # A (color)
    mix.inputs[7].default_value = (0.35, 0.36, 0.38, 1.0)  # B (color)
    nt.links.new(geo.outputs["Pointiness"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], mix.inputs[0])
    nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])  # Result (color)
    tex = _noise_rough(nt, bsdf, 22.0, 0.34, 0.58, w)
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.12
    bump.inputs["Distance"].default_value = 0.004
    nt.links.new(tex.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def _mat_machined(w):
    """Bright machined guide-rail steel; procedural rack-tooth bump above z=6."""
    mat, nt, bsdf = _base_mat("LGT_Machined", (0.40, 0.41, 0.43), 0.95, 0.25)
    _noise_rough(nt, bsdf, 60.0, 0.18, 0.32, w)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])
    freq = nt.nodes.new("ShaderNodeMath")
    freq.operation = "MULTIPLY"
    freq.inputs[1].default_value = 2.0 * math.pi / 0.35
    nt.links.new(sep.outputs["Z"], freq.inputs[0])
    sine = nt.nodes.new("ShaderNodeMath")
    sine.operation = "SINE"
    nt.links.new(freq.outputs["Value"], sine.inputs[0])
    mask = nt.nodes.new("ShaderNodeMath")
    mask.operation = "GREATER_THAN"
    mask.inputs[1].default_value = 6.0
    nt.links.new(sep.outputs["Z"], mask.inputs[0])
    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    nt.links.new(sine.outputs["Value"], mul.inputs[0])
    nt.links.new(mask.outputs["Value"], mul.inputs[1])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.45
    bump.inputs["Distance"].default_value = 0.012
    nt.links.new(mul.outputs["Value"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def _mat_grate(w):
    """Grated deck: crossed wave-band bump, worn dark steel."""
    mat, nt, bsdf = _base_mat("LGT_Grate", (0.13, 0.14, 0.16), 0.80, 0.55)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    wa = nt.nodes.new("ShaderNodeTexWave")
    wb = nt.nodes.new("ShaderNodeTexWave")
    for wv, axis in ((wa, "X"), (wb, "Y")):
        wv.bands_direction = axis
        wv.inputs["Scale"].default_value = 40.0
        wv.wave_profile = "SAW"
        nt.links.new(tc.outputs["Object"], wv.inputs["Vector"])
    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    nt.links.new(wa.outputs["Fac"], mul.inputs[0])
    nt.links.new(wb.outputs["Fac"], mul.inputs[1])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.6
    bump.inputs["Distance"].default_value = 0.01
    nt.links.new(mul.outputs["Value"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    _noise_rough(nt, bsdf, 15.0, 0.42, 0.66, w)
    return mat


def _mat_concrete(w):
    mat, nt, bsdf = _base_mat("LGT_Concrete", (0.28, 0.28, 0.29), 0.0, 0.9)
    tex = _noise_rough(nt, bsdf, 9.0, 0.82, 0.96, w)
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.25
    bump.inputs["Distance"].default_value = 0.006
    nt.links.new(tex.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def _mat_beacon():
    """Intentional aviation beacon light — zone keys the blink."""
    mat, nt, bsdf = _base_mat("LGT_Beacon", (0.25, 0.02, 0.02), 0.0, 0.3)
    bsdf.inputs["Emission Color"].default_value = (1.0, 0.05, 0.03, 1.0)
    bsdf.inputs["Emission Strength"].default_value = 18.0
    return mat


# ---------------------------------------------------------------- bmesh ops
def _tag(bm, start, idx):
    bm.faces.ensure_lookup_table()
    for f in bm.faces[start:]:
        f.material_index = idx


def _box(bm, center, size, mat=0, bevel=0.0):
    n = len(bm.faces)
    m = (Matrix.Translation(Vector(center)) @
         Matrix.Diagonal(Vector((*size, 1.0))))
    res = bmesh.ops.create_cube(bm, size=1.0, matrix=m, calc_uvs=False)
    if bevel > 0.0:
        edges = {e for v in res["verts"] for e in v.link_edges}
        bmesh.ops.bevel(bm, geom=list(edges), offset=bevel,
                        segments=1, affect="EDGES", profile=0.7)
    _tag(bm, n, mat)


def _slant_box(bm, a, b, width, height, mat=0):
    """Box beam from a to b (XZ plane, constant y), width along Y."""
    a, b = Vector(a), Vector(b)
    d = b - a
    length = d.length
    ang = math.atan2(d.z, d.x)
    m = (Matrix.Translation((a + b) * 0.5) @
         Matrix.Rotation(-ang, 4, "Y") @
         Matrix.Diagonal(Vector((length, width, height, 1.0))))
    n = len(bm.faces)
    bmesh.ops.create_cube(bm, size=1.0, matrix=m, calc_uvs=False)
    _tag(bm, n, mat)


def _cyl(bm, a, b, r, seg=8, mat=0):
    a, b = Vector(a), Vector(b)
    d = b - a
    m = (Matrix.Translation((a + b) * 0.5) @
         d.to_track_quat("Z", "Y").to_matrix().to_4x4())
    n = len(bm.faces)
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=seg,
                          radius1=r, radius2=r, depth=d.length,
                          matrix=m, calc_uvs=False)
    _tag(bm, n, mat)


def _finish(ctx, coll, name, bm, mats, provenance="observed", emissive=False):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for m in mats:
        me.materials.append(m)
    obj = bpy.data.objects.new(name, me)
    obj["c3d_lod"] = "L2"
    obj["c3d_provenance"] = provenance
    if emissive:
        obj["c3d_emissive"] = True
    coll.objects.link(obj)
    return obj


# ---------------------------------------------------------------- structure
def _build_frame(bm, rng):
    # corner columns, chamfered arrises, full height
    for sx in (-1, 1):
        for sy in (-1, 1):
            _box(bm, (sx * CX, sy * CY, TOP * 0.5), (COL, COL, TOP),
                 mat=0, bevel=0.012)
    # ring beams on all 4 faces at every tier (clamped inside 0..TOP)
    for i in range(NTIER + 1):
        z = min(max(i * TIER, 0.03), TOP - 0.03)
        _box(bm, (0.0, -CY, z), (2 * CX + COL, 0.06, 0.06))
        _box(bm, (0.0, CY, z), (2 * CX + COL, 0.06, 0.06))
        _box(bm, (-CX, 0.0, z), (0.06, 2 * CY + COL, 0.06))
        _box(bm, (CX, 0.0, z), (0.06, 2 * CY + COL, 0.06))
    # concrete pedestals + anchor bolts
    for sx in (-1, 1):
        for sy in (-1, 1):
            px, py = sx * CX, sy * CY
            _box(bm, (px, py, 0.05), (0.22, 0.22, 0.10), mat=1, bevel=0.01)
            for bx in (-0.08, 0.08):
                for by in (-0.08, 0.08):
                    j = rng.uniform(-0.002, 0.002)
                    _cyl(bm, (px + bx + j, py + by, 0.095),
                         (px + bx + j, py + by, 0.13), 0.008, seg=6)


def _build_bracing(bm):
    faces = (  # (fixed axis, fixed coord, span axis half-length, normal sign)
        ("y", -CY, CX, -1), ("y", CY, CX, 1),
        ("x", -CX, CY, -1), ("x", CX, CY, 1),
    )
    for i in range(NTIER):
        z0, z1 = i * TIER + 0.05, (i + 1) * TIER - 0.05
        for axis, fixed, half, nrm in faces:
            off = 0.012 if i % 2 == 0 else -0.012

            def pt(t, z, o):
                return (t, fixed + nrm * o, z) if axis == "y" else \
                       (fixed + nrm * o, t, z)

            _cyl(bm, pt(-half + 0.05, z0, off), pt(half - 0.05, z1, off),
                 0.0225, seg=8)
            _cyl(bm, pt(half - 0.05, z0, -off), pt(-half + 0.05, z1, -off),
                 0.0225, seg=8)
            # center crossing gusset
            gc = pt(0.0, (z0 + z1) * 0.5, nrm * 0.0)
            size = (0.10, 0.01, 0.10) if axis == "y" else (0.01, 0.10, 0.10)
            _box(bm, gc, size)
    # node gusset plates + bolt studs at every corner / tier
    for i in range(NTIER + 1):
        z = min(max(i * TIER, 0.08), TOP - 0.08)
        for sx in (-1, 1):
            for sy in (-1, 1):
                _box(bm, (sx * CX, sy * (CY - 0.05), z), (0.10, 0.01, 0.10))
                _box(bm, (sx * (CX - 0.05), sy * CY, z), (0.01, 0.10, 0.10))
                for dz in (-0.03, 0.03):
                    _cyl(bm, (sx * CX, sy * (CY - 0.055), z + dz),
                         (sx * CX, sy * (CY - 0.068), z + dz), 0.009, seg=6)


def _build_rails(bm):
    for sx in (-1, 1):
        x = sx * RAIL_X
        _box(bm, (x, RAIL_Y, 8.3), (0.06, 0.10, 16.6), bevel=0.006)
        # physical rack teeth below z=6 (bump takes over above)
        z = 0.175
        while z < 6.0:
            _box(bm, (x, -0.965, z), (0.06, 0.012, 0.03))
            z += 0.35
        # tie brackets back to the front ring beams
        for i in range(NTIER + 1):
            zb = min(max(i * TIER, 0.05), 16.55)
            _box(bm, (x, -0.90, zb), (0.10, 0.06, 0.05))


def _build_access(bm):
    # --- service landings (rear bay, inside locked bbox) ---
    for z in LANDINGS:
        _box(bm, (0.0, 0.70, z - 0.015), (1.10, 0.50, 0.03), mat=0)  # grate
        _box(bm, (0.0, 0.455, z - 0.05), (1.10, 0.03, 0.06), mat=1)  # edge beam
        # guardrail posts: rear edge every 0.28 + side edges
        for k in range(5):
            x = -0.544 + k * 0.272
            _box(bm, (x, 0.944, z + 0.077), (0.012, 0.012, 0.154), mat=1)
        for sx in (-1, 1):
            for y in (0.47, 0.70):
                _box(bm, (sx * 0.544, y, z + 0.077),
                     (0.012, 0.012, 0.154), mat=1)
            _cyl(bm, (sx * 0.544, 0.45, z + 0.154),
                 (sx * 0.544, 0.944, z + 0.154), 0.010, seg=6, mat=1)
            _cyl(bm, (sx * 0.544, 0.45, z + 0.077),
                 (sx * 0.544, 0.944, z + 0.077), 0.008, seg=6, mat=1)
            _box(bm, (sx * 0.544, 0.70, z + 0.01), (0.02, 0.50, 0.02), mat=1)
        for zr, r in ((z + 0.154, 0.010), (z + 0.077, 0.008)):
            _cyl(bm, (-0.544, 0.944, zr), (0.544, 0.944, zr), r, seg=6, mat=1)
        _box(bm, (0.0, 0.944, z + 0.01), (1.10, 0.02, 0.02), mat=1)  # toe
        # cantilever knee braces from rear columns
        for sx in (-1, 1):
            _cyl(bm, (sx * CX, CY - 0.05, z - 0.55),
                 (sx * 0.45, 0.90, z - 0.04), 0.018, seg=6, mat=1)
    # --- zig-zag stairwell between landings (and apron -> first landing) ---
    spans = (0.0,) + LANDINGS
    riser = TIER / 32.0
    for s in range(len(spans) - 1):
        z0 = spans[s]
        for k in range(4):
            d = 1.0 if k % 2 == 0 else -1.0
            xs = -0.55 * d
            zf0 = z0 + k * 8 * riser
            for i in range(8):
                xt = xs + d * (i + 0.5) * 0.11
                zt = zf0 + (i + 1) * riser
                _box(bm, (xt, 0.72, zt - 0.01), (0.11, 0.28, 0.02), mat=0)
            xe = xs + d * 0.88
            zf1 = zf0 + 8 * riser
            for sy in (0.59, 0.85):
                _slant_box(bm, (xs, sy, zf0 - 0.03), (xe, sy, zf1 - 0.03),
                           0.02, 0.06, mat=1)                       # stringer
                _slant_box(bm, (xs, sy, zf0 + 0.154), (xe, sy, zf1 + 0.154),
                           0.015, 0.015, mat=1)                     # handrail
                for f in (0.05, 0.5, 0.95):
                    xp = xs + d * 0.88 * f
                    zp = zf0 + (zf1 - zf0) * f
                    _box(bm, (xp, sy, zp + 0.077),
                         (0.012, 0.012, 0.154), mat=1)
            if k < 3:  # switchback landing
                xc = xe + d * 0.14
                _box(bm, (xc, 0.72, zf1 - 0.01), (0.28, 0.28, 0.02), mat=0)
                _box(bm, (xc + d * 0.13, 0.72, zf1 + 0.077),
                     (0.012, 0.28, 0.154), mat=1)
    # --- cable tray on +X column, full height, clamp rings every tier ---
    tx = 0.627
    _box(bm, (tx - 0.017, CY, 8.35), (0.006, 0.05, 16.5), mat=1)
    _box(bm, (tx + 0.017, CY, 8.35), (0.006, 0.05, 16.5), mat=1)
    _box(bm, (tx, CY - 0.022, 8.35), (0.04, 0.006, 16.5), mat=1)
    for i in range(NTIER + 1):
        z = min(max(i * TIER, 0.06), TOP - 0.06)
        _box(bm, (tx, CY, z), (0.044, 0.075, 0.02), mat=1)


def _build_crown(bm):
    # tapering cap frame 16.4 -> 16.8
    for sx in (-1, 1):
        for sy in (-1, 1):
            _cyl(bm, (sx * CX, sy * CY, 16.4), (sx * 0.30, sy * 0.45, 16.77),
                 0.03, seg=8)
    _box(bm, (0.0, -0.45, 16.77), (0.66, 0.05, 0.05))
    _box(bm, (0.0, 0.45, 16.77), (0.66, 0.05, 0.05))
    _box(bm, (-0.30, 0.0, 16.77), (0.05, 0.95, 0.05))
    _box(bm, (0.30, 0.0, 16.77), (0.05, 0.95, 0.05))
    _box(bm, (0.0, 0.0, 16.775), (0.62, 0.06, 0.04))  # sheave support beam
    # sheave wheel r=0.18 at z=16.55, axle along X, grooved rim
    wc = Vector((0.0, -0.30, 16.55))
    for dx, r, dep in ((-0.028, 0.18, 0.016), (0.028, 0.18, 0.016),
                       (0.0, 0.155, 0.05)):
        _cyl(bm, wc + Vector((dx - dep / 2, 0, 0)),
             wc + Vector((dx + dep / 2, 0, 0)), r, seg=20, mat=1)
    _cyl(bm, wc + Vector((-0.05, 0, 0)), wc + Vector((0.05, 0, 0)),
         0.05, seg=12, mat=1)
    _cyl(bm, (-0.30, -0.30, 16.55), (0.30, -0.30, 16.55), 0.02, seg=8)
    for a in range(6):  # spokes (YZ plane — use oriented cylinders)
        t = a * math.pi / 3.0
        _cyl(bm, (0.0, -0.30, 16.55),
             (0.0, -0.30 + 0.15 * math.cos(t), 16.55 + 0.15 * math.sin(t)),
             0.012, seg=4, mat=1)
    # tether lug plates on front face at z=15.8 (zone attaches cables)
    for sx in (-1, 1):
        _box(bm, (sx * RAIL_X, -0.955, 15.8), (0.10, 0.02, 0.16), bevel=0.006)
        _cyl(bm, (sx * RAIL_X, -0.968, 15.8), (sx * RAIL_X, -0.945, 15.8),
             0.022, seg=10, mat=1)
    # red aviation beacon dome (intentional light, zone keys blink)
    _cyl(bm, (0.0, 0.0, 16.73), (0.0, 0.0, 16.755), 0.04, seg=10)
    n = len(bm.faces)
    bmesh.ops.create_uvsphere(bm, u_segments=12, v_segments=8, radius=0.035,
                              matrix=Matrix.Translation((0.0, 0.0, 16.765)),
                              calc_uvs=False)
    _tag(bm, n, 2)


# ---------------------------------------------------------------- entry
def build_lattice_guide_tower(ctx, variant=0) -> bpy.types.Collection:
    """Build one lattice guide tower at origin (base z=0, rails facing -Y)."""
    rng = ctx.rng(4102 + int(variant))
    w = float(int(variant) % 7)
    m_steel = _mat_steel(w)
    m_mach = _mat_machined(w)
    m_grate = _mat_grate(w)
    m_conc = _mat_concrete(w)
    m_beacon = _mat_beacon()

    coll = bpy.data.collections.new("LatticeGuideTower")

    bm = bmesh.new()
    _build_frame(bm, rng)
    _finish(ctx, coll, "LGT_Frame", bm, [m_steel, m_conc])

    bm = bmesh.new()
    _build_bracing(bm)
    _finish(ctx, coll, "LGT_Bracing", bm, [m_steel])

    bm = bmesh.new()
    _build_rails(bm)
    _finish(ctx, coll, "LGT_GuideRails", bm, [m_mach])

    bm = bmesh.new()
    _build_access(bm)
    _finish(ctx, coll, "LGT_Access", bm, [m_grate, m_steel],
            provenance="inferred")  # rear stairwell not directly observed

    bm = bmesh.new()
    _build_crown(bm)
    _finish(ctx, coll, "LGT_Crown", bm, [m_steel, m_mach, m_beacon],
            emissive=True)

    return coll
