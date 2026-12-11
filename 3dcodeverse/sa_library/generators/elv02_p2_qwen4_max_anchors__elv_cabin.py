"""ELV-02 hero orbital elevator cabin (L2, observed).

Built at origin, base z=0, front facade faces -Y, length along X.
Bounding box: X -3.16..3.16, Y -1.09..1.09, Z 0.00..2.68.
Merged into 6 static parent meshes: hull / skirt / bells / roof / glass / stencils.
No animation inside the asset (beacon blink is keyed by the zone).
"""

import math

import bpy
import bmesh
from mathutils import Vector, Matrix

# ---------------------------------------------------------------- materials

MAT_SPECS = [
    # name,               base color,            rough, metal, extra
    ("elv_cabin_hull",    (0.68, 0.69, 0.70),    0.45, 0.15, "hull"),
    ("elv_cabin_skirt",   (0.10, 0.10, 0.11),    0.55, 0.35, None),
    ("elv_cabin_bell",    (0.25, 0.24, 0.23),    0.35, 0.90, None),
    ("elv_cabin_nozzle",  (0.04, 0.035, 0.03),   0.60, 0.40, None),
    ("elv_cabin_throat",  (0.05, 0.08, 0.09),    0.40, 0.00, ("emit", (0.6, 0.85, 1.0), 0.6)),
    ("elv_cabin_frame",   (0.08, 0.08, 0.085),   0.50, 0.30, None),
    ("elv_cabin_glass",   (0.75, 0.85, 0.82),    0.08, 0.00, ("glass",)),
    ("elv_cabin_interior",(0.05, 0.05, 0.06),    0.70, 0.00, None),
    ("elv_cabin_warm",    (0.12, 0.10, 0.07),    0.50, 0.00, ("emit", (1.0, 0.8, 0.5), 0.8)),
    ("elv_cabin_navy",    (0.05, 0.06, 0.09),    0.60, 0.00, None),
    ("elv_cabin_white",   (0.85, 0.85, 0.85),    0.55, 0.00, None),
    ("elv_cabin_roof",    (0.42, 0.43, 0.45),    0.60, 0.20, None),
    ("elv_cabin_hazard",  (0.75, 0.55, 0.08),    0.50, 0.10, None),
    ("elv_cabin_beacon",  (0.10, 0.02, 0.02),    0.30, 0.00, ("emit", (1.0, 0.05, 0.03), 18.0)),
]
M_HULL, M_SKIRT, M_BELL, M_NOZZLE, M_THROAT, M_FRAME, M_GLASS, M_INT, \
    M_WARM, M_NAVY, M_WHITE, M_ROOF, M_HAZARD, M_BEACON = range(14)


def _set(bsdf, name, value):
    if name in bsdf.inputs:
        bsdf.inputs[name].default_value = value


def _build_materials():
    mats = []
    for name, col, rough, metal, extra in MAT_SPECS:
        m = bpy.data.materials.new(name)
        nt = m.node_tree
        bsdf = next((n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'), None)
        if bsdf is None:
            bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
            out = next((n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL'), None)
            if out is None:
                out = nt.nodes.new("ShaderNodeOutputMaterial")
            nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
        _set(bsdf, "Base Color", (*col, 1.0))
        _set(bsdf, "Roughness", rough)
        _set(bsdf, "Metallic", metal)
        if extra:
            if extra[0] == "emit":
                _set(bsdf, "Emission Color", (*extra[1], 1.0))
                _set(bsdf, "Emission Strength", extra[2])
            elif extra[0] == "glass":
                _set(bsdf, "Transmission Weight", 0.85)
                _set(bsdf, "IOR", 1.45)
            elif extra == "hull":
                _hull_nodes(nt, bsdf, col)
        mats.append(m)
    return mats


def _hull_nodes(nt, bsdf, col):
    """Procedural panel seams (brick bump) + rivet dots + bottom grime."""
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])
    brick = nt.nodes.new("ShaderNodeTexBrick")
    brick.offset = 0.0
    _set(brick, "Scale", 1.0)
    _set(brick, "Brick Width", 0.52)
    _set(brick, "Row Height", 0.42)
    _set(brick, "Mortar Size", 0.006)
    _set(brick, "Mortar Smooth", 0.1)
    nt.links.new(tc.outputs["Object"], brick.inputs["Vector"])
    bump1 = nt.nodes.new("ShaderNodeBump")
    bump1.invert = True
    _set(bump1, "Strength", 0.5)
    _set(bump1, "Distance", 0.004)
    nt.links.new(brick.outputs["Fac"], bump1.inputs["Height"])
    # rivet dots along seams: voronoi cells ~0.09, masked by mortar lines
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    _set(vor, "Scale", 11.0)
    nt.links.new(tc.outputs["Object"], vor.inputs["Vector"])
    dot = nt.nodes.new("ShaderNodeMath")
    dot.operation = 'LESS_THAN'
    dot.inputs[1].default_value = 0.16
    nt.links.new(vor.outputs["Distance"], dot.inputs[0])
    rivet = nt.nodes.new("ShaderNodeMath")
    rivet.operation = 'MULTIPLY'
    nt.links.new(dot.outputs[0], rivet.inputs[0])
    nt.links.new(brick.outputs["Fac"], rivet.inputs[1])
    bump2 = nt.nodes.new("ShaderNodeBump")
    _set(bump2, "Strength", 0.4)
    _set(bump2, "Distance", 0.003)
    nt.links.new(rivet.outputs[0], bump2.inputs["Height"])
    nt.links.new(bump1.outputs["Normal"], bump2.inputs["Normal"])
    nt.links.new(bump2.outputs["Normal"], bsdf.inputs["Normal"])
    # grime toward bottom 0.3 of hull, noise-masked multiply ~0.75
    noise = nt.nodes.new("ShaderNodeTexNoise")
    _set(noise, "Scale", 4.0)
    _set(noise, "Detail", 3.0)
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
    grad = nt.nodes.new("ShaderNodeMapRange")
    _set(grad, "From Min", 0.62)
    _set(grad, "From Max", 1.15)
    _set(grad, "To Min", 0.8)
    _set(grad, "To Max", 0.0)
    nt.links.new(sep.outputs["Z"], grad.inputs["Value"])
    gfac = nt.nodes.new("ShaderNodeMath")
    gfac.operation = 'MULTIPLY'
    nt.links.new(noise.outputs["Fac"], gfac.inputs[0])
    nt.links.new(grad.outputs["Result"], gfac.inputs[1])
    # Blender 5.x-safe RGBA mix (legacy ShaderNodeMixRGB is gone)
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = 'RGBA'
    mix.blend_type = 'MIX'
    mix.inputs[6].default_value = (*col, 1.0)          # A (Color)
    mix.inputs[7].default_value = (col[0] * 0.75, col[1] * 0.75, col[2] * 0.75, 1.0)  # B
    nt.links.new(gfac.outputs[0], mix.inputs[0])       # Factor (Float)
    nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])  # Result (Color)


# ---------------------------------------------------------------- bmesh helpers

def _merge(dst, src, mi):
    src.verts.ensure_lookup_table()
    src.verts.index_update()
    vmap = [dst.verts.new(v.co) for v in src.verts]
    for f in src.faces:
        try:
            nf = dst.faces.new([vmap[v.index] for v in f.verts])
            nf.material_index = mi
            nf.smooth = f.smooth
        except ValueError:
            pass
    src.free()


def _box(bm, cx, cy, cz, sx, sy, sz, mi, bevel=0.0):
    b = bmesh.new()
    bmesh.ops.create_cube(b, size=1.0)
    bmesh.ops.scale(b, vec=(sx, sy, sz), verts=list(b.verts))
    if bevel > 0.0:
        bmesh.ops.bevel(b, geom=list(b.edges), offset=bevel, segments=1,
                        affect='EDGES', profile=0.7)
    bmesh.ops.translate(b, vec=(cx, cy, cz), verts=list(b.verts))
    _merge(bm, b, mi)


def _cyl(bm, p0, p1, r0, r1, segs, mi, caps=True, smooth=True):
    p0, p1 = Vector(p0), Vector(p1)
    axis = p1 - p0
    h = axis.length
    if h < 1e-6:
        return
    b = bmesh.new()
    bmesh.ops.create_cone(b, cap_ends=caps, cap_tris=False, segments=segs,
                          radius1=r0, radius2=r1, depth=h)
    rot = Vector((0, 0, 1)).rotation_difference(axis.normalized())
    mat = Matrix.Translation((p0 + p1) * 0.5) @ rot.to_matrix().to_4x4()
    bmesh.ops.transform(b, matrix=mat, verts=list(b.verts))
    if smooth:
        for f in b.faces:
            f.smooth = len(f.verts) == 4
    _merge(bm, b, mi)


def _sphere(bm, center, r, mi, u=12, v=8):
    b = bmesh.new()
    bmesh.ops.create_uvsphere(b, u_segments=u, v_segments=v, radius=r)
    bmesh.ops.translate(b, vec=center, verts=list(b.verts))
    for f in b.faces:
        f.smooth = True
    _merge(bm, b, mi)


def _poly_prism(bm, poly_xz, y0, y1, mi):
    """Extrude a convex XZ polygon along Y (used for stencil letter strokes)."""
    b = bmesh.new()
    front = [b.verts.new((x, y0, z)) for x, z in poly_xz]
    back = [b.verts.new((x, y1, z)) for x, z in poly_xz]
    b.faces.new(list(reversed(front)))
    b.faces.new(back)
    n = len(front)
    for i in range(n):
        j = (i + 1) % n
        b.faces.new((front[i], front[j], back[j], back[i]))
    _merge(bm, b, mi)


# stencil glyphs: unit-height rects (x0, z0, x1, z1) or convex quads
_GLYPHS = {
    "E": (0.55, [(0, 0, .14, 1), (0, .86, .55, 1), (0, .43, .48, .57), (0, 0, .55, .14)]),
    "L": (0.55, [(0, 0, .14, 1), (0, 0, .55, .14)]),
    "V": (0.62, [[(0, 1), (.15, 1), (.36, 0), (.21, 0)],
                 [(.47, 1), (.62, 1), (.41, 0), (.26, 0)]]),
    "0": (0.55, [(0, 0, .13, 1), (.42, 0, .55, 1), (0, .87, .55, 1), (0, 0, .55, .13)]),
    "2": (0.55, [(0, .87, .55, 1), (.42, .5, .55, .87), (0, .43, .55, .57),
                 (0, .13, .13, .43), (0, 0, .55, .13)]),
}


def _stencil(bm, text, cx, zc, h, y_face, mi):
    """Flat letter prisms offset 0.0005..0.0045 off the -Y facing surface."""
    gap = 0.14 * h
    total = sum(_GLYPHS[c][0] * h for c in text) + gap * (len(text) - 1)
    x = cx - total * 0.5
    y0, y1 = y_face - 0.0045, y_face - 0.0005
    for ch in text:
        w, strokes = _GLYPHS[ch]
        for s in strokes:
            if len(s) == 4 and all(isinstance(v, (int, float)) for v in s):
                x0, z0, x1, z1 = s
                pts = [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]
            else:
                pts = s
            poly = [(x + px * h, zc - h * 0.5 + pz * h) for px, pz in pts]
            _poly_prism(bm, poly, y0, y1, mi)
        x += w * h + gap


# ---------------------------------------------------------------- sub-assemblies

def _bell(bm, cx, cy):
    """Lathe booster bell: throat r=0.10 @ z=0.35, exit r=0.22 @ z=0."""
    segs, levels = 24, 9

    def r_out(z):
        return 0.10 + 0.12 * ((0.35 - z) / 0.35) ** 1.7

    b = bmesh.new()
    outer, inner = [], []
    for k in range(levels):
        z = 0.35 * k / (levels - 1)
        ro = r_out(z)
        ri = max(ro - 0.015, 0.05)
        ring_o, ring_i = [], []
        for j in range(segs):
            a = 2.0 * math.pi * j / segs
            ca, sa = math.cos(a), math.sin(a)
            ring_o.append(b.verts.new((cx + ro * ca, cy + ro * sa, z)))
            ring_i.append(b.verts.new((cx + ri * ca, cy + ri * sa, z)))
        outer.append(ring_o)
        inner.append(ring_i)

    def band(rings, mi, smooth=True):
        for k in range(len(rings) - 1):
            for j in range(segs):
                j2 = (j + 1) % segs
                f = b.faces.new((rings[k][j], rings[k][j2],
                                 rings[k + 1][j2], rings[k + 1][j]))
                f.material_index = mi
                f.smooth = smooth

    band(outer, M_BELL)
    band(inner, M_NOZZLE)
    band([outer[0], inner[0]], M_BELL, False)          # exit rim
    band([outer[-1], inner[-1]], M_BELL, False)        # throat rim
    ctr = b.verts.new((cx, cy, 0.35))                  # throat cap
    for j in range(segs):
        f = b.faces.new((inner[-1][j], inner[-1][(j + 1) % segs], ctr))
        f.material_index = M_NOZZLE
    # faint cyan glow ring just inside the throat
    glow = []
    for z in (0.315, 0.345):
        rr = max(r_out(z) - 0.015, 0.05) - 0.003
        glow.append([b.verts.new((cx + rr * math.cos(2 * math.pi * j / segs),
                                  cy + rr * math.sin(2 * math.pi * j / segs), z))
                     for j in range(segs)])
    band(glow, M_THROAT)
    _merge(bm, b, M_BELL)
    # 12 regen-pipe ridges hugging the bell profile
    for j in range(12):
        a = 2.0 * math.pi * j / 12.0
        ca, sa = math.cos(a), math.sin(a)
        r_lo, r_hi = r_out(0.02) + 0.010, r_out(0.33) + 0.010
        _cyl(bm, (cx + r_lo * ca, cy + r_lo * sa, 0.02),
             (cx + r_hi * ca, cy + r_hi * sa, 0.33), 0.008, 0.008, 6, M_BELL)


def _window_band(hull, glass, sign, centers, rng):
    """Recessed observation windows on a long facade (sign=-1 front, +1 rear)."""
    yf = sign * 1.09
    xs = [-3.16]
    for c in centers:
        xs += [c - 0.17, c + 0.17]
    xs += [3.16]
    for a, b in zip(xs[0::2], xs[1::2]):               # facade fillers between windows
        if b - a > 0.005:
            _box(hull, (a + b) / 2, sign * 1.065, 1.70, b - a, 0.05, 0.23, M_HULL)
    for c in centers:
        _box(hull, c, sign * 1.0625, 1.835, 0.40, 0.055, 0.03, M_FRAME)
        _box(hull, c, sign * 1.0625, 1.565, 0.40, 0.055, 0.03, M_FRAME)
        _box(hull, c - 0.185, sign * 1.0625, 1.70, 0.03, 0.055, 0.30, M_FRAME)
        _box(hull, c + 0.185, sign * 1.0625, 1.70, 0.03, 0.055, 0.30, M_FRAME)
        _box(glass, c, sign * 1.046, 1.70, 0.34, 0.008, 0.24, M_GLASS)
        # interior seat silhouettes ~0.06 behind glass
        jitter = (rng.random() - 0.5) * 0.02
        _box(hull, c + jitter, sign * 0.98, 1.63, 0.30, 0.09, 0.10, M_INT)
        _box(hull, c + jitter, sign * 0.945, 1.70, 0.30, 0.03, 0.14, M_INT)
    # dark bulkhead backdrop + dim warm inhabited strips
    _box(hull, 0, sign * 0.88, 1.70, 6.0, 0.04, 0.23, M_INT)
    _box(hull, 0, sign * 0.845, 1.79, 5.8, 0.02, 0.025, M_WARM)
    if sign < 0:
        _box(hull, 0, sign * 0.845, 1.595, 5.8, 0.02, 0.025, M_WARM)


def _end_doors(hull, glass, sx):
    """Door recess at x = sx*3.16, sill z=0.89, recessed 0.08, double sliders."""
    _box(hull, sx * 3.12, 0, 0.755, 0.08, 2.18, 0.27, M_HULL)
    _box(hull, sx * 3.12, 0, 1.97, 0.08, 2.18, 0.66, M_HULL)
    _box(hull, sx * 3.12, 0.67, 1.265, 0.08, 0.84, 0.75, M_HULL)
    _box(hull, sx * 3.12, -0.67, 1.265, 0.08, 0.84, 0.75, M_HULL)
    _box(hull, sx * 3.12, 0, 1.6325, 0.08, 0.50, 0.015, M_FRAME)
    _box(hull, sx * 3.12, 0, 0.8975, 0.08, 0.50, 0.015, M_FRAME)
    _box(hull, sx * 3.12, 0.2425, 1.265, 0.08, 0.015, 0.75, M_FRAME)
    _box(hull, sx * 3.12, -0.2425, 1.265, 0.08, 0.015, 0.75, M_FRAME)
    _box(hull, sx * 3.09, -0.1275, 1.265, 0.018, 0.235, 0.72, M_ROOF)
    _box(hull, sx * 3.09, 0.1275, 1.265, 0.018, 0.235, 0.72, M_ROOF)
    _cyl(hull, (sx * 3.099, 0.1275, 1.42), (sx * 3.108, 0.1275, 1.42),
         0.07, 0.07, 16, M_FRAME)
    _cyl(glass, (sx * 3.104, 0.1275, 1.42), (sx * 3.110, 0.1275, 1.42),
         0.055, 0.055, 16, M_GLASS)


# ---------------------------------------------------------------- main build

def build_elv_cabin(ctx, variant=0) -> bpy.types.Collection:
    rng = ctx.rng(101 + int(variant))
    mats = _build_materials()
    buckets = {n: bmesh.new() for n in
               ("hull", "skirt", "bells", "roof", "glass", "stencils")}
    hull, skirt, bells, roof, glass, stenc = (buckets[n] for n in
        ("hull", "skirt", "bells", "roof", "glass", "stencils"))

    # 1 — booster bells: 2 rows of 3
    for bx in (-2.1, 0.0, 2.1):
        for by in (-0.45, 0.45):
            _bell(bells, bx, by)

    # 2 — chamfered skirt deck + seams + hold-down lugs
    _box(skirt, 0, 0, 0.485, 6.0, 1.9, 0.27, M_SKIRT, bevel=0.05)
    for i in range(10):
        x = -2.7 + 0.6 * i
        for sy in (-1, 1):
            _box(skirt, x, sy * 0.952, 0.485, 0.012, 0.006, 0.23, M_FRAME)
    for lx in (-2.6, 2.6):
        for ly in (-0.8, 0.8):
            _box(skirt, lx, ly, 0.45, 0.20, 0.14, 0.20, M_SKIRT, bevel=0.02)
            _cyl(skirt, (lx, ly, 0.55), (lx, ly, 0.60), 0.03, 0.03, 10, M_BELL)
    _stencil(stenc, "02", 2.3, 0.485, 0.16, -0.95, M_WHITE)

    # 3 — main hull: lower / window band / upper, real recesses
    _box(hull, 0, 0, 1.085, 6.16, 2.18, 0.93, M_HULL, bevel=0.02)
    _box(hull, 0, 0, 2.075, 6.16, 2.18, 0.45, M_HULL, bevel=0.02)
    _box(hull, 0, 0, 1.5675, 6.32, 2.18, 0.035, M_HULL)
    _box(hull, 0, 0, 1.8325, 6.32, 2.18, 0.035, M_HULL)
    _window_band(hull, glass, -1, [-2.64 + 0.48 * i for i in range(12)], rng)
    _window_band(hull, glass, +1, [-2.31 + 0.66 * i for i in range(8)], rng)
    for sx in (-1, 1):
        _end_doors(hull, glass, sx)
    # armor pilasters + bolt bands (attached ribs, front & rear)
    for sy in (-1, 1):
        for x in (-2.9, -1.45, 0.0, 1.45, 2.9):
            _box(hull, x, sy * 1.095, 1.085, 0.07, 0.014, 0.90, M_HULL)
            _box(hull, x, sy * 1.095, 2.075, 0.07, 0.014, 0.42, M_HULL)
        _box(hull, 0, sy * 1.093, 0.665, 6.16, 0.010, 0.035, M_SKIRT)
        _box(hull, 0, sy * 1.093, 2.26, 6.16, 0.010, 0.035, M_SKIRT)
    # stencils (flat prisms, <=0.0045 off hull surface)
    _stencil(stenc, "ELV", -1.9, 2.02, 0.22, -1.09, M_NAVY)
    _stencil(stenc, "02", 2.3, 2.02, 0.22, -1.09, M_NAVY)
    _stencil(stenc, "ELV", -0.9, 1.15, 0.12, -1.09, M_NAVY)
    _stencil(stenc, "ELV", 0.9, 1.15, 0.12, -1.09, M_NAVY)

    # 4 — roof deck, walkways, clamp jaws, radiators, hatches
    _box(roof, 0, 0, 2.40, 6.20, 2.10, 0.20, M_ROOF, bevel=0.03)
    for sy in (-0.75, 0.75):
        _box(roof, 0, sy, 2.506, 5.8, 0.18, 0.012, M_FRAME)
    for sx in (-1, 1):
        _box(roof, sx * 2.4, 0, 2.52, 0.30, 0.50, 0.28, M_SKIRT, bevel=0.02)
        _box(roof, sx * 2.4, 0, 2.665, 0.32, 0.52, 0.015, M_HAZARD)
        for ty in (-0.15, 0.0, 0.15):
            _box(roof, sx * 2.22, ty, 2.50, 0.06, 0.10, 0.20, M_HAZARD)
    for i in range(16):
        _box(roof, -1.5 + 0.2 * i, 0, 2.565, 0.024, 0.90, 0.13, M_BELL)
    for hx in (-0.9, 0.9):
        _cyl(roof, (hx, -0.55, 2.50), (hx, -0.55, 2.525), 0.14, 0.14, 20, M_SKIRT)
        _box(roof, hx, -0.55, 2.535, 0.10, 0.02, 0.02, M_FRAME)

    # 5 — roof gear: masts, whips, red beacon dome (blink keyed by zone)
    for mx, mh in ((-1.2, 0.18), (0.4, 0.14), (1.8, 0.10)):
        _cyl(roof, (mx, 0.3, 2.50), (mx, 0.3, 2.50 + mh), 0.012, 0.008, 8, M_FRAME)
    for wx, wh in ((-0.5, 0.12), (1.1, 0.10)):
        _cyl(roof, (wx, 0.55, 2.50), (wx, 0.55, 2.50 + wh), 0.004, 0.002, 6, M_FRAME)
    _cyl(roof, (0, 0, 2.50), (0, 0, 2.625), 0.02, 0.016, 10, M_FRAME)
    _sphere(roof, (0, 0, 2.65), 0.03, M_BEACON)

    # ---- finalize: recalc normals, emit <=6 tagged parent meshes
    col = bpy.data.collections.new("elv_cabin")
    emissive_parts = {"hull", "bells", "roof"}
    for name, bm in buckets.items():
        bm.verts.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        me = bpy.data.meshes.new("elv_cabin_" + name)
        bm.to_mesh(me)
        bm.free()
        for m in mats:
            me.materials.append(m)
        obj = bpy.data.objects.new("elv_cabin_" + name, me)
        obj["c3d_lod"] = "L2"
        obj["c3d_provenance"] = "observed"
        if name in emissive_parts:
            obj["c3d_emissive"] = True
        col.objects.link(obj)
    if getattr(ctx, "collection", None) is not None:
        ctx.collection.children.link(col)
    return col
