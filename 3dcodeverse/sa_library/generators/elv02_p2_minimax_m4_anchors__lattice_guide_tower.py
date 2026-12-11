"""src/assets/lattice_guide_tower.py — ELV-02 twin steel lattice guide tower.

Local frame = gantry frame: +X = +u (cabin-facing guide-rail face), +Y = +v, base z = 0,
top z = 16.8 (14 tiers x 1.2). Footprint 1.30 (X) x 1.94 (Y). Scale 0.14 units / m.
All geometry is procedural bmesh; nothing animates except the beacon emission.

variant = 0 : beacon phase 0.0 s (left tower)
variant = 1 : beacon phase +0.5 s (right tower); geometry identical so the zone can mirror it.
"""
import math
import bpy
import bmesh
from mathutils import Vector

TIERS = 14
TIER_H = 1.2
TOP_Z = TIER_H * TIERS          # 16.8
COL_X, COL_Y = 0.60, 0.92
LANDINGS = (2.4, 4.8, 7.2, 9.6, 12.0, 14.4)
RAIL_R = 0.010
BRACE_R = 0.035
CABLE_R = 0.018
OPEN_X, OPEN_Y = 0.19, 0.44     # stairwell opening in the service decks


# --------------------------------------------------------------------------- #
# context helpers
# --------------------------------------------------------------------------- #
def _frame(ctx, t):
    try:
        return int(ctx.frame(t))
    except Exception:
        return int(round(t * 24.0))


def _fcurves(id_block):
    """Version-safe fcurve access (Blender 5.2 slotted actions; never Action.fcurves)."""
    out = []
    ad = getattr(id_block, "animation_data", None)
    act = getattr(ad, "action", None) if ad else None
    if act is None:
        return out
    try:
        for layer in act.layers:
            for strip in layer.strips:
                for bag in strip.channelbags:
                    out.extend(bag.fcurves)
    except Exception:
        pass
    return out


def _set_interp(id_block, mode):
    for fc in _fcurves(id_block):
        for kp in fc.keyframe_points:
            kp.interpolation = mode
        fc.update()


# --------------------------------------------------------------------------- #
# shader helpers
# --------------------------------------------------------------------------- #
class _NT:
    def __init__(self, tree):
        self.t, self.nodes, self.links = tree, tree.nodes, tree.links

    def node(self, typ, **props):
        n = self.nodes.new(typ)
        for k, v in props.items():
            setattr(n, k, v)
        return n

    def set(self, sock, v):
        if v is None:
            return
        if isinstance(v, bpy.types.NodeSocket):
            self.links.new(v, sock)
        else:
            sock.default_value = v

    def sock(self, node, ident):
        for s in list(node.inputs) + list(node.outputs):
            if s.identifier == ident:
                return s
        return node.inputs[ident]

    def math(self, op, a, b=None, c=None):
        n = self.node('ShaderNodeMath', operation=op)
        self.set(n.inputs[0], a)
        self.set(n.inputs[1], b)
        self.set(n.inputs[2], c)
        return n.outputs[0]

    def mix(self, fac, a, b):
        n = self.node('ShaderNodeMix', data_type='RGBA')
        self.set(self.sock(n, 'Factor_Float'), fac)
        self.set(self.sock(n, 'A_Color'), a)
        self.set(self.sock(n, 'B_Color'), b)
        return self.sock(n, 'Result_Color')

    def maprange(self, v, a, b, c=0.0, d=1.0, smooth=False):
        n = self.node('ShaderNodeMapRange')
        if smooth:
            n.interpolation_type = 'SMOOTHSTEP'
        for name, val in (('Value', v), ('From Min', a), ('From Max', b), ('To Min', c), ('To Max', d)):
            self.set(n.inputs[name], val)
        return n.outputs['Result']

    def noise(self, vec, scale, detail=4.0, rough=0.55):
        n = self.node('ShaderNodeTexNoise')
        self.set(n.inputs['Vector'], vec)
        n.inputs['Scale'].default_value = scale
        n.inputs['Detail'].default_value = detail
        n.inputs['Roughness'].default_value = rough
        return n.outputs[0]

    def bump(self, height, strength, distance=0.02):
        n = self.node('ShaderNodeBump')
        self.set(n.inputs['Height'], height)
        n.inputs['Strength'].default_value = strength
        n.inputs['Distance'].default_value = distance
        return n.outputs['Normal']

    def surf(self, bsdf):
        out = self.node('ShaderNodeOutputMaterial')
        self.links.new(bsdf.outputs[0], out.inputs['Surface'])
        return bsdf


def _new_mat(name):
    """Materials always carry a node tree in Blender 5.2 — never touch use_nodes."""
    m = bpy.data.materials.new(name)
    nt = _NT(m.node_tree)
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    return m, nt


def _rgba(r, g, b):
    return (r, g, b, 1.0)


def _steel(name, rgb, metallic, rough, grime=0.55, warm=0.35):
    """Galvanised / dark steel with an object-Z rust + grime gradient and noise breakup."""
    m, nt = _new_mat(name)
    P = nt.node('ShaderNodeTexCoord').outputs['Object']
    sep = nt.node('ShaderNodeSeparateXYZ')
    nt.links.new(P, sep.inputs[0])
    n_big = nt.noise(P, 1.3, 5.0)
    n_mid = nt.noise(P, 7.0, 5.0)
    n_fine = nt.noise(P, 38.0, 3.0, 0.65)
    low = nt.maprange(sep.outputs[2], 0.0, TOP_Z, 1.0, 0.0)          # 1 at base -> 0 at top
    streak = nt.math('MULTIPLY', low, nt.maprange(n_mid, 0.30, 0.72, 0.35, 1.0))
    streak = nt.math('MULTIPLY', streak, nt.math('MULTIPLY_ADD', n_big, 0.5, 0.75))
    hi = tuple(min(c * 1.12, 0.9) for c in rgb)
    col = nt.mix(nt.maprange(n_mid, 0.35, 0.68),
                 _rgba(rgb[0] * 0.80, rgb[1] * 0.80, rgb[2] * 0.82), _rgba(*hi))
    col = nt.mix(nt.math('MULTIPLY', streak, warm), col, _rgba(0.19, 0.11, 0.065))
    col = nt.mix(nt.math('MULTIPLY', streak, grime * 0.6), col, _rgba(0.045, 0.045, 0.048))
    rough_v = nt.math('ADD', nt.math('MULTIPLY_ADD', n_mid, 0.16, rough - 0.08),
                      nt.math('MULTIPLY', streak, 0.22))
    metal_v = nt.math('SUBTRACT', metallic, nt.math('MULTIPLY', streak, metallic * 0.55))
    height = nt.math('ADD', nt.math('MULTIPLY', n_fine, 0.6), nt.math('MULTIPLY', n_mid, 0.4))
    bsdf = nt.node('ShaderNodeBsdfPrincipled')
    nt.set(bsdf.inputs['Base Color'], col)
    nt.set(bsdf.inputs['Roughness'], rough_v)
    nt.set(bsdf.inputs['Metallic'], metal_v)
    nt.set(bsdf.inputs['Normal'], nt.bump(height, 0.16, 0.006))
    nt.surf(bsdf)
    return m


def _mat_grate():
    """Open-bar grating: bearing bars every 0.03 along Y, cross rods every 0.10 along X."""
    m, nt = _new_mat("M_Grate")
    P = nt.node('ShaderNodeTexCoord').outputs['Object']
    sep = nt.node('ShaderNodeSeparateXYZ')
    nt.links.new(P, sep.inputs[0])

    def bar(coord, pitch, half):
        a = nt.math('DIVIDE', coord, pitch)
        b = nt.math('FRACT', nt.math('ADD', a, 0.5))
        return nt.math('LESS_THAN', nt.math('ABSOLUTE', nt.math('SUBTRACT', b, 0.5)), half / pitch)

    grid = nt.math('MAXIMUM', bar(sep.outputs[1], 0.030, 0.007), bar(sep.outputs[0], 0.100, 0.010))
    n = nt.noise(P, 9.0, 4.0)
    col = nt.mix(grid, _rgba(0.030, 0.032, 0.034), _rgba(0.19, 0.20, 0.21))
    col = nt.mix(nt.math('MULTIPLY', nt.maprange(n, 0.35, 0.7), 0.35), col, _rgba(0.10, 0.085, 0.07))
    bsdf = nt.node('ShaderNodeBsdfPrincipled')
    nt.set(bsdf.inputs['Base Color'], col)
    nt.set(bsdf.inputs['Roughness'], nt.math('MULTIPLY_ADD', n, 0.2, 0.48))
    bsdf.inputs['Metallic'].default_value = 0.6
    nt.set(bsdf.inputs['Normal'], nt.bump(grid, 0.65, 0.01))
    nt.surf(bsdf)
    return m


def _mat_plinth():
    m, nt = _new_mat("M_Plinth")
    P = nt.node('ShaderNodeTexCoord').outputs['Object']
    n1 = nt.noise(P, 3.0, 5.0)
    n2 = nt.noise(P, 22.0, 4.0, 0.7)
    col = nt.mix(nt.maprange(n1, 0.3, 0.7), _rgba(0.38, 0.38, 0.37), _rgba(0.47, 0.47, 0.46))
    col = nt.mix(nt.math('MULTIPLY', nt.maprange(n1, 0.5, 0.8), 0.45), col, _rgba(0.24, 0.22, 0.20))
    bsdf = nt.node('ShaderNodeBsdfPrincipled')
    nt.set(bsdf.inputs['Base Color'], col)
    nt.set(bsdf.inputs['Roughness'], nt.math('MULTIPLY_ADD', n2, 0.10, 0.80))
    bsdf.inputs['Metallic'].default_value = 0.0
    nt.set(bsdf.inputs['Normal'], nt.bump(n2, 0.35, 0.01))
    nt.surf(bsdf)
    return m


def _mat_hazard():
    m, nt = _new_mat("M_HazardYellow")
    P = nt.node('ShaderNodeTexCoord').outputs['Object']
    sep = nt.node('ShaderNodeSeparateXYZ')
    nt.links.new(P, sep.inputs[0])
    s = nt.math('DIVIDE', nt.math('ADD', sep.outputs[0],
                                  nt.math('ADD', sep.outputs[1], sep.outputs[2])), 0.07)
    stripe = nt.math('LESS_THAN', nt.math('FRACT', s), 0.42)
    wear = nt.maprange(nt.noise(P, 14.0, 4.0), 0.34, 0.62)
    col = nt.mix(stripe, _rgba(0.05, 0.05, 0.055), _rgba(0.85, 0.65, 0.05))
    col = nt.mix(nt.math('MULTIPLY', wear, 0.45), col, _rgba(0.20, 0.19, 0.17))
    bsdf = nt.node('ShaderNodeBsdfPrincipled')
    nt.set(bsdf.inputs['Base Color'], col)
    nt.set(bsdf.inputs['Roughness'], nt.math('MULTIPLY_ADD', wear, 0.18, 0.46))
    bsdf.inputs['Metallic'].default_value = 0.0
    nt.surf(bsdf)
    return m


def _mat_beacon(ctx, phase=0.0, name="M_BeaconRed"):
    """Red aviation beacon lens: emission (1.0, 0.06, 0.03) x 18, blink 1.0 s / on 0.35 s."""
    m, nt = _new_mat(name)
    em = nt.node('ShaderNodeEmission')
    em.name = "BeaconEmission"
    em.inputs['Color'].default_value = _rgba(1.0, 0.06, 0.03)
    em.inputs['Strength'].default_value = 18.0
    out = nt.node('ShaderNodeOutputMaterial')
    nt.links.new(em.outputs[0], out.inputs['Surface'])
    sock = em.inputs['Strength']
    keys = [(0.0, 0.0)] if phase > 0.0 else []
    t = phase - 1.0
    while t <= 8.6:
        keys.extend(((t, 18.0), (t + 0.35, 0.0)))
        t += 1.0
    for tt, val in keys:
        if tt >= -1e-6:
            sock.default_value = val
            sock.keyframe_insert("default_value", frame=_frame(ctx, tt))
    sock.default_value = 18.0 if phase == 0.0 else 0.0
    _set_interp(m.node_tree, 'CONSTANT')
    return m


# --------------------------------------------------------------------------- #
# bmesh primitives
# --------------------------------------------------------------------------- #
def _box(bm, c, s, mat=0):
    cx, cy, cz = c
    hx, hy, hz = s[0] * 0.5, s[1] * 0.5, s[2] * 0.5
    v = [bm.verts.new((cx + sx * hx, cy + sy * hy, cz + sz * hz))
         for sz in (-1, 1) for sy in (-1, 1) for sx in (-1, 1)]
    for q in ((0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (1, 3, 7, 5), (3, 2, 6, 7), (2, 0, 4, 6)):
        bm.faces.new([v[i] for i in q]).material_index = mat


def _frame_basis(d, up=(0.0, 0.0, 1.0)):
    d = Vector(d).normalized()
    side = d.cross(Vector(up))
    if side.length < 1e-5:
        side = d.cross(Vector((1.0, 0.0, 0.0)))
    side.normalize()
    return d, side, side.cross(d).normalized()


def _beam(bm, p0, p1, w, h, mat=0, up=(0.0, 0.0, 1.0)):
    """Rectangular bar p0 -> p1 (w across, h along the 'up'-ish axis)."""
    p0, p1 = Vector(p0), Vector(p1)
    _, side, upv = _frame_basis(p1 - p0, up)
    rings = [[bm.verts.new(p + side * (sx * w * 0.5) + upv * (sz * h * 0.5))
              for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))] for p in (p0, p1)]
    a, b = rings
    for i in range(4):
        j = (i + 1) % 4
        bm.faces.new([a[i], a[j], b[j], b[i]]).material_index = mat
    bm.faces.new(a[::-1]).material_index = mat
    bm.faces.new(b).material_index = mat


def _rod(bm, p0, p1, r, seg=8, mat=0):
    """Capped n-gon cylinder (brace rod / cable / post)."""
    p0, p1 = Vector(p0), Vector(p1)
    _, side, upv = _frame_basis(p1 - p0)
    rings = [[bm.verts.new(p + (side * math.cos(a) + upv * math.sin(a)) * r)
              for a in (2.0 * math.pi * i / seg for i in range(seg))] for p in (p0, p1)]
    a, b = rings
    for i in range(seg):
        j = (i + 1) % seg
        bm.faces.new([a[i], a[j], b[j], b[i]]).material_index = mat
    bm.faces.new(a[::-1]).material_index = mat
    bm.faces.new(b).material_index = mat


def _dome(bm, c, r, mat=0, seg=10, rings=4, base_mat=None):
    """Hemisphere lens sitting on z = c.z with an optional dark collar below it."""
    cx, cy, cz = c
    ring = lambda rr, zz: [bm.verts.new((cx + rr * math.cos(2 * math.pi * i / seg),
                                         cy + rr * math.sin(2 * math.pi * i / seg), zz))
                           for i in range(seg)]
    prev = base = ring(r, cz)
    for k in range(1, rings):
        phi = 0.5 * math.pi * k / rings
        cur = ring(r * math.cos(phi), cz + r * math.sin(phi))
        for i in range(seg):
            j = (i + 1) % seg
            bm.faces.new([prev[i], prev[j], cur[j], cur[i]]).material_index = mat
        prev = cur
    apex = bm.verts.new((cx, cy, cz + r))
    for i in range(seg):
        bm.faces.new([prev[i], prev[(i + 1) % seg], apex]).material_index = mat
    bm.faces.new(base[::-1]).material_index = mat
    if base_mat is not None:
        _rod(bm, (cx, cy, cz - 0.035), (cx, cy, cz + 0.004), r * 1.25, seg, base_mat)


def _finish(bm, name, mats, coll, parent, prov, lod="L2", emissive=False):
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for m in mats:
        me.materials.append(m)
    ob = bpy.data.objects.new(name, me)
    coll.objects.link(ob)
    ob.parent = parent
    ob["c3d_lod"] = lod
    ob["c3d_provenance"] = prov
    if emissive:
        ob["c3d_emissive"] = True
    return ob


# --------------------------------------------------------------------------- #
# geometry: frame + bracing + guide rails + plinth
# --------------------------------------------------------------------------- #
def _build_frame(ctx, coll, parent, mats):
    galv, dark, plinth = mats
    bm = bmesh.new()
    # concrete plinth (stepped top course) + anchor bolts + base gussets
    _box(bm, (0.0, 0.0, 0.07), (1.50, 2.14, 0.14), 2)
    _box(bm, (0.0, 0.0, 0.15), (1.44, 2.08, 0.02), 2)
    for sx in (-1, 1):
        for sy in (-1, 1):
            _box(bm, (sx * 0.68, sy * 1.00, 0.185), (0.09, 0.09, 0.05), 0)
            for bx, by in ((0.60, 0.92), (0.60, 0.84), (0.52, 0.92)):
                _rod(bm, (sx * bx, sy * by, 0.16), (sx * bx, sy * by, 0.21), 0.02, 8, 1)
    # corner columns, splice plates every 2.4, inner guide columns, +-Y mid posts
    for sx in (-1, 1):
        for sy in (-1, 1):
            _box(bm, (sx * COL_X, sy * COL_Y, 0.5 * (0.16 + TOP_Z)), (0.11, 0.11, TOP_Z - 0.16), 0)
            for k in range(1, 7):
                _box(bm, (sx * COL_X, sy * COL_Y, 2.4 * k), (0.16, 0.16, 0.03), 1)
        _box(bm, (sx * COL_X, 0.0, 0.5 * (0.16 + TOP_Z)), (0.07, 0.07, TOP_Z - 0.16), 0)
    for sy in (-1, 1):
        _box(bm, (0.0, sy * COL_Y, 0.5 * (0.16 + TOP_Z)), (0.06, 0.06, TOP_Z - 0.16), 0)
    # continuous guide rails on the +X face
    for sy in (-1, 1):
        _box(bm, (0.625, sy * 0.30, 0.5 * (0.20 + 16.6)), (0.05, 0.09, 16.4), 1)
    for k in range(1, TIERS + 1):
        z = TIER_H * k
        for sx in (-1, 1):                                             # ring beams
            _beam(bm, (sx * COL_X, -COL_Y, z), (sx * COL_X, COL_Y, z), 0.06, 0.06, 0)
        for sy in (-1, 1):
            _beam(bm, (-COL_X, sy * COL_Y, z), (COL_X, sy * COL_Y, z), 0.06, 0.06, 0)
        _beam(bm, (-COL_X, 0.0, z), (COL_X, 0.0, z), 0.05, 0.06, 0)     # inner cross beam
        _beam(bm, (0.0, -COL_Y, z - 0.05), (0.0, COL_Y, z - 0.05), 0.05, 0.06, 0)  # stair spine
        _beam(bm, (0.615, -COL_Y, z), (0.615, COL_Y, z), 0.045, 0.06, 0)           # rail carrier
        for sy in (-1, 1):
            _box(bm, (0.640, sy * 0.30, z), (0.10, 0.14, 0.05), 1)                   # rail clamps
            zz = z - 0.6
            if zz > 0.3:
                _box(bm, (0.640, sy * 0.30, zz), (0.10, 0.14, 0.05), 1)
                _beam(bm, (0.615, sy * 0.30, zz), (0.615, sy * COL_Y, zz), 0.04, 0.045, 0)
                _beam(bm, (0.615, sy * 0.30, zz), (0.615, 0.0, zz), 0.04, 0.045, 0)
    # X bracing, per tier, on all four faces (+-Y faces carry a double X)
    for k in range(TIERS):
        z0 = TIER_H * k if k else 0.16
        z1 = TIER_H * (k + 1)
        xf, yf = COL_X - 0.045, COL_Y - 0.045
        for sx in (-1, 1):
            _rod(bm, (sx * xf, -COL_Y, z0), (sx * xf, COL_Y, z1), BRACE_R, 8, 0)
            _rod(bm, (sx * xf, COL_Y, z0), (sx * xf, -COL_Y, z1), BRACE_R, 8, 0)
            for sy in (-1, 1):
                for zz in (z0, z1):
                    _box(bm, (sx * xf, sy * COL_Y, zz), (0.02, 0.14, 0.14), 1)
        for sy in (-1, 1):
            for x0, x1 in ((-COL_X, 0.0), (0.0, COL_X)):
                _rod(bm, (x0, sy * yf, z0), (x1, sy * yf, z1), BRACE_R, 8, 0)
                _rod(bm, (x1, sy * yf, z0), (x0, sy * yf, z1), BRACE_R, 8, 0)
                for xx in (x0, x1):
                    for zz in (z0, z1):
                        _box(bm, (xx, sy * yf, zz), (0.14, 0.02, 0.14), 1)
    return _finish(bm, "LGT_Frame", [galv, dark, plinth], coll, parent, "observed")


# --------------------------------------------------------------------------- #
# geometry: service decks + handrails + toe boards
# --------------------------------------------------------------------------- #
def _build_decks(ctx, coll, parent, mats):
    grate, galv, hazard = mats
    bm = bmesh.new()
    for top in list(LANDINGS) + [TOP_Z]:
        # grated deck 1.30 x 1.94 x 0.04, top face exactly at z, open over the stairwell
        for sx in (-1, 1):
            _box(bm, (sx * 0.5 * (0.65 + OPEN_X - 0.01), 0.0, top - 0.02),
                 (0.65 - OPEN_X + 0.01, 1.94, 0.04), 0)
        for sy in (-1, 1):
            _box(bm, (0.0, sy * 0.5 * (0.97 + OPEN_Y - 0.01), top - 0.02),
                 (2.0 * OPEN_X + 0.02, 0.97 - OPEN_Y + 0.01, 0.04), 0)
        for sx in (-1, 1):                                             # edge angles + joists
            _beam(bm, (sx * 0.645, -0.97, top - 0.025), (sx * 0.645, 0.97, top - 0.025), 0.02, 0.07, 1)
            _beam(bm, (sx * OPEN_X, -OPEN_Y, top - 0.02), (sx * OPEN_X, OPEN_Y, top - 0.02), 0.03, 0.05, 1)
            _beam(bm, (sx * 0.30, -COL_Y, top - 0.07), (sx * 0.30, COL_Y, top - 0.07), 0.04, 0.06, 1)
        for sy in (-1, 1):
            _beam(bm, (-0.65, sy * 0.965, top - 0.025), (0.65, sy * 0.965, top - 0.025), 0.02, 0.07, 1)
            _beam(bm, (-OPEN_X, sy * OPEN_Y, top - 0.02), (OPEN_X, sy * OPEN_Y, top - 0.02), 0.03, 0.05, 1)
        if top >= TOP_Z:
            continue
        h = 0.154
        runs = [((-0.63, -0.90), (-0.63, 0.90)), ((-0.63, -0.955), (0.60, -0.955)),
                ((-0.63, 0.955), (0.60, 0.955))]                        # -X, -Y, +Y (never +X)
        for (x0, y0), (x1, y1) in runs:
            n = max(2, int(round(math.hypot(x1 - x0, y1 - y0) / 0.32)) + 1)
            for i in range(n):
                t = i / (n - 1)
                px, py = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
                _rod(bm, (px, py, top - 0.01), (px, py, top + h), RAIL_R, 6, 1)
            _rod(bm, (x0, y0, top + h), (x1, y1, top + h), RAIL_R, 6, 1)
            _rod(bm, (x0, y0, top + 0.080), (x1, y1, top + 0.080), RAIL_R * 0.85, 6, 1)
            _beam(bm, (x0, y0, top + 0.0125), (x1, y1, top + 0.0125), 0.012, 0.025, 2)   # toe board
        _beam(bm, (0.645, -COL_Y, top + 0.0125), (0.645, COL_Y, top + 0.0125), 0.012, 0.025, 2)
    return _finish(bm, "LGT_Decks", [grate, galv, hazard], coll, parent, "observed")


# --------------------------------------------------------------------------- #
# geometry: zig-zag stairwell (inferred — inside the core, never seen directly)
# --------------------------------------------------------------------------- #
def _build_stairs(ctx, coll, parent, mats):
    galv, dark = mats
    bm = bmesh.new()
    hw, rise = 0.15, 0.60
    for k in range(TIERS):
        z0 = TIER_H * k
        for flight, (ya, yb) in enumerate(((-0.275, 0.275), (0.275, -0.275))):
            za, zb = z0 + flight * rise, z0 + (flight + 1) * rise
            for sx in (-1, 1):
                _beam(bm, (sx * hw, ya, za - 0.01), (sx * hw, yb, zb - 0.01), 0.02, 0.05, 0)
            for i in range(8):
                t = (i + 0.5) / 8.0
                _box(bm, (0.0, ya + (yb - ya) * t, za + 0.075 * (i + 1) - 0.006),
                     (0.30, 0.08, 0.012), 1)
        for ly0, ly1, lz, sy in ((0.275, 0.42, z0 + rise, 1.0), (-0.42, -0.275, z0 + TIER_H, -1.0)):
            _box(bm, (0.0, 0.5 * (ly0 + ly1), lz - 0.008), (0.32, abs(ly1 - ly0), 0.016), 1)
            _beam(bm, (0.0, ly1, lz - 0.03), (0.0, sy * COL_Y, lz - 0.03), 0.04, 0.04, 0)
            if sy > 0:                                                 # tie mid landing to guide columns
                for sx in (-1, 1):
                    _beam(bm, (sx * hw, 0.5 * (ly0 + ly1), lz - 0.03), (sx * COL_X, 0.0, lz - 0.03),
                          0.03, 0.04, 0)
    _box(bm, (0.0, -0.35, 0.165), (0.32, 0.16, 0.012), 1)              # ground landing on the plinth
    return _finish(bm, "LGT_Stairs", [galv, dark], coll, parent, "inferred")


# --------------------------------------------------------------------------- #
# geometry: tether cables + beacons
# --------------------------------------------------------------------------- #
def _build_cables(ctx, coll, parent, mats):
    dark, beacon, galv = mats
    bm = bmesh.new()
    # collector yoke on the top ring
    _box(bm, (0.0, 0.0, TOP_Z + 0.05), (0.34, 0.62, 0.10), 0)
    _box(bm, (0.0, 0.0, TOP_Z + 0.115), (0.22, 0.56, 0.03), 2)
    for sx in (-1, 1):
        for sy in (-1, 1):
            _rod(bm, (sx * COL_X, sy * COL_Y, 16.6), (sx * 0.10, sy * 0.22, TOP_Z + 0.05), CABLE_R, 8, 0)
            _box(bm, (sx * COL_X, sy * COL_Y, 16.60), (0.16, 0.16, 0.05), 2)
    for sy in (-1, 1):
        _rod(bm, (0.0, sy * 0.20, TOP_Z + 0.10), (0.0, sy * 0.20, 22.0), 0.020, 8, 0)
        _rod(bm, (0.0, sy * 0.20, TOP_Z + 0.10), (0.0, sy * 0.20, TOP_Z + 0.24), 0.032, 8, 2)
    # beacons: top cap centre + outer -X corner of the z = 7.2 / 14.4 landings
    _dome(bm, (0.0, 0.0, TOP_Z + 0.13), 0.05, 1, 10, 4, 0)
    for z in (7.2, 14.4):
        _dome(bm, (-0.63, -0.90, z + 0.19), 0.05, 1, 10, 4, 0)
    return _finish(bm, "LGT_CablesBeacons", [dark, beacon, galv], coll, parent, "observed",
                   emissive=True)


# --------------------------------------------------------------------------- #
# return wrapper: a Collection that also answers result["root"]
# --------------------------------------------------------------------------- #
_ROOTS = {}


class _TowerCollection(bpy.types.Collection):
    """Collection that is additionally dict-like: result["root"] -> parent Empty."""

    def __getitem__(self, key):
        if key == "root":
            ob = _ROOTS.get(self.name)
            if ob is not None:
                return ob
        raise KeyError(key)

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default

    def keys(self):
        return ("root",)

    def __contains__(self, key):
        return key == "root"


LAST_BUILD = {}


def build_lattice_guide_tower(ctx, variant=0):
    """Build the lattice guide tower at the origin (base z = 0, guide-rail face +X).

    Returns the asset Collection (instanced by the zone); it is also dict-like, so
    result["root"] yields the 'LatticeGuideTower' parent Empty.
    """
    # NOTE: the asset collection stays unlinked — the zone instances it (a linked copy
    # would put a second tower at the world origin, right on the kf_00 camera).
    coll = bpy.data.collections.new("LatticeGuideTower")
    root = bpy.data.objects.new("LatticeGuideTower", None)
    root.empty_display_type = 'PLAIN_AXES'
    root.empty_display_size = 0.5
    coll.objects.link(root)
    root["c3d_lod"] = "L2"
    root["c3d_provenance"] = "observed"

    galv = _steel("M_GalvSteel", (0.42, 0.44, 0.46), 0.85, 0.42)
    dark = _steel("M_DarkSteel", (0.09, 0.10, 0.11), 0.80, 0.50, grime=0.8, warm=0.25)
    grate = _mat_grate()
    plinth = _mat_plinth()
    hazard = _mat_hazard()
    phase = 0.5 if int(variant) % 2 else 0.0
    beacon = _mat_beacon(ctx, phase, "M_BeaconRed" if phase == 0.0 else "M_BeaconRed_B")

    _build_frame(ctx, coll, root, (galv, dark, plinth))
    _build_decks(ctx, coll, root, (grate, galv, hazard))
    _build_stairs(ctx, coll, root, (galv, dark))
    _build_cables(ctx, coll, root, (dark, beacon, galv))

    coll["c3d_lod"] = "L2"
    coll["c3d_provenance"] = "observed"
    try:
        coll["root"] = root
    except Exception:
        pass
    _ROOTS[coll.name] = root
    LAST_BUILD["root"] = root
    try:
        coll.__class__ = _TowerCollection
    except Exception:
        pass
    return coll
