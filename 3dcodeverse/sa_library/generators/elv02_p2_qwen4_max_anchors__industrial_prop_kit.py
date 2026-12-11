"""IndustrialPropKit — reusable yard-prop family for ELV-02 ground launch complex.

build_industrial_prop_kit(ctx, variant=0) -> bpy.types.Collection
Variants (int index or name string):
    0 gantry_crane      1 propellant_tank   2 cargo_container
    3 cryo_vent_stack   4 floodlight_mast   5 perimeter_shed
Every variant: built at origin, base on z=0, facing -Y. Pure bmesh, <=3k tris
(shed <=2k), merged body mesh + named children ('trolley', 'steam_anchor').
No internal animation. Deterministic via ctx.rng only.
"""

import math
import bmesh
import bpy
from mathutils import Vector

KIT_VARIANTS = (
    "gantry_crane", "propellant_tank", "cargo_container",
    "cryo_vent_stack", "floodlight_mast", "perimeter_shed",
)


# ---------------------------------------------------------------- materials
def _make_mat(prefix, key, color, rough=0.6, metal=0.0, bump=0.15,
              noise_scale=18.0, emission=None, frost=False, w=0.0):
    mat = bpy.data.materials.new(f"{prefix}_{key}")
    nt = mat.node_tree  # materials ALWAYS have nodes in Blender 5.2
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    bsdf.inputs["Base Color"].default_value = (color[0], color[1], color[2], 1.0)
    bsdf.inputs["Metallic"].default_value = metal
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.noise_dimensions = '4D'
    noise.inputs["W"].default_value = w
    noise.inputs["Scale"].default_value = noise_scale
    noise.inputs["Detail"].default_value = 3.0
    bump_n = nt.nodes.new("ShaderNodeBump")
    bump_n.inputs["Strength"].default_value = bump
    bump_n.inputs["Distance"].default_value = 0.01
    nt.links.new(noise.outputs["Fac"], bump_n.inputs["Height"])
    nt.links.new(bump_n.outputs["Normal"], bsdf.inputs["Normal"])
    rmap = nt.nodes.new("ShaderNodeMapRange")
    rmap.inputs["From Min"].default_value = 0.0
    rmap.inputs["From Max"].default_value = 1.0
    rmap.inputs["To Min"].default_value = max(0.05, rough - 0.08)
    rmap.inputs["To Max"].default_value = min(1.0, rough + 0.08)
    nt.links.new(noise.outputs["Fac"], rmap.inputs["Value"])
    nt.links.new(rmap.outputs["Result"], bsdf.inputs["Roughness"])
    if frost:  # frost noise mask creeping up from the base
        geo = nt.nodes.new("ShaderNodeNewGeometry")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(geo.outputs["Position"], sep.inputs["Vector"])
        zmap = nt.nodes.new("ShaderNodeMapRange")
        zmap.inputs["From Min"].default_value = 0.10
        zmap.inputs["From Max"].default_value = 0.70
        zmap.inputs["To Min"].default_value = 1.0
        zmap.inputs["To Max"].default_value = 0.0
        nt.links.new(sep.outputs["Z"], zmap.inputs["Value"])
        mul = nt.nodes.new("ShaderNodeMath")
        mul.operation = 'MULTIPLY'
        nt.links.new(zmap.outputs["Result"], mul.inputs[0])
        nt.links.new(noise.outputs["Fac"], mul.inputs[1])
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = 'RGBA'
        nt.links.new(mul.outputs["Value"], mix.inputs[0])
        mix.inputs[6].default_value = (color[0], color[1], color[2], 1.0)
        mix.inputs[7].default_value = (0.86, 0.89, 0.93, 1.0)
        nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])
    if emission is not None:
        ec, strength = emission
        bsdf.inputs["Emission Color"].default_value = (ec[0], ec[1], ec[2], 1.0)
        bsdf.inputs["Emission Strength"].default_value = strength
    return mat


# ---------------------------------------------------------------- mesh kit
class _Kit:
    """One bmesh with per-face material indices; emit merged mesh objects."""

    def __init__(self, ctx, col, name):
        self.ctx = ctx
        self.col = col
        self.prefix = name
        self.bm = bmesh.new()
        self.mats = []
        self._midx = {}
        self.rng = ctx.rng(7700 + KIT_VARIANTS.index(name))

    def mi(self, key, **kw):
        if key not in self._midx:
            w = self.rng.random() * 10.0
            self.mats.append(_make_mat(self.prefix, key, w=w, **kw))
            self._midx[key] = len(self.mats) - 1
        return self._midx[key]

    def _face(self, verts, mi, smooth=False):
        f = self.bm.faces.new(verts)
        f.material_index = mi
        f.smooth = smooth
        return f

    def prism(self, c, mi, smooth=False):
        """c = 8 corners: bottom ring (000,100,110,010), top ring same order."""
        v = [self.bm.verts.new(p) for p in c]
        for a, b, cc, d in ((3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4),
                            (2, 3, 7, 6), (3, 0, 4, 7), (1, 2, 6, 5)):
            self._face((v[a], v[b], v[cc], v[d]), mi, smooth)

    def box(self, cx, cy, cz, sx, sy, sz, mi):
        x, y, z = sx / 2.0, sy / 2.0, sz / 2.0
        self.prism(((cx - x, cy - y, cz - z), (cx + x, cy - y, cz - z),
                    (cx + x, cy + y, cz - z), (cx - x, cy + y, cz - z),
                    (cx - x, cy - y, cz + z), (cx + x, cy - y, cz + z),
                    (cx + x, cy + y, cz + z), (cx - x, cy + y, cz + z)), mi)

    @staticmethod
    def _frame(d):
        d = Vector(d).normalized()
        helper = Vector((0.0, 0.0, 1.0)) if abs(d.z) < 0.9 else Vector((1.0, 0.0, 0.0))
        a = d.cross(helper).normalized()
        b = d.cross(a).normalized()
        return d, a, b

    def beam(self, p0, p1, w, mi):
        _, a, b = self._frame(Vector(p1) - Vector(p0))
        h = w / 2.0
        p0, p1 = Vector(p0), Vector(p1)
        ring = lambda p: (p - a * h - b * h, p + a * h - b * h,
                          p + a * h + b * h, p - a * h + b * h)
        self.prism(ring(p0) + ring(p1), mi)

    def _rings(self, c0, c1, r, seg):
        _, a, b = self._frame(Vector(c1) - Vector(c0))
        c0, c1 = Vector(c0), Vector(c1)
        bot, top = [], []
        for i in range(seg):
            t = 2.0 * math.pi * i / seg
            off = a * (r * math.cos(t)) + b * (r * math.sin(t))
            bot.append(self.bm.verts.new(c0 + off))
            top.append(self.bm.verts.new(c1 + off))
        return bot, top

    def tube(self, p0, p1, r, mi, seg=8, caps=True, smooth=True):
        bot, top = self._rings(p0, p1, r, seg)
        for i in range(seg):
            j = (i + 1) % seg
            self._face((bot[i], bot[j], top[j], top[i]), mi, smooth)
        if caps:
            self._face(tuple(reversed(bot)), mi)
            self._face(tuple(top), mi)

    def cyl(self, cx, cy, z0, z1, r, mi, seg=12, caps=True):
        self.tube((cx, cy, z0), (cx, cy, z1), r, mi, seg, caps)

    def sweep(self, pts, r, mi, seg=4, closed=False):
        """Round tube swept along a polyline (hoops, rims, wheels)."""
        pts = [Vector(p) for p in pts]
        n = len(pts)
        rings = []
        for i, p in enumerate(pts):
            nxt = pts[(i + 1) % n] if (closed or i < n - 1) else pts[i]
            prv = pts[(i - 1) % n] if (closed or i > 0) else pts[i]
            d = (nxt - prv)
            if d.length < 1e-9:
                d = Vector((0.0, 0.0, 1.0))
            _, a, b = self._frame(d)
            ring = []
            for k in range(seg):
                t = 2.0 * math.pi * k / seg
                ring.append(self.bm.verts.new(p + a * (r * math.cos(t)) + b * (r * math.sin(t))))
            rings.append(ring)
        pairs = list(zip(range(n), [((i + 1) % n) for i in range(n)]))
        if not closed:
            pairs = pairs[:-1]
        for i, j in pairs:
            for k in range(seg):
                k2 = (k + 1) % seg
                self._face((rings[i][k], rings[i][k2], rings[j][k2], rings[j][k]), mi, True)
        if not closed:
            self._face(tuple(reversed(rings[0])), mi)
            self._face(tuple(rings[-1]), mi)

    def dome(self, cx, cy, zbase, r, h, mi, seg=16, rings=4):
        prev = None
        for j in range(rings):
            phi = (math.pi / 2.0) * j / rings
            rr, zz = r * math.cos(phi), zbase + h * math.sin(phi)
            ring = [self.bm.verts.new((cx + rr * math.cos(2 * math.pi * i / seg),
                                       cy + rr * math.sin(2 * math.pi * i / seg), zz))
                    for i in range(seg)]
            if prev is not None:
                for i in range(seg):
                    j2 = (i + 1) % seg
                    self._face((prev[i], prev[j2], ring[j2], ring[i]), mi, True)
            prev = ring
        apex = self.bm.verts.new((cx, cy, zbase + h))
        for i in range(seg):
            self._face((prev[i], prev[(i + 1) % seg], apex), mi, True)

    def emit(self, obj_name, emissive=False):
        me = bpy.data.meshes.new(obj_name)
        self.bm.to_mesh(me)
        self.bm.free()
        self.bm = bmesh.new()
        for m in self.mats:
            me.materials.append(m)
        obj = bpy.data.objects.new(obj_name, me)
        obj["c3d_lod"] = "L1"
        obj["c3d_provenance"] = "inferred"
        if emissive:
            obj["c3d_emissive"] = True
        self.col.objects.link(obj)
        return obj


# ---------------------------------------------------------------- variants
def _gantry_crane(k):
    yellow = k.mi("hazard_yellow", color=(0.75, 0.55, 0.08), rough=0.55, metal=0.25)
    steel = k.mi("dark_steel", color=(0.10, 0.10, 0.11), rough=0.5, metal=0.7)
    black = k.mi("chevron_black", color=(0.03, 0.03, 0.03), rough=0.6)
    glass = k.mi("cab_glass", color=(0.08, 0.11, 0.14), rough=0.15, metal=0.4)
    for sx in (-1.1, 1.1):
        for sy in (-0.45, 0.45):
            k.box(sx, sy, 0.135, 0.26, 0.12, 0.09, steel)          # bogie
            for dx in (-0.075, 0.075):                              # 2 wheels each
                k.tube((sx + dx, sy - 0.05, 0.06), (sx + dx, sy + 0.05, 0.06),
                       0.06, black, seg=10)
            k.beam((sx, sy, 0.18), (sx, 0.0, 2.80), 0.10, yellow)   # A-frame leg
        k.beam((sx, -0.30, 1.10), (sx, 0.30, 1.10), 0.05, steel)    # leg brace
        k.beam((sx, -0.22, 1.80), (sx, 0.22, 1.80), 0.05, steel)
        k.box(sx, 0.0, 0.10, 0.30, 1.06, 0.05, steel)               # rail sill
    k.box(0.0, 0.0, 2.89, 2.2, 0.18, 0.18, yellow)                  # box girder
    k.beam((-1.05, 0.0, 2.99), (1.05, 0.0, 2.99), 0.02, steel)      # trolley rail
    for px in (-0.95, 0.0, 0.95):                                   # walkway posts
        k.beam((px, 0.10, 2.98), (px, 0.10, 3.00), 0.015, steel)
    k.beam((-1.05, 0.10, 3.00), (1.05, 0.10, 3.00), 0.015, steel)   # handrail
    for ex in (-1.105, 1.105):                                      # chevron ends
        sgn = 1.0 if ex > 0 else -1.0
        for i in range(4):
            y0 = -0.09 + i * 0.045
            mi = black if i % 2 else yellow
            k.prism(((ex, y0, 2.80), (ex + sgn * 0.012, y0, 2.80),
                     (ex + sgn * 0.012, y0 + 0.045, 2.80), (ex, y0 + 0.045, 2.80),
                     (ex, y0 + 0.04, 2.98), (ex + sgn * 0.012, y0 + 0.04, 2.98),
                     (ex + sgn * 0.012, y0 + 0.085, 2.98), (ex, y0 + 0.085, 2.98)), mi)
    k.box(0.98, -0.22, 2.55, 0.30, 0.25, 0.30, yellow)              # operator cab
    k.box(0.98, -0.35, 2.58, 0.24, 0.012, 0.16, glass)
    body = k.emit("gantry_crane_body")
    # trolley: SEPARATE child mesh, local origin so zone can slide it along X
    k.box(0.0, 0.0, 0.0, 0.25, 0.20, 0.12, steel)
    k.box(0.0, 0.0, 0.065, 0.29, 0.10, 0.03, yellow)
    k.tube((0.0, 0.0, -0.06), (0.0, 0.0, -1.10), 0.008, black, seg=6)
    k.box(0.0, 0.0, -1.14, 0.07, 0.05, 0.09, yellow)                # hook block
    k.sweep([(0.0, 0.0, -1.20), (0.02, 0.0, -1.24), (0.0, 0.0, -1.27),
             (-0.02, 0.0, -1.24)], 0.008, steel, seg=4)
    trolley = k.emit("trolley")
    trolley.location = (0.0, 0.0, 2.74)
    trolley.parent = body


def _propellant_tank(k):
    shell = k.mi("cryo_white", color=(0.72, 0.74, 0.76), rough=0.6,
                 metal=0.15, frost=True, noise_scale=9.0)
    steel = k.mi("tank_steel", color=(0.14, 0.14, 0.16), rough=0.5, metal=0.7)
    stencil = k.mi("lox_stencil", color=(0.05, 0.06, 0.08), rough=0.65)
    for sx in (-0.38, 0.38):
        for sy in (-0.38, 0.38):
            k.box(sx, sy, 0.075, 0.06, 0.06, 0.15, steel)
            k.box(sx, sy, 0.008, 0.10, 0.10, 0.016, steel)          # foot pad
    k.cyl(0.0, 0.0, 0.15, 1.55, 0.55, shell, seg=20)
    k.dome(0.0, 0.0, 1.55, 0.55, 0.25, shell, seg=20, rings=4)
    for z in (0.45, 0.85, 1.25):
        k.cyl(0.0, 0.0, z - 0.02, z + 0.02, 0.57, steel, seg=20, caps=False)
    k.cyl(0.0, 0.0, 0.98, 1.10, 0.553, stencil, seg=20, caps=False)  # LOX-7 band
    for i in range(5):                                               # stencil glyphs
        k.box(-0.20 + i * 0.09, -0.545, 1.04, 0.05, 0.012, 0.07, shell)
    for sy in (-0.09, 0.09):                                         # ladder rails
        k.beam((0.60, sy, 0.10), (0.60, sy, 1.60), 0.02, steel)
    for i in range(10):                                              # rungs
        z = 0.20 + i * 0.15
        k.tube((0.60, -0.09, z), (0.60, 0.09, z), 0.008, steel, seg=4)
    for i in range(5):                                               # cage hoops
        z = 0.65 + i * 0.22
        pts = [(0.60 + 0.16 * math.cos(math.pi * j / 6 - math.pi / 2),
                0.16 * math.sin(math.pi * j / 6 - math.pi / 2), z) for j in range(7)]
        k.sweep(pts, 0.008, steel, seg=4)
    for sy in (-0.20, 0.0, 0.20):                                    # base manifold
        k.tube((-0.42, sy, 0.30), (-0.62, sy, 0.30), 0.03, steel, seg=8)
        k.tube((-0.62, sy, 0.30), (-0.62, sy, 0.02), 0.03, steel, seg=8)
        k.cyl(-0.62, sy, 0.12, 0.17, 0.045, stencil, seg=8)          # valve collar
    k.cyl(0.0, 0.0, 1.78, 1.80, 0.06, steel, seg=8)                  # relief stub
    k.emit("propellant_tank_body")


def _cargo_container(k):
    palette = (("grey_green", (0.28, 0.32, 0.30)),
               ("rust_red", (0.35, 0.14, 0.09)),
               ("white", (0.65, 0.66, 0.67)))
    key, col = palette[int(k.rng.random() * 3.0) % 3]
    paint = k.mi(f"container_{key}", color=col, rough=0.65, metal=0.2,
                 bump=0.25, noise_scale=30.0)
    steel = k.mi("corner_cast", color=(0.12, 0.12, 0.13), rough=0.5, metal=0.7)
    k.box(0.0, 0.0, 0.18, 0.85, 0.35, 0.36, paint)
    for sy in (-0.178, 0.178):                                       # corrugation ribs
        for i in range(14):
            x = -0.36 + i * 0.055
            k.box(x, sy, 0.18, 0.022, 0.014, 0.30, paint)
    for sx in (-0.405, 0.405):                                       # corner castings
        for sy in (-0.155, 0.155):
            for z in (0.025, 0.335):
                k.box(sx, sy, z, 0.04, 0.04, 0.04, steel)
    for sx in (-0.42, 0.42):                                         # end frames
        k.box(sx, 0.0, 0.18, 0.015, 0.35, 0.36, paint)
    for dx in (0.24, 0.34):                                          # door bars, -Y end
        k.tube((dx, -0.19, 0.04), (dx, -0.19, 0.32), 0.008, steel, seg=6)
        for z in (0.08, 0.28):
            k.box(dx, -0.19, z, 0.03, 0.02, 0.02, steel)             # hinges
    k.box(0.29, -0.192, 0.18, 0.005, 0.01, 0.30, steel)              # door seam
    k.box(0.0, 0.0, 0.005, 0.85, 0.31, 0.01, steel)                  # base rail
    k.emit("cargo_container_body")


def _cryo_vent_stack(k):
    steel = k.mi("vent_steel", color=(0.16, 0.17, 0.19), rough=0.5, metal=0.75)
    frost = k.mi("vent_frost", color=(0.78, 0.82, 0.86), rough=0.65,
                 frost=True, noise_scale=14.0)
    glow = k.mi("cryo_glow", color=(0.10, 0.14, 0.18), rough=0.4,
                emission=((0.6, 0.85, 1.0), 3.0))
    k.cyl(0.0, 0.0, 0.0, 0.05, 0.24, steel, seg=16)                  # base flange
    for i in range(8):                                               # flange bolts
        t = 2.0 * math.pi * i / 8
        k.cyl(0.20 * math.cos(t), 0.20 * math.sin(t), 0.05, 0.08, 0.015, steel, seg=6)
    k.cyl(0.0, 0.0, 0.05, 0.45, 0.18, steel, seg=16)
    k.cyl(0.0, 0.0, 0.45, 0.90, 0.18, frost, seg=16)                 # frost upper
    k.cyl(0.0, 0.0, 0.43, 0.47, 0.20, steel, seg=16, caps=False)     # mid flange
    k.tube((0.0, -0.16, 0.45), (0.0, -0.24, 0.45), 0.015, steel, seg=6)  # stem
    pts = [(0.07 * math.cos(2 * math.pi * j / 10), -0.25,
            0.45 + 0.07 * math.sin(2 * math.pi * j / 10)) for j in range(10)]
    k.sweep(pts, 0.010, steel, seg=4, closed=True)                   # valve wheel
    for j in range(3):
        t = 2.0 * math.pi * j / 3
        k.tube((0.0, -0.25, 0.45),
               (0.07 * math.cos(t), -0.25, 0.45 + 0.07 * math.sin(t)), 0.006, steel, seg=4)
    rim = [(0.18 * math.cos(2 * math.pi * j / 12), 0.18 * math.sin(2 * math.pi * j / 12), 0.90)
           for j in range(12)]
    k.sweep(rim, 0.018, frost, seg=4, closed=True)                   # mouth rim
    k.cyl(0.0, 0.0, 0.86, 0.885, 0.155, glow, seg=16)                # inner glow disc
    body = k.emit("cryo_vent_stack_body", emissive=True)
    anchor = bpy.data.objects.new("steam_anchor", None)
    anchor.empty_display_type = 'PLAIN_AXES'
    anchor.empty_display_size = 0.06
    anchor.location = (0.0, 0.0, 0.92)
    anchor["c3d_lod"] = "L1"
    anchor["c3d_provenance"] = "inferred"
    anchor.parent = body
    k.col.objects.link(anchor)


def _floodlight_mast(k):
    steel = k.mi("mast_steel", color=(0.13, 0.13, 0.15), rough=0.5, metal=0.7)
    lamp = k.mi("sodium_lamp", color=(0.20, 0.14, 0.08), rough=0.4,
                emission=((1.0, 0.62, 0.25), 6.0))
    k.box(0.0, 0.0, 0.015, 0.16, 0.16, 0.03, steel)                  # base plate
    for sx in (-0.06, 0.06):
        for sy in (-0.06, 0.06):
            k.cyl(sx, sy, 0.03, 0.05, 0.010, steel, seg=6)           # anchor bolts
    k.cyl(0.0, 0.0, 0.03, 1.55, 0.03, steel, seg=10)
    k.cyl(0.0, 0.0, 0.70, 0.74, 0.04, steel, seg=10, caps=False)     # collar
    k.box(0.0, 0.0, 1.55, 0.30, 0.04, 0.04, steel)                   # crossbar
    for i, hx in enumerate((-0.115, -0.04, 0.04, 0.115)):            # 4 heads
        tilt = -0.02 if i % 2 else 0.02
        k.box(hx, -0.01, 1.585 + tilt, 0.07, 0.05, 0.05, steel)
        k.box(hx, -0.037, 1.585 + tilt, 0.055, 0.006, 0.038, lamp)   # emissive lens
    for i in range(3):                                               # guy wires 120deg
        t = 2.0 * math.pi * i / 3 + math.pi / 6
        ax, ay = 0.14 * math.cos(t), 0.14 * math.sin(t)
        k.tube((0.0, 0.0, 1.45), (ax, ay, 0.012), 0.004, steel, seg=4)
        k.box(ax, ay, 0.012, 0.03, 0.03, 0.024, steel)               # ground anchor
    k.emit("floodlight_mast_body", emissive=True)


def _perimeter_shed(k):
    wall = k.mi("shed_wall", color=(0.32, 0.34, 0.36), rough=0.7,
                metal=0.3, bump=0.3, noise_scale=24.0)
    roof = k.mi("shed_roof", color=(0.26, 0.28, 0.30), rough=0.65, metal=0.35)
    dark = k.mi("shed_door", color=(0.20, 0.20, 0.21), rough=0.6, metal=0.4)
    win = k.mi("shed_window", color=(0.15, 0.13, 0.10), rough=0.3,
               emission=((1.0, 0.85, 0.6), 0.8))
    steel = k.mi("shed_trim", color=(0.14, 0.14, 0.16), rough=0.5, metal=0.7)
    k.box(0.0, -0.975, 0.655, 4.0, 0.05, 1.31, wall)                 # long walls
    k.box(0.0, 0.975, 0.655, 4.0, 0.05, 1.31, wall)
    for sx in (-1.975, 1.975):                                       # end walls + gables
        k.box(sx, 0.0, 0.655, 0.05, 2.0, 1.31, wall)
        v = [k.bm.verts.new(p) for p in (
            (sx - 0.025, -1.0, 1.31), (sx - 0.025, 1.0, 1.31), (sx - 0.025, 0.0, 1.40),
            (sx + 0.025, -1.0, 1.31), (sx + 0.025, 1.0, 1.31), (sx + 0.025, 0.0, 1.40))]
        k._face((v[0], v[1], v[2]), wall)
        k._face((v[5], v[4], v[3]), wall)
        for a, b in ((0, 1), (1, 2), (2, 0)):
            k._face((v[a], v[b], v[b + 3], v[a + 3]), wall)
    for sgn in (-1.0, 1.0):                                          # 5deg pitched roof
        y_e, z_e = sgn * 1.02, 1.305
        k.prism(((-2.04, y_e, z_e), (2.04, y_e, z_e), (2.04, 0.0, 1.395), (-2.04, 0.0, 1.395),
                 (-2.04, y_e, z_e + 0.04), (2.04, y_e, z_e + 0.04),
                 (2.04, 0.0, 1.435), (-2.04, 0.0, 1.435)), roof)
    for i in range(8):                                               # wall pilaster ribs
        x = -1.75 + i * 0.5
        for sy in (-1.005, 1.005):
            k.box(x, sy, 0.655, 0.045, 0.02, 1.31, wall)
    k.box(0.9, -1.005, 0.47, 1.06, 0.03, 0.94, steel)                # door frame
    k.box(0.9, -1.02, 0.45, 1.0, 0.02, 0.90, dark)                   # rolling door
    for i in range(6):                                               # door slats
        k.box(0.9, -1.032, 0.09 + i * 0.15, 1.0, 0.006, 0.02, steel)
    k.box(-0.7, -1.005, 1.10, 2.2, 0.015, 0.12, win)                 # window strip
    for i in range(5):                                               # mullions
        k.box(-1.7 + i * 0.5, -1.01, 1.10, 0.03, 0.02, 0.14, steel)
    for vx in (-1.2, 0.0, 1.2):                                      # 3 roof vents
        k.box(vx, 0.0, 1.47, 0.15, 0.15, 0.10, steel)
        k.box(vx, 0.0, 1.535, 0.19, 0.19, 0.02, roof)
    for sy in (-1.03, 1.03):                                         # gutters
        k.tube((-2.0, sy, 1.29), (2.0, sy, 1.29), 0.025, steel, seg=6)
    for sx, sy in ((-1.95, -1.03), (1.95, 1.03)):                    # downpipes
        k.tube((sx, sy, 1.29), (sx, sy, 0.02), 0.022, steel, seg=6)
    for sx in (-1.99, 1.99):                                         # corner trims
        for sy in (-0.99, 0.99):
            k.box(sx, sy, 0.655, 0.06, 0.06, 1.31, steel)
    k.box(0.0, 0.0, 0.02, 4.04, 2.04, 0.04, steel)                   # plinth
    k.emit("perimeter_shed_body", emissive=True)


_BUILDERS = (_gantry_crane, _propellant_tank, _cargo_container,
             _cryo_vent_stack, _floodlight_mast, _perimeter_shed)


# ---------------------------------------------------------------- entry
def build_industrial_prop_kit(ctx, variant=0) -> bpy.types.Collection:
    if isinstance(variant, str):
        name = variant if variant in KIT_VARIANTS else KIT_VARIANTS[0]
    else:
        name = KIT_VARIANTS[int(variant) % len(KIT_VARIANTS)]
    col = bpy.data.collections.new(f"IndustrialPropKit_{name}")
    kit = _Kit(ctx, col, name)
    _BUILDERS[KIT_VARIANTS.index(name)](kit)
    kit.bm.free()
    return col


# harness convenience alias
build = build_industrial_prop_kit
