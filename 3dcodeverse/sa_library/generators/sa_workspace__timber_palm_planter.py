"""Split-timber tub with a clumping feather palm. Local dimensions are metres."""
from math import cos, pi, sin

import bmesh
import bpy
from mathutils import Vector


def _tag(data, hidden=False):
    data["c3d_lod"] = "L1" if hidden else "L2"
    data["c3d_provenance"] = "inferred" if hidden else "observed"


class _Surface:
    def __init__(self):
        self.points = []
        self.faces = []

    def point(self, xyz):
        self.points.append(Vector(xyz))
        return len(self.points) - 1

    def face(self, verts, material=0, smooth=False):
        self.faces.append((tuple(verts), material, smooth))

    def strip(self, a, b, material=0, smooth=False):
        for i in range(len(a)):
            j = (i + 1) % len(a)
            self.face((a[i], a[j], b[j], b[i]), material, smooth)

    def finish(self, collection, name, materials, hidden=False, bevel=0):
        bm = bmesh.new()
        verts = [bm.verts.new(p) for p in self.points]
        for indices, slot, smooth in self.faces:
            face = bm.faces.new([verts[i] for i in indices])
            face.material_index = slot
            face.smooth = smooth
        mesh = bpy.data.meshes.new(name)
        for mat in materials:
            mesh.materials.append(mat)
        bm.to_mesh(mesh)
        bm.free()
        mesh.update()
        obj = bpy.data.objects.new(name, mesh)
        collection.objects.link(obj)
        _tag(obj, hidden)
        if bevel:
            mod = obj.modifiers.new("Worn arrises", "BEVEL")
            mod.width = bevel
            mod.segments = 2
            mod.harden_normals = True
        return obj


def _finish(name, rgb, roughness, frequency, relief, translucent=False):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*rgb, 1)
    tree = mat.node_tree
    node = tree.nodes.new
    link = tree.links.new
    bsdf = tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*rgb, 1)
    bsdf.inputs["Roughness"].default_value = roughness
    coords = node("ShaderNodeTexCoord")
    axes = node("ShaderNodeVectorMath")
    axes.operation = "MULTIPLY"
    axes.inputs[1].default_value = frequency
    link(coords.outputs["Object"], axes.inputs[0])
    grain = node("ShaderNodeTexNoise")
    grain.inputs["Scale"].default_value = 1
    grain.inputs["Detail"].default_value = 3
    grain.inputs["Distortion"].default_value = .23
    link(axes.outputs[0], grain.inputs["Vector"])
    tint = node("ShaderNodeValToRGB")
    for stop, pos, value in zip(tint.color_ramp.elements, (.26, .75), (.67, 1.28)):
        stop.position = pos
        stop.color = (*[c * value for c in rgb], 1)
    link(grain.outputs["Fac"], tint.inputs[0])
    link(tint.outputs[0], bsdf.inputs["Base Color"])
    bump = node("ShaderNodeBump")
    bump.inputs["Distance"].default_value = relief
    bump.inputs["Strength"].default_value = .22
    link(grain.outputs["Fac"], bump.inputs["Height"])
    link(bump.outputs["Normal"], bsdf.inputs["Normal"])
    gloss = node("ShaderNodeMapRange")
    gloss.inputs["To Min"].default_value = roughness - .06
    gloss.inputs["To Max"].default_value = roughness + .06
    link(grain.outputs["Fac"], gloss.inputs[0])
    link(gloss.outputs[0], bsdf.inputs["Roughness"])
    if translucent:
        thin = node("ShaderNodeBsdfTranslucent")
        link(tint.outputs[0], thin.inputs["Color"])
        mix = node("ShaderNodeMixShader")
        mix.inputs[0].default_value = .10
        link(bsdf.outputs[0], mix.inputs[1])
        link(thin.outputs[0], mix.inputs[2])
        link(mix.outputs[0], tree.nodes.get("Material Output").inputs["Surface"])
    return mat


def _staves(collection, rng, wood):
    tub = _Surface()
    for side in range(4):
        angle = side * pi / 2
        along = Vector((cos(angle), sin(angle), 0))
        out = Vector((sin(angle), -cos(angle), 0))
        # Fixed endpoints and jittered saw lines preserve the assembled width.
        cuts = [-.205] + [-.205 + j*.410/6 + rng.uniform(-.009, .009)
                          for j in range(1, 6)] + [.205]
        for j in range(6):
            lo, hi = cuts[j] + .00055, cuts[j+1] - .00055
            crown = .78 - rng.uniform(0, .005)
            shade = int(rng.uniform(0, 2.999))
            split = (j + side) % 3 == 1
            stations = [0, .22, .51, .78, 1]
            if split:
                stations[2:3] = [.48, .505, .53]
            previous = None
            for u in stations:
                x = lo + (hi-lo)*u
                # Return along a 45-degree mitre at each external corner.
                offset = (.045*(1-u) if j == 0 else -.045*u if j == 5 else 0)
                expose = .205 if u in (0, 1) else .205 - rng.uniform(.0004, .0025)
                z = crown - rng.uniform(0, .005)
                if split and u == .505:
                    z -= rng.uniform(.031, .087)
                outer = along*x + out*expose
                inner = along*(x+offset) + out*.160
                ring = [tub.point(p + Vector((0, 0, h))) for p, h in
                        ((outer, 0), (inner, 0), (inner, z+.0007), (outer, z))]
                if previous is None:
                    tub.face(reversed(ring), shade)
                else:
                    tub.strip(previous, ring, shade)
                previous = ring
            tub.face(previous, shade)
    tub.finish(collection, "Radially split staves • mitred corners", wood, bevel=.0008)


def _square(surf, half, z):
    return [surf.point((x*half, y*half, z)) for x, y in
            ((-1, -1), (1, -1), (1, 1), (-1, 1))]


def _interior(col, rng, liner, soil, minerals):
    shell = _Surface()
    foot = _square(shell, .160, 0)
    rim = _square(shell, .162, .760)
    lip = _square(shell, .160, .760)
    bed = _square(shell, .159, .021)
    shell.face(reversed(foot))
    for a, b in ((foot, rim), (rim, lip), (lip, bed)):
        shell.strip(a, b)
    shell.face(bed)
    shell.finish(col, "Recessed charcoal liner and bottom", [liner], True, .0006)
    grit = _Surface()
    grit.face(_square(grit, .160, .744))
    for _ in range(420):
        x, y = rng.uniform(-.148, .148), rng.uniform(-.148, .148)
        r = rng.uniform(.0027, .0076)
        phase = rng.uniform(0, 2*pi)
        slot = int(rng.uniform(0, 3.999))
        rings = []
        for h, scale in ((-.002, .67), (.001, 1), (r*.65, .56)):
            ring = []
            for i in range(5):
                a = phase + 2*pi*i/5
                radius = r*scale*rng.uniform(.79, 1.13)
                ring.append(grit.point((x+radius*cos(a), y+.80*radius*sin(a),
                                        .744+h+rng.uniform(-.0008, .0008))))
            rings.append(ring)
        grit.face(reversed(rings[0]), slot)
        grit.strip(rings[0], rings[1], slot)
        grit.strip(rings[1], rings[2], slot)
        grit.face(rings[2], slot)
    grit.finish(col, "Potting mix • basalt grit and weathered chips", [soil, *minerals])


def _tube(surface, centers, radii, slot=0, sides=8):
    rings = []
    for i, p in enumerate(centers):
        axis = (centers[min(i+1, len(centers)-1)] - centers[max(0, i-1)]).normalized()
        ref = Vector((0, 1, 0)) if abs(axis.y) < .9 else Vector((1, 0, 0))
        u = axis.cross(ref).normalized()
        v = axis.cross(u)
        ring = [surface.point(p + radii[i]*(cos(2*pi*j/sides)*u + sin(2*pi*j/sides)*v))
                for j in range(sides)]
        if rings:
            surface.strip(rings[-1], ring, slot, True)
        rings.append(ring)
    surface.face(reversed(rings[0]), slot)
    surface.face(rings[-1], slot)


def _pinna(surface, base, forward, lateral, length, half_width, slot, curl):
    # The blade forms a shallow V in section, with a distinct narrow midrib.
    direction = (.73*lateral + .69*forward).normalized()
    side = Vector((-direction.y, direction.x, 0)).normalized()
    up = Vector((0, 0, 1))
    rows = []
    for t, width in ((0, .19), (.22, .89), (.55, 1), (.83, .48)):
        center = base + length*(direction*t + up*(.12*sin(pi*t)-curl*t*t))
        row = []
        for w, lift in ((-1, -.27), (-.08, .11), (.08, .13), (1, -.40)):
            row.append(surface.point(center + width*half_width*(side*w + up*lift)))
        if rows:
            for j in range(3):
                surface.face((rows[-1][j], row[j], row[j+1], rows[-1][j+1]),
                             3 if j == 1 else slot)
        rows.append(row)
    tip = surface.point(base + length*(direction-up*curl))
    for j in range(3):
        surface.face((rows[-1][j], tip, rows[-1][j+1]), 3 if j == 1 else slot)


def _crown(col, rng, stem_materials, leaf_materials):
    stems, leaves = _Surface(), _Surface()
    up = Vector((0, 0, 1))
    hearts = []
    for k in range(4):
        a = k*pi*.5 + .22
        outward = Vector((cos(a), sin(a), 0))
        root = outward*.031 + up*.736
        height = (.194, .236, .264, .215)[k]
        def stem(t):
            return root + up*(height*t) + outward*(.014*t+.022*t*t)
        _tube(stems, [stem(j/8) for j in range(9)],
              [.014-.004*j/8 for j in range(9)], 0, 10)
        for j in range(1, 7):
            t = j/7.5
            r = .014-.004*t
            _tube(stems, [stem(t-.013), stem(t), stem(t+.009)],
                  [r, r+.0018, r+.0005], 1, 10)
        hearts.append(stem(1))

    # Four taller forward sprays, five middle sprays, four low arching fans.
    bearings = (-143, -112, -73, -42, 9, 68, 125, 181, 235, 44, 99, 159, 312)
    owners = (2, 3, 1, 0, 0, 1, 2, 2, 3, 0, 1, 2, 3)
    for k, (degrees, owner) in enumerate(zip(bearings, owners)):
        a = (degrees+rng.uniform(-5, 5))*pi/180
        out = Vector((cos(a), sin(a), 0))
        cross = Vector((-sin(a), cos(a), 0))
        origin = hearts[owner] - up*(.010*(k//4))
        if k < 4:
            reach, rise, sag = rng.uniform(.14, .24), (.83, .87, .79, .76)[k], .072
        elif k < 9:
            reach, rise, sag = rng.uniform(.26, .34), rng.uniform(.49, .64), .11
        else:
            reach, rise, sag = rng.uniform(.25, .32), rng.uniform(.31, .42), .146
        sweep = rng.uniform(-.048, .048)
        def axis(t):
            return (origin + out*(reach*(.29*t+.71*t*t)) + cross*(sweep*sin(t*pi*.85))
                    + up*(rise*t+sag*sin(pi*t)))
        _tube(stems, [axis(i/22) for i in range(23)],
              [.00065+.0082*(1-i/22)**1.45 for i in range(23)], 1)
        count = 20 if k < 4 else 16
        for j in range(count):
            f = j/(count-1)
            for sign in (-1, 1):
                t = .15 + .81*f + (.005 if sign == 1 else 0) + rng.uniform(-.002, .002)
                tangent = (axis(t+.001)-axis(t-.001)).normalized()
                length = (.046+.081*sin(pi*(.16+.84*f))**.86)*rng.uniform(.96, 1.02)
                _pinna(leaves, axis(t), tangent, sign*cross, length,
                       rng.uniform(.0030, .0050)*(1-.26*f), (owner+j//5)%3,
                       rng.uniform(.025, .17))
    # Fit the flexible crown to the family's surveyed envelope at every seed.
    points = stems.points + leaves.points
    sx = .808/(max(p.x for p in points)-min(p.x for p in points))
    sy = .788/(max(p.y for p in points)-min(p.y for p in points))
    sz = (1.88-.736)/(max(p.z for p in points)-.736)
    for p in points:
        p.x *= sx
        p.y *= sy
        p.z = .736+(p.z-.736)*sz
    stems.finish(col, "Ringed canes and arched petioles", stem_materials)
    leaves.finish(col, "Pinnate crown • keeled leaflets", leaf_materials)


def build_timber_palm_planter(ctx, variant=0) -> bpy.types.Collection:
    rng = ctx.rng(9147 + int(variant)*97)
    col = bpy.data.collections.new("TimberPalmPlanter")
    _tag(col)
    wood = [_finish("Split timber • "+name, tuple(v*m for v in (.40, .26, .14)),
                    .73, (320, 320, 4.8), .0019)
            for name, m in (("honey", 1), ("weathered", 1.15), ("heartwood", .82))]
    _staves(col, rng, wood)
    liner = _finish("Charcoal liner", (.033, .034, .031), .80, (210,)*3, .0002)
    soil = _finish("Potting mulch", (.064, .046, .031), .86, (260,)*3, .0012)
    minerals = [_finish(name, rgb, .79, (380,)*3, .0008) for name, rgb in (
        ("Basalt", (.051, .049, .043)), ("Ochre grit", (.155, .111, .070)),
        ("Weathered gravel", (.254, .235, .177)))]
    _interior(col, rng, liner, soil, minerals)
    cane = _finish("Palm cane", (.164, .172, .068), .65, (260, 260, 15), .0007)
    rachis = _finish("Dry palm rachis", (.25, .23, .091), .61, (220, 220, 11), .0004)
    leaf = [_finish("Leaflet • "+name, rgb, .43, (96, 96, 56), .00010, True)
            for name, rgb in (("olive", (.090, .207, .040)), ("deep", (.072, .168, .031)),
                              ("young", (.115, .241, .053)), ("midrib", (.148, .274, .068)))]
    _crown(col, rng, [cane, rachis], leaf)
    return col
