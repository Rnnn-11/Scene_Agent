"""Bolted, double-crossarm lattice support for the Arctic transmission line."""

import math

import bpy
import bmesh
from mathutils import Vector


def _material(name, rgb, metal, rough, scale, relief):
    name = "Pylon | " + name
    existing = bpy.data.materials.get(name)
    if existing:
        return existing
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*rgb, 1)
    mat.metallic = metal
    mat.roughness = rough
    tree = mat.node_tree
    if tree is None:
        return mat
    shader = next(node for node in tree.nodes if node.type == 'BSDF_PRINCIPLED')
    shader.inputs["Metallic"].default_value = metal
    coord = tree.nodes.new("ShaderNodeTexCoord")
    grain = tree.nodes.new("ShaderNodeTexNoise")
    grain.inputs["Scale"].default_value = scale
    grain.inputs["Detail"].default_value = 3.0
    tree.links.new(coord.outputs["Object"], grain.inputs["Vector"])
    color = tree.nodes.new("ShaderNodeValToRGB")
    for stop, pos, gain in zip(color.color_ramp.elements, (.22, .78), (.76, 1.24)):
        stop.position = pos
        stop.color = (*(channel * gain for channel in rgb), 1)
    tree.links.new(grain.outputs["Fac"], color.inputs[0])
    tree.links.new(color.outputs[0], shader.inputs["Base Color"])
    finish = tree.nodes.new("ShaderNodeMapRange")
    finish.inputs["To Min"].default_value = rough - .09
    finish.inputs["To Max"].default_value = rough + .09
    tree.links.new(grain.outputs["Fac"], finish.inputs["Value"])
    tree.links.new(finish.outputs[0], shader.inputs["Roughness"])
    bump = tree.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = .17
    bump.inputs["Distance"].default_value = relief
    tree.links.new(grain.outputs["Fac"], bump.inputs["Height"])
    tree.links.new(bump.outputs[0], shader.inputs["Normal"])
    return mat


def _chamfer(points, cut):
    """Clip profile corners before extrusion, including long angle-iron arrises."""
    pts = [Vector(p) for p in points]
    result = []
    for i, p in enumerate(pts):
        for other in (pts[i - 1], pts[(i + 1) % len(pts)]):
            result.append(p + (other - p).normalized() * cut)
    return result


class _Steelwork:
    def __init__(self, collection, materials):
        self.collection = collection
        self.materials = materials
        self.bm = bmesh.new()

    def face(self, verts, mat, smooth=False):
        f = self.bm.faces.new(verts)
        f.material_index = mat
        f.smooth = smooth

    def shell(self, rings, mat, smooth=False):
        rows = [[self.bm.verts.new(p) for p in ring] for ring in rings]
        self.face(rows[0][::-1], mat)
        for a, b in zip(rows, rows[1:]):
            for i in range(len(a)):
                self.face([a[i-1], a[i], b[i], b[i-1]], mat, smooth)
        self.face(rows[-1], mat)

    def member(self, a, b, width, depth=None, angle=False, guide=(1, 0, 0), mat=0):
        start, end = Vector(a), Vector(b)
        axis = (end - start).normalized()
        guide = Vector(guide)
        if abs(axis.dot(guide.normalized())) > .97:
            guide = Vector((0, 1, 0))
        u = (guide - axis * axis.dot(guide)).normalized()
        v = axis.cross(u)
        w, h = width / 2, (depth or width) / 2
        profile = [(-w, -h), (w, -h), (w, h), (-w, h)]
        if angle:
            t = width * .15
            profile = [(-w, -h), (w, -h), (w, -h+t), (-w+t, -h+t),
                       (-w+t, h), (-w, h)]
        profile = _chamfer(profile, min(w, h) * .08)
        self.shell([[p + u*x + v*y for x, y in profile] for p in (start, end)], mat)

    def pedestal(self, x, y, z, span, height, chamfer, mat):
        rings = []
        for dz, inset in [(0, chamfer), (chamfer, 0),
                          (height-chamfer, 0), (height, chamfer)]:
            a = span / 2 - inset
            outline = _chamfer([(-a,-a), (a,-a), (a,a), (-a,a)], chamfer)
            rings.append([(x+i, y+j, z+dz) for i, j in outline])
        self.shell(rings, mat)

    def turned(self, x, y, profile, mat, sides=16, smooth=True):
        rings = []
        for z, radius in profile:
            rings.append([(x + radius * math.cos(i * math.tau / sides),
                           y + radius * math.sin(i * math.tau / sides), z)
                          for i in range(sides)])
        self.shell(rings, mat, smooth)

    def finish(self, name, provenance="observed"):
        mesh = bpy.data.meshes.new(name)
        for mat in self.materials:
            mesh.materials.append(mat)
        self.bm.normal_update()
        self.bm.to_mesh(mesh)
        self.bm.free()
        mesh.update()
        obj = bpy.data.objects.new(name, mesh)
        self.collection.objects.link(obj)
        obj["c3d_lod"] = "L1"
        obj["c3d_provenance"] = provenance
        self.bm = bmesh.new()


def _radius(z):
    if z <= 34:
        return 4 - 2.9 * (z - .5) / 33.5
    return 1.1 * (41.3 - z) / 7.3


def _corner(k, z):
    x, y = ((-1,-1), (1,-1), (1,1), (-1,1))[k % 4]
    return Vector((x * _radius(z), y * _radius(z), z))


def _foundations(work):
    for x in (-3.85, 3.85):
        for y in (-3.85, 3.85):
            work.pedestal(x, y, 0, 1.30, .70, .055, 2)
            work.pedestal(x, y, .70, .86, .085, .012, 1)
            for dx in (-.32, .32):
                for dy in (-.32, .32):
                    work.turned(x+dx, y+dy, [(.783,.076), (.798,.076),
                                              (.799,.060), (.86,.060)], 1, 6, False)
    work.finish("Pylon | concrete piers and anchor shoes")


def _body(work):
    levels = [.5, 4.5, 8.5, 12.5, 16.5, 20.5, 24.5, 28.5, 32.5, 34,
              36.5, 38.8, 40.8]
    for side in range(4):
        base = _corner(side, .5)
        work.member(base, _corner(side, 34), .19, angle=True,
                    guide=(math.copysign(1, base.x), 0, 0))
        work.member(_corner(side, 34), _corner(side, 40.8), .14, angle=True)
        for bay, (z, top) in enumerate(zip(levels, levels[1:])):
            a, b = _corner(side,z), _corner(side+1,z)
            c, d = _corner(side,top), _corner(side+1,top)
            work.member(a, b, .115, angle=True)
            # Stagger the back strap at each crossing, like a riveted lap joint.
            tangent = (b-a).normalized()
            outward = Vector((tangent.y, -tangent.x, 0))
            offset = outward * (.045 if bay % 2 else -.045)
            work.member(a+offset, d+offset, .10, .055, guide=tangent)
            work.member(b-offset, c-offset, .10, .055, guide=tangent)
            # Broad joint fishplates at panel splices.
            if z < 34:
                work.member(a+outward*.075, a+outward*.075+Vector((0,0,.38)),
                            .27, .033, guide=tangent, mat=1)
        work.member(_corner(side,40.8), (0,0,41.48), .085)
    work.turned(0, 0, [(41.20,.085), (41.53,.085), (41.57,.043),
                        (41.99,.014), (42,.01)], 1, 10)
    work.finish("Pylon | tapered four-face lattice and lightning finial")


def _arms(work):
    for z, reach in ((27,11), (34,8)):
        for sign in (-1,1):
            root = _radius(z)
            # Paired trusses converge to a narrow dead-end yoke.
            tip = reach - .25
            for face in (-1,1):
                upper, lower = [], []
                for t in (0, .25, .5, .75, 1):
                    x = sign * (root + t*(tip-root))
                    y = face * ((1-t)*root + t*.15)
                    upper.append((x, y, z+.06))
                    lower.append((x, y, z-2.6*(1-t)-.10))
                work.member(upper[0], upper[-1], .17, angle=True)
                work.member(lower[0], lower[-1], .15, angle=True)
                for i in range(4):
                    work.member(upper[i], lower[i], .095, angle=True)
                    a,b = ((lower,upper) if i % 2 == 0 else (upper,lower))
                    work.member(a[i], b[i+1], .10, angle=True)
                    work.member(upper[i], (upper[i+1][0], -upper[i+1][1],
                                           upper[i+1][2]), .08, angle=True)
                work.member(upper[-1], lower[-1], .10)
            work.member((sign*tip,-.20,z), (sign*tip,.20,z), .19)
    work.finish("Pylon | triangulated cantilevers")


def _strings(work):
    for z, reach in ((27,11), (34,8)):
        for sign in (-1,1):
            x = sign * (reach-.25)
            work.turned(x, 0, [(z-1.71,.052), (z-.12,.052),
                                (z-.11,.095), (z,.095)], 1)
            for i in range(10):
                base = z - .26 - i*.153
                # Re-entrant drip skirt, rolled rim and raised ceramic boss.
                work.turned(x, 0, [(base,.078), (base+.032,.135),
                                    (base+.012,.211), (base+.026,.236),
                                    (base+.050,.239), (base+.072,.212),
                                    (base+.10,.105), (base+.123,.072)], 3, 24)
            work.member((x,0,z-1.67), (sign*(reach-.035),0,z-1.765), .066, mat=1)
            work.turned(sign*(reach-.035), 0,
                        [(z-1.8,.035), (z-1.72,.035)], 1, 10)
    work.finish("Pylon | porcelain suspension strings and conductor clevises")


def _ladder(work):
    for x in (-.25,.25):
        work.member((x,_radius(1)+.33,1), (x,_radius(34)+.33,34), .053)
    for i in range(95):
        z = 1.25 + i*.345
        y = _radius(z)+.33
        work.member((-.25,y,z), (.25,y,z), .035)
        if i % 10 == 0:
            for sign in (-1,1):
                work.member((sign*.25,y,z), (sign*_radius(z),_radius(z),z), .06)
    work.finish("Pylon | rear climbing ladder and stays", "inferred")


def build_transmission_pylon(ctx, variant=0) -> bpy.types.Collection:
    """Build the unlinked family at the origin. The corridor owns line placement."""
    family = bpy.data.collections.new("TransmissionPylon")
    materials = [
        _material("weathered zinc", (.18,.23,.25), .78, .52, 9, .008),
        _material("galvanized hardware", (.29,.33,.35), .88, .35, 18, .003),
        _material("precast concrete", (.16,.19,.20), 0, .86, 14, .016),
        _material("celadon glaze", (.16,.245,.217), .06, .24, 31, .001),
    ]
    work = _Steelwork(family, materials)
    _foundations(work)
    _body(work)
    _arms(work)
    _strings(work)
    _ladder(work)
    work.bm.free()
    ctx.assets["TransmissionPylon"] = family
    return family
