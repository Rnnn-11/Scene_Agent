"""ELV-02 telescoping apron access span. All dimensions are in metres."""
from math import cos, pi, sin

import bmesh
import bpy
from mathutils import Vector


STEEL, RAIL, YELLOW, TREAD, FASTENER, AMBER = range(6)


def _finish(name, color, metallic, roughness, glow=False):
    mat = bpy.data.materials.new("Access span / " + name)
    mat.diffuse_color = (*color, 1)
    nodes = mat.node_tree.nodes
    connect = mat.node_tree.links.new
    shader = nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = (*color, 1)
    shader.inputs["Metallic"].default_value = metallic
    shader.inputs["Roughness"].default_value = roughness
    if glow:
        shader.inputs["Emission Color"].default_value = (1, .31, .037, 1)
        shader.inputs["Emission Strength"].default_value = 3
        return mat

    coords = nodes.new("ShaderNodeTexCoord")
    patina = nodes.new("ShaderNodeTexNoise")
    patina.inputs["Scale"].default_value = 3.8
    patina.inputs["Detail"].default_value = 4
    connect(coords.outputs["Object"], patina.inputs["Vector"])
    tint = nodes.new("ShaderNodeValToRGB")
    for elem, position, gain in zip(tint.color_ramp.elements, (.2, .8), (.78, 1.18)):
        elem.position = position
        elem.color = (*(c * gain for c in color), 1)
    connect(patina.outputs["Fac"], tint.inputs[0])
    connect(tint.outputs[0], shader.inputs["Base Color"])
    wear = nodes.new("ShaderNodeMapRange")
    wear.inputs["To Min"].default_value = roughness - .1
    wear.inputs["To Max"].default_value = roughness + .1
    connect(patina.outputs["Fac"], wear.inputs["Value"])
    connect(wear.outputs[0], shader.inputs["Roughness"])
    grain = nodes.new("ShaderNodeTexNoise")
    grain.inputs["Scale"].default_value = 160
    connect(coords.outputs["Object"], grain.inputs["Vector"])
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = .0014
    bump.inputs["Strength"].default_value = .21
    connect(grain.outputs["Fac"], bump.inputs["Height"])
    connect(bump.outputs["Normal"], shader.inputs["Normal"])
    return mat


def _tag(owner, source):
    owner["c3d_lod"] = "L1"
    owner["c3d_provenance"] = source


class _Shop:
    """Collect related fabrications into a single mesh with shared finishes."""

    def __init__(self, collection, materials):
        self.collection = collection
        self.materials = materials
        self.bm = bmesh.new()

    def face(self, vertices, material, smooth=False):
        face = self.bm.faces.new(vertices)
        face.material_index = material
        face.smooth = smooth

    def sweep(self, a, b, u, v, profile, material, smooth=False):
        a, b, u, v = map(Vector, (a, b, u, v))
        if u.cross(v).dot(b - a) < 0:
            profile = profile[::-1]
        offsets = [u * x + v * y for x, y in profile]
        near = [self.bm.verts.new(a + d) for d in offsets]
        far = [self.bm.verts.new(b + d) for d in offsets]
        self.face(near[::-1], material)
        self.face(far, material)
        for i in range(len(near)):
            j = (i + 1) % len(near)
            self.face((near[i], near[j], far[j], far[i]), material, smooth)

    def member(self, a, b, profile, material, smooth=False):
        axis = (Vector(b) - Vector(a)).normalized()
        ref = Vector((0, 1, 0)) if abs(axis.y) < .95 else Vector((1, 0, 0))
        v = axis.cross(ref).normalized()
        self.sweep(a, b, v.cross(axis), v, profile, material, smooth)

    def tube(self, a, b, radius, material, sides=12):
        section = [(radius * cos(2*pi*i/sides), radius * sin(2*pi*i/sides))
                   for i in range(sides)]
        self.member(a, b, section, material, sides >= 10)

    def plate(self, x, y, z, dx, dy, dz, material):
        self.member((x-dx/2, y, z), (x+dx/2, y, z),
                    _rect(dy, dz), material)

    def release(self, name, source="observed", bevel=0, emissive=False):
        mesh = bpy.data.meshes.new("Span / " + name)
        self.bm.to_mesh(mesh)
        self.bm.free()
        self.bm = bmesh.new()
        obj = bpy.data.objects.new(mesh.name, mesh)
        self.collection.objects.link(obj)
        for mat in self.materials:
            mesh.materials.append(mat)
        _tag(obj, source)
        if emissive:
            obj["c3d_emissive"] = True
        if bevel:
            mod = obj.modifiers.new("Broken fabrication edges", "BEVEL")
            mod.width = bevel
            mod.segments = 2
            mod.harden_normals = True


def _rect(w, h):
    return [(-w/2, -h/2), (w/2, -h/2), (w/2, h/2), (-w/2, h/2)]


def _channel(width, depth, t):
    """Cold-formed lipped channel, with both flange tips returned."""
    w, h = width/2, depth/2
    lip = depth * .24
    return [(-w, -h), (w, -h), (w, -h+lip), (w-t, -h+lip),
            (w-t, -h+t), (-w+t, -h+t), (-w+t, h-t), (w-t, h-t),
            (w-t, h-lip), (w, h-lip), (w, h), (-w, h)]


def _side_frames(shop):
    for sign in (-1, 1):
        y = sign * 1.36
        for z in (.125, 1.725):
            # Return the flanges towards the inside of the walkway.
            section = _channel(.24, .25, .024)
            if sign > 0:
                section = [(-u, v) for u, v in reversed(section)]
            shop.member((-6, y, z), (6, y, z), section, STEEL)
        for bay in range(6):
            x = -6 + 2*bay
            for a, b in (((x+.045, y, 1.68), (x+1, y, .165)),
                         ((x+1, y, .165), (x+1.955, y, 1.68))):
                shop.member(a, b, _channel(.13, .145, .013), STEEL)
        for x in (-5.91, 5.91):
            shop.member((x, y, .12), (x, y, 1.72), _rect(.16, .14), STEEL)
    shop.release("Warren webs and rolled chords", bevel=.004)

    for sign in (-1, 1):
        y = sign*1.48
        for k in range(13):
            x = k-6
            upper = k % 2 == 0
            z = 1.81 if upper else .04
            d = -1 if upper else 1
            # Clip the two end gussets flush with the module joint.
            wide_l, wide_r = max(-6, x-.34), min(6, x+.34)
            tip_l, tip_r = max(-6, x-.09), min(6, x+.09)
            outline = [(wide_l, z), (wide_r, z), (wide_r, z+d*.10),
                       (tip_r, z+d*.38), (tip_l, z+d*.38), (wide_l, z+d*.10)]
            # End cuts can contain collinear edges along the cut plane.
            if d < 0:
                outline.reverse()
            shop.sweep((0,y,0), (0,y+sign*.012,0), (1,0,0), (0,0,1),
                       outline, STEEL)
            for dx, dz in ((-.245,.065),(-.105,.065),(.105,.065),(.245,.065),
                           (-.072,.22),(.072,.22)):
                if abs(x+dx) < 5.99:
                    shop.tube((x+dx,y+sign*.012,z+d*dz),
                              (x+dx,y+sign*.020,z+d*dz), .025, FASTENER, 8)
    shop.release("Clipped fishplates and rivets", bevel=.002)


def _bearers(shop):
    for i in range(13):
        x = max(-5.94, min(5.94, i-6))
        shop.member((x,-1.49,1.946), (x,1.49,1.946),
                    _channel(.12,.192,.013), STEEL)
    for y in (-1.44,-.72,0,.72,1.44):
        shop.member((-6,y,2.052), (6,y,2.052), _rect(.075,.060), STEEL)
    shop.release("Floor beams and longitudinal seats", bevel=.003)
    for i in range(6):
        x = -5.90 + 2*i
        for s in (-1, 1):
            z = .23 + .019*s
            shop.member((x,1.31*s,z), (x+1.80,-1.31*s,z), _rect(.056,.018), STEEL)
    shop.release("Underfloor sway ties", "inferred", .002)


def _floor(shop):
    # Six removable plates with punched obround slots. Share the lattice
    # vertices within each plate so the top skin is continuous at cell edges.
    for bay in range(6):
        cache = {}
        def point(x, y, z):
            key = (round(x,6), round(y,6), z)
            if key not in cache:
                cache[key] = shop.bm.verts.new(key)
            return cache[key]

        for i in range(8):
            for j in range(24):
                w, h = 1.992/16, 3/48
                cx = -6 + 2*bay + .004 + (2*i+1)*w
                cy = -1.5 + (2*j+1)*h
                outer = [(w,0),(w,h),(0,h),(-w,h),(-w,0),(-w,-h),(0,-h),(w,-h)]
                slot = [(.082,0),(.067,.018),(0,.018),(-.067,.018),
                        (-.082,0),(-.067,-.018),(0,-.018),(.067,-.018)]
                rings = [[point(cx+x,cy+y,z) for x,y in loop]
                         for z in (2.10,2.08) for loop in (outer,slot)]
                top,hole,base,lower = rings
                for k in range(8):
                    n = (k+1)%8
                    shop.face((top[k],top[n],hole[n],hole[k]), TREAD)
                    shop.face((base[n],base[k],lower[k],lower[n]), TREAD)
                    shop.face((hole[k],hole[n],lower[n],lower[k]), TREAD)
                    if ((i==7 and k in (7,0)) or (j==23 and k in (1,2)) or
                        (i==0 and k in (3,4)) or (j==0 and k in (5,6))):
                        shop.face((top[n],top[k],base[k],base[n]), TREAD)
    shop.release("Slotted deck cassettes")


def _guards(shop):
    for s in (-1, 1):
        y = s*1.416
        for z in (2.674, 3.1725):
            shop.tube((-6,y,z),(6,y,z),.0275,RAIL,16)
        for i in range(8):
            x = -5.25 + 1.5*i
            shop.plate(x,y,2.115,.12,.14,.03,STEEL)
            shop.tube((x,y,2.127),(x,y,3.171),.031,RAIL)
            shop.tube((x,y,2.13),(x,y,2.257),.047,STEEL)
        for i in range(6):
            x = -5+2*i
            shop.plate(x,s*1.478,2.20,1.99,.018,.20,STEEL)
            shop.plate(x,s*1.478,2.296,1.99,.028,.012,YELLOW)
            for j in range(20):
                cx = x-.95+j*.1
                lean = .022 if j%2 else -.022
                shop.member((cx-lean,s*1.488,2.146), (cx+lean,s*1.488,2.249),
                            _rect(.006,.017), RAIL)
    shop.release("Pipe guards and checker toe boards", bevel=.0018)


def _work_lamps(shop):
    for x in (-4.5,4.5):
        y = 1.40
        shop.plate(x,y-.052,2.708,.12,.12,.09,STEEL)
        shop.tube((x-.102,y,2.75),(x+.102,y,2.75),.061,STEEL,16)
        for dx in (-.088,.088):
            shop.tube((x+dx-.012,y,2.75),(x+dx+.012,y,2.75),.083,FASTENER,16)
        for angle in (0, pi/2, pi, 3*pi/2):
            yy, zz = y+.076*cos(angle), 2.75+.076*sin(angle)
            shop.tube((x-.083,yy,zz),(x+.083,yy,zz),.005,RAIL,8)
    shop.release("Work lamp cages")
    for x in (-4.5,4.5):
        shop.tube((x-.079,1.4,2.75),(x+.079,1.4,2.75),.070,AMBER,20)
    shop.release("Amber work lamp lenses", emissive=True)


def build_access_span(ctx, variant=0) -> bpy.types.Collection:
    collection = bpy.data.collections.new("AccessSpan")
    _tag(collection, "observed")
    materials = [
        _finish("Oxidized structural steel", (.12,.155,.15), .7,.54),
        _finish("Worn rail", (.4,.42,.37), .68,.41),
        _finish("Safety ochre", (.55,.34,.065), .24,.62),
        _finish("Graphite nonslip plate", (.075,.091,.088), .62,.63),
        _finish("Blackened fasteners", (.19,.205,.193), .79,.46),
        _finish("Amber glass", (.68,.265,.054), .10,.25, True),
    ]
    shop = _Shop(collection, materials)
    _side_frames(shop)
    _bearers(shop)
    _floor(shop)
    _guards(shop)
    _work_lamps(shop)
    shop.bm.free()
    return collection
