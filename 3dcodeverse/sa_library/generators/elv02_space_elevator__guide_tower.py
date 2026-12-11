"""Bolted guide pylon for the ELV-02 climbing carriage."""
from math import cos, pi, sin

import bmesh
import bpy
from mathutils import Vector


BAY = 8.5
X = 4.25
Y = 10.25
OX, ZN, DARK, RAIL, PAINT, RED = range(6)


def _metal(name, color, metallic, roughness, emission=0):
    mat = bpy.data.materials.new("GT / " + name)
    mat.diffuse_color = (*color, 1)
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if emission:
        bsdf.inputs["Emission Color"].default_value = (1, .027, .009, 1)
        bsdf.inputs["Emission Strength"].default_value = emission
        return mat
    coord = nodes.new("ShaderNodeTexCoord")
    mottling = nodes.new("ShaderNodeTexNoise")
    mottling.inputs["Scale"].default_value = 2.8
    mottling.inputs["Detail"].default_value = 4
    links.new(coord.outputs["Object"], mottling.inputs["Vector"])
    tint = nodes.new("ShaderNodeValToRGB")
    for el, pos, gain in zip(tint.color_ramp.elements, (.24, .76), (.74, 1.2)):
        el.position = pos
        el.color = (*(v * gain for v in color), 1)
    links.new(mottling.outputs["Fac"], tint.inputs[0])
    links.new(tint.outputs[0], bsdf.inputs["Base Color"])
    wear = nodes.new("ShaderNodeMapRange")
    wear.inputs["To Min"].default_value = roughness - .105
    wear.inputs["To Max"].default_value = roughness + .105
    links.new(mottling.outputs["Fac"], wear.inputs["Value"])
    links.new(wear.outputs["Result"], bsdf.inputs["Roughness"])
    grain = nodes.new("ShaderNodeTexNoise")
    grain.inputs["Scale"].default_value = 115
    links.new(coord.outputs["Object"], grain.inputs["Vector"])
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = .18
    bump.inputs["Distance"].default_value = .006
    links.new(grain.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def _tag(item, lod, provenance="observed"):
    item["c3d_lod"] = lod
    item["c3d_provenance"] = provenance
    return item


class Fabrication:
    """Sweep closed plate, flange and tube profiles into one shop assembly."""

    def __init__(self):
        self.mesh = bmesh.new()

    def sweep(self, a, b, u, v, profile, mat, smooth=False):
        a, b, u, v = map(Vector, (a, b, u, v))
        bm = self.mesh
        offsets = [u * x + v * y for x, y in profile]
        near = [bm.verts.new(a + offset) for offset in offsets]
        far = [bm.verts.new(b + offset) for offset in offsets]
        bm.faces.new(near[::-1]).material_index = mat
        bm.faces.new(far).material_index = mat
        for i in range(len(profile)):
            j = (i + 1) % len(profile)
            wall = bm.faces.new((near[i], near[j], far[j], far[i]))
            wall.material_index = mat
            wall.smooth = smooth

    def plate(self, x, y, z, dx, dy, dz, mat=OX, bevel=.025):
        a, b = dx / 2, dy / 2
        k = min(bevel, a * .45, b * .45)
        section = [(-a+k,-b), (a-k,-b), (a,-b+k), (a,b-k),
                   (a-k,b), (-a+k,b), (-a,b-k), (-a,-b+k)]
        self.sweep((x,y,z), (x,y,z+dz), (1,0,0), (0,1,0), section, mat)

    def pipe(self, a, b, r, mat=ZN, sides=12, smooth=True):
        d = (Vector(b) - Vector(a)).normalized()
        u = d.cross(Vector((0,1,0)) if abs(d.y) < .85 else Vector((1,0,0))).normalized()
        section = [(r*cos(i*2*pi/sides), r*sin(i*2*pi/sides)) for i in range(sides)]
        self.sweep(a, b, u, d.cross(u), section, mat, smooth)

    def girder(self, a, b, normal, mat=OX):
        d = (Vector(b) - Vector(a)).normalized()
        v = Vector(normal)
        u = v.cross(d).normalized()
        # Rolled I section, .56 deep and .27 across its flanges.
        h, w, t, f = .28, .135, .032, .056
        section = [(-h,-w), (-h+f,-w), (-h+f,-t), (h-f,-t),
                   (h-f,-w), (h,-w), (h,w), (h-f,w), (h-f,t),
                   (-h+f,t), (-h+f,w), (-h,w)]
        self.sweep(a, b, u, v, section, mat)

    def finish(self, name, col, mats, lod, provenance="observed"):
        mesh = bpy.data.meshes.new(name)
        bmesh.ops.recalc_face_normals(self.mesh, faces=list(self.mesh.faces))
        self.mesh.to_mesh(mesh)
        self.mesh.free()
        for mat in mats:
            mesh.materials.append(mat)
        mesh.update()
        obj = _tag(bpy.data.objects.new(name, mesh), lod, provenance)
        col.objects.link(obj)
        return obj


def _columns(g):
    for x in (-X, X):
        for y in (-Y, Y):
            g.plate(x,y,0,1.38,1.4,BAY,DARK,.085)
            for s in (-1,1):
                g.plate(x,y+s*.705,.018,1.5,.09,BAY-.036,OX)
                g.plate(x+s*.708,y,.018,.084,1.28,BAY-.036,OX)
            g.plate(x,y,.11,1.5,1.5,.18,ZN,.065)


def _truss(g, reverse, portal, detailed):
    _columns(g)
    sense = -1 if reverse else 1
    for s in (-1,1):
        x, y = s*X, s*Y
        g.girder((x,-Y,.34),(x,Y,.34),(1,0,0))
        g.girder((-X,y,.34),(X,y,.34),(0,1,0))
        g.girder((-sense*X,y,.40),(sense*X,y,BAY-.39),(0,1,0))
        foot, crown = (.4, BAY-.39) if reverse else (BAY-.39, .4)
        if portal:
            # Bay starts at 17 m. The header soffit is z=22.63.
            g.girder((x,-Y,5.91),(x,Y,5.91),(1,0,0),ZN)
            for j in (-1,1):
                g.girder((x,j*Y,.42),(x,j*2.12,5.91),(1,0,0))
                g.girder((x,j*2.12,.42),(x,j*2.12,5.91),(1,0,0))
                g.girder((x,j*Y,8.10),(x,j*2.12,5.91),(1,0,0))
        else:
            for j in (-1,1):
                g.girder((x,j*Y,foot),(x,0,crown),(1,0,0))
        # Front and rear fishplates lap the flange. Bolts sit on the free face.
        for j in (-1,1):
            face_y = y + s*(.22 if not reverse else -.22)
            px = j*(X-.89)
            plate = [(-.57,0),(.57,0),(.57,.64),(.21,1.04),(-.57,1.04)]
            g.sweep((px,face_y,.065),(px,face_y+s*.075,.065),
                    (j,0,0),(0,0,1),plate,ZN)
            if detailed:
                for bx in (-.37,.03,.37):
                    for bz in (.24,.58):
                        g.pipe((px+bx,face_y+s*.075,bz),(px+bx,face_y+s*.137,bz),
                               .081,DARK,6,False)
        if detailed:
            for j in (-1,1):
                yy = j*(Y-.97)
                xx = x + s*sense*.19
                g.sweep((xx,yy,.11),(xx+s*sense*.08,yy,.11),
                        (0,j,0),(0,0,1),[(-.73,0),(.66,0),(.66,1.15),
                                         (.05,1.15),(-.73,.53)],ZN)
                for offset in (-.42,.04,.42):
                    for h in (.32,.58):
                        g.pipe((xx+s*sense*.08,yy+offset,h),
                               (xx+s*sense*.14,yy+offset,h),.078,DARK,6,False)


def _landing(g, detailed):
    # Two narrow galleries on the front return; the east end has ladder access.
    for x in (-2.74, 2.15):
        g.plate(x,-8.08,.14,.12,2.42,.29,DARK)
    for y in (-9.28,-6.88):
        g.girder((-3.55,y,.34),(2.95,y,.34),(0,1,0))
        g.plate(-.30,y,.52,6.58,.079,.24,ZN)
    if detailed:
        for i in range(55):
            g.plate(-3.52+i*.119,-8.08,.52,.028,2.40,.105,ZN,.005)
        for y in (-8.8,-8.12,-7.46):
            g.plate(-.30,y,.53,6.52,.025,.067,DARK,.005)
    else:
        g.plate(-.30,-8.08,.52,6.52,2.4,.1,OX)
    for y in (-6.88,-9.28):
        for x in (-3.52,-1.35,.82,2.93):
            g.pipe((x,y,.59),(x,y,1.70),.043,ZN,8)
        for h in (1.15,1.70):
            g.pipe((-3.54,y,h),(2.96,y,h),.036,ZN,8)
    for x in (3.14,3.80):
        g.pipe((x,-8.18,0),(x,-8.18,BAY),.046,ZN,8)
    for i in range(25):
        h = .18 + i*.34
        g.pipe((3.14,-8.18,h),(3.8,-8.18,h),.027,DARK,8)
    for h in (1.5,5.75):
        g.plate(3.47,-8.79,h,.78,1.32,.089,OX)


def _service(g, detailed):
    # Back-face ladder tray with offset feeders and stand-offs.
    for x in (-2.24,-1.32):
        g.plate(x,9.7,0,.075,.24,BAY,ZN)
    for i in range(11 if detailed else 5):
        h = (i+.35)*BAY/(11 if detailed else 5)
        g.plate(-1.78,9.72,h,.96,.12,.065,OX)
    for x, r in ((-2.02,.108),(-1.73,.08),(-1.52,.053)):
        g.pipe((x,9.65,0),(x,9.65,BAY),r,DARK,10)
    # Pair of channel cleats spans between column cheeks behind the pipe rack.
    for h in (1.27,6.96):
        g.girder((-X,-10.02,h),(X,-10.02,h),(0,1,0))
    for x, r in ((-2.59,.14),(1.72,.21),(2.71,.325)):
        g.pipe((x,-10.54,0),(x,-10.54,BAY),r,ZN,16)
        for h in (1.24,1.53,6.95):
            g.pipe((x,-10.54,h),(x,-10.54,h+.125),r+.052,OX,16)
        for h in (1.28,6.96):
            g.plate(x,-10.16,h,r*1.5,.68,.26,DARK)
    for y in (-5.6,5.6):
        for h in (.28,6.92):
            g.plate(-4.09,y,h,1.12,.94,.21,OX)
            g.plate(-3.60,y,h-.28,.15,1.04,.75,ZN)


def _fixed_hardware(col, mats):
    g = Fabrication()
    for y in (-5.6,5.6):
        # The crown is flush with the tower's negative-X limit.
        g.plate(-4.44,y,0,.24,.89,340,DARK)
        g.plate(-4.62,y,0,.20,.26,340,ZN)
        g.plate(-4.845,y,0,.31,.44,340,RAIL,.069)
    for x in (-X,X):
        for y in (-Y,Y):
            sx, sy = (1 if x>0 else -1), (1 if y>0 else -1)
            g.plate(x-sx*.60,y-sy*.55,0,2.70,2.60,.28,ZN,.16)
            g.plate(x-sx*.39,y-sy*.34,.28,2.28,2.18,.45,DARK,.14)
            g.plate(x-sx*.18,y-sy*.17,.73,1.86,1.84,.67,OX,.10)
            for ax,ay in ((1.66,1.53),(1.67,-.35),(-.36,1.57)):
                xx, yy = x-sx*ax, y-sy*ay
                g.pipe((xx,yy,.28),(xx,yy,.48),.139,DARK,6,False)
    g.finish("Continuous guide heads & anchor stools",col,mats,"L2")
    # Bent drain take-offs inside the front return, tangent to the downcomers.
    g = Fabrication()
    for x,r,z in ((-2.59,.14,1.9),(1.72,.21,2.8),(2.71,.325,4.0)):
        radius = r*2.7
        path = [(x,-10.54+radius*(1-cos(i*pi/16)),z-radius*sin(i*pi/16))
                for i in range(9)]
        path.append((x,-8.65,z-radius))
        for a,b in zip(path,path[1:]):
            g.pipe(a,b,r*.83,ZN,16)
        g.pipe((x,-8.94,z-radius),(x,-8.82,z-radius),r*1.11,OX,16)
    g.finish("Drain manifold returns",col,mats,"L2","inferred")


def build_guide_tower(ctx, variant=0) -> bpy.types.Collection:
    col = _tag(bpy.data.collections.new("GuideTower"),"L2")
    mats = [_metal("Oxide steel",(.085,.117,.115),.72,.57),
            _metal("Flaked zinc",(.31,.34,.32),.76,.42),
            _metal("Dark recess",(.035,.048,.047),.55,.62),
            _metal("Drawn rail",(.54,.59,.56),.84,.28),
            _metal("Ochre enamel",(.49,.27,.065),.38,.42),
            _metal("Clearance glass",(.52,.042,.025),.15,.24,5)]
    _fixed_hardware(col,mats)
    templates = {}
    for index in range(40):
        detail, reverse, portal = index < 16, bool(index % 2), index == 2
        key = detail, reverse, portal
        lod = "L2" if detail else "L1"
        if key not in templates:
            template = _tag(bpy.data.collections.new(
                "GuideTower • %s panel %s%s" % (lod, int(reverse), " portal" if portal else "")),lod)
            frame = Fabrication()
            _truss(frame,reverse,portal,detail)
            frame.finish("Plated columns and rolled truss",template,mats,lod)
            access = Fabrication()
            _landing(access,detail)
            access.finish("Inspection gallery",template,mats,lod)
            service = Fabrication()
            _service(service,detail)
            service.finish("Feeders and service risers",template,mats,lod,"inferred")
            templates[key] = template
        bay = _tag(bpy.data.objects.new("GT • bay %02d" % (index+1),None),lod)
        bay.instance_type = 'COLLECTION'
        bay.instance_collection = templates[key]
        bay.empty_display_size = .4
        bay.location.z = index * BAY
        col.objects.link(bay)
    # Cast bases, protective hoods, and inset ruby signal lenses.
    body, lights = Fabrication(), Fabrication()
    for index in range(3,40,4):
        z = index*BAY+7.3
        body.plate(-4.73,-9.23,z-.20,.37,.70,.4,DARK)
        body.plate(-4.73,-9.23,z+.18,.48,.77,.063,ZN)
        body.pipe((-4.86,-9.17,z),(-4.937,-9.17,z),.126,PAINT,16)
        lights.pipe((-4.937,-9.17,z),(-4.989,-9.17,z),.08,RED,16)
    body.finish("Clearance signal housings",col,mats,"L2")
    lights.finish("Red clearance signals",col,mats,"L2")["c3d_emissive"] = True
    return col
