"""Six-axle polar freight tractor and integral lighting, in local metres."""
from functools import lru_cache
from math import cos, pi, radians, sin

import bmesh
import bpy
from mathutils import Vector


def _finish(name, rgb, metal, rough, dirt=0.23, glow=0):
    template = bpy.data.materials.get("Material")
    if (template and template.node_tree and
            any(n.type == 'BSDF_PRINCIPLED' for n in template.node_tree.nodes)):
        mat = template.copy()
        mat.name = "AT / " + name
    else:
        mat = bpy.data.materials.new("AT / " + name)
    mat.diffuse_color = (*rgb, 1)
    mat.metallic, mat.roughness = metal, rough
    if mat.node_tree is None:  # Older preview hosts use viewport material values.
        return mat
    nodes, link = mat.node_tree.nodes, mat.node_tree.links.new
    bs = next(n for n in nodes if n.type == 'BSDF_PRINCIPLED')
    bs.inputs["Metallic"].default_value = metal
    bs.inputs["Base Color"].default_value = (*rgb, 1)
    bs.inputs["Roughness"].default_value = rough
    if glow:
        bs.inputs["Emission Color"].default_value = (*rgb, 1)
        bs.inputs["Emission Strength"].default_value = glow
        return mat
    coords = nodes.new("ShaderNodeTexCoord")
    def noise(scale, detail):
        n = nodes.new("ShaderNodeTexNoise")
        n.inputs["Scale"].default_value = scale
        n.inputs["Detail"].default_value = detail
        link(coords.outputs["Object"], n.inputs["Vector"])
        return n.outputs["Fac"]
    patina = noise(4.7, 4)
    ramp = nodes.new("ShaderNodeValToRGB")
    lo, hi = ramp.color_ramp.elements
    lo.position, hi.position = 0.24, 0.76
    lo.color = tuple(max(0.021, c * (1 - dirt)) for c in rgb) + (1,)
    hi.color = tuple(min(.89, c * (1 + dirt) + dirt * .024) for c in rgb) + (1,)
    link(patina, ramp.inputs[0])
    link(ramp.outputs[0], bs.inputs["Base Color"])
    r = nodes.new("ShaderNodeMapRange")
    r.inputs["To Min"].default_value = max(.08, rough - .1)
    r.inputs["To Max"].default_value = min(.98, rough + .1)
    link(patina, r.inputs[0])
    link(r.outputs[0], bs.inputs["Roughness"])
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = .17
    bump.inputs["Distance"].default_value = .007 * dirt
    link(noise(165, 2), bump.inputs["Height"])
    link(bump.outputs[0], bs.inputs["Normal"])
    return mat


@lru_cache(maxsize=192)
def _block(size, chamfer):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1)
    for v in bm.verts:
        v.co = tuple(v.co[i] * size[i] for i in range(3))
    bmesh.ops.bevel(bm, geom=list(bm.edges), offset=min(chamfer, min(size)*.35),
                    segments=2, affect='EDGES')
    bm.verts.index_update()
    verts = [tuple(v.co) for v in bm.verts]
    faces = [tuple(v.index for v in f.verts) for f in bm.faces]
    bm.free()
    return verts, faces


class _Parts:
    """Batch disconnected machined parts by assembly while retaining material slots."""
    def __init__(self, collection):
        self.collection = collection
        self.verts, self.faces, self.slots, self.indices, self.smooth = [], [], [], [], []

    def add(self, verts, faces, mat, smooth=False):
        start = len(self.verts)
        self.verts.extend(verts)
        if mat not in self.slots:
            self.slots.append(mat)
        index = self.slots.index(mat)
        for face in faces:
            self.faces.append(tuple(start+i for i in face))
            self.indices.append(index)
            self.smooth.append(smooth)

    def box(self, center, size, mat, bevel=.024):
        verts, faces = _block(tuple(size), bevel)
        self.add([Vector(center)+Vector(v) for v in verts], faces, mat)

    def rings(self, rings, mat, smooth=False):
        n, k = len(rings[0]), len(rings)
        faces = [tuple(reversed(range(n))), tuple(range((k-1)*n, k*n))]
        faces.extend((j*n+i, j*n+(i+1)%n, (j+1)*n+(i+1)%n, (j+1)*n+i)
                     for j in range(k-1) for i in range(n))
        self.add([v for ring in rings for v in ring], faces, mat, smooth)

    def pipe(self, a, b, r, mat, n=12, r2=None):
        axis = (Vector(b)-Vector(a)).normalized()
        u = axis.cross(Vector((0,0,1) if abs(axis.z)<.9 else (1,0,0))).normalized()
        v = axis.cross(u)
        self.rings([[Vector(c)+rad*(u*cos(2*pi*i/n)+v*sin(2*pi*i/n)) for i in range(n)]
                    for c,rad in ((a,r),(b,r if r2 is None else r2))], mat, True)

    def slab(self, outline, offset, mat):
        self.rings([outline, [Vector(p)+Vector(offset) for p in outline]], mat)

    def finish(self, name, provenance="observed", emissive=False):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(self.verts, [], self.faces)
        for mat in self.slots:
            mesh.materials.append(mat)
        for face, idx, smooth in zip(mesh.polygons, self.indices, self.smooth):
            face.material_index, face.use_smooth = idx, smooth
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        bm.to_mesh(mesh)
        bm.free()
        obj = bpy.data.objects.new(name, mesh)
        self.collection.objects.link(obj)
        _tag(obj, provenance, emissive)
        self.verts, self.faces, self.slots, self.indices, self.smooth = [], [], [], [], []
        return obj


def _tag(obj, provenance="observed", emissive=False):
    obj["c3d_lod"], obj["c3d_provenance"] = "L2", provenance
    if emissive:
        obj["c3d_emissive"] = True


def build_arctic_transport(ctx, variant=0) -> bpy.types.Collection:
    col = bpy.data.collections.new("ArcticTransport")
    p = _Parts(col)
    box, rod = p.box, p.pipe
    armor = _finish("Graphite manganese steel", (.062,.082,.095),.72,.46)
    dark = _finish("Undercarriage phosphate", (.026,.034,.037),.65,.62)
    red = _finish("Faded red oxide", (.19,.055,.042),.45,.59,.46)
    steel = _finish("Burnished hardware", (.29,.33,.35),.88,.35)
    cargo = _finish("Blue grey freight enamel", (.085,.127,.145),.53,.58,.48)
    rubber = _finish("Studless winter compound", (.019,.021,.024),0,.89,.32)
    frost = _finish("Salt and compacted snow", (.42,.52,.55),.06,.81,.65)
    ink = _finish("Weathered ivory stencil", (.39,.43,.41),.16,.68)
    glass = _finish("Polar laminated glass", (.028,.052,.065),.25,.21,.05)
    lamp = _finish("Amber projector", (1,.39,.075),.08,.22,glow=11)
    marker = _finish("Clearance lamps", (1,.39,.075),.1,.29,glow=3)
    stations = (-5.42,-3.32,-1.22,1.04,3.25,5.43)

    for s in (-1,1):
        box((s*.97,0,1.15),(.27,12.8,.43),dark)
    for y in stations:
        box((0,y,1.35),(2.48,.24,.22),armor)
        rod((-1.78,y,.93),(1.78,y,.93),.15,dark)
        rod((0,y-.31,.93),(0,y+.31,.93),.32,armor,12,.24)
        for s in (-1,1):
            for j in range(4):
                box((s*1.19,y,1.06+j*.058),(.25,.88+j*.18,.054),dark,.009)
    box((0,-4.55,.89),(1.62,2.88,.15),armor,.05)
    p.finish("AT • axle housings and ladder frame","inferred")

    # One shared wheel mesh. The outermost tread corners sit on the rolling circle.
    profile = [(-.445,.40),(-.442,.59),(-.412,.74),(-.35,.836),
               (-.285,.861),(.285,.861),(.35,.836),(.412,.74),(.442,.59),(.445,.40)]
    p.rings([[(x,r*cos(2*pi*j/68),r*sin(2*pi*j/68)) for j in range(68)]
             for x,r in profile],rubber,True)
    for s in (-1,1):
        for x1,x2,r,r2,m in ((.423,.449,.438,.421,dark),(.449,.464,.372,.352,armor),
                              (.464,.493,.225,.203,cargo),(.493,.508,.14,.13,dark)):
            rod((s*x1,0,0),(s*x2,0,0),r,m,32,r2)
        for j in range(10):
            a = 2*pi*j/10
            y,z = .282*cos(a),.282*sin(a)
            rod((s*.465,y,z),(s*.489,y,z),.034,steel,6)
        for j in range(34):
            a = 2*pi*j/34 + (.032 if s==1 else 0)
            outline = [(s*.022,-.049,.923),(s*.30,.015,.93),(s*.394,.051,.881),
                       (s*.394,.127,.881),(s*.30,.093,.93),(s*.022,.032,.923)]
            p.rings([[(x,(r-dr)*cos(a+da),(r-dr)*sin(a+da)) for x,da,r in outline]
                     for dr in (.083,0)],rubber)
    wheel = p.finish("AT • traction wheel 01")
    for j,(y,s) in enumerate((y,s) for y in stations for s in (-1,1)):
        ob = wheel if j==0 else wheel.copy()
        if j:
            ob.name = f"AT • traction wheel {j+1:02}"
            col.objects.link(ob)
        ob.location = (s*1.78,y,.93)

    # Narrow lower footwell leaves the leading wheel shoulders visible.
    box((0,-4.72,1.77),(3.0,3.85,.64),dark,.12)
    outline = [(-6.65,2.08),(-6.65,2.83),(-6.46,3.05),(-5.98,4.51),
               (-5.75,4.84),(-3.03,4.88),(-2.70,4.53),(-2.70,2.12)]
    p.slab([(-2.16,y,z) for y,z in outline],(4.32,0,0),armor)
    for s in (-1,1):
        side = lambda yz,x: [(s*x,y,z) for y,z in yz]
        door = [(-5.85,4.48),(-3.81,4.54),(-3.64,4.29),(-3.68,2.16),
                (-4.91,2.16),(-5.31,2.37),(-6.23,2.44),(-6.23,3.03)]
        p.slab(side(door,2.16),(s*.056,0,0),red)
        window = [(-5.79,4.37),(-3.89,4.41),(-3.85,3.28),(-6.10,3.23)]
        p.slab(side(window,2.217),(s*.012,0,0),rubber)
        for front,back in ((-5.72,-4.62),(-4.53,-3.96)):
            pts = [(front,4.30),(back,4.33),(back,3.36),(front-(.29 if front< -5 else 0),3.32)]
            p.slab(side(pts,2.23),(s*.008,0,0),glass)
        box((s*2.244,-3.96,3.01),(.06,.34,.085),dark)
        rod((s*2.19,-5.65,3.4),(s*2.335,-5.84,3.79),.034,steel)
        box((s*2.335,-5.83,3.92),(.13,.28,.45),dark,.052)
        for yl in (-4.36,-2.64):
            box((s*2.01,yl,1.48),(.58,.65,.14),armor)
        # Sectioned mud wings over each front tire.
        for y in stations[:2]:
            angles = [radians(a) for a in (24,45,68,90,112,135,156)]
            wing = [(y+r*cos(a),.93+r*sin(a)) for r,seq in
                    ((1.02,angles),(1.14,reversed(angles))) for a in seq]
            p.slab(side(wing,1.53),(s*.77,0,0),armor)
        rod((s*2.10,-6.60,1.83),(s*2.10,-6.48,3.20),.095,dark)
        rod((s*2.10,-6.48,3.20),(s*1.99,-5.94,4.87),.095,dark)
        rod((s*1.99,-5.94,4.87),(s*1.75,-5.64,5.105),.095,dark)
        rod((s*1.75,-5.64,5.105),(s*1.88,-3.04,4.92),.095,dark)
    rod((-1.75,-5.64,5.105),(1.75,-5.64,5.105),.095,dark)
    def wy(z):
        return -6.49+(z-3.0)*.48/1.46
    for s in (-1,1):
        for pad,m,offset in ((0,rubber,-.008),(.055,glass,-.027)):
            corners = [(s*(.063+pad),3.04+pad),(s*(1.93-pad),3.04+pad),
                       (s*(1.80-pad),4.45-pad),(s*(.063+pad),4.45-pad)]
            p.slab([(x,wy(z)+offset,z) for x,z in corners],(0,-.023,0),m)
        for (x,z),(xx,zz),r in [((1.48,3.04),(.81,3.30),.024),
                                 ((1.19,3.24),(.43,3.36),.036)]:
            rod((s*x,wy(z)-.085,z),(s*xx,wy(zz)-.085,zz),r,dark,8)
    box((0,-6.70,2.48),(1.96,.26,1.04),armor,.078)
    box((0,-6.843,2.5),(1.72,.046,.76),dark)
    for j in range(8):
        box((0,-6.88,2.17+j*.096),(1.66,.060,.038),cargo,.009)
    for x in (-.80,0,.80):
        box((x,-6.90,2.50),(.034,.031,.73),armor,.008)
    box((0,-6.78,1.56),(4.36,.44,.48),armor,.11)
    for s in (-1,1):
        box((s*1.63,-6.72,1.77),(.96,.27,.52),dark,.08)
        box((s*1.63,-6.849,1.77),(.70,.047,.32),steel,.04)
        for x in (1.32,1.94):
            box((s*x,-6.91,1.77),(.036,.05,.34),armor,.01)
        rod((s*.94,-6.92,1.71),(s*.94,-6.92,2.89),.066,dark)
        for z in (2.05,2.84):
            rod((s*.96,-6.92,z),(s*2.07,-6.82,z),.061,armor)
        # Open towing shackle with captured cross pin.
        for x in (.53,.74):
            box((s*x,-6.81,1.33),(.085,.30,.24),dark)
        rod((s*.47,-6.91,1.27),(s*.80,-6.91,1.27),.072,steel,8)
        box((s*1.49,-5.88,4.81),(.33,.34,.15),dark,.047)
    p.finish("AT • forward control cab and brush cage")

    # Folded sheet, full-length top and bottom channels, ISO lifting blocks.
    box((0,2.2,1.78),(4.13,9.30,.21),dark)
    box((0,2.2,4.94),(4.42,9.12,.15),cargo)
    for s in (-1,1):
        sheet = []
        for j in range(34):
            y = -2.26+j*.26
            sheet.extend([(s*x,y+dy,2.04) for dy,x in
                          ((0,2.155),(.045,2.155),(.099,2.222),(.194,2.222),(.248,2.155))])
        for a,b in zip(sheet,sheet[1:]):
            p.add([a,b,(b[0],b[1],4.83),(a[0],a[1],4.83)],[(0,1,2,3)],cargo)
        for z in (1.955,4.931):
            box((s*2.16,2.20,z),(.18,8.99,.18),armor)
        for y in (-2.28,6.68):
            box((s*2.14,y,3.435),(.20,.21,3.0),cargo)
            for z in (1.98,4.89):
                box((s*2.09,y,z),(.32,.24,.28),armor,.034)
                box((s*2.247,y,z),(.009,.127,.082),dark,.003)
        # Painted fleet number 047 on a riveted identification plate.
        box((s*2.225,-1.52,4.32),(.024,.98,.41),dark)
        digits = (("111","101","101","101","111"),("101","101","111","001","001"),
                  ("111","001","010","010","010"))
        for digit,rows in enumerate(digits):
            for row,bits in enumerate(rows):
                for bit,active in enumerate(bits):
                    if active == "1":
                        y = -1.52+s*(.28-.235*digit-.056*bit)
                        box((s*2.24,y,4.44-.060*row),(.008,.055,.059),ink,.001)
        for j in range(6):
            box((s*2.254,-1.95+.104*j,4.925),(.009,.065,.053),ink,.002)
    for j in range(32):
        box((0,-2.03+.266*j,5.004),(3.99,.087,.052),cargo,.018)
    box((0,-2.322,3.435),(4.3,.15,3.06),cargo)
    for x in (-1.8,-1.2,-.6,0,.6,1.2,1.8):
        box((x,-2.39,3.43),(.085,.08,2.95),armor)
    p.finish("AT • intermodal freight module")
    for s in (-1,1):
        box((s*1.045,6.664,3.43),(2.06,.17,2.92),cargo,.045)
        for z in (2.48,3.32,4.25):
            box((s*1.06,6.757,z),(1.83,.044,.105),armor)
        for x in (.37,1.75):
            rod((s*x,6.765,2.10),(s*x,6.765,4.79),.031,steel)
            box((s*(x+.105),6.77,2.85),(.25,.05,.056),dark,.013)
    box((0,6.84,1.38),(4.24,.32,.28),armor,.055)
    p.finish("AT • rear closure and cam locks","inferred")

    for s in (-1,1):
        rod((s*1.98,-2.56,1.73),(s*1.98,-2.56,4.63),.103,dark)
        rod((s*1.98,-2.56,2.22),(s*1.98,-2.56,3.64),.144,armor)
        for z in (2.28,2.93,3.55):
            rod((s*1.98,-2.56,z),(s*1.98,-2.56,z+.052),.15,steel)
        for y in stations[2:]:
            box((s*1.87,y+1.00,1.15),(.79,.073,1.05),rubber)
        # Wind-packed crust accumulated along the tread plates and lower bumper.
        rng = ctx.rng(501+int(s))
        for j in range(45):
            x = s*rng.uniform(.18,2.07)
            box((x,-6.976,1.49+rng.uniform(-.068,.053)),
                (rng.uniform(.036,.15),.027,rng.uniform(.014,.061)),frost,.01)
    p.finish("AT • stacks, mud flaps and sill accretion")

    for s in (-1,1):
        box((s*1.63,-6.88,1.77),(.57,.037,.225),lamp,.043)
        for x in (1.41,1.56):
            box((s*x,-6.047,4.815),(.10,.036,.079),marker,.023)
    p.finish("AT • amber projectors and brow markers",emissive=True)
    for s in (-1,1):
        light = bpy.data.lights.new("AT / sealed beam", 'SPOT')
        light.energy, light.color = 1600,(1,.39,.075)
        light.spot_size, light.spot_blend = radians(43),.65
        light.shadow_soft_size = .105
        ob = bpy.data.objects.new("AT • dipped headlight",light)
        col.objects.link(ob)
        ob.location = (s*1.63,-6.915,1.77)
        ob.rotation_euler = Vector((0,-1,-.115)).to_track_quat('-Z','Y').to_euler()
        _tag(ob,emissive=True)
    ctx.assets["ArcticTransport"] = col
    return col
