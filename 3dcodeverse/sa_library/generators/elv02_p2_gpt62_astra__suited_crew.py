"""Insulated terminal suit. Pattern dimensions below are in recovered millimetres."""
from math import cos, pi, sin, sqrt

import bpy
import bmesh
from mathutils import Vector


def _material(name, rgb, metal, rough, grain=0, glow=0):
    mat = bpy.data.materials.new("ELV crew | " + name)
    mat.diffuse_color = (*rgb, 1)
    tree = mat.node_tree
    surface = next(n for n in tree.nodes if n.type == 'BSDF_PRINCIPLED')
    sockets = surface.inputs
    sockets["Base Color"].default_value = (*rgb, 1)
    sockets["Metallic"].default_value = metal
    sockets["Roughness"].default_value = rough
    if grain:
        noise = tree.nodes.new("ShaderNodeTexNoise")
        coord = tree.nodes.new("ShaderNodeTexCoord")
        tree.links.new(coord.outputs["Object"], noise.inputs["Vector"])
        noise.inputs["Scale"].default_value = grain
        noise.inputs["Detail"].default_value = 2
        bump = tree.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = .14
        bump.inputs["Distance"].default_value = .00014
        tree.links.new(noise.outputs["Fac"], bump.inputs["Height"])
        tree.links.new(bump.outputs["Normal"], sockets["Normal"])
        ramp = tree.nodes.new("ShaderNodeValToRGB")
        for element, value in zip(ramp.color_ramp.elements, (rough-.06, rough+.06)):
            element.color = (value, value, value, 1)
        tree.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
        tree.links.new(ramp.outputs["Color"], sockets["Roughness"])
    if glow:
        sockets["Emission Color"].default_value = (*rgb, 1)
        sockets["Emission Strength"].default_value = glow
    return mat


class _Pattern:
    """Collect panel, cloth and trim islands into one rigid anatomical part."""
    def __init__(self, collection, palette):
        self.collection = collection
        self.palette = palette
        self.bm = bmesh.new()

    def surface(self, material, rows, closed=True, caps=True, smooth=True):
        rings = [[self.bm.verts.new(Vector(p)*.001) for p in row] for row in rows]

        def face(points, curved):
            f = self.bm.faces.new(points)
            f.material_index = material
            f.smooth = curved

        for a, b in zip(rings, rings[1:]):
            for i in range(len(a) if closed else len(a)-1):
                j = (i+1) % len(a)
                face((a[i], a[j], b[j], b[i]), smooth)
        if caps:
            face(rings[0][::-1], False)
            face(rings[-1], False)

    def loft(self, mat, sections, power=1, sides=24):
        # Superellipse sections give tailored flat faces and soft sewn corners.
        rows = []
        for x, y, z, w, d in sections:
            row = []
            for i in range(sides):
                a = 2*pi*i/sides
                c, s = cos(a), sin(a)
                row.append((x+w*c*abs(c)**(power-1) if c else x,
                            y+d*s*abs(s)**(power-1) if s else y, z))
            rows.append(row)
        self.surface(mat, rows)

    def segment(self, mat, start, end, stations, sides=18):
        start, end = Vector(start), Vector(end)
        axis = (end-start).normalized()
        seed = Vector((1, 0, 0)) if abs(axis.x) < .92 else Vector((0, 1, 0))
        v = axis.cross(seed).normalized()
        u = v.cross(axis)
        rows = []
        for fraction, w, d in stations:
            center = start.lerp(end, fraction)
            rows.append([center+w*cos(2*pi*i/sides)*u+d*sin(2*pi*i/sides)*v
                         for i in range(sides)])
        self.surface(mat, rows)

    def band(self, mat, a, b, w, d):
        self.segment(mat, a, b, [(0,.91*w,.91*d),(.13,w,d),(.87,w,d),(1,.91*w,.91*d)])

    def shell(self, mat, x, y, rings, arc):
        # Closed visor lens, including the gasket's side returns.
        rows = []
        for z, w, d in rings:
            row = []
            for i in range(33):
                a = arc*(i/16-1)
                row.append((x+w*sin(a), y-d*cos(a), z+1.3*(1-cos(a))))
            rows.append(row)
        for z, w, d in reversed(rings):
            rows.append([(x+(w-.65)*sin(arc*(i/16-1)),
                          y-(d-.65)*cos(arc*(i/16-1)),
                          z+1.3*(1-cos(arc*(i/16-1)))) for i in range(33)])
        # Transpose so each cross section closes around the thickness.
        self.surface(mat, list(zip(*rows)))

    def finish(self, name, origin=(0,0,0), parent=None, inferred=False, emissive=False):
        pivot = Vector(origin)*.001
        for vert in self.bm.verts:
            vert.co -= pivot
        bmesh.ops.recalc_face_normals(self.bm, faces=list(self.bm.faces))
        mesh = bpy.data.meshes.new("Suit pattern | "+name)
        self.bm.to_mesh(mesh)
        self.bm.clear()
        for mat in self.palette:
            mesh.materials.append(mat)
        obj = bpy.data.objects.new("Crew | "+name, mesh)
        self.collection.objects.link(obj)
        obj.parent = parent
        obj.location = pivot if parent is None else pivot-parent.location
        obj["c3d_lod"] = "L2"
        obj["c3d_provenance"] = "inferred" if inferred else "observed"
        if emissive:
            obj["c3d_emissive"] = True
        return obj


def build_suited_crew(ctx, variant=0) -> bpy.types.Collection:
    neutral = bpy.data.collections.get("SuitedCrew")
    signal = bpy.data.collections.get("SuitedCrew_Signal")
    if neutral and signal and neutral.get("crew_pattern_complete"):
        return signal if variant in (1, "signal", "SuitedCrew_Signal") else neutral
    neutral = neutral if neutral is not None else bpy.data.collections.new("SuitedCrew")
    signal = signal if signal is not None else bpy.data.collections.new("SuitedCrew_Signal")
    neutral.use_fake_user = signal.use_fake_user = True
    palette = [
        _material("storm cloth", (.07,.10,.11), .05,.79,4900),
        _material("ceramic scales", (.38,.39,.35), .34,.52,1700),
        _material("helmet enamel", (.62,.57,.40), .25,.42,2400),
        _material("smoked optical laminate", (.027,.055,.064), .36,.19),
        _material("seal rubber", (.022,.027,.028), .04,.68,3500),
        _material("seatbelt webbing", (.046,.063,.064), .06,.85,5400),
        _material("brushed alloy", (.34,.39,.38), .84,.31),
        _material("station ochre", (.70,.40,.07), .27,.50),
        _material("locator amber", (.85,.37,.043), .12,.36,glow=1.6),
    ]
    cloth, plate, enamel, glass, rubber, web, alloy, ochre, lamp = range(len(palette))
    p = _Pattern(neutral, palette)
    for s, shift in [(-1,-2), (1,2)]:
        x = s*19
        def shoe(mat, rings):
            p.loft(mat, [(x,y+shift,z,w,d) for y,z,w,d in rings], .59)
        shoe(rubber, [(-4,0,9.6,20.7),(-4,1,10.5,21.5),(-4,5.8,10.5,21.5),
                      (-4,7,10,21)])
        shoe(web, [(-4,6,10,21),(-4.4,9.5,10.2,20.5),(-4.7,12,10,19),
                   (-2,15,9.6,16),(2.6,21,8.8,9.7),(3,28,8.1,8.4)])
        shoe(rubber, [(-15,7.3,9.3,9.7),(-15,10.4,9.5,9.9),(-14,13.5,8,8)])
        for z in (20,24):
            shoe(rubber, [(2,z,8.8,9.8),(2,z+2.2,9,10),(2,z+3,8.8,9.8)])
        ankle = (x,3+shift,26)
        knee = (x*.91,-4+shift,75)
        hip = (s*14,4,133)
        p.segment(cloth, ankle, knee, [(0,8,8),(.12,8.5,9),(.18,8,8),
                                     (.46,10,11),(.74,10.6,11.7),(1,10,10)])
        p.segment(cloth,knee,hip,[(0,10.5,10),(.12,12.1,11.9),(.17,11.6,11.1),
                                  (.52,13.1,14),(.85,13.4,14.4),(1,12,12)])
        p.loft(plate, [(knee[0],shift-11,z,w,d) for z,w,d in
                       [(65,6,4),(68,9,5.7),(77,10,6.4),(84,8,4),(86,6,2)]], .72)
        p.band(web,(x*.93,shift-2.4,64),(x*.92,shift-3,67),10.8,11.8)
        p.finish("Left leg" if s<0 else "Right leg", hip)

    p.loft(cloth, [(0,4,120,17,12),(0,3,128,26,16),(0,3,131,27.5,17),
                   (0,3,144,25,16),(0,2,154,25,16.8),(0,0,170,30,18.2),
                   (0,-1.5,185,35,18),(0,-1,194,34,15),(0,-2,199,21,13),
                   (0,-3,203,13,10)], .81)
    p.loft(web, [(0,2,139,25.6,16.8),(0,2,140,26.2,17.6),
                 (0,2,146,26.2,17.6),(0,2,147,25.4,16.8)], .8)
    for x in (-19,18):
        p.loft(web,[(x,-10,z,w,d) for z,w,d in
                    [(134,5,5),(136,6.5,6),(146,6.5,6),(148,6,5)]],.48)
        p.band(alloy,(x,-16.1,142),(x,-16.1,144),2.4,.7)
    # Lower scales tuck underneath the breastplate, with a central clasp.
    for z,w in [(149,19),(157,22),(165,25),(174,29)]:
        top = 192 if z==174 else z+11
        p.loft(plate,[(0,-7,z,w*.77,10),(0,-7,z+2,w,12.8),
                      (0,-7,top-3,w+1,14),(0,-6,top,w*.89,13)],.76)
    p.loft(alloy,[(0,-16.5,140,4,1.8),(0,-16.5,141,4.5,2.1),
                  (0,-16.5,146,4.5,2.1)],.48)
    for x in (-12,12):
        p.band(ochre,(x,-17,193),(x*.85,-15,197),2.6,1.1)
    p.finish("Pressure suit and segmented cuirass")

    p.loft(web, [(0,20,149,15,10),(0,22,153,20,14),(0,22,184,20,14),
                 (0,19,195,16,12)],.56)
    p.loft(plate,[(0,31,154,14,6),(0,32,157,16,8),(0,32,185,16,8),
                  (0,29,190,14,7)],.61)
    for s in (-1,1):
        x = 11*s
        path = [(x,26,151),(x,37.5,156),(x,38,185),(x,31,191),
                (x*1.5,12,198),(x*1.6,-5,198),(x*1.6,-16,190)]
        for a,b in zip(path,path[1:]):
            p.band(web,a,b,2.3,1.05)
        p.band(alloy,(x,38.6,164),(x,38.6,168),2.7,1.25)
    for z in (162,167,172,177):
        p.band(rubber,(-7,39.5,z),(7,39.5,z),.5,.9)
    p.finish("Breathing cartridge and load straps", inferred=True)

    p.loft(rubber,[(0,-3,197,14,12),(0,-3,199,16,13),
                   (0,-3,204,16,13),(0,-4,207,14,12)])
    p.loft(alloy,[(0,-3,201,16.2,13.2),(0,-3,203,16.2,13.2)])
    p.loft(rubber,[(0,-5,204,10,10),(0,-6,208,14,13.5),(0,-7,217,16,15),
                   (0,-7,230,16,15.4),(0,-7,235,14,14)])
    p.shell(rubber,0,-7,[(214,15.3,14.4),(217,16.5,16),(231,17.2,16.3),
                          (233,16.2,15.7)],2.0)
    p.shell(glass,0,-7,[(216.1,15.9,15.3),(218.3,16.8,16.6),
                         (228.8,17.4,16.9),(231.4,17.1,16.3)],1.93)
    p.loft(enamel,[(0,-7,231.7,17,16.8),(0,-7.4,233.4,18,18.4),
                   (0,-7,236,17.8,17.7),(0,-6.2,241.6,16.6,16.1),
                   (0,-5.9,246,14.3,14.5),(0,-5.7,249.2,10.6,11),
                   (0,-5.5,251.2,6,6.5),(0,-5.5,252,2,2.3)])
    for s in (-1,1):
        p.band(rubber,(s*14,-3,224),(s*16.9,-3,224),6.8,8)
        p.band(enamel,(s*16.6,-3,224),(s*18,-3,224),5.9,6.9)
        p.band(alloy,(s*17.8,-3,224),(s*18,-3,224),1.7,1.7)
    p.finish("Helm, ear defenders and panoramic lens")

    elbow = Vector((-41,-9,167))
    wrist = Vector((-11,-31,151))
    forearm = None
    for s in (-1,1):
        shoulder = Vector((s*40,0,190))
        joint = elbow if s<0 else Vector((40,-9,158))
        hand = wrist if s<0 else Vector((12,-30,186))
        p.segment(cloth, shoulder, joint,[(-.22,6.6,7.3),(0,10,10.5),(.29,9.65,11),
                                         (.68,8.1,8.8),(.86,8.7,9),(1.06,8.2,8.5)])
        p.loft(plate,[(s*39,0,z,w,d) for z,w,d in
                      [(187,9.4,9.5),(190,11,11.3),(194,10.3,10),
                       (197,7.8,7.5),(198,5.6,6)]])
        if s<0:
            p.band(rubber,(-41,-7,196),(-41,-10.5,196),2.6,2.6)
        if s>0:
            p.band(ochre,(47,-2,177),(47,-3,182),2.3,5)
        upper = p.finish("Left shoulder" if s<0 else "Right shoulder", shoulder)
        p.segment(cloth,joint,hand,[(-.12,6.3,6.8),(.06,8.2,8.4),(.25,8,8.5),
                                   (.62,7.2,7.6),(.88,5.5,6),(1,5.1,5.4)])
        p.band(rubber,joint.lerp(hand,.78),joint.lerp(hand,.96),6.6,6.9)
        p.band(alloy,joint.lerp(hand,.84),joint.lerp(hand,.88),6.7,7)
        tip = hand+Vector((7,-2,2) if s<0 else (-9,-1,6))
        p.segment(web,hand,tip,[(-.2,4.3,4.7),(.15,5,5),(.63,5,4.7),
                               (1,3.7,3.6),(1.18,2.3,2.5)])
        for j in range(4):
            a = tip+Vector((0,-2.9+j*1.85,-.4))
            p.band(rubber,a,a+Vector((-s*2.6,0,-2.7)),1.4,1.45)
        part = p.finish("Left forearm and glove" if s<0 else "Right forearm and glove",
                        joint,upper)
        if s<0:
            forearm = part
    p.loft(rubber,[(-3,-34,z,w,d) for z,w,d in
                   [(185,4,4),(187,5,5.6),(201,5,5.6),(203,4.4,5)]],.45)
    for z in (196,198,200):
        p.band(web,(-6,-39.45,z),(0,-39.45,z),.55,.55)
    p.band(rubber,(-6,-33,201),(-7,-33,211),1,1)
    p.finish("Hand radio", inferred=True)
    lead = [(18,-3,224),(20,0,220),(20,4,211),(17,10,203),(18,16,196)]
    for a,b in zip(lead,lead[1:]):
        p.band(rubber,a,b,.72,.72)
    p.finish("Headset lead", inferred=True)
    p.band(lamp,(-41,-10.3,196),(-41,-11.7,196),2,2)
    p.finish("Amber shoulder locator",emissive=True)
    p.bm.free()

    # Linked geometry, independent elbow transform for the balcony marshal.
    copies = {}
    for obj in neutral.objects:
        clone = obj.copy()
        signal.objects.link(clone)
        copies[obj] = clone
    for obj, clone in copies.items():
        if obj.parent:
            clone.parent = copies[obj.parent]
    moving = copies[forearm]
    moving["c3d_provenance"] = "inferred"
    rest = wrist-elbow
    raised = Vector((21,-sqrt(rest.length_squared-21**2-33**2),33))
    angle = rest.rotation_difference(raised)
    moving.rotation_mode = 'QUATERNION'
    for t, high in [(0,False),(1.5,True),(3.1667,True),(4.6667,False),(8,False)]:
        moving.rotation_quaternion = angle if high else (1,0,0,0)
        moving.keyframe_insert(data_path="rotation_quaternion",frame=ctx.frame(t))
    neutral["crew_pattern_complete"] = True
    return signal if variant in (1, "signal", "SuitedCrew_Signal") else neutral
