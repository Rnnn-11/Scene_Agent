"""Rubber-tired harbor portal with a twin-drum travelling hoist."""
import math

import bmesh
import bpy
from mathutils import Vector


def _tag(item):
    item["c3d_lod"] = "L1"
    item["c3d_provenance"] = "inferred"
    return item


def _finish(name, rgb, metallic, roughness, light=0, glass=False):
    mat = bpy.data.materials.new("Port crane | " + name)
    mat.diffuse_color = (*rgb, 1)
    nodes = mat.node_tree.nodes
    link = mat.node_tree.links.new
    p = nodes.get("Principled BSDF")
    for key, value in (("Base Color", (*rgb, 1)), ("Metallic", metallic),
                       ("Roughness", roughness)):
        p.inputs[key].default_value = value
    if light:
        p.inputs["Emission Color"].default_value = (*rgb, 1)
        p.inputs["Emission Strength"].default_value = light
        mat["c3d_emissive"] = True
    elif glass:
        p.inputs["Transmission Weight"].default_value = .93
        p.inputs["IOR"].default_value = 1.46
    else:
        tex = nodes.new("ShaderNodeTexCoord")
        grain = nodes.new("ShaderNodeTexNoise")
        grain.inputs["Scale"].default_value = 65
        grain.inputs["Detail"].default_value = 3.2
        link(tex.outputs["Object"], grain.inputs["Vector"])
        rough = nodes.new("ShaderNodeMapRange")
        rough.inputs["To Min"].default_value = roughness - .08
        rough.inputs["To Max"].default_value = roughness + .09
        link(grain.outputs["Fac"], rough.inputs["Value"])
        link(rough.outputs[0], p.inputs["Roughness"])
        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = .15
        bump.inputs["Distance"].default_value = .00065
        link(grain.outputs["Fac"], bump.inputs["Height"])
        link(bump.outputs["Normal"], p.inputs["Normal"])
    return mat


class _Shop:
    def __init__(self, collection):
        self.collection = collection
        self.parent = None
        self.parts = {}

    def object(self, name, data=None):
        obj = _tag(bpy.data.objects.new(name, data))
        self.collection.objects.link(obj)
        obj.parent = self.parent
        return obj

    def solid(self, name, mat, rings, bevel=0, caps=True):
        key = self.parent, name, mat, bevel
        if key not in self.parts:
            self.parts[key] = bmesh.new()
        bm = self.parts[key]
        layers = [[bm.verts.new(v) for v in ring] for ring in rings]
        if caps:
            bm.faces.new(layers[0][::-1])
            bm.faces.new(layers[-1])
        for a, b in zip(layers, layers[1:] if caps else layers[1:] + layers[:1]):
            for i in range(len(a)):
                bm.faces.new((a[i-1], a[i], b[i], b[i-1]))

    def block(self, name, mat, center, dims, bevel=.002):
        x, y, z = center
        w, d, h = dims
        self.solid(name, mat, [[(x+i*w/2, y+j*d/2, z+k*h/2)
                                for i, j in ((-1,-1),(1,-1),(1,1),(-1,1))]
                               for k in (-1,1)], bevel)

    def bar(self, name, mat, a, b, w, d=None, n=12):
        a, b = Vector(a), Vector(b)
        axis = (b-a).normalized()
        u = axis.cross(Vector((0,0,1)))
        if u.length < .001:
            u = Vector((1,0,0))
        u.normalize()
        v = axis.cross(u)
        if d is None:
            rim = [w*(u*math.cos(math.tau*i/n) + v*math.sin(math.tau*i/n)) for i in range(n)]
        else:
            rim = [u*i*w/2 + v*j*d/2 for i,j in ((-1,-1),(1,-1),(1,1),(-1,1))]
        self.solid(name, mat, [[p+e for e in rim] for p in (a,b)], .0015 if d else 0)

    def axle(self, name, mat, x, y, z, profile, n=32, closed=False):
        self.solid(name, mat, [[(x+s, y+r*math.cos(math.tau*i/n), z+r*math.sin(math.tau*i/n))
                                for i in range(n)] for s,r in profile], caps=not closed)

    def finish(self):
        for (self.parent, name, mat, bevel), bm in self.parts.items():
            bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
            mesh = bpy.data.meshes.new(name)
            bm.to_mesh(mesh)
            bm.free()
            mesh.update()
            obj = self.object(name, mesh)
            mesh.materials.append(mat)
            if mat.get("c3d_emissive"):
                obj["c3d_emissive"] = True
            if bevel:
                mod = obj.modifiers.new("Broken fabrication edges", "BEVEL")
                mod.width = bevel
                mod.segments = 2
                mod = obj.modifiers.new("Flat panel normals", "WEIGHTED_NORMAL")


def build_mobile_gantry_crane(ctx, variant=0) -> bpy.types.Collection:
    family = _tag(bpy.data.collections.new("MobileGantryCrane"))
    s = _Shop(family)
    box, rod, axle = s.block, s.bar, s.axle
    paint = _finish("Oxidized sage enamel", (.22,.29,.25), .62,.61)
    faded = _finish("Chalked gray sage", (.32,.38,.33), .56,.65)
    dark = _finish("Gunmetal", (.072,.10,.105), .82,.40)
    zinc = _finish("Galvanized edges", (.34,.39,.38), .84,.31)
    rust = _finish("Oxide at welds", (.23,.114,.061), .42,.73)
    yellow = _finish("Safety ochre", (.70,.40,.07), .27,.50)
    rubber = _finish("Molded rubber", (.017,.023,.024), .04,.68)
    wear = _finish("Worn contact ribs", (.047,.054,.052), .07,.75)
    glass = _finish("Cab safety glass", (.72,.85,.83), .04,.095, glass=True)
    lamp = _finish("Work light phosphor", (.98,.80,.56), .13,.29, light=3.2)
    red = _finish("Clearance ruby", (.76,.035,.021), .09,.31, light=2.0)

    for side in (-1,1):
        x = side*1.05
        for end in (-1,1):
            y = end*.55
            by = end*.505
            box("Equalizing truck", dark, (x,by,.19), (.174,.435,.10), .016)
            for yy in (by-.119,by+.119):
                profile = [(-.067,.066),(-.066,.094),(-.053,.111),(-.038,.115),
                           (.038,.115),(.053,.111),(.066,.094),(.067,.066)]
                axle("Pneumatic casing", rubber, x,yy,.116, profile, 40, True)
                for rib in (-.03,-.01,.01,.03):
                    axle("Tread land", wear, x,yy,.116,
                         [(rib-.007,.114),(rib-.006,.116),(rib+.006,.116),(rib+.007,.114)],40,True)
                axle("Pressed wheel dish", zinc,x,yy,.116,
                     [(-.059,.034),(-.060,.061),(-.066,.064),(-.066,.069),
                      (.066,.069),(.066,.064),(.060,.061),(.059,.034)])
                axle("Axle bearing",dark,x,yy,.116,[(-.072,.031),(.072,.031)])
                for f in (-1,1):
                    for k in range(6):
                        angle = math.tau*k/6
                        axle("Wheel nuts", zinc,x+f*.062,yy+.046*math.cos(angle),
                             .116+.046*math.sin(angle),[(-.003,.006),(.003,.006)],6)
                arc = [math.pi*i/18 for i in range(2,17)]
                rim = [(yy+r*math.cos(a),.116+r*math.sin(a))
                       for r,angles in ((.132,arc),(.125,arc[::-1])) for a in angles]
                s.solid("Rolled mudguard", paint, [[(x+k*.083,u,v) for u,v in rim] for k in (-1,1)],.001)
            box("Collision buffer", yellow,(x,by,.277),(.214,.448,.060),.015)
            box("Turntable shoe",dark,(x,y,.326),(.170,.168,.045),.008)
            for sign in (-1,1):
                # Folded cheeks open out towards the crosshead.
                layers = []
                for z,spread,w,d in ((.345,.038,.067,.105),(.69,.049,.069,.107),
                                     (1.88,.084,.084,.124),(2.045,.084,.101,.158)):
                    layers.append([(x+sign*spread+i*w/2,y+j*d/2,z)
                                   for i,j in ((-1,-1),(1,-1),(1,1),(-1,1))])
                s.solid("Split tapered stanchion",paint,layers,.004)
            for z in (.49,1.16,1.82):
                box("Column diaphragm",faded,(x,y,z),(.203,.120,.032))
            box("Crosshead weld",rust,(x,y,2.015),(.272,.171,.019))
            box("Bolted crosshead",faded,(x,y,2.035),(.284,.182,.029))
            for i in (-1,1):
                for j in (-1,1):
                    rod("Cap plate fasteners",zinc,(x+i*.118,y+j*.074,2.048),
                        (x+i*.118,y+j*.074,2.059),.008,n=6)
            rod("Knee haunch",paint,(x,y,1.694),(x-side*.345,y,2.071),.081,.099)
            rod("End frame diagonal",paint,(x,y,1.31),(x,y-end*.39,2.067),.062,.077)
            box("Clearance lamp socket",dark,(x,by+end*.188,.33),(.083,.046,.058),.008)
            box("Clearance lens",red,(x,by+end*.213,.33),(.059,.012,.035),.005)
        box("Sill tie",paint,(x,0,.43),(.118,1.09,.096),.006)
        box("Header tie",paint,(x,0,2.115),(.17,1.18,.145),.005)

    for end in (-1,1):
        y = end*.55
        # Hollow box girder with pierced cheek plates around elliptical lightening ports.
        for z in (2.026,2.214):
            box("Box girder flange",paint,(0,y,z),(2.45,.157,.025),.004)
        for cheek in (-1,1):
            yc = y+cheek*.061
            for k in range(10):
                x = (k-4.5)*.241
                rings = []
                for yy,outer in ((yc-.005,True),(yc+.005,True),(yc+.005,False),(yc-.005,False)):
                    loop = []
                    for n in range(24):
                        a = math.tau*n/24
                        c, v = math.cos(a), math.sin(a)
                        m = max(abs(c),abs(v))
                        dx,dz = (.1205*c/m,.089*v/m) if outer else (.073*c,.047*v)
                        loop.append((x+dx,yy,2.12+dz))
                    rings.append(loop)
                s.solid("Pierced structural webs",paint,rings,.0014,False)
            for k in range(11):
                box("Web stiffeners",faded,((k-5)*.241,yc+cheek*.009,2.12),(.014,.020,.177))
        box("Crane rail",zinc,(0,y,2.237),(2.408,.031,.022))
        for side in (-1,1):
            x = side*1.08
            box("Floodlight yoke",dark,(x,y,2.26),(.115,.093,.078),.009)
            box("Fluted floodlight lens",lamp,(x,y+end*.049,2.26),(.090,.009,.054))
            for offset in (-.027,0,.027):
                box("Lens guard",zinc,(x+offset,y+end*.055,2.26),(.003,.003,.055),.0005)

        # Outboard catwalk, toe board and two rails.
        yy = end*.68
        for j in range(6):
            box("Walkway grate",dark,(0,yy+(j-2.5)*.019,2.216),(2.39,.007,.017),.0009)
        for i in range(41):
            box("Grating cross strap",zinc,((i-20)*.059,yy,2.209),(.006,.115,.012),.0005)
        box("Toe plate",faded,(0,end*.745,2.242),(2.4,.010,.055))
        for x in (-1.18,-.80,-.40,0,.40,.80,1.18):
            rod("Handrail stanchion",zinc,(x,end*.739,2.226),(x,end*.739,2.513),.008)
        for z in (2.376,2.513):
            rod("Walkway pipe rail",zinc,(-1.19,end*.739,z),(1.19,end*.739,z),.007)

    # Pilot house between the port-side legs. Clear panes enclose a furnished interior.
    x,y = -1.046,-.125
    for z,dims,mat in ((1.555,(.311,.366,.069),paint),(1.61,(.302,.347,.056),faded),
                       (1.932,(.337,.383,.038),paint),(1.956,(.349,.396,.014),zinc)):
        box("Pilot house shell",mat,(x,y,z),dims,.007)
    for i in (-1,1):
        for j in (-1,1):
            box("Glazing posts",dark,(x+i*.145,y+j*.164,1.773),(.017,.021,.282))
        box("Side window",glass,(x+i*.146,y,1.773),(.006,.308,.272),.001)
        box("Windshield",glass,(x,y+i*.165,1.773),(.275,.006,.272),.001)
        box("Sliding light divider",zinc,(x+i*.151,y+.044,1.773),(.009,.010,.276))
    box("Seat pedestal",dark,(x,y+.051,1.661),(.057,.058,.084))
    box("Seat cushion",rubber,(x,y+.049,1.711),(.109,.094,.026),.009)
    box("Padded back",rubber,(x,y+.093,1.76),(.107,.024,.096),.010)
    box("Control desk",dark,(x,y-.108,1.702),(.227,.064,.121),.006)
    for i in (-1,1):
        rod("Controller stalk",zinc,(x+i*.081,y-.104,1.762),(x+i*.081,y-.091,1.792),.004)
        box("Control grip",rubber,(x+i*.081,y-.091,1.795),(.013,.015,.013))
    rod("Wiper arm",dark,(x-.12,y-.174,1.64),(x+.025,y-.174,1.80),.003)
    rod("Wiper blade",rubber,(x-.05,y-.175,1.793),(x+.088,y-.175,1.807),.004)
    # Switchback maintenance stairs and ladder to the headframe.
    for flight in range(2):
        xx = 1.00+flight*.147
        start, stop = (-.405,.385) if flight == 0 else (.385,-.405)
        lo = .315+flight*.694
        for i in range(12):
            f = i/11
            yy,zz = start+(stop-start)*f,lo+f*.694
            box("Stair tread",dark,(xx,yy,zz),(.134,.079,.017))
            box("Anti-slip nosing",zinc,(xx,yy-(stop-start)*.042,zz+.010),(.132,.012,.005),.0007)
            if i in (0,5,11):
                rod("Stair guard upright",zinc,(xx+.067,yy,zz),(xx+.067,yy,zz+.159),.005)
        for i in (-1,1):
            rod("Channel stringers",paint,(xx+i*.062,start,lo-.02),(xx+i*.062,stop,lo+.674),.017,.036)
        rod("Stair handrail",zinc,(xx+.067,start,lo+.159),(xx+.067,stop,lo+.853),.006)
    box("Stair return landing",paint,(1.073,.444,1.009),(.287,.119,.028))
    box("Upper landing",paint,(1.146,-.47,1.704),(.145,.15,.028))
    for xx in (1.082,1.204):
        rod("Ladder stile",paint,(xx,-.49,1.706),(xx,-.49,2.428),.008)
    for i in range(8):
        rod("Ladder rung",zinc,(1.082,-.49,1.77+.065*i),(1.204,-.49,1.77+.065*i),.005)
    box("Power cabinet",paint,(-1.05,.261,.692),(.212,.222,.399),.009)
    box("Sealed access lid",faded,(-1.163,.261,.69),(.015,.201,.369))
    for k in range(7):
        box("Rain louvers",dark,(-1.175,.261,.743+.014*k),(.016,.130,.007))
    axle("Trailing cable drum",dark,-1.05,-.199,.688,[(-.079,.125),(-.065,.125),(-.065,.084),
         (.065,.084),(.065,.125),(.079,.125)])
    for i in range(12):
        axle("Cable reel wraps",rubber,-1.05+(i-5.5)*.011,-.199,.688,
             [(-.005,.099),(0,.104),(.005,.099)],32,True)

    # Broken-stroke signwriter's capitals in raised, close-fitting paint on both sides.
    glyphs = {"P":[[(0,0),(0,1),(.57,1),(.7,.86),(.7,.63),(.55,.5),(.14,.5)]],
              "O":[[(.27,1),(.12,1),(0,.86),(0,.14),(.13,0),(.55,0),(.7,.14),(.7,.86),(.57,1),(.43,1)]],
              "R":[[(0,0),(0,1),(.57,1),(.7,.86),(.7,.63),(.55,.5),(.14,.5)],[(.36,.47),(.73,0)]],
              "T":[[(0,1),(.74,1)],[(.37,.85),(.37,0)]],
              "0":[[(.28,1),(.14,1),(0,.84),(0,.16),(.14,0),(.55,0),(.69,.16),(.69,.84),(.55,1),(.42,1)]],
              "7":[[(0,1),(.71,1),(.23,0)]]}
    for end in (-1,1):
        yy=end*.639
        box("PORT 07 sign plate",faded,(0,yy,2.12),(.698,.009,.145),.003)
        for j,ch in enumerate("PORT 07"):
            for stroke in glyphs.get(ch,[]):
                points = [(-end*(-.306+j*.091+u*.086),yy+end*.005,2.073+v*.094) for u,v in stroke]
                for a,b in zip(points,points[1:]):
                    rod("PORT 07 stencil",dark,a,b,.0047,n=8)

    trolley = s.object("Rail carriage travel")
    s.parent = trolley
    for end in (-1,1):
        yy=end*.55
        box("Carriage end truck",paint,(0,yy,2.293),(.575,.094,.085),.009)
        for xx in (-.202,.202):
            rod("Rail wheel",dark,(xx,yy-.028,2.278),(xx,yy+.028,2.278),.032,n=24)
            box("Wheel journal",zinc,(xx,yy+end*.046,2.29),(.085,.021,.059),.006)
    for xx in (-.202,.202):
        box("Travelling bridge",faded,(xx,0,2.301),(.072,1.18,.095),.006)
    for yy in (-.078,.078):
        axle("Hoist drum",dark,0,yy,2.275,[(-.176,.066),(-.165,.066),(-.165,.043),
             (.165,.043),(.165,.066),(.176,.066)])
        for i in range(22):
            axle("Spooled wire",zinc,(i-10.5)*.014,yy,2.275,
                 [(-.006,.046),(0,.051),(.006,.046)],24,True)
        for xx in (-.237,.237):
            box("Reduction gearbox",paint,(xx,yy,2.294),(.079,.134,.132),.013)

    spreader = s.object("Spreader lift datum")
    s.parent = spreader
    for yy in (-.103,.103):
        box("Spreader side rail",yellow,(0,yy,.052),(.65,.062,.065),.006)
    for xx in (-.267,.267):
        box("Lock beam",yellow,(xx,0,.055),(.097,.27,.076),.009)
        for yy in (-.099,.099):
            box("Twistlock",dark,(xx,yy,.013),(.046,.043,.026),.007)
    for xx in (-.151,.151):
        box("Sling crossbeam",faded,(xx,0,.079),(.051,.236,.055))
        for yy in (-.078,.078):
            axle("Lower rope sheave",dark,xx,yy,.12,[(-.012,.052),(-.007,.052),
                 (-.006,.044),(.006,.044),(.007,.052),(.012,.052)])
            arc = [(xx,yy+.049*math.cos(i*math.pi/16),.12-.049*math.sin(i*math.pi/16))
                   for i in range(17)]
            for a,b in zip(arc,arc[1:]):
                rod("Wire around return sheave",dark,a,b,.006,n=10)
            for side in (-1,1):
                box("Sheave cheek",paint,(xx+side*.016,yy,.106),(.008,.089,.090),.005)
    # Ropes maintain a constant radius while their bottom endpoints track the sheaves.
    s.parent = trolley
    ropes = s.object("Reeving below drum tangent")
    ropes.location.z = 2.275
    s.parent = ropes
    for xx in (-.151,.151):
        for yy in (-.078,.078):
            for sign in (-1,1):
                rod("Hoist fall",dark,(xx,yy+sign*.049,0),(xx,yy+sign*.049,-1),.006,n=10)
    s.finish()
    for t,travel,bottom in ((0,-.44,.82),(2,-.44,1.08),(6.3333,.28,1.08),(8,.28,.88)):
        frame = ctx.frame(t)
        trolley.location.x = travel
        spreader.location.z = bottom
        ropes.scale.z = 2.275-bottom-.12
        trolley.keyframe_insert(data_path="location",index=0,frame=frame)
        spreader.keyframe_insert(data_path="location",index=2,frame=frame)
        ropes.keyframe_insert(data_path="scale",index=2,frame=frame)
    return family
