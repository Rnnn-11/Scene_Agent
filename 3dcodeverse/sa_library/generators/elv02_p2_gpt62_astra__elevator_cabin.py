"""ELV-02 pressure carriage, in recovered terminal metres."""
import math
import bpy
import bmesh
from mathutils import Vector

PI = math.pi


class Fabrication:
    """Accumulate disconnected solids that share finish, edge tooling and motion."""
    def __init__(self, collection):
        self.collection = collection
        self.batches = {}
        self.aft = False
        self.parent = None

    def solid(self, name, mat, verts, faces, bevel=0, smooth=False):
        key = (name, mat, bevel, self.aft, self.parent, smooth)
        v, f = self.batches.setdefault(key, ([], []))
        start = len(v)
        v.extend(verts)
        f.extend(tuple(i + start for i in face) for face in faces)

    def tag(self, obj, aft):
        obj["c3d_lod"] = "L2"
        obj["c3d_provenance"] = "inferred" if aft else "observed"
        self.collection.objects.link(obj)

    def finish(self):
        for (name, mat, bevel, aft, parent, smooth), (verts, faces) in self.batches.items():
            mesh = bpy.data.meshes.new(name)
            mesh.from_pydata(verts, [], faces)
            bm = bmesh.new()
            bm.from_mesh(mesh)
            bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
            bm.to_mesh(mesh)
            bm.free()
            mesh.update()
            mesh.materials.append(mat)
            obj = bpy.data.objects.new(name, mesh)
            self.tag(obj, aft)
            obj.parent = parent
            if smooth:
                for p in mesh.polygons:
                    p.use_smooth = True
            if bevel:
                mod = obj.modifiers.new("Rolled tooling radius", "BEVEL")
                mod.width, mod.segments = bevel, 2
                mod = obj.modifiers.new("Panel normals", "WEIGHTED_NORMAL")
                mod.keep_sharp = True
            if mat.get("lamp"):
                obj["c3d_emissive"] = True

    def sweep(self, n, m, ring1, ring2, b=0):
        k = len(ring1)
        faces = [tuple(reversed(range(k))), tuple(range(k, 2*k))]
        faces += [(i, (i+1)%k, k+(i+1)%k, k+i) for i in range(k)]
        self.solid(n, m, ring1+ring2, faces, b)

    def profile(self, n, m, x0, x1, yz, b=.006):
        self.sweep(n, m, [(x0,y,z) for y,z in yz], [(x1,y,z) for y,z in yz], b)

    def box(self, n, m, x,y,z, w,d,h, b=.004):
        self.profile(n,m,x-w/2,x+w/2,[(y-d/2,z-h/2),(y+d/2,z-h/2),
                                       (y+d/2,z+h/2),(y-d/2,z+h/2)],b)

    def rod(self,n,m,a,b,r,sides=12):
        a, b = Vector(a), Vector(b)
        axis = (b-a).normalized()
        u = axis.orthogonal().normalized()*r
        v = axis.cross(u)
        rim = [u*math.cos(2*PI*i/sides)+v*math.sin(2*PI*i/sides) for i in range(sides)]
        self.sweep(n,m,[a+p for p in rim],[b+p for p in rim])

    def text(self, string, loc, size, mat, angle=PI/2, spacing=.94):
        curve = bpy.data.curves.new(string, "FONT")
        curve.body, curve.align_x, curve.align_y = string, "CENTER", "CENTER"
        curve.size, curve.space_character = size, spacing
        obj = bpy.data.objects.new("Printed / "+string,curve)
        curve.materials.append(mat)
        obj.location, obj.rotation_euler.x = loc, angle
        self.tag(obj,self.aft)
        obj.parent = self.parent


def finish(name, rgb, metallic, rough, transmission=0, glow=0):
    mat = bpy.data.materials.new("ELV | "+name)
    mat.diffuse_color = (*rgb,1)
    node = mat.node_tree.nodes
    link = mat.node_tree.links.new
    p = node.get("Principled BSDF")
    p.inputs["Base Color"].default_value = (*rgb,1)
    p.inputs["Metallic"].default_value = metallic
    p.inputs["Roughness"].default_value = rough
    p.inputs["Transmission Weight"].default_value = transmission
    if glow:
        p.inputs["Emission Color"].default_value = (*rgb,1)
        p.inputs["Emission Strength"].default_value = glow
        mat["lamp"] = True
    elif not transmission:
        noise = node.new("ShaderNodeTexNoise")
        tex = node.new("ShaderNodeTexCoord")
        link(tex.outputs["Object"],noise.inputs["Vector"])
        noise.inputs["Scale"].default_value = 39
        noise.inputs["Detail"].default_value = 3
        ramp = node.new("ShaderNodeValToRGB")
        for e,f in zip(ramp.color_ramp.elements,(.82,1.07)):
            e.color = tuple(c*f for c in rgb)+(1,)
        link(noise.outputs["Fac"],ramp.inputs[0])
        link(ramp.outputs[0],p.inputs["Base Color"])
        bump = node.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = .13
        bump.inputs["Distance"].default_value = .0009
        link(noise.outputs["Fac"],bump.inputs["Height"])
        link(bump.outputs[0],p.inputs["Normal"])
        remap = node.new("ShaderNodeMapRange")
        remap.inputs["To Min"].default_value = rough-.07
        remap.inputs["To Max"].default_value = rough+.09
        link(noise.outputs["Fac"],remap.inputs[0])
        link(remap.outputs[0],p.inputs["Roughness"])
    return mat


def build_elevator_cabin(ctx, variant=0) -> bpy.types.Collection:
    col = bpy.data.collections.new("ElevatorCabin")
    g = Fabrication(col)
    box, rod, profile = g.box, g.rod, g.profile
    ivory = finish("Ceramic shell",(.58,.61,.56),.36,.46)
    bone = finish("Service enamel",(.49,.53,.49),.36,.48)
    steel = finish("Galvanized edges",(.34,.39,.38),.84,.31)
    iron = finish("Graphite steel",(.072,.10,.105),.82,.40)
    seal = finish("Compression rubber",(.017,.023,.024),.04,.68)
    ink = finish("Graphite stencil",(.047,.055,.051),.1,.64)
    ochre = finish("Safety ochre",(.70,.40,.07),.27,.50)
    glass = finish("Pressure laminate",(.065,.12,.13),.24,.16,.38)
    amber = finish("Pod indicators",(1,.51,.12),.1,.33,glow=2.4)
    warm = finish("Cabin lighting",(.93,.72,.46),.12,.35,glow=.8)

    def studs(x0,x1,y,z):
        count = max(1,round((x1-x0)/.073))
        for j in range(count+1):
            x = x0+(x1-x0)*j/count
            rod("Captive hex screws",steel,(x,y,z),(x,y-.0025,z),.004,6)

    profile("Faceted load cradle",iron,-2.25,2.25,
            [(-.95,.78),(.95,.78),(.95,.54),(.70,.22),(-.65,.22),(-.95,.55)],.017)
    for y in [-.65,.65]:
        box("Continuous engine longerons",iron,0,y,.332,5.80,.18,.22,.015)
        box("Beam edge",steel,0,y,.226,5.76,.12,.018)
    for x in [-2.47,-.84,.84,2.47]:
        for y in [-.53,.53]:
            # Revolved open cup; the return path curls over the lip and up to the throat.
            sections = [(.064,.35),(.084,.28),(.080,.23),(.094,.17),(.119,.093),
                        (.155,.019),(.160,.012),(.158,0),(.143,.004),(.136,.028),
                        (.098,.11),(.072,.19),(.051,.238)]
            rings = [[(x+r*math.cos(i*PI/20),y+r*math.sin(i*PI/20),z) for i in range(40)]
                     for r,z in sections]
            for k in range(len(rings)-1):
                g.aft = k>=8
                g.solid("Bell jacket" if k<8 else "Refractory liner",steel if k in (5,6) else iron,
                        rings[k]+rings[k+1],[(i,(i+1)%40,40+(i+1)%40,40+i) for i in range(40)],smooth=True)
            rod("Cooled throat",seal,(x,y,.235),(x,y,.249),.053,32)
            g.aft = False
            for z,r in [(.267,.088),(.246,.085),(.216,.086),(.194,.092)]:
                rod("Jacket bands",steel,(x,y,z),(x,y,z+.007),r,32)
            for sign in [-1,1]:
                rod("Feed pipes",steel,(x+sign*.145,y,.35),(x+sign*.084,y,.204),.012)

    profile("Public sill",ivory,-2.25,2.25,[(-1.09,.75),(-1.09,.817),(-1.018,.89),
            (.99,.89),(1.03,.74),(.99,.7),(-1.036,.72)],.009)
    box("Bay floor",iron,0,-.12,.879,4.30,1.77,.022)
    for x in [-.82,-.41,0,.41,.82]:
        box("Scuffed threshold",steel,x,-1.012,.889,.398,.098,.002,.0006)
    for side in [-1,1]:
        x = side*1.52
        box("Door pockets / face",bone,x,-.998,1.21,1.274,.044,.64)
        box("Pocket liner",iron,x,-.812,1.21,1.27,.075,.64)
        for i in range(3):
            px = side*(1.085+.42*i)
            box("Pocket face plates",ivory,px,-1.023,1.225,.413,.009,.545)
            studs(px-.172,px+.172,-1.029,1.464)
        g.text("ELV-02",(side*1.57,-1.030,1.30),.094,ink)
        for i in range(4):
            box("Kick ribs",steel,x,-1.032,.921+.016*i,1.24,.012,.008,.002)
        # Outer halves of the docking roundel stay on the fixed jambs.
        for i in range(28):
            a,b = [(i+j)*PI/28-PI/2 for j in (0,1)]
            ring = [(side*(.881+r*math.cos(t)),-1.032,1.22+r*math.sin(t))
                    for r,t in [(.164,a),(.164,b),(.149,b),(.149,a)]]
            g.solid("Docking roundels",ink,ring,[(0,1,2,3)])
        for j in range(4):
            px = side*(1.87+.048*j)
            g.solid("Sill chevrons",ochre,[(px,-1.0905,.756),(px+.021,-1.0905,.756),
                    (px+.048,-1.0905,.809),(px+.027,-1.0905,.809)],[(0,1,2,3)])

    g.aft = True
    box("Cargo hold liner",iron,0,.45,1.22,4.32,.06,.67)
    for x in [-.93,-.64,-.35,-.06,.23,.52,.81]:
        box("Hold stiffeners",steel,x,.408,1.21,.023,.031,.62)
    for ix in range(6):
        for iy in range(2):
            x,y = -.70+.256*ix+.033*iy,.22-.295*iy-.034*(ix%2)
            box("Fork skids",iron,x,y,.907,.216,.269,.034)
            for iz in range(1+int((ix+iy)%3==0)):
                z = 1.024+iz*.204
                box("Freight canisters",bone if ix%3==1 else iron,x,y,z,.16,.24,.20,.009)
                box("Case lid",steel,x,y,z+.089,.166,.244,.019)
                box("Case latch",ochre,x,y-.122,z+.071,.022,.005,.025,.001)
    g.aft = False
    for s in [-1,1]:
        pivot = bpy.data.objects.new("Freight shutter "+("L" if s<0 else "R"),None)
        g.tag(pivot,False)
        g.parent = pivot
        box("Sliding leaf",ivory,0,-.947,1.21,.90,.055,.64,.007)
        box("Leading seal",seal,-s*.446,-.947,1.21,.008,.057,.635,.002)
        box("Stamped inset",bone,0,-.976,1.21,.814,.005,.52)
        for z in (.95,1.469):
            studs(-.399,.399,-.980,z)
        g.text("02",(s*.23,-.980,1.33),.107,ink)
        for x in (-.32,.32):
            rod("Roller carriages",steel,(x,-.952,1.529),(x,-.931,1.529),.025)
        for t,d in [(0,1.30),(4.6667,1.30),(6.3333,.71),(6.8333,.45),(8,.45)]:
            pivot.location.x = s*d
            pivot.keyframe_insert(data_path="location",index=0,frame=ctx.frame(t))
        pivot.location.x = s*1.30
        g.parent = None
    for side in (-1,1):
        for y in [-.67,-.33,.01,.35,.69]:
            box("Vestibule uprights",steel,side*2.16,y,1.787,.030,.022,.41)
    for z in (.898,1.538):
        box("Shutter guide",steel,0,-.918,z,4.3,.027,.014,.003)
    box("Window band stringer",iron,0,0,1.555,4.46,2.07,.05)
    box("Upper belt",iron,0,0,2.008,4.48,2.084,.045)

    # Concentric rounded loops bridge real openings from outer panels down to glass.
    def loop(cx,y,z,w,h,r):
        pts = []
        for j,(sx,sz) in enumerate([(1,1),(-1,1),(-1,-1),(1,-1)]):
            for k in range(6):
                a = (j+k/5)*PI/2
                pts.append((cx+sx*(w/2-r)+r*math.cos(a),y,z+sz*(h/2-r)+r*math.sin(a)))
        return pts

    for face in [-1,1]:
        g.aft = face==1
        edges = [-2.17,-1.63,-.85,-.53,.25,.60,1.38,1.74,2.17]
        for ix,(a,b) in enumerate(zip(edges,edges[1:])):
            narrow = ix in (1,3,5)
            door = ix in (2,4,6)
            count = 4 if narrow else 1
            for j in range(count):
                x = a+(b-a)*(j+.5)/count
                w,h = (.079,.152) if narrow else ((.087,.092) if door else (.225,.14))
                z = 1.836 if door else 1.796
                ring = [loop(x,face*1.020,1.790,(b-a)/count-(.002 if narrow else .006),.41,.012),
                        loop(x,face*1.020,z,w+.045,h+.045,.040),
                        loop(x,face*1.024,z,w+.018,h+.018,.032),
                        loop(x,face*1.016,z,w,h,.026),
                        loop(x,face*.995,z,w,h,.026)]
                for k,m in enumerate([bone if door else ivory,steel,seal,iron]):
                    g.solid("Pressure shell / reveals",m,ring[k]+ring[k+1],
                            [(i,(i+1)%24,24+(i+1)%24,24+i) for i in range(24)])
                g.solid("Inset glazing",glass,ring[-1],[tuple(range(24))])
                box("Seat upholstery",iron,x,face*.838,1.745,w*.85,.047,.113,.011)
                if door:
                    box("Lever",iron,x+.09,face*1.027,1.747,.035,.014,.012,.003)
            for z in [1.609,1.975]:
                studs(a+.032,b-.032,face*1.022,z)
            box("Interior light coves",warm,(a+b)/2,face*.876,1.87,b-a-.036,.025,.014)
        box("Cabin lining",iron,0,face*.75,1.79,4.34,.035,.42)
    g.aft = False
    angle = math.atan2(.375,.38)
    length = math.hypot(.375,.38)
    def slope(x,t,n=0):
        return (x,-1.01+t*math.cos(angle)-n*math.sin(angle),2.025+t*math.sin(angle)+n*math.cos(angle))
    def tile(name,mat,x0,x1,t0,t1,n0,n1):
        g.sweep(name,mat,[slope(x,t,n0) for x,t in [(x0,t0),(x1,t0),(x1,t1),(x0,t1)]],
                [slope(x,t,n1) for x,t in [(x0,t0),(x1,t0),(x1,t1),(x0,t1)]],.0015)
    tile("Fascia subplate",iron,-2.185,2.185,0,length,-.025,-.005)
    edges = [-2.18,-1.89,-1.53,-.79,-.42,-.04,.37,.71,1.04,1.66,2.18]
    for i,(a,b) in enumerate(zip(edges,edges[1:])):
        for j,(p,q) in enumerate([(0,.178),(.184,length)]):
            tile("Canted ceramic armor",bone if (i+3*j)%9==1 else ivory,a+.003,b-.003,p,q,-.009,0)
        for t in [.044,.473]:
            rod("Flush anchors",steel,slope(a+.034,t),slope(a+.034,t,.003),.006,8)
    for x,label in [(-1.16,"ELV"),(1.34,"02")]:
        g.text(label,slope(x,.345,.0008),.247,ink,angle,.89)
    g.text("ORBITAL LIFT",slope(-1.16,.093,.0008),.047,ink,angle)
    tile("Intake housing",iron,-.32,.14,.233,.489,.001,.013)
    for j in range(8):
        tile("Intake vanes",steel,-.305,.125,.244+j*.029,.254+j*.029,.013,.023)
    for x in [-1.94,-.52,.77,1.96]:
        tile("Anchor feet",steel,x-.045,x+.045,.038,.102,0,.011)
        for dx in [-.026,.026]:
            rod("Lift eye legs",iron,slope(x+dx,.075,.009),slope(x+dx,.094,.053),.009)
        rod("Lift eye",iron,slope(x-.026,.094,.053),slope(x+.026,.094,.053),.009)

    profile("Walk roof",bone,-2.18,2.18,[(-.634,2.395),(.82,2.395),(1.03,2.03),(.98,2.006),(-.64,2.355)])
    for side in (-1,1):
        profile("Roof end closures",bone,*sorted((side*2.164,side*2.18)),
                [(-1.006,2.026),(-.63,2.396),(.82,2.396),(1.029,2.026)])
        for j in range(6):
            y = -.34+j*.108
            box("Attic vent slots",iron,side*2.182,y,2.218,.004,.063,.101,.001)
    for i in range(5):
        x = -1.73+.865*i
        box("Walk roof plates",ivory,x,.092,2.400,.856,1.426,.013)
        box("Inspection covers",bone,x,.26,2.418,.54,.53,.032,.012)
        for dx in (-.20,.20):
            box("Roof cleats",iron,x+dx,.48,2.444,.078,.024,.025)
    for y in [-.495,.734]:
        for x in [-2.04,-1.36,-.68,0,.68,1.36,2.04]:
            rod("Guard stanchions",steel,(x,y,2.407),(x,y,2.515),.007)
        for z in [2.461,2.516]:
            rod("Roof guard",iron,(-2.04,y,z),(2.04,y,z),.007)
    rod("Whip foot",iron,(1.86,.57,2.409),(1.86,.57,2.454),.026)
    rod("Whip antenna",steel,(1.86,.57,2.449),(1.86,.57,2.68),.005)

    for s in (-1,1):
        def pod(name,mat,a,b,y0,y1,z0,z1,r=.006):
            box(name,mat,s*(a+b)/2,(y0+y1)/2,(z0+z1)/2,b-a,y1-y0,z1-z0,r)
        pod("Pod isolation coupling",iron,2.155,2.32,-.936,.98,.54,2.065,.012)
        pod("Pod load casting",iron,2.30,3.102,-.884,1.016,.226,2.274,.018)
        for a,b in [(2.30,2.408),(3.038,3.16)]:
            pod("Clamp cheek armor",ivory,a,b,-1.035,-.862,.32,2.197,.012)
            pod("Recess wall liner",steel,a+.026,b-.026,-1.04,-.877,.406,2.119)
        pod("Lower clamp shoe",bone,2.30,3.16,-1.021,1.048,.20,.358,.014)
        profile("Overhanging clamp brow",ivory,*sorted((s*2.30,s*3.16)),
                [(-1.04,2.096),(-1.04,2.238),(-.914,2.34),(.956,2.34),
                 (1.05,2.23),(1.05,2.11)],.013)
        g.text("02",(s*2.73,-1.041,2.174),.113,ink)
        for k in range(7):
            x = s*(2.49+k*.070)
            g.solid("Brow warning marks",ochre,
                    [(x,-1.0408,2.103),(x+.031,-1.0408,2.103),
                     (x+.052,-1.0408,2.134),(x+.021,-1.0408,2.134)],[(0,1,2,3)])
        ax = [s*2.61,s*2.84,s*2.65]
        zz = [.69,1.24,1.87]
        for k,(x,z) in enumerate(zip(ax,zz)):
            rod("Pivot boss",iron,(x,-.888,z),(x,-.959,z),.138,32)
            rod("Machined trunnion",steel,(x,-.960,z),(x,-.981,z),.094,32)
            rod("Axle cap",iron,(x,-.981,z),(x,-.990,z),.062,12)
            if k<2:
                start,end = Vector((x,-.938,z)),Vector((ax[k+1],-.938,zz[k+1]))
                mid = start.lerp(end,.61)
                rod("Hydraulic ram casing",iron,start,mid,.071,20)
                rod("Ram gland",steel,mid,mid.lerp(end,.09),.075,20)
                rod("Polished piston",steel,mid,end,.038,20)
        for j in range(3):
            x = s*(2.437+j*.03)
            for p,q in zip([(.42,x),(.51,x+.022*s),(1.89,x+.022*s)],
                           [(.51,x+.022*s),(1.89,x+.022*s),(2.05,x+.087*s)]):
                rod("Brake fluid lines",steel,(p[1],-.927,p[0]),(q[1],-.927,q[0]),.007)
        pod("Status bezel",iron,3.073,3.120,-1.040,-1.025,.429,.721)
        pod("Amber clamp indicator",amber,3.083,3.109,-1.043,-1.039,.45,.70,.002)
        # End skin cut away at the personnel entry; return the liner to the deck.
        for y0,y1,z0,z1 in [(-.867,-.158,.36,2.108),(.158,1.04,.36,2.108),
                            (-.159,.159,.36,.889),(-.159,.159,1.251,2.108)]:
            pod("Return face plates",bone,3.105,3.151,y0,y1,z0,z1)
        pod("Access vestibule floor",steel,2.12,3.16,-.158,.158,.865,.89)
        pod("Personnel hatch",ivory,3.102,3.112,-.153,.153,.891,1.248)
        pod("Hatch vision port",glass,3.112,3.115,-.086,.086,1.105,1.182)
        pod("Dog lever",iron,3.113,3.136,.089,.119,.993,1.032)
        for y in [-.53,.54]:
            pod("Return light bezel",iron,3.150,3.158,y-.149,y+.149,1.659,1.913)
            pod("Return glazing",glass,3.157,3.160,y-.123,y+.123,1.689,1.884,.002)
            for j in range(7):
                pod("Pod cooling vanes",steel,3.148,3.159,y-.164,y+.164,.49+j*.035,.505+j*.035)
        g.aft = True
        pod("Aft clamp cover",ivory,2.304,3.151,1.013,1.05,.358,2.113)
        g.aft = False

    g.aft = True
    box("Aft pressure wall",bone,0,1.016,1.212,4.49,.061,.67,.009)
    box("Rear hatch surround",iron,0,1.050,1.218,1.14,.025,.625)
    for s in [-1,1]:
        box("Rear lift hatch",ivory,s*.274,1.069,1.218,.539,.022,.594)
        box("Rear vent aperture",iron,s*1.53,1.052,1.213,.93,.022,.38)
        for j in range(9):
            box("Thermal louver",steel,s*1.53,1.070,1.051+j*.039,.88,.037,.016,.003)
    g.finish()
    return col
