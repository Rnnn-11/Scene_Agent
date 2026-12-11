"""ELV-02 orbital lift cabin, in its local docking frame."""
from math import atan2, cos, sin, tau
import bpy
import bmesh
from mathutils import Vector


def _material(name, color, metal, rough, relief=.009):
    m = bpy.data.materials.new("ELV | " + name)
    m.diffuse_color = (*color, 1)
    nt = m.node_tree
    p = nt.nodes.get("Principled BSDF")
    p.inputs["Metallic"].default_value = metal
    p.inputs["Base Color"].default_value = (*color, 1)
    tex = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 3.8
    noise.inputs["Detail"].default_value = 4
    nt.links.new(tex.outputs["Object"], noise.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    for elem, level, factor in zip(ramp.color_ramp.elements, (.23, .77), (.82, 1.045)):
        elem.position = level
        elem.color = (*(v * factor for v in color), 1)
    nt.links.new(noise.outputs["Fac"], ramp.inputs[0])
    nt.links.new(ramp.outputs[0], p.inputs["Base Color"])
    remap = nt.nodes.new("ShaderNodeMapRange")
    remap.inputs["To Min"].default_value = rough - .08
    remap.inputs["To Max"].default_value = rough + .08
    nt.links.new(noise.outputs["Fac"], remap.inputs[0])
    nt.links.new(remap.outputs[0], p.inputs["Roughness"])
    grain = nt.nodes.new("ShaderNodeTexNoise")
    grain.inputs["Scale"].default_value = 85
    nt.links.new(tex.outputs["Object"], grain.inputs[0])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = relief
    bump.inputs["Strength"].default_value = .19
    nt.links.new(grain.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs[0], p.inputs["Normal"])
    return m


def _rounded(w, h, r):
    """Profile cut with the same four tool radii as the glazing rebates."""
    bm = bmesh.new()
    block = bmesh.ops.create_cube(bm, size=1)["verts"]
    for v in block:
        v.co.x *= w
        v.co.y *= h
    bm.normal_update()
    verticals = [e for e in bm.edges if abs(e.verts[0].co.z-e.verts[1].co.z) > .9]
    bmesh.ops.bevel(bm, geom=verticals, offset=r, segments=6, affect='EDGES')
    pts = sorted([(v.co.x, v.co.y) for v in bm.verts if v.co.z > .49],
                 key=lambda q: atan2(q[1], q[0]))
    bm.free()
    return pts


def build_carriage_hull(ctx, variant=0) -> bpy.types.Collection:
    col = bpy.data.collections.new("CarriageHull")
    col["c3d_lod"], col["c3d_provenance"] = "L2", "observed"
    armor = [_material("ceramic alloy %d" % i, tuple(v+t for v in (.57,.58,.50)), .38,.55)
             for i,t in enumerate((0,-.033,.028,-.015,.015))]
    iron = _material("black oxide steel", (.065,.084,.082),.8,.44)
    void = _material("carbon gasket", (.024,.031,.032),.16,.81)
    gun = _material("door graphite", (.19,.215,.208),.63,.52)
    alloy = _material("machined nickel", (.40,.43,.40),.82,.34)
    primer = _material("exposed primer", (.22,.24,.21),.48,.70)
    yellow = _material("ochre enamel", (.62,.42,.105),.36,.59)
    white = _material("bone white ink", (.80,.81,.73),.15,.62)
    glass = _material("laminated smoked glass", (.018,.055,.061),.3,.18,.0002)
    amber = _material("signal amber", (.74,.27,.045),.2,.26)
    shader = amber.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Emission Color"].default_value = (1,.32,.048,1)
    shader.inputs["Emission Strength"].default_value = 3
    batches = {}
    section, source = "Keel", "observed"

    def mesh(mat, pts, faces, bevel=0):
        verts, polys = batches.setdefault((section, source, mat, bevel), ([], []))
        k = len(verts)
        verts.extend(pts)
        polys.extend([k+i for i in f] for f in faces)

    def loft(mat, a, b, bevel=0):
        # Keep both caps outward for fore/aft, lateral and sloped extrusions.
        normal = (Vector(a[1])-Vector(a[0])).cross(Vector(a[2])-Vector(a[0]))
        if normal.dot(Vector(b[0])-Vector(a[0])) < 0:
            a, b = b, a
        n = len(a)
        faces = [list(reversed(range(n))), list(range(n,2*n))]
        faces.extend((i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n))
        mesh(mat, list(a)+list(b), faces, bevel)

    def rect(x,y,z,w,d):
        return [(x+a*w/2,y+b*d/2,z) for a,b in [(-1,-1),(1,-1),(1,1),(-1,1)]]

    def box(mat,x,y,z,w,d,h,bevel=.025):
        loft(mat,rect(x,y,z-h/2,w,d),rect(x,y,z+h/2,w,d),bevel)

    def beam(mat,start,end,r,sides=10):
        a,b = Vector(start),Vector(end)
        axis = (b-a).normalized()
        u = axis.orthogonal().normalized()*r
        v = axis.cross(u)
        circle = [u*cos(i*tau/sides)+v*sin(i*tau/sides) for i in range(sides)]
        loft(mat,[tuple(a+p) for p in circle],[tuple(b+p) for p in circle])

    def ink(mat, points):
        mesh(mat,points,[tuple(range(len(points)))])

    def mark(word, x, level, height, surface, mat, stretch=.74):
        # Cut-metal stencil outlines, with bridges through the bowl of the zero.
        glyph = {
            'E':[[(0,0),(.98,0),(.98,.19),(.23,.19),(.23,.42),(.8,.42),(.8,.60),(.23,.60),(.23,.81),(.98,.81),(.98,1),(0,1)]],
            'L':[[(0,0),(.97,0),(.97,.2),(.24,.2),(.24,1),(0,1)]],
            'V':[[(0,1),(.25,1),(.51,.27),(.77,1),(1,1),(.64,0),(.37,0)]],
            '-':[[(.06,.42),(.82,.42),(.82,.57),(.06,.57)]],
            '0':[[(.45,0),(.16,0),(0,.17),(0,.83),(.16,1),(.45,1),(.45,.81),(.29,.81),(.23,.74),(.23,.26),(.29,.19),(.45,.19)],
                 [(.55,0),(.84,0),(1,.17),(1,.83),(.84,1),(.55,1),(.55,.81),(.71,.81),(.77,.74),(.77,.26),(.71,.19),(.55,.19)]],
            '2':[[(0,0),(1,0),(1,.2),(.29,.2),(.91,.65),(1,.76),(1,.86),(.84,1),(.17,1),(0,.85),(0,.70),(.22,.70),(.22,.77),(.28,.82),(.72,.82),(.77,.77),(.73,.71),(0,.19)]]}
        width = stretch*height
        for j,c in enumerate(word):
            left = x + (1.18*(j-(len(word)-1)/2)-.5)*width
            for poly in glyph[c]:
                area = sum(a*d-b*c for (a,b),(c,d) in zip(poly,poly[1:]+poly[:1]))
                outline = poly if area > 0 else reversed(poly)
                ink(mat,[surface(left+s*width,level+t*height) for s,t in outline])

    loft(iron,rect(0,0,.48,24.02,12.98),rect(0,0,2.8,27.56,15.96),.09)
    for i in range(-7,8):
        x = i*1.65
        if i == 0:
            for low, high in [(-6.49,-3.59),(-1.21,6.49)]:
                box(iron,x,(low+high)/2,.24,.22,high-low,.48,.025)
        else:
            box(iron,x,0,.24,.22,12.98,.48,.025)
    for j in range(-4,5):
        # Break the transverse webs at the inspection flange.
        gap = .96 if j in (-1,-2) else 0
        for side in (-1,1):
            box(gun,side*(12.01+gap)/2,j*1.6,.242,12.01-gap,.22,.476,.025)
    beam(iron,(0,-2.4,.012),(0,-2.4,.49),1.2,64)
    beam(gun,(0,-2.4,.006),(0,-2.4,.025),1.065,64)
    for i in range(12):
        a = tau*i/12
        x,y = 1.13*cos(a),-2.4+1.13*sin(a)
        beam(alloy,(x,y,.003),(x,y,.015),.045,6)
    for side in (-1,1):
        for y in (-5.55,-5.05):
            beam(alloy,(side*1.5,y,.23),(side*10.6,y,.23),.105)
        beam(alloy,(side*10.6,-5.55,.23),(side*10.6,-5.05,.23),.107)
        for i in range(6):
            x = side*(1.05+i*2.04)
            tri = [(x,-7.84,2.72),(x,-6.56,.54),(x,-7.06,.75)]
            loft(gun,tri,[(a+.15,b,c) for a,b,c in tri],.022)

    # Removable belly cassettes and collector couplings in selected waffle cells.
    for s in (-1,1):
        for i in range(6):
            x = s*(.825+1.65*i)
            for j in (-3,2):
                y = (j+.5)*1.6
                box(gun,x,y,.456,1.28,1.22,.06,.035)
                for dx in (-.49,.49):
                    beam(alloy,(x+dx,y+.46,.406),(x+dx,y+.46,.434),.048,6)
                for k in range(4):
                    box(void,x,y-.36+.15*k,.421,.88,.073,.018,.008)
            for y in (-5.55,-5.05):
                beam(primer,(x-.09,y,.23),(x+.09,y,.23),.139)
    mark("02",6.1,.95,.83,lambda x,z:(x,-6.49-(z-.48)*1.49/2.32-.009,z),primer)

    section = "Freight lock"
    box(iron,0,.635,5.15,27.04,14.17,4.7,.09)
    source = "inferred"
    box(void,0,-6.50,4.90,22,.10,3.8)
    for x in (-.61,.61):
        box(gun,x,-6.56,4.67,.085,.09,3.08,.017)
    source = "observed"
    for s in (-1,1):
        box(armor[0],s*12.4,-7.20,5.15,2.8,1.5,4.7,.09)
        # Recess returns carry the sliding leaves and protect the sill track.
        box(primer,s*10.959,-7.32,4.91,.082,1.18,3.78,.018)
        for z in (3.27,6.59):
            box(alloy,s*10.907,-7.31,z,.042,.96,.075,.011)
        box(gun,s*12.42,-7.957,5.25,1.76,.04,2.30,.037)
        box(armor[2],s*12.42,-7.98,5.25,1.66,.035,2.20,.028)
        for dx in (-.68,.68):
            for z in (4.32,6.18):
                beam(gun,(s*12.42+dx,-7.995,z),(s*12.42+dx,-8,z),.045,6)
        box(gun,s*5.9,-6.69,4.65,10.2,.32,3.3,.045)
        for i in range(5):
            x = s*(1.82+2.04*i)
            box(gun,x,-6.846,4.97,1.995,.065,2.46,.035)
            for dx in (-.88,.88):
                for z in (3.85,6.06):
                    beam(alloy,(x+dx,-6.875,z),(x+dx,-6.895,z),.036,6)
        for i in range(5):
            box(primer,s*5.9,-6.857,3.14+.126*i,10.15,.09,.064,.014)
        for i in range(24):
            a,b = (-.25+i/24*.5)*tau, (-.25+(i+1)/24*.5)*tau
            ink(white,[(s*(.8+r*cos(t)),-6.883,5.06+r*sin(t))
                       for t,r in [(a,.87),(b,.87),(b,.79),(a,.79)]])
        box(iron,s*11,-7.955,6.3,.28,.090,.68,.035)
        box(amber,s*11,-7.988,6.3,.096,.018,.46,.017)
        # Open-sided protective bezel, with the lens below the outer lips.
        for dx in (-.096,.096):
            box(primer,s*11+dx,-7.992,6.3,.042,.016,.47,.007)
        for i in range(3):
            box(primer,s*12.55,-7.947,3.62+i*.13,1.26,.032,.047,.01)
    mark("ELV-02",-6.05,4.72,.87,lambda x,z:(x,-6.884,z),white)
    mark("02",5.94,4.83,.69,lambda x,z:(x,-6.884,z),white)
    box(iron,0,-7.25,7.15,27.52,1.47,.7,.07)
    box(iron,0,-7.01,6.55,22,.32,.5,.04)
    box(armor[0],0,-7.24,2.85,27.56,1.46,.30,.06)
    for y in (-7.66,-7.13):
        box(alloy,0,y,3.009,21.82,.082,.018,.006)
    box(void,0,-7.977,2.85,22,.04,.28,.008)
    for i in range(50):
        x = -11+i*.44
        ink(yellow,[(x,-7.999,2.71),(x+.22,-7.999,2.71),
                    (x+.44,-7.999,2.99),(x+.22,-7.999,2.99)])

    section = "Passenger pressure belt"
    box(iron,0,.225,9.25,27.14,15.03,3.5,.085)
    for z,h in [(7.74,.47),(10.85,.30)]:
        box(armor[1],0,0,z,27.6,15.95,h,.075)
    def pane(x,z,w,h,pw,ph,mat):
        # Annulus extends to the rectangular plate boundary, leaving an open well.
        prof = _rounded(w,h,.17)
        outer, lip, inner, pane_pts = [],[],[],[]
        for a,b in prof:
            outer.append((x+(.5*pw if a>0 else -.5*pw),-7.80,z+(.5*ph if b>0 else -.5*ph)))
            lip.append((x+a*1.16,-7.825,z+b*1.095))
            inner.append((x+a,-7.847,z+b))
            pane_pts.append((x+a*.99,-7.687,z+b*.99))
        for i in range(len(prof)):
            j = (i+1)%len(prof)
            patch = [outer[i],outer[j],lip[j],lip[i]]
            ink(mat,list(dict.fromkeys(patch)))
            ink(alloy,[lip[i],lip[j],inner[j],inner[i]])
            ink(void,[inner[i],inner[j],pane_pts[j],pane_pts[i]])
        ink(glass,pane_pts)
    for s in (-1,1):
        box(void,s*3.9,-7.49,9.35,3.65,.32,2.66)
        for i in range(4):
            x = s*3.9+(i-1.5)*.84
            pane(x,9.35,.52,.94,.836,2.6,armor[(i+1)%5])
        for x,pw,w in [(s*7.58,3.92,1.46),(s*11.66,4.12,1.65)]:
            pane(x,9.35,w,1.00,pw,2.59,armor[1])
            box(iron,x+.35,-7.85,8.48,.48,.09,.09,.02)
            for dx in (-pw*.44,pw*.44):
                for z in (8.25,10.45):
                    beam(gun,(x+dx,-7.796,z),(x+dx,-7.835,z),.048,6)
            for z in (8.72,9.92):
                box(primer,x-pw*.46,-7.832,z,.20,.075,.39,.028)
                beam(alloy,(x-pw*.46,-7.881,z-.16),(x-pw*.46,-7.881,z+.16),.049)
            mark("02",x-.48,8.39,.235,lambda u,v:(u,-7.816,v),gun)
        box(armor[3],s*1.38,-7.595,9.35,1.65,.41,2.59,.055)
    box(armor[3],0,-7.59,9.35,1.035,.43,2.59,.055)
    beam(alloy,(0,-7.80,9.82),(0,-7.91,9.82),.36,32)
    beam(glass,(0,-7.91,9.82),(0,-7.935,9.82),.276,32)

    section = "Inclined roof armor"
    loft(iron,rect(0,0,11,27.58,15.87),rect(0,0,14.77,23.9,11.53),.06)
    def slope(x,z,offset=0):
        return (x,-8+(z-11)*2.2/3.8-offset,z)
    for row,(low,high,n) in enumerate([(11.06,11.68,8),(11.72,13.47,6),(13.51,14.76,7)]):
        for i in range(n):
            def edge(j,z):
                return (j/n-.5)*(27.54-(z-11)*.969)
            face = [slope(edge(j,z)+dx,z) for j,z,dx in
                    [(i,low,.026),(i+1,low,-.026),(i+1,high,-.026),(i,high,.026)]]
            loft(armor[(i+row*2)%5],face,[(x,y+.085,z) for x,y,z in face],.033)
            for side in (-1,1):
                x = edge(i+(side>0),high)-side*.14
                a = slope(x,high-.125,.005)
                beam(gun,a,(a[0],a[1]-.017,a[2]),.039,6)
                ink(primer,[slope(x-.033,high-.15,.004),slope(x+.036,high-.15,.004),
                            slope(x+.01,high-.26-(i%3)*.11,.004)])
    mark("ELV",-7.1,11.94,1.34,lambda x,z:slope(x,z,.014),iron,1.02)
    mark("02",7.8,11.93,1.38,lambda x,z:slope(x,z,.014),iron,1.03)
    for x in (-2.12,2.12):
        def ventplate(w,lo,hi,off,mat):
            p = [slope(x+dx,z,off) for dx,z in [(-w/2,lo),(w/2,lo),(w/2,hi),(-w/2,hi)]]
            loft(mat,p,[(a,b+.09,c) for a,b,c in p],.022)
        ventplate(2.97,13.63,14.56,.08,alloy)
        ventplate(2.81,13.70,14.47,.104,void)
        for i in range(6):
            ventplate(2.68,13.76+.11*i,13.795+.11*i,.145,gun)

    section = "Weather deck"
    box(armor[1],0,0,14.72,23.9,11.6,.16,.065)
    box(iron,0,0,14.778,23,10,.076,.033)
    mark("02",0,-1.70,3.4,lambda x,y:(x,y,14.819),white,.95)
    # Flush removable traction panels beside the painted deck identifier.
    for side in (-1,1):
        for j in range(4):
            x = side*(4.02+1.86*j)
            box(gun,x,-2.60,14.821,1.78,1.50,.025,.016)
            for k in range(9):
                box(iron,x,-3.19+.147*k,14.839,1.52,.055,.020,.006)
    for s in (-1,1):
        for y in (-4.86,4.86):
            a,b = (.98*s,y),(11.35*s,y)
            for z,r in [(15.4,.032),(15.95,.05)]:
                beam(iron,(*a,z),(*b,z),r)
            for n in range(7):
                x = s*(.98+10.37*n/6)
                box(alloy,x,y,14.846,.20,.20,.09,.014)
                beam(iron,(x,y,14.85),(x,y,15.95),.043)
        for z,r in [(15.4,.032),(15.95,.05)]:
            beam(iron,(s*11.35,-4.86,z),(s*11.35,4.86,z),r)
        for y in (-2.43,0,2.43):
            beam(iron,(s*11.35,y,14.8),(s*11.35,y,15.95),.044)
        x = s*7.6
        box(void,x,1.4,14.836,2.75,2.16,.07,.035)
        box(gun,x,1.4,14.9,2.62,2.02,.10,.045)
        for dx in (-.91,.91):
            box(alloy,x+dx,.45,14.97,.34,.16,.13,.027)
        for j in range(4):
            x = s*(2.8+2.1*j)
            for y in (-4.24,4.24):
                for i in range(10):
                    a,b = i*tau/20,(i+1)*tau/20
                    beam(alloy,(x+.16*cos(a),y,14.82+.16*sin(a)),
                         (x+.16*cos(b),y,14.82+.16*sin(b)),.032,8)
    for side in (-1,1):
        for dx in (-.49,.49):
            beam(alloy,(dx,side*7.92,11.24),(dx,side*5.92,14.87),.052)
        for j in range(10):
            t = j/9
            y,z = side*(7.92-2.00*t),11.24+3.63*t
            beam(gun,(-.49,y,z),(.49,y,z),.046)

    section, source = "Return bulkheads", "inferred"
    for row,(low,high,n) in enumerate([(11.06,12.38,7),(12.43,14.73,6)]):
        for i in range(n):
            face = []
            for j,z,margin in ((i,low,.027),(i+1,low,-.027),
                               (i+1,high,-.027),(i,high,.027)):
                x = (j/n-.5)*(27.54-(z-11)*.969)+margin
                face.append((x,8-(z-11)*2.2/3.8,z))
            loft(armor[(row+i)%5],face,[(x,y-.09,z) for x,y,z in face],.035)
    for s in (-1,1):
        for j in range(6):
            y = -6.53+2.60*j
            box(armor[(j+2)%5],s*13.62,y,5.25,.30,2.52,4.16,.067)
            for k in range(7):
                box(iron,s*13.77,y,4.05+.145*k,.058,1.75,.067,.003)
            box(armor[1],s*13.67,y,9.36,.22,2.52,2.52,.06)
        for j in range(3):
            x = s*(2.29+j*4.53)
            box(armor[(j+1)%5],x,7.838,5.21,4.42,.23,4.28,.068)
            box(gun,x,7.956,5.13,2.18,.078,3.15,.044)
            box(iron,x+.63,7.995,5.2,.25,.01,.077,.008)
            box(armor[1],x,7.79,9.37,4.42,.27,2.48,.06)
            for k in range(6):
                box(gun,x,7.936,9.02+.17*k,2.95,.08,.09,.017)
    box(primer,0,7.84,10.88,27.5,.32,.24,.065)
    for (group, provenance, mat, radius),(verts,faces) in batches.items():
        name = group + " | " + mat.name.split(" | ")[-1]
        data = bpy.data.meshes.new(name)
        data.from_pydata(verts,[],faces)
        data.update()
        obj = bpy.data.objects.new(name,data)
        col.objects.link(obj)
        data.materials.append(mat)
        obj["c3d_lod"], obj["c3d_provenance"] = "L2", provenance
        if mat == amber:
            obj["c3d_emissive"] = True
        if radius:
            mod = obj.modifiers.new("Machined edges",'BEVEL')
            mod.width, mod.segments = radius, 3
            mod.harden_normals = True
            obj.modifiers.new("Plate normals",'WEIGHTED_NORMAL')
    return col
