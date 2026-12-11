"""Bolted coastal lift guide, local +X toward the carriage running gear."""
import math
import bmesh
import bpy
from mathutils import Vector


def _finish(name, rgb, metal, rough, grain=45, glow=0):
    mat = bpy.data.materials.new("Guideworks / " + name)
    mat.diffuse_color = (*rgb, 1)
    nodes = mat.node_tree.nodes
    link = mat.node_tree.links.new
    p = nodes.get("Principled BSDF")
    p.inputs["Base Color"].default_value = (*rgb, 1)
    p.inputs["Roughness"].default_value = rough
    p.inputs["Metallic"].default_value = metal
    if glow:
        mat["lamp"] = True
        p.inputs["Emission Color"].default_value = (*rgb, 1)
        p.inputs["Emission Strength"].default_value = glow
    else:
        coord = nodes.new("ShaderNodeTexCoord")
        noise = nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = grain
        noise.inputs["Detail"].default_value = 3
        link(coord.outputs["Object"], noise.inputs["Vector"])
        color = nodes.new("ShaderNodeValToRGB")
        for elt, fac in zip(color.color_ramp.elements, (.69, 1.14)):
            elt.color = (*[min(.89, c * fac) for c in rgb], 1)
        link(noise.outputs["Fac"], color.inputs[0])
        link(color.outputs[0], p.inputs["Base Color"])
        wear = nodes.new("ShaderNodeMapRange")
        wear.inputs["To Min"].default_value = max(.15, rough - .12)
        wear.inputs["To Max"].default_value = min(.95, rough + .13)
        link(noise.outputs["Fac"], wear.inputs["Value"])
        link(wear.outputs[0], p.inputs["Roughness"])
        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = .16
        bump.inputs["Distance"].default_value = .0009
        link(noise.outputs["Fac"], bump.inputs["Height"])
        link(bump.outputs[0], p.inputs["Normal"])
    return mat


_H = [(-.06,-.06),(.06,-.06),(.06,-.042),(.0165,-.042),(.0165,.042),
      (.06,.042),(.06,.06),(-.06,.06),(-.06,.042),(-.0165,.042),
      (-.0165,-.042),(-.06,-.042)]
_ANGLE = [(-.023,-.016),(.023,-.016),(.023,-.007),(-.014,-.007),
          (-.014,.016),(-.023,.016)]


class _Shop:
    """Fabricate groups of closed extrusions, and reuse complete bay sections."""
    def __init__(self, col):
        self.col = col
        self.parts = {}
        self.rear = False

    def sweep(self, name, mat, a, b, profile, along=(1,0,0), bevel=0):
        a, b = Vector(a), Vector(b)
        axis = (b-a).normalized()
        u = Vector(along)
        if abs(u.dot(axis)) > .995:
            u = Vector((0,1,0))
        v = axis.cross(u).normalized()
        u = v.cross(axis)
        bm = self.parts.setdefault((name, mat, self.rear, bevel), None)
        if bm is None:
            bm = self.parts[name, mat, self.rear, bevel] = bmesh.new()
        offsets = [x*u + y*v for x,y in profile]
        p, q = [[bm.verts.new(origin + d) for d in offsets] for origin in (a,b)]
        bm.faces.new(p[::-1])
        bm.faces.new(q)
        for i in range(len(p)):
            bm.faces.new((p[i-1], p[i], q[i], q[i-1]))

    def box(self, name, mat, x,y,z, w,d,h, bevel=0):
        w, d = w/2, d/2
        self.sweep(name, mat, (x,y,z-h/2), (x,y,z+h/2),
                   [(-w,-d),(w,-d),(w,d),(-w,d)], bevel=bevel)

    def rod(self, name, mat, a,b,r, n=8):
        ring = [(r*math.cos(math.tau*i/n), r*math.sin(math.tau*i/n)) for i in range(n)]
        self.sweep(name, mat, a,b,ring)

    def finish(self, levels=(0,), crown=False):
        for (name, mat, rear, bevel), bm in self.parts.items():
            mesh = bpy.data.meshes.new(name)
            bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
            bm.to_mesh(mesh)
            bm.free()
            mesh.materials.append(mat)
            mesh.update()
            for z in levels:
                obj = bpy.data.objects.new("GT / " + name, mesh)
                obj.location.z = z
                self.col.objects.link(obj)
                obj["c3d_provenance"] = "inferred" if rear or crown or z >= 7 else "observed"
                obj["c3d_lod"] = "L1" if crown or z >= 7 else "L2"
                if mat.get("lamp"):
                    obj["c3d_emissive"] = True
                if bevel:
                    mod = obj.modifiers.new("Mill edge", "BEVEL")
                    mod.width, mod.segments = bevel, 1
                    mod.harden_normals = True
        self.parts.clear()
        self.rear = False


def build_guide_tower(ctx, variant=0) -> bpy.types.Collection:
    col = bpy.data.collections.new("GuideTower")
    s = _Shop(col)
    box, rod, sweep = s.box, s.rod, s.sweep
    iron = _finish("Gunmetal", (.072,.10,.105), .82,.40)
    zinc = _finish("Hot dip steel", (.34,.39,.38), .84,.31)
    edge = _finish("Ground running edge", (.49,.54,.53), .93,.22)
    sheet = _finish("Oxidised web", (.080,.128,.134), .72,.53, 9)
    dark = _finish("Pickled sheet", (.049,.078,.082), .72,.48, 7)
    ivory = _finish("Enamel", (.58,.61,.56), .36,.46)
    yellow = _finish("Safety ochre", (.70,.40,.07), .27,.50)
    stone = _finish("Salt concrete", (.30,.32,.29), .04,.82, 65)
    frost = _finish("Wind packed snow", (.72,.78,.76), .03,.79)
    rubber = _finish("Cable jacket", (.025,.031,.032), .04,.68)
    warm = _finish("Flood glass", (1,.82,.58), .10,.25, glow=4)

    box("Raft sole",stone, 0,0,.045,1.30,1.94,.09,.018)
    for x in (-.48,.48):
        for y in (-.76,.76):
            s.rear = y > 0
            box("Grouted pier",stone,x,y,.155,.30,.36,.15,.014)
            box("Bedplate",iron,x,y,.245,.24,.24,.030,.004)
            sweep("Rolled H chord",iron,(x,y,.26),(x,y,16.55),_H,bevel=.0014)
            for i in (-1,1):
                # Vertical triangular web stiffeners on the foot flange.
                sweep("Heel gussets",zinc,(x,y-.007,.26),(x,y+.007,.26),
                      [(0,0),(.112*i,0),(.043*i,-.138),(0,-.138)])
                for j in (-1,1):
                    xx, yy = x+i*.092,y+j*.092
                    rod("Anchor washers",iron,(xx,yy,.260),(xx,yy,.265),.016,12)
                    rod("Anchor nuts",zinc,(xx,yy,.265),(xx,yy,.28),.011,6)
    s.finish()

    # Each longitudinal running bar has a dark back, bright head and oil line.
    for y in (-.51,.51):
        box("Guide blade root",iron,.553,y,8.39,.068,.082,16.30,.002)
        box("Ground guide webs",edge,.60,y,8.39,.063,.033,16.30,.002)
        rod("Metered grease pipe",zinc,(.518,y+.061,.32),(.518,y+.061,16.45),.009)
    s.rear = True
    for j in range(4):
        y = -.69+j*.08
        rod("Outboard risers",ivory if j in (0,3) else zinc,
            (-.575,y,.27),(-.575,y,16.51),.023 if j%2 else .027,12)
    s.finish()

    # Local planes for each wall. t runs across the wall, n is measured outwards.
    def pt(side,t,n,z):
        if side < 2:
            return (t,(-1 if side==0 else 1)*(.76+n),z)
        return ((-1 if side==2 else 1)*(.48+n),t,z)

    def wallbox(name,mat,side,t,n,z,w,d,h,b=.0):
        box(name,mat,*pt(side,t,n,z),*( (w,d,h) if side<2 else (d,w,h) ),b)

    def bay(kind, parity, levels):
        for side in range(4):
            s.rear = side in (1,2)
            end = .48 if side<2 else .76
            portal = side>=2 and kind in (0,1)
            cut = side>=2 and kind==1
            if cut:
                for sign in (-1,1):
                    wallbox("Portal transom ends",iron,side,sign*(end+.254)/2,
                            0,0,end-.254,.096,.091,.002)
            else:
                wallbox("Splice transoms",iron,side,0,0,0,2*end,.096,.094,.002)
                wallbox("Transom top flange",zinc,side,0,0,.047,2*end,.112,.013)
                wallbox("Windward flange rime",frost,side,-.12*end,.039,.056,
                        1.23*end,.026,.006,.002)
            # Sheet cassettes alternate between the near and far skins.
            clad = (parity+side)%2==0 or side==2
            if clad and not portal:
                for j in range(3):
                    width=(2*end-.14)/3
                    t=(j-1)*width
                    wallbox("Folded spine cassettes",dark if j==1 else sheet,side,t,-.079,
                            .54,width-.008,.026,1.02,.003)
                    wallbox("Standing seams",iron,side,t-width*.43,-.057,.54,.012,.020,1.02)
                wallbox("Drip flashing",zinc,side,0,-.056,1.044,2*end-.16,.052,.017)
            normal = (0,1,0) if side<2 else (1,0,0)
            sign = (-1 if (side+parity)%2 else 1)
            for k in (-1,1):
                a = pt(side,-sign*(end-.02),.010+k*.023,.055)
                b = pt(side,sign*(end-.02),.010+k*.023,1.088)
                if cut:
                    a = pt(side,-sign*.21,.010+k*.023,.554)
                sweep("Laced double angles",zinc,a,b,_ANGLE,normal,.001)
            for sign in (-1,1):
                # Clipped five-sided splice cheek, with two rows of fasteners.
                e = end-.008
                polygon = [(sign*e,-.048),(sign*(e-.20),-.048),
                           (sign*(e-.20),.024),(sign*(e-.064),.159),(sign*e,.159)]
                a,b=pt(side,0,.056,0),pt(side,0,.069,0)
                axis = (1,0,0) if side<2 else (0,1,0)
                up = (Vector(b)-Vector(a)).normalized().cross(Vector(axis)).z
                sweep("Clipped splice cheeks",iron,a,b,[(t,z*up) for t,z in polygon],axis,.001)
                for t,z in ((e-.034,.099),(e-.034,.043),(e-.091,.028),(e-.153,-.014)):
                    rod("Milled splice bolts",zinc,pt(side,sign*t,.069,z),
                        pt(side,sign*t,.077,z),.006,6)
        s.rear = True
        for j in range(4):
            y=-.69+j*.08
            rod("Riser sockets",iron,(-.575,y,.13),(-.575,y,.165),.031,12)
        s.rear=False
        for y in (-.51,.51):
            box("Guide fishplates",zinc,.537,y,.09,.084,.142,.115,.004)
            rod("Roller journals",iron,(.525,y-.046,.15),(.525,y+.046,.15),.041,12)
        s.finish(levels)

    for kind in (0,1):
        bay(kind,kind,(.34+1.14*kind,))
    for parity in (0,1):
        bay(2,parity,[.34+1.14*i for i in range(2+parity,14,2)])
    for side in (2,3):
        s.rear=side==2
        for sign in (-1,1):
            wallbox("Transfer jamb",iron,side,sign*.256,0,1.71,.046,.107,.59,.002)
            sweep("Portal knee",zinc,pt(side,sign*.29,.02,1.99),
                  pt(side,sign*.70,.02,2.31),_ANGLE,(1,0,0),.002)
        wallbox("Transfer lintel",zinc,side,0,0,2.005,.60,.123,.075,.003)
    s.finish()

    decks=[2.62+2.28*i for i in range(7)]
    for side in range(4):
        s.rear=side in (1,2)
        end=.55 if side<2 else .71
        center=-.015 if side<2 else 0
        width=.18 if side!=3 else .12
        for offset in (-.5,.5):
            wallbox("Landing channel",iron,side,center,.012+offset*width,-.025,
                    2*end,.017,.050,.002)
        count=math.ceil(2*end/.031)
        for i in range(count):
            wallbox("Galvanized grating",zinc,side,center-end+(i+.5)*2*end/count,
                    .012,-.008,.008,width,.016)
        # Guard the inner edge alongside the guide blades.
        n=.098 if side<2 else (.098 if side==2 else -.045)
        for t in (-end+.01,center,end-.01):
            wallbox("Rail shoes",iron,side,t,n,.007,.034,.034,.025,.002)
            rod("Tubular stanchions",zinc,pt(side,t,n,.006),pt(side,t,n,.154),.009)
        for h in (.079,.154):
            rod("Safety rails",zinc,pt(side,-end,n,h),pt(side,end,n,h),.008)
    # The rear strip leads to both lower flight entries through a short
    # transverse grated walkway. Close the rail corners at the bent elbows.
    s.rear=True
    for i in range(16):
        box("Stair access grating",zinc,-.57+.03*i,.133,-.008,.008,.09,.016)
    for y in (.09,.176):
        box("Stair access channels",iron,-.345,y,-.024,.48,.012,.038,.001)
    for sign in (-1,1):
        s.rear=sign>0
        for x, end in ((-.578,-.55),(.435,.55)):
            for h in (.079,.154):
                rod("Corner rail returns",zinc,(x,sign*.71,h),(x,sign*.858,h),.008)
                if x<0:
                    rod("Corner rail elbows",zinc,(x,sign*.858,h),(end,sign*.858,h),.008)
    s.finish(decks)

    # Four reversed flights each gain 0.57 m. Mirroring the sequence on
    # successive stages connects the top exit to the following entry.
    for parity in (0,1):
        s.rear=True
        for j in range(4):
            lane=3-j if parity else j
            x=-.546+lane*.137
            start=.177 if j%2==0 else .837
            direction=1 if j%2==0 else -1
            height=j*.57
            for i in range(22):
                y=start+direction*.66*(i+.5)/22
                h=height+.57*(i+1)/22
                box("Punched stair pans",zinc,x,y,h-.005,.123,.034,.010)
                box("Folded tread lips",iron,x,y-direction*.014,h-.011,.123,.005,.012)
            for dx in (-.059,.059):
                a=(x+dx,start,height-.017)
                b=(x+dx,start+direction*.66,height+.553)
                sweep("Flight stringers",iron,a,b,[(-.006,-.022),(.006,-.022),
                      (.006,.022),(-.006,.022)])
            for i in (0,11,22):
                y=start+direction*.66*i/22
                h=height+.57*i/22
                rod("Stair standards",iron,(x-.056,y,h),(x-.056,y,h+.137),.005)
            rod("Flight handrails",zinc,(x-.056,start,height+.137),
                (x-.056,start+direction*.66,height+.707),.006)
            width=.26 if j<3 else .125
            shift=(1 if not parity else -1)*.0685 if j<3 else 0
            box("Return landing",iron,x+shift,start+direction*.704,height+.56,
                width,.088,.020,.002)
        s.finish(decks[parity:6:2])

    s.rear=True
    for x in (-.20,-.035):
        rod("Escape ladder stiles",iron,(x,.818,7.20),(x,.818,16.48),.011)
    for i in range(81):
        z=7.23+i*.114
        rod("Knurled rungs",zinc,(-.20,.818,z),(-.035,.818,z),.007)
    for i in range(19):
        z=7.59+.48*i
        points=[(-.1175+.119*math.cos(math.pi*j/10),
                 .818+.131*math.sin(math.pi*j/10),z) for j in range(11)]
        for a,b in zip(points,points[1:]):
            rod("Escape hoops",zinc,a,b,.008)
        if i==0:
            for x,y,h in points[2:10:3]:
                rod("Cage uprights",iron,(x,y,h),(x,y,h+8.64),.006)
    s.finish(crown=True)
    s.rear=True
    box("Service disconnect",ivory,-.368,.73,.157,.142,.084,.222,.007)
    for i in range(5):
        box("Cabinet louvers",iron,-.367,.774,.12+i*.015,.088,.009,.005)
    box("Isolation handle",yellow,-.317,.777,.211,.016,.013,.043,.003)
    s.finish(decks)

    for x,y,z in ((.48,-.74,2.72),(-.48,.74,4.98)):
        s.rear=y>0
        direction=1 if y>0 else -1
        box("Flood yoke",iron,x,y,z,.234,.086,.165,.009)
        for dx in (-.045,.045):
            rod("Polished lamp bowls",edge,(x+dx,y,z),(x+dx,y+.061*direction,z),.054,16)
            rod("Recessed work lights",warm,(x+dx,y+.061*direction,z),
                (x+dx,y+.063*direction,z),.044,16)
        for dz in (-.025,.025):
            rod("Impact guard",iron,(x-.105,y+.068*direction,z+dz),
                (x+.105,y+.068*direction,z+dz),.003)
    s.finish()
    for phase,(x,y) in enumerate(((-.44,.71),(.44,-.71))):
        red=_finish("Port lens "+str(phase),(1,.035,.013),.18,.25,glow=7)
        power=red.node_tree.nodes.get("Principled BSDF").inputs["Emission Strength"]
        for n in range(17):
            power.default_value=7 if n%4==2*phase else .15
            power.keyframe_insert(data_path="default_value",frame=ctx.frame(n*.5))
        rod("Beacon pedestal",iron,(x,y,16.31),(x,y,16.656),.042,12)
        rod("Beacon rim",zinc,(x,y,16.65),(x,y,16.668),.041,16)
        rod("Signal fresnel",red,(x,y,16.668),(x,y,16.732),.030,20)
        for i in range(3):
            z=16.681+i*.018
            rod("Lens ribs",red,(x,y,z),(x,y,z+.004),.032,20)
        rod("Storm cap",iron,(x,y,16.733),(x,y,16.745),.039,16)
        rod("Static wick",zinc,(x,y,16.745),(x,y,16.80),.004)
    s.finish(crown=True)
    return col
