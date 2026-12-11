"""ELV-02 retractable personnel gangway, heel datum at the local origin."""
import math

import bmesh
import bpy
from mathutils import Vector


def _finish(name, rgb, metal, rough, emission=0):
    mat = bpy.data.materials.new("Gangway / " + name)
    mat.diffuse_color = (*rgb, 1)
    nodes = mat.node_tree.nodes
    link = mat.node_tree.links.new
    p = nodes.get("Principled BSDF")
    p.inputs["Base Color"].default_value = (*rgb, 1)
    p.inputs["Metallic"].default_value = metal
    p.inputs["Roughness"].default_value = rough
    if emission:
        p.inputs["Emission Color"].default_value = (*rgb, 1)
        p.inputs["Emission Strength"].default_value = emission
        mat["lamp"] = True
        return mat
    tex = nodes.new("ShaderNodeTexCoord")
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 142
    noise.inputs["Detail"].default_value = 2.4
    link(tex.outputs["Object"], noise.inputs["Vector"])
    ramp = nodes.new("ShaderNodeValToRGB")
    for e, k in zip(ramp.color_ramp.elements, (.78, 1.14)):
        e.color = (*[c * k for c in rgb], 1)
    link(noise.outputs["Fac"], ramp.inputs[0])
    link(ramp.outputs["Color"], p.inputs["Base Color"])
    variation = nodes.new("ShaderNodeMapRange")
    variation.inputs["To Min"].default_value = rough - .075
    variation.inputs["To Max"].default_value = rough + .085
    link(noise.outputs["Fac"], variation.inputs["Value"])
    link(variation.outputs[0], p.inputs["Roughness"])
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = .18
    bump.inputs["Distance"].default_value = .00036
    link(noise.outputs["Fac"], bump.inputs["Height"])
    link(bump.outputs[0], p.inputs["Normal"])
    return mat


class _Shop:
    """Batch like-finished fabricated pieces by assembly and motion."""
    def __init__(self, collection):
        self.collection = collection
        self.parent = None
        self.groups = {}

    def object(self, name, data, inferred=False):
        obj = bpy.data.objects.new(name, data)
        self.collection.objects.link(obj)
        obj.parent = self.parent
        obj["c3d_lod"] = "L2"
        obj["c3d_provenance"] = "inferred" if inferred else "observed"
        return obj

    def prism(self, name, mat, a, b, bevel=0, inferred=False):
        key = (name, mat, self.parent, bevel, inferred)
        bm = self.groups.setdefault(key, None)
        if bm is None:
            bm = self.groups[key] = bmesh.new()
        bottom, top = [[bm.verts.new(p) for p in ring] for ring in (a, b)]
        bm.faces.new(bottom[::-1])
        bm.faces.new(top)
        for i in range(len(a)):
            bm.faces.new((bottom[i-1], bottom[i], top[i], top[i-1]))

    def box(self, name, mat, x, y, z, dx, dy, dz, bevel=.0006, inferred=False):
        base = [(x+i*dx/2, y+j*dy/2) for i, j in ((-1,-1),(1,-1),(1,1),(-1,1))]
        self.prism(name, mat, [(u,v,z-dz/2) for u,v in base],
                   [(u,v,z+dz/2) for u,v in base], bevel, inferred)

    def rod(self, name, mat, a, b, radius, sides=12, inferred=False):
        a, b = Vector(a), Vector(b)
        axis = (b-a).normalized()
        u = axis.orthogonal().normalized() * radius
        v = axis.cross(u)
        ring = [u*math.cos(math.tau*i/sides) + v*math.sin(math.tau*i/sides)
                for i in range(sides)]
        self.prism(name, mat, [a+r for r in ring], [b+r for r in ring], 0, inferred)

    def finish(self):
        for (name, mat, parent, bevel, inferred), bm in self.groups.items():
            self.parent = parent
            mesh = bpy.data.meshes.new(name)
            bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
            bm.to_mesh(mesh)
            bm.free()
            mesh.materials.append(mat)
            obj = self.object(name, mesh, inferred)
            if bevel:
                mod = obj.modifiers.new("Broken edges", "BEVEL")
                mod.width = bevel
                mod.segments = 2
                mod = obj.modifiers.new("Face weighted normals", "WEIGHTED_NORMAL")
            if mat.get("lamp"):
                obj["c3d_emissive"] = True
        self.parent = None


def build_boarding_bridge(ctx, variant=0) -> bpy.types.Collection:
    coll = bpy.data.collections.new("BoardingBridge")
    shop = _Shop(coll)
    box, rod = shop.box, shop.rod
    gun = _finish("Graphite phosphate", (.072,.10,.105), .82,.40)
    zinc = _finish("Hot dipped lattice", (.34,.39,.38), .84,.31)
    ivory = _finish("Salt washed ceramic", (.58,.61,.56), .36,.46)
    ochre = _finish("Safety ochre", (.70,.40,.07), .27,.50)
    black = _finish("EPDM jacket", (.017,.023,.024), .04,.68)
    braid = _finish("Woven cryogenic sleeve", (.20,.25,.25), .55,.53)
    lens = _finish("Flood prismatic glass", (1,.86,.65), .05,.22, 4)
    amber = _finish("Unlock indicator", (.98,.35,.045), .08,.21, .4)
    slide = shop.object("Gangway • telescoping carriage", None)
    slide.empty_display_size = .035
    motion = ((0,0), (1.50,0), (3.1667,-.31), (4.6667,-.65), (8,-.65))
    for t, offset in motion:
        slide.location.x = offset
        slide.keyframe_insert(data_path="location", index=0, frame=ctx.frame(t))
    slide.location.x = 0

    # Alternating longitudinal bearing bars pass each other at the same top datum.
    for moving, start, end, width, n in ((False,0,.82,.32,11),
                                         (True,.72,1.52,.255,9)):
        shop.parent = slide if moving else None
        prefix = "Tongue " if moving else "Carriage "
        rail_y = .112 if moving else .163
        posts = ([.743,1.09,1.465] if moving else [.043,.297,.55,.795])
        grate_start = start if moving else .027
        for i in range(-n, n + (0 if moving else 1)):
            y = (i + (.5 if moving else 0)) * .014
            box(prefix+"serrated bearing bars", zinc, (grate_start+end)/2,y,.036,
                end-grate_start,.003,.010,.00025)
        for i in range(2, int((end-start)/.052)):
            x = start+i*.052
            z = .029 if moving else .019
            rod(prefix+"swaged crossing wires", gun, (x,-width/2,z),
                (x,width/2,z),.0018,8)
        for sign in (-1,1):
            y = sign*(width/2-.004)
            # Flanged lattice girder with open triangular drainage bays.
            for z, dy, dz, material in ((.037,.008,.008,zinc),(.008,.012,.005,gun)):
                box(prefix+"edge flanges",material,(start+end)/2,y,z,end-start,dy,dz)
            cells = 9
            pitch = (end-start-.012)/cells
            for i in range(cells+1):
                x = start+.006+i*pitch
                box(prefix+"web stiffeners",ivory,x,y,.022,.006,.006,.025)
                if i < cells:
                    za, zb = (.011,.033) if i%2 else (.033,.011)
                    rod(prefix+"diagonal web",gun,(x,y,za),(x+pitch,y,zb),.0037,6)
                rod(prefix+"riveted edge",zinc,(x,y+.003*sign,.023),
                    (x,y+.005*sign,.023),.0032,8)
            y = rail_y*sign
            rod(prefix+"continuous handrail",zinc,(posts[0],y,.195),
                (posts[-1],y,.195),.007,20)
            rod(prefix+"kneerail",gun,(posts[0],y,.124),(posts[-1],y,.124),.0038)
            for x in posts:
                box(prefix+"post shoes",gun,x,y,.043,.021,.019,.009,.0012)
                rod(prefix+"stanchions",zinc,(x,y,.044),(x,y,.195),.0049)
                rod(prefix+"handrail unions",gun,(x-.008,y,.195),(x+.008,y,.195),.0079)
                rod(prefix+"post ferrules",ivory,(x,y,.048),(x,y,.063),.0068)
                for bx in (x-.007,x+.007):
                    rod(prefix+"anchor heads",zinc,(bx,y,.047),(bx,y,.049),.0024,6)
            for i in range(13):
                box(prefix+"grip ribs",gun,start+.022+i*(end-start-.044)/12,
                    sign*(width/2-.0035),.0413,.003,.006,.0012,.0002)
        for i in range(3):
            xa = start+.025+i*(end-start-.05)/3
            xb = xa+(end-start-.05)/3
            for s in (-1,1):
                z = .015 if moving else .004
                rod(prefix+"underslung ties",gun,(xa,s*(width/2-.012),z),
                    (xb,-s*(width/2-.012),z),.0024,8,inferred=True)

    shop.parent = slide
    box("Replaceable landing shoe",ivory,1.486,0,.026,.068,.255,.022,.003)
    box("Sill warning inlay",ochre,1.484,0,.038,.068,.253,.006)
    for i in range(8):
        y = -.124+i*.031
        footprint = [(1.452,y),(1.516,y+.011),(1.516,y+.025),(1.452,y+.014)]
        shop.prism("Diagonal nonskid inlay",gun,[(x,v,.0408) for x,v in footprint],
                   [(x,v,.0413) for x,v in footprint])
    for x in (1.46,1.478,1.496,1.514):
        box("Serrated shoe cleats",zinc,x,0,.042,.0026,.246,.002,.0004)
    for s in (-1,1):
        box("Shoe bearing insert",black,1.476,s*.089,.009,.070,.043,.012,.002,True)

    shop.parent = None
    # Pierced heel threshold. Radial sectors leave actual through-holes in the plate.
    for cell in range(6):
        cy = (cell-2.5)*.050
        outer = [(.013,0),(.013,.025),(0,.025),(-.013,.025),
                 (-.013,0),(-.013,-.025),(0,-.025),(.013,-.025)]
        inner = [(.0045*math.cos(i*math.tau/8),.0045*math.sin(i*math.tau/8))
                 for i in range(8)]
        for i in range(8):
            j = (i+1)%8
            rim = (inner[i],outer[i],outer[j],inner[j])
            shop.prism("Scuppered heel threshold",ivory,
                       [(.014+x,cy+y,.037) for x,y in rim],
                       [(.014+x,cy+y,.041) for x,y in rim])
    for x in (.037,.162):
        box("Pier interface crossmember",gun,x,0,.008,.057,.345,.016,.002)
        for s in (-1,1):
            y = s*.152
            rod("Pier mount washers",black,(x,y,.016),(x,y,.018),.011)
            rod("Galvanized mounting studs",zinc,(x,y,.018),(x,y,.026),.0077,6)
    for x in (.245,.507,.77):
        for s in (-1,1):
            y = s*.143
            box("Split journal saddle",ivory,x,y,.023,.040,.026,.030,.002,True)
            rod("Tongue guide rollers",black,(x,s*.129,.023),(x,s*.141,.023),.015,20,True)
            rod("Roller spindle cap",zinc,(x,s*.155,.023),(x,s*.160,.023),.009,6,True)

    # Heel interlock housing with recessed door, slotted grille and captive screws.
    box("Interlock weather seal",black,.126,-.132,.099,.119,.049,.103,.005)
    box("Ochre interlock case",ochre,.126,-.131,.099,.115,.048,.097,.004)
    box("Recessed service cover",gun,.124,-.155,.099,.103,.005,.084,.002)
    box("Engraved handle backplate",zinc,.091,-.159,.097,.013,.003,.033)
    box("Quarter turn latch",black,.091,-.161,.097,.008,.004,.013)
    for i in range(6):
        box("Pressed cabinet louvers",ivory,.132,-.159,.073+i*.007,.041,.005,.0026)
    for x in (.078,.17):
        for z in (.062,.136):
            rod("Cover screws",zinc,(x,-.156,z),(x,-.159,z),.0022,8)
    rod("Pilot jewel bezel",zinc,(.17,-.155,.12),(.17,-.158,.12),.0082,16)
    rod("Amber unlock jewel",amber,(.17,-.158,.12),(.17,-.162,.12),.0063,16)
    strength = amber.node_tree.nodes.get("Principled BSDF").inputs["Emission Strength"]
    for t, value in ((1.5,.4),(2.33,3),(4.6667,.4)):
        strength.default_value = value
        strength.keyframe_insert(data_path="default_value",frame=ctx.frame(t))

    # Flood housing is pitched along the beam; all trim shares its optical axis.
    base = Vector((.14,-.135,.51))
    aim = Vector((1.49,0,.041))-base
    axis = aim.normalized()
    side = axis.cross(Vector((0,0,1))).normalized()
    up = side.cross(axis)
    def surround(name, mat, x0, x1, w, h, rise=0):
        rings = [[base+axis*x+side*(i*w/2)+up*(rise+j*h/2)
                  for i,j in ((-1,-1),(1,-1),(1,1),(-1,1))] for x in (x0,x1)]
        shop.prism(name, mat, *rings, bevel=.001)
    box("Mast socket",gun,.14,-.133,.165,.024,.026,.036,.002)
    rod("Flood standard",ivory,(.14,-.133,.154),(.14,-.133,.48),.0068,16)
    rod("Mast gland",gun,(.14,-.133,.173),(.14,-.133,.184),.009)
    for s in (-1,1):
        rod("Adjustable flood yoke",gun,(.14,-.133,.473),
            base+side*(s*.023),.0035)
    surround("Flood enamel casting",ivory,-.0325,.022,.045,.042)
    surround("Cast lens gasket",black,.022,.025,.043,.039)
    surround("Fluted flood glass",lens,.025,.026,.036,.030)
    surround("Upper glare shield",gun,.012,.0325,.047,.003,.020)
    for i in range(4):
        surround("Cast cooling fins",gun,-.031+i*.007,-.028+i*.007,.047,.044)
    lamp = bpy.data.lights.new("Gangway shoe flood","SPOT")
    lamp.energy = 3.3
    lamp.color = (1,.82,.61)
    lamp.spot_size = math.radians(48)
    lamp.spot_blend = .68
    lamp.shadow_soft_size = .018
    obj = shop.object("Shoe working light",lamp)
    obj.location = base + axis*.033
    obj.rotation_euler = axis.to_track_quat('-Z','Y').to_euler()
    obj["c3d_emissive"] = True

    # Spring take-up drums feed three separate insulated lines along the rear rail.
    # Shape targets match the carriage timing and retain positive bend radii.
    for i, (r, mat, y, z) in enumerate(((.014,braid,.141,.131),
                                         (.009,black,.160,.100),
                                         (.009,black,.139,.073))):
        x0 = .245+i*.043
        x1 = 1.437-i*.021
        shop.parent = None
        box("Take-up drum pedestal",gun,x0,.134,.079,.032,.055,.070,.002,True)
        for yy in (.113,.167):
            rod("Stamped reel flange",ivory,(x0,yy-.002,z),(x0,yy+.002,z),.032,24,True)
            rod("Reel hub",zinc,(x0,yy-.004,z),(x0,yy+.004,z),.010,8,True)
        rod("Wound line drum",gun,(x0,.115,z),(x0,.165,z),.028,20,True)
        for moving, x, direction in ((False,x0,1),(True,x1,-1)):
            shop.parent = slide if moving else None
            if moving:
                box("Moving terminal manifold",gun,x,.126,z,.026,.049,.029,.002,True)
                box("Return manifold spine",ivory,x,.116,(z+.039)/2,.018,.013,z-.039,.001,True)
            rod("Hexagonal utility gland",zinc,(x,y,z),(x+direction*.015,y,z),r*1.28,6,True)
            for j in range(3):
                d = .016+j*.005
                rod("Plug strain relief",black,(x+direction*d,y,z),
                    (x+direction*(d+.0035),y,z),r*1.14,12,True)
        shop.parent = None
        curve = bpy.data.curves.new("Flexible service line","CURVE")
        curve.dimensions = "3D"
        curve.resolution_u = 1
        curve.bevel_depth = r
        curve.bevel_resolution = 3
        curve.use_fill_caps = True
        curve.materials.append(mat)
        spline = curve.splines.new("POLY")
        count = 81
        spline.points.add(count-1)
        def pose(offset):
            sag = (.071,.048,.035)[i]*(1+.32*(-offset/.65))
            for j in range(count):
                u = j/(count-1)
                # Two shallow hanging spans and a common traveling support collar.
                phase = 2*(u*2 % 1)-1
                drop = (math.cosh(1.3)-math.cosh(1.3*phase))/(math.cosh(1.3)-1)
                yield (x0+.029+(x1+offset-x0-.058)*u, y, z-sag*drop)
        for point, xyz in zip(spline.points, pose(0)):
            point.co = (*xyz,1)
        obj = shop.object(("Cryogenic feed","Port power lead","Auxiliary power lead")[i],curve,True)
        obj.shape_key_add(name="Deployed")
        key = obj.shape_key_add(name="Taken up")
        for point, xyz in zip(key.data,pose(-.65)):
            point.co = xyz
        for t, offset in motion:
            key.value = -offset/.65
            key.keyframe_insert(data_path="value",frame=ctx.frame(t))
        key.value = 0
        # Midspan fairlead rides a half-travel equalizing slide.
        trolley = shop.object("Traveling hose hanger",None,True)
        trolley.empty_display_size = .012
        for t, offset in motion:
            trolley.location.x = offset*.5
            trolley.keyframe_insert(data_path="location",index=0,frame=ctx.frame(t))
        trolley.location.x = 0
        shop.parent = trolley
        mid = (x0+x1)/2
        rod("Fairlead ferrule",zinc,(mid-.009,y,z),(mid+.009,y,z),r+.002,16,True)
        rod("Keeper bracket",gun,(mid,y,z+r),(mid,.144,.148),.003,8,True)
        box("Hanger running block",ivory,mid,.144,.148,.027,.016,.012,.002,True)
        shop.parent = None
    rod("Fairlead runner",gun,(.39,.144,.148),(.91,.144,.148),.0038,12,True)
    shop.finish()
    return coll
