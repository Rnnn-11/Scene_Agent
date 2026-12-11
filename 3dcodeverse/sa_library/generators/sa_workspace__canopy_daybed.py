"""Round basket daybed with a seven-panel folding sun hood."""
from math import cos, sin, pi, exp, radians, copysign

import bpy
import bmesh
from mathutils import Vector, Euler, Matrix


TAU = 2 * pi


def _tag(item, hidden=False):
    item["c3d_lod"] = "L1" if hidden else "L2"
    item["c3d_provenance"] = "inferred" if hidden else "observed"


def _finish(name, rgb, rough, metal=0, pitch=None, basket=False):
    mat = bpy.data.materials.new("Daybed | " + name)
    mat.diffuse_color = (*rgb, 1)
    tree = mat.node_tree
    bs = tree.nodes.get("Principled BSDF")
    bs.inputs["Base Color"].default_value = (*rgb, 1)
    bs.inputs["Metallic"].default_value = metal
    bs.inputs["Roughness"].default_value = rough
    coord = tree.nodes.new("ShaderNodeTexCoord")
    noise = tree.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 85 if pitch else 480
    noise.inputs["Detail"].default_value = 2
    tree.links.new(coord.outputs["Object"], noise.inputs["Vector"])
    ramp = tree.nodes.new("ShaderNodeValToRGB")
    for stop, factor in zip(ramp.color_ramp.elements, (.90, 1.10)):
        stop.color = (*[c * factor for c in rgb], 1)
    tree.links.new(noise.outputs["Fac"], ramp.inputs[0])
    tree.links.new(ramp.outputs[0], bs.inputs["Base Color"])
    remap = tree.nodes.new("ShaderNodeMapRange")
    remap.inputs["To Min"].default_value = rough - .045
    remap.inputs["To Max"].default_value = rough + .045
    tree.links.new(noise.outputs["Fac"], remap.inputs["Value"])
    tree.links.new(remap.outputs[0], bs.inputs["Roughness"])
    if pitch:
        # Alternating strand crowns. UVs on the drum measure arc and height in metres.
        axes = tree.nodes.new("ShaderNodeSeparateXYZ")
        tree.links.new(coord.outputs["UV" if basket else "Object"], axes.inputs[0])

        def math_node(op, a, b=None):
            node = tree.nodes.new("ShaderNodeMath")
            node.operation = op
            for i, v in enumerate((a, b)):
                if isinstance(v, (int, float)):
                    node.inputs[i].default_value = v
                elif v is not None:
                    tree.links.new(v, node.inputs[i])
            return node.outputs[0]

        a = axes.outputs["X"]
        b = axes.outputs["Y"]
        if not basket:
            b = math_node("ADD", b, axes.outputs["Z"])
            bs.inputs["Sheen Weight"].default_value = .19
        u = math_node("MULTIPLY", a, pi / pitch)
        v = math_node("MULTIPLY", b, pi / pitch)
        cross = math_node("MULTIPLY", math_node("SINE", u), math_node("SINE", v))
        crown = math_node("MAXIMUM", math_node("ABSOLUTE", math_node("SINE", u)),
                          math_node("ABSOLUTE", math_node("SINE", v)))
        relief = math_node("ADD", crown, math_node("MULTIPLY", cross, .55))
        bump = tree.nodes.new("ShaderNodeBump")
        bump.inputs["Distance"].default_value = pitch * .14
        bump.inputs["Strength"].default_value = .56
        tree.links.new(relief, bump.inputs["Height"])
        tree.links.new(bump.outputs[0], bs.inputs["Normal"])
    return mat


class _Workshop:
    def __init__(self, collection):
        self.collection = collection

    def mesh(self, name, verts, faces, mat, hidden=False):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(verts, [], faces)
        mesh.update()
        obj = bpy.data.objects.new(name, mesh)
        self.collection.objects.link(obj)
        mesh.materials.append(mat)
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
        _tag(obj, hidden)
        return obj

    def lathe(self, name, profile, mat, center=(0, 0), hidden=False, wicker=False):
        n = 160
        verts = [(center[0] + r*cos(TAU*i/n), center[1] + r*sin(TAU*i/n), z)
                 for r, z in profile for i in range(n)]
        faces = [(j*n+i, j*n+(i+1)%n, (j+1)*n+(i+1)%n, (j+1)*n+i)
                 for j in range(len(profile)-1) for i in range(n)]
        faces += [tuple(reversed(range(n))), tuple(range(len(verts)-n, len(verts)))]
        obj = self.mesh(name, verts, faces, mat, hidden)
        if wicker:
            uv = obj.data.uv_layers.new(name="Basket metres")
            for k, poly in enumerate(obj.data.polygons[:-2]):
                j, i = divmod(k, n)
                for loop, col, row in zip(poly.loop_indices, (i,i+1,i+1,i), (j,j,j+1,j+1)):
                    uv.data[loop].uv = (col/n * .0046 * 1324, profile[row][1])
        return obj

    def tubes(self, name, paths, radius, mat, hidden=False, sides=8):
        verts, faces = [], []
        for points, closed in paths:
            pts = [Vector(p) for p in points]
            start = len(verts)
            normal = None
            for i, p in enumerate(pts):
                prev = pts[(i-1)%len(pts)] if closed or i else p
                nxt = pts[(i+1)%len(pts)] if closed or i+1<len(pts) else p
                t = (nxt-prev).normalized()
                if normal is None:
                    normal = Vector((0,0,1)) if abs(t.z)<.8 else Vector((0,1,0))
                normal = (normal-t*t.dot(normal)).normalized()
                binormal = t.cross(normal)
                for s in range(sides):
                    angle = TAU*s/sides
                    verts.append(p + radius*(normal*cos(angle)+binormal*sin(angle)))
            for i in range(len(pts) if closed else len(pts)-1):
                a = start+i*sides
                b = start+((i+1)%len(pts))*sides
                for s in range(sides):
                    q = (s+1)%sides
                    faces.append((a+s,a+q,b+q,b+s))
            if not closed:
                faces.extend((tuple(reversed(range(start,start+sides))),
                              tuple(range(len(verts)-sides,len(verts)))))
        return self.mesh(name, verts, faces, mat, hidden)


def _pillow(shop, name, w, d, h, center, angles, face, welt):
    rotation = Euler(tuple(radians(v) for v in angles)).to_matrix()
    def point(t, scale, depth):
        c, s = cos(t), sin(t)
        x = copysign(abs(c)**.50, c)
        z = copysign(abs(s)**.52, s)
        # Corner ears and small pulls immediately inside the sewn border.
        gather = exp(-((scale-.84)/.15)**2) * abs(x*z)**3
        bulge = 1 - .22*gather*(1+cos(19*t+.7))
        local = Vector((x*w*.5*scale, d*.5*depth*bulge,
                        z*h*.5*scale - .008*(1-x*x)*scale))
        return rotation @ local + Vector(center)
    rings = [(.055,-1),(.30,-.99),(.58,-.92),(.78,-.76),(.91,-.48),
             (.975,-.20),(1,0),(.975,.20),(.91,.48),(.78,.76),
             (.58,.92),(.30,.99),(.055,1)]
    n = 80
    verts = [point(TAU*i/n, scale, depth) for scale,depth in rings for i in range(n)]
    faces = [(j*n+i,(j+1)*n+i,(j+1)*n+(i+1)%n,j*n+(i+1)%n)
             for j in range(len(rings)-1) for i in range(n)]
    faces.extend((tuple(range(n)),tuple(reversed(range(len(verts)-n,len(verts))))))
    shop.mesh(name, verts, faces, face)
    shop.tubes(name+" | edge welt", [([point(TAU*i/n,1,0) for i in range(n)],True)],
               .0028, welt)


def build_canopy_daybed(ctx, variant=0) -> bpy.types.Collection:
    col = bpy.data.collections.new("Canopy Daybed")
    _tag(col)
    shop = _Workshop(col)
    wicker = _finish("Ash brown basket", (.128,.094,.071), .43, pitch=.0046, basket=True)
    braid = _finish("Twisted ash rail", (.145,.106,.081), .43)
    oat = _finish("Oat canvas", (.69,.59,.49), .80, pitch=.00065)
    sand = _finish("Sand awning", (.52,.38,.25), .78, pitch=.00065)
    lining = _finish("Sand lining", (.58,.46,.33), .80, pitch=.00065)
    binding = _finish("Folded flax binding", (.435,.317,.221), .76, pitch=.00065)
    taupe = _finish("Taupe twill", (.40,.30,.225), .8, pitch=.00065)
    amber = _finish("Amber canvas", (.66,.286,.043), .79, pitch=.00065)
    ochre = _finish("Ochre canvas", (.72,.34,.05), .79, pitch=.00065)
    alloy = _finish("Charcoal powder coat", (.043,.049,.050), .38, .12)
    steel = _finish("Satin stainless", (.62,.66,.68), .24, 1)

    def lock(obj):
        for t in (0,4):
            for prop in ("location","rotation_euler","scale"):
                obj.keyframe_insert(data_path=prop, frame=ctx.frame(t))
        return obj

    lock(shop.lathe("Recessed pedestal", [(.823,0),(.834,.005),(.835,.010),
                    (.835,.061),(.829,.065)], alloy, hidden=True))
    shop.lathe("Woven circular basket", [(.931,.055),(.947,.058),(.961,.066),
               (.968,.079),(.970,.092),(.970,.255),(.968,.265),(.962,.273),
               (.953,.278),(.945,.280)], wicker, wicker=True)

    # Two twisted strands follow the upper rail, with a finer lower binding.
    for z, radius, turns, cord in ((.263,.960,160,.0053),(.084,.967,168,.0024)):
        paths = []
        for offset in (0,pi):
            pts = []
            for i in range(turns*12):
                a = TAU*i/(turns*12)
                r = radius + cord*.84*cos(turns*a+offset)
                pts.append((r*cos(a),r*sin(a),z+cord*.84*sin(turns*a+offset)))
            paths.append((pts,True))
        shop.tubes("Basket cable binding", paths, cord, braid, sides=6)

    shop.lathe("Oat mattress • dished crown", [(.885,.265),(.902,.270),
               (.910,.286),(.910,.366),(.906,.381),(.898,.392),(.875,.399),
               (.84,.402),(.74,.401),(.62,.397),(.48,.391),(.31,.384),
               (.16,.380),(.04,.379)], oat)
    shop.tubes("Mattress double welt", [([(r*cos(TAU*i/160),r*sin(TAU*i/160),z)
               for i in range(160)],True) for r,z in ((.906,.380),(.908,.283))],
               .0037, oat)

    for sign in (-1,1):
        x = sign*1.0575
        lock(shop.lathe("Spun side tray", [(.105,.396),(.122,.397),(.127,.400),
             (.1275,.405),(.1265,.409),(.123,.409),(.119,.405),(.108,.404)],
             steel, (x,.015)))
        shop.tubes("Cantilever bracket", [([(sign*.951,.015,.154),(sign*.981,.015,.172),
                   (sign*1.049,.015,.233),(x,.015,.251),(x,.015,.397)],False)],
                   .012, alloy, sides=16)
        shop.tubes("Hinge socket", [([(sign*.878,0,.241),(sign*.878,0,.425)],False)],
                   .022, alloy, hidden=True)
        for r, a, b, mat in ((.036,.865,.895,alloy),(.020,.894,.902,steel)):
            shop.tubes("Pivot escutcheon", [([(sign*a,0,.42),(sign*b,0,.42)],False)],
                       r, mat, sides=32)

        bm = bmesh.new()
        pose = Matrix.Translation((sign*.904,0,.42)) @ Matrix.Rotation(pi/2,4,"Y")
        bmesh.ops.create_cone(bm, cap_ends=True, segments=6, radius1=.009,
                              radius2=.008, depth=.005, matrix=pose)
        mesh = bpy.data.meshes.new("Pivot retaining screw")
        bm.to_mesh(mesh)
        bm.free()
        screw = bpy.data.objects.new("Pivot retaining screw",mesh)
        col.objects.link(screw)
        screw.data.materials.append(steel)
        _tag(screw)

    # Two loft bays share the middle bow. Each gore tapers into the hinge fan.
    bows = ((.10,.93),(.50,.78),(.91,.22))
    def canopy(theta, bay, across):
        y0,z0 = bows[bay]
        y1,z1 = bows[bay+1]
        s = sin(theta)
        yy = y0*(1-across)+y1*across
        zz = z0*(1-across)+z1*across
        # Crown the unsupported cloth along the rib-to-rib direction.
        yy += .025*sin(pi*across)
        zz += .027*sin(pi*across)
        sag = .012*sin(7*theta)**2*sin(pi*across)*s
        return Vector((.88*cos(theta),yy*s-sag*yy,.42+zz*s-sag*zz))

    for bay in range(2):
        for gore in range(7):
            verts, faces = [], []
            nt, nv = 10, 10
            for i in range(nt+1):
                # Stop within the hinge cap so every edge has finite area.
                theta = max(.008,min(pi-.008,pi*(gore+i/nt)/7))
                for j in range(nv+1):
                    verts.append(canopy(theta,bay,j/nv))
            for i in range(nt):
                for j in range(nv):
                    a = i*(nv+1)+j
                    faces.append((a,a+1,a+nv+2,a+nv+1))
            cloth = lock(shop.mesh("Awning | gore %02d bay %d"%(gore+1,bay+1),
                                   verts,faces,sand))
            cloth.data.materials.append(lining)
            solid = cloth.modifiers.new("Lined outdoor cloth", "SOLIDIFY")
            solid.thickness = .0022
            solid.material_offset = 1

    for idx in range(3):
        bay, v = ((0,0),(0,1),(1,1))[idx]
        arch = [canopy(pi*i/100,bay,v) for i in range(101)]
        inset = [(p.x*.993,p.y*.99,.42+(p.z-.42)*.99) for p in arch]
        lock(shop.tubes("Bent aluminium bow", [(inset,False)], .009, alloy, sides=12))
        lock(shop.tubes("Bound arch piping", [(arch,False)], .0095, binding, sides=12))
    seams = []
    for g in range(1,7):
        theta = pi*g/7
        seam = [canopy(theta,0,j/16) for j in range(16)]
        seam.extend(canopy(theta,1,j/16) for j in range(17))
        seams.append((seam,False))
    lock(shop.tubes("Raised gore seams", seams, .0023, binding))
    _pillow(shop,"Rear pillow • left",.43,.14,.40,(-.40,.43,.585),(-16,-9,-22),taupe,taupe)
    _pillow(shop,"Rear pillow • right",.43,.14,.40,(.37,.44,.590),(-18,11,24),taupe,taupe)
    _pillow(shop,"Amber back pillow",.38,.14,.38,(-.13,.46,.700),(-18,-8,3),amber,amber)
    _pillow(shop,"Ochre scatter pillow",.34,.14,.31,(-.19,.235,.527),(-23,-15,-9),ochre,ochre)
    return col
