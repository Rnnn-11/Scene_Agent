"""Graphite PE wave chaise and its fitted sun towel, in local metres."""
from bisect import bisect_right
from math import cos, exp, hypot, pi, sin, sqrt

import bpy
import bmesh
from mathutils import Vector


TOP = ((-.99, .115), (-.78, .190), (-.48, .287), (-.14, .255),
       (.17, .210), (.44, .285), (.68, .520), (.91, .777), (.99, .790))
SOLE = ((-.99, .073), (-.88, .025), (-.79, 0), (-.75, 0),
        (-.47, .035), (-.14, .065), (.18, .071), (.45, .046),
        (.69, 0), (.75, 0), (.84, .061), (.93, .289), (.99, .691))


def profile(table, y):
    """Shape-preserving cubic with flat tangents at extrema and feet."""
    i = min(len(table) - 2, max(0, bisect_right([k[0] for k in table], y) - 1))

    def slope(j):
        return (table[j+1][1] - table[j][1]) / (table[j+1][0] - table[j][0])

    def tangent(j):
        if j in (0, len(table)-1):
            return slope(max(0, j-1))
        a, b = slope(j-1), slope(j)
        return 2*a*b/(a+b) if a*b > 0 else 0.0

    x, z = table[i]
    h = table[i+1][0] - x
    t = min(1, max(0, (y-x)/h))
    return ((1-t)**2 * ((1+2*t)*z + h*t*tangent(i))
            + t*t * ((3-2*t)*table[i+1][1] + h*(t-1)*tangent(i+1)))


def crown(x, y):
    return profile(TOP, y) - .009 * (abs(x)/.353)**2


def finish(name, rgb, rough, metal=0, weave=False, cotton=False):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*rgb, 1)
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    bsdf.inputs["Metallic"].default_value = metal
    bsdf.inputs["Roughness"].default_value = rough
    if cotton:
        bsdf.inputs["Sheen Weight"].default_value = .13
    uv = nodes.new("ShaderNodeTexCoord").outputs["UV"]
    noise = nodes.new("ShaderNodeTexNoise")
    links.new(uv, noise.inputs["Vector"])
    noise.inputs["Scale"].default_value = 1700 if cotton else 490
    noise.inputs["Detail"].default_value = 2.5

    def math_node(op, a, b=0):
        node = nodes.new("ShaderNodeMath")
        node.operation = op
        for socket, value in zip(node.inputs, (a, b)):
            if isinstance(value, (float, int)):
                socket.default_value = value
            else:
                links.new(value, socket)
        return node.outputs[0]

    height = noise.outputs["Fac"]
    if weave:
        # Complementary binder arches swap the upper tape at each crossing.
        sep = nodes.new("ShaderNodeSeparateXYZ")
        links.new(uv, sep.inputs[0])
        arches = []
        carriers = []
        for axis in ("X", "Y"):
            phase = math_node("MULTIPLY", sep.outputs[axis], pi/.0034)
            arch = math_node("COSINE", phase)
            arches.append(math_node("ABSOLUTE", arch))
            carriers.append(arch)
        checker = math_node("MULTIPLY", carriers[0], carriers[1])
        warp = math_node("ADD", arches[0], math_node("MULTIPLY", checker, .48))
        fill = math_node("SUBTRACT", arches[1], math_node("MULTIPLY", checker, .48))
        height = math_node("ADD", math_node("MAXIMUM", warp, fill),
                           math_node("MULTIPLY", height, .085))

    tint = nodes.new("ShaderNodeValToRGB")
    for stop, factor in zip(tint.color_ramp.elements, (.73, 1.09)):
        stop.color = (*(v*factor for v in rgb), 1)
    links.new(height, tint.inputs[0])
    links.new(tint.outputs[0], bsdf.inputs["Base Color"])
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = .74 if weave else .42
    bump.inputs["Distance"].default_value = .00055 if weave else .00065 if cotton else .00012
    links.new(height, bump.inputs["Height"])
    links.new(bump.outputs[0], bsdf.inputs["Normal"])
    variable_r = math_node("ADD", rough-.03, math_node("MULTIPLY", noise.outputs["Fac"], .06))
    links.new(variable_r, bsdf.inputs["Roughness"])
    return mat


def part(coll, name, vertices, faces, mats, uvs=None, slots=None, hidden=False):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    for mat in mats:
        mesh.materials.append(mat)
    layer = mesh.uv_layers.new(name="Surface metres")
    for i, poly in enumerate(mesh.polygons):
        poly.use_smooth = True
        if slots:
            poly.material_index = slots[i]
        for j, li in enumerate(poly.loop_indices):
            co = vertices[mesh.loops[li].vertex_index]
            layer.data[li].uv = uvs[i][j] if uvs else (co[1], co[2]+co[0])
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    coll.objects.link(obj)
    obj["c3d_lod"] = "L1" if hidden else "L2"
    obj["c3d_provenance"] = "inferred" if hidden else "observed"
    return obj


def bevel(obj, width):
    mod = obj.modifiers.new("Moulded edge radius", "BEVEL")
    mod.width = width
    mod.segments = 3


def outline(y):
    # Clockwise transverse ring viewed from the toe.
    top, low = profile(TOP, y), profile(SOLE, y)
    upper = [(x, crown(x, y)) for x in [-.352 + .704*i/20 for i in range(21)]]
    right = [(.358, top-.011), (.362, top-.016), (.364, top-.024),
             (.365, low+.40*(top-.024-low)), (.362, low+.009),
             (.358, low+.003), (.350, low)]
    return [(x, y, z) for x, z in upper + right + [(-x,z) for x,z in reversed(right)]]


def shell(coll, mat, ys, arc):
    rings = [outline(y) for y in ys]
    n = len(rings[0])
    verts = [v for ring in rings for v in ring]
    faces, uv = [], []
    for i in range(len(rings)-1):
        for j in range(n):
            k = (j+1) % n
            face = (i*n+j, i*n+k, (i+1)*n+k, (i+1)*n+j)
            faces.append(face)
            if j < 21 or j == n-1 or j == 27:
                uv.append([(verts[p][0], arc[p//n]) for p in face])
            else:
                uv.append([(verts[p][1], verts[p][2]) for p in face])
    for i, indices in [(0, reversed(range(n))), (len(ys)-1, range(n))]:
        face = tuple(i*n+j for j in indices)
        faces.append(face)
        uv.append([(verts[p][0], verts[p][2]) for p in face])
    obj = part(coll, "Wicker • continuous wave shell", verts, faces, [mat], uv)
    bevel(obj, .006)


def binding(coll, mat, ys):
    # Closed rounded rectangular path following the margin of the top surface.
    path = []
    def add(x, y):
        path.append(Vector((x, y, crown(x, y)-.001)))
    for sy, sx in [(1, 1), (-1, -1)]:
        for y in ys[::sy]:
            if abs(y) < .953:
                add(sx*.358, y)
        for i in range(11):
            a = pi*i/20
            add(sx*(.326+.032*cos(a)), sy*(.953+.032*sin(a)))
        for i in range(1, 10):
            add(sx*.326*(1-2*i/10), sy*.985)
        for i in range(11):
            a = pi*i/20
            add(-sx*(.326+.032*sin(a)), sy*(.953+.032*cos(a)))
    verts, faces = [], []
    for i, p in enumerate(path):
        t = (path[(i+1)%len(path)]-path[i-1]).normalized()
        u = t.cross(Vector((0, 0, 1))).normalized()
        v = t.cross(u)
        for j in range(10):
            a = 2*pi*j/10
            verts.append(tuple(p+.005*(cos(a)*u+sin(a)*v)))
            k = (i+1)%len(path)
            faces.append((10*i+j, 10*i+(j+1)%10, 10*k+(j+1)%10, 10*k+j))
    part(coll, "Wicker • rolled perimeter binding", verts, faces, [mat])


def towel(coll, mats, ys, arc):
    length = 1.48
    # Arc coordinate measured from the foot hem, in the draped surface.
    start = arc[bisect_right(ys, .944)-1]-length
    xs = sorted(set([-.265, .265] + [i*.072+.036 for i in range(-4,4)]
                    + [-.265+.53*i/60 for i in range(1,60)]))
    ss = sorted(set([0., .003, .012, .021, length-.003, length-.012, length-.021,
                     length] + [length*i/155 for i in range(1,155)]))
    verts, faces, uv, slots = [], [], [], []
    for s in ss:
        for x in xs:
            end = min(s, length-s)
            corner = max(0, 1-end/.009)
            xx = x*(1-.007/.265*corner**2*(abs(x)/.265)**12)
            xx += .0025*sin(5*s)+.0014*sin(17*s)*(abs(x)/.265)**4
            offset = .0025*sin(9*x+.4) * exp(-end/.07)
            along = start+s+offset
            i = max(0, min(len(arc)-2, bisect_right(arc, along)-1))
            f = (along-arc[i])/(arc[i+1]-arc[i])
            y = ys[i]+(ys[i+1]-ys[i])*f
            grade = (profile(TOP, y+.0002)-profile(TOP, y-.0002))/.0004
            # Rounded pile over doubled turned hems, plus two biased cloth folds.
            rise = .0041+.0017*exp(-(end/.012)**4)
            for pos, skew, amp in [(.135, .20, .009), (.68, -.32, .006)]:
                rise += amp*exp(-((s-pos-skew*x)/.023)**2)*(.68+.32*sin(8*x))
            n = sqrt(1+grade*grade)
            verts.append((xx, y-rise*grade/n, crown(xx, y)+rise/n))
    nx = len(xs)
    for i in range(len(ss)-1):
        for j in range(nx-1):
            face = (i*nx+j, i*nx+j+1, (i+1)*nx+j+1, (i+1)*nx+j)
            faces.append(face)
            uv.append([(xs[p%nx], ss[p//nx]) for p in face])
            s = (ss[i]+ss[i+1])/2
            x = (xs[j]+xs[j+1])/2
            hem = min(s, length-s)
            slots.append(2 if .012 < hem < .021 else int((x+.324)//.072)%2)
    obj = part(coll, "Terry • cabana stripe with indigo hem bands",
               verts, faces, mats, uv, slots)
    solid = obj.modifiers.new("Cotton pile and folded edges", "SOLIDIFY")
    solid.thickness = .0025
    bevel(obj, .0008)


def chassis(coll, mat):
    bm = bmesh.new()
    # Inset crossmembers behind the toe and head end returns.
    for y, z in [(-.786, .030), (.726, .040)]:
        for v in bmesh.ops.create_cube(bm, size=1)["verts"]:
            v.co.x *= .65
            v.co.y = v.co.y*.033+y
            v.co.z = v.co.z*.028+z
    mesh = bpy.data.meshes.new("Recessed crossmembers")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("Chassis • recessed end rails", mesh)
    coll.objects.link(obj)
    mesh.materials.append(mat)
    obj["c3d_lod"] = "L1"
    obj["c3d_provenance"] = "inferred"
    bevel(obj, .003)


def build_wave_chaise(ctx, variant=0) -> bpy.types.Collection:
    coll = bpy.data.collections.new("Wave chaise")
    coll["c3d_lod"] = "L2"
    coll["c3d_provenance"] = "observed"
    wicker = finish("Graphite • woven polyethylene", (.105, .101, .105), .45, weave=True)
    cord = finish("Graphite • bound edge", (.105, .101, .105), .45)
    cotton = [finish(name, color, rough, cotton=True) for name, color, rough in (
        ("Cotton • ivory", (.78, .72, .61), .85),
        ("Cotton • burnt orange", (.78, .178, .035), .84),
        ("Cotton • indigo selvedge", (.038, .045, .114), .79))]
    alloy = finish("Aluminium • charcoal coating", (.043, .049, .050), .38, .12)
    ys = sorted(set([round(-.99+1.98*i/180, 7) for i in range(181)]
                    + [p[0] for p in TOP+SOLE]))
    arc = [0.]
    for a, b in zip(ys, ys[1:]):
        arc.append(arc[-1]+hypot(b-a, profile(TOP,b)-profile(TOP,a)))
    shell(coll, wicker, ys, arc)
    binding(coll, cord, ys)
    towel(coll, cotton, ys, arc)
    chassis(coll, alloy)
    return coll
