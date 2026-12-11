"""Deep-seat pool court armchair. All dimensions and weave coordinates are metres."""
from math import cos, exp, hypot, pi, radians, sin, tan

import bmesh
import bpy
from mathutils import Vector


def _tag(item, concealed=False):
    item["c3d_lod"] = "L1" if concealed else "L2"
    item["c3d_provenance"] = "inferred" if concealed else "observed"


def _material(name, rgb, rough, metal=0, weave=False, canvas=False):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*rgb, 1)
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    shader = nodes.get("Principled BSDF")
    shader.inputs["Metallic"].default_value = metal
    shader.inputs["Roughness"].default_value = rough
    shader.inputs["Sheen Weight"].default_value = .14 if canvas else 0
    coords = nodes.new("ShaderNodeTexCoord")
    grain = nodes.new("ShaderNodeTexNoise")
    links.new(coords.outputs["Object"], grain.inputs["Vector"])
    grain.inputs["Scale"].default_value = 1650 if canvas else 540
    grain.inputs["Detail"].default_value = 2

    def math(op, a, b=0):
        node = nodes.new("ShaderNodeMath")
        node.operation = op
        for socket, value in zip(node.inputs, (a, b)):
            if isinstance(value, (float, int)):
                socket.default_value = value
            else:
                links.new(value, socket)
        return node.outputs[0]

    height = grain.outputs["Fac"]
    if weave:
        axes = nodes.new("ShaderNodeSeparateXYZ")
        links.new(coords.outputs["UV"], axes.inputs[0])
        # Each half-wave spans one reed. Signed waves alternate the lift at
        # successive crossings, while their magnitudes round each tape edge.
        u, v = [math("SINE", math("MULTIPLY", axes.outputs[i], pi/.0037))
                for i in range(2)]
        uprights = math("POWER", math("ABSOLUTE", u), .55)
        courses = math("POWER", math("ABSOLUTE", v), .34)
        lift = math("MULTIPLY", u, v)
        warp = math("MULTIPLY", uprights, math("ADD", .65, math("MULTIPLY", lift, .33)))
        weft = math("MULTIPLY", courses, math("SUBTRACT", .70, math("MULTIPLY", lift, .32)))
        height = math("ADD", math("MAXIMUM", warp, weft), math("MULTIPLY", height, .065))

    tint = nodes.new("ShaderNodeValToRGB")
    low, high = (.56, 1.18) if weave else (.95, 1.05)
    for entry, mult in zip(tint.color_ramp.elements, (low, high)):
        entry.color = tuple(c * mult for c in rgb) + (1,)
    links.new(height, tint.inputs["Fac"])
    links.new(tint.outputs["Color"], shader.inputs["Base Color"])
    roughness = math("ADD", rough-.035, math("MULTIPLY", grain.outputs["Fac"], .07))
    links.new(roughness, shader.inputs["Roughness"])
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = .00125 if weave else .00019
    bump.inputs["Strength"].default_value = .75 if weave else .23
    links.new(height, bump.inputs["Height"])
    links.new(bump.outputs["Normal"], shader.inputs["Normal"])
    return mat


def _mesh(col, name, points, faces, mat, uv=None, concealed=False):
    bm = bmesh.new()
    verts = [bm.verts.new(p) for p in points]
    layer = bm.loops.layers.uv.new("Metres") if uv else None
    for i, indices in enumerate(faces):
        face = bm.faces.new([verts[j] for j in indices])
        face.smooth = True
        if uv:
            for loop, coord in zip(face.loops, uv[i]):
                loop[layer].uv = coord
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mat)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    col.objects.link(obj)
    _tag(obj, concealed)
    return obj


def _rim(width, depth, radius):
    """CCW horizontal section with tangent quarter-circle returns."""
    result = []
    for k, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        for j in range(9):
            a = .5*pi*(k+j/8)
            result.append((sx*(width/2-radius)+radius*cos(a),
                           sy*(depth/2-radius)+radius*sin(a)))
    return result


def _tube(col, name, paths, radius, material):
    verts, faces = [], []
    sides = 8
    for line in paths:
        path = [Vector(p) for p in line]
        start, count = len(verts), len(path)
        # All rings have a stable interior direction from their own plane.
        normal = Vector((0, 0, 0))
        for i, p in enumerate(path):
            normal += (p-path[0]).cross(path[(i+1) % count]-path[0])
        normal.normalize()
        for i, p in enumerate(path):
            before = (p-path[i-1]).normalized()
            after = (path[(i+1) % count]-p).normalized()
            axis = (before+after).normalized()
            radial = axis.cross(normal).normalized()
            other = axis.cross(radial)
            for j in range(sides):
                a = 2*pi*j/sides
                verts.append(p+radius*(cos(a)*radial+sin(a)*other))
                k = (j+1) % sides
                base = start+i*sides
                nxt = start+((i+1) % count)*sides
                faces.append((base+j, base+k, nxt+k, nxt+j))
    return _mesh(col, name, verts, faces, material)


def _shell(col, name, lo, hi, z0, top, center, radius, material,
           binding=None, concealed=False):
    """Loft a closed skin and roll its perimeter back onto the end faces."""
    points, faces, uvs, rails = [], [], [], []
    # f locates a cross-section along the tapered loft. Insets and heights
    # generate actual roundovers even on the rising arm caps.
    mid_height = top(0)-z0
    levels = []
    for j in range(7):
        a = j*pi/12
        levels.append((radius*(1-cos(a))/mid_height, radius*(1-sin(a))))
    for j in range(7):
        a = j*pi/12
        levels.append((1-radius*(1-sin(a))/mid_height, radius*(1-cos(a))))
    length = None
    for row, (f, inset) in enumerate(levels):
        w, d = [a+(b-a)*f-2*inset for a, b in zip(lo, hi)]
        cx, cy = center(f)
        ring = _rim(w, d, min(.024-inset*.8, w*.45, d*.45))
        path = [(cx+x, cy+y, z0+(top(y)-z0)*f) for x, y in ring]
        points.extend(path)
        n = len(path)
        if row in (7, 9):
            rails.append(path)
        if length is None:
            # Fixed unwrapped U keeps uprights continuous around flared sides.
            ref = _rim(hi[0], hi[1], .024)
            length = [0.]
            for j, p in enumerate(ref):
                q = ref[(j+1) % n]
                length.append(length[-1]+hypot(q[0]-p[0], q[1]-p[1]))
            repeat = round(length[-1]/.0074)*.0074
            length = [s*repeat/length[-1] for s in length]
        if row:
            for j in range(n):
                k = (j+1) % n
                face = ((row-1)*n+j, (row-1)*n+k, row*n+k, row*n+j)
                faces.append(face)
                uvs.append([(u, points[idx][2]) for u, idx in
                            zip((length[j], length[j+1], length[j+1], length[j]), face)])
    for face in (tuple(reversed(range(n))), tuple(range(len(points)-n, len(points)))):
        faces.append(face)
        uvs.append([points[idx][:2] for idx in face])
    _mesh(col, name, points, faces, material, uvs, concealed)
    if binding:
        _tube(col, name+" • double bound return", rails, .0018, binding)


def _cushion(col, back, canvas, piping, phase):
    # Local xy spans the cushion face. Positive local z faces the sitter.
    width, depth, thick = (.810, .400, .125) if back else (.790, .690, .100)
    hx, hy, hz = width/2, depth/2, thick/2
    radius = .023 if back else .020
    angle = radians(78 if back else 0)
    cy, cz = (.279, .586) if back else (-.080, .342)
    name = "Back pillow" if back else "Seat pad"

    def surface(u, v, w):
        raw = (hx*u, hy*v, hz*w)
        core = [max(-h+radius, min(h-radius, p))
                for p, h in zip(raw, (hx, hy, hz))]
        delta = Vector(raw)-Vector(core)
        x, y, z = Vector(core)+radius*delta.normalized()
        # Fill tension recedes toward the boxed edge and the lower corners.
        crown = max(0, 1-u*u)*max(0, 1-v*v)
        front = max(w, 0)
        z += front*crown*(.013 if back else .004)
        x *= 1-(.012 if back else .024)*max(-w, 0)*abs(v)**3
        if back:
            y += (.0028*sin(6*u+phase)+.002*sin(12*u-.5))*max(v, 0)**2
        # Tapering diagonal puckers from opposite stitched corners.
        for side, end, slope, reach in ((1, 1, .64, .13), (-1, 1, .45, .17),
                                        (1, -1, .86, .10)):
            along = hx*(1-side*u)
            across = hy*(1-end*v)-(.026+slope*along)
            envelope = exp(-(along/reach)**2)*min(1, along/.025)
            fold = .0025*exp(-((across-.016)/.013)**2)-.0045*exp(-(across/.012)**2)
            z += fold*envelope*front
        return (x, cy+y*cos(angle)-z*sin(angle), cz+y*sin(angle)+z*cos(angle))

    points, faces, cache = [], [], {}
    nx, ny, nz = 56, 44, 12
    def vert(i, j, k):
        key = (i, j, k)
        if key not in cache:
            cache[key] = len(points)
            points.append(surface(2*i/nx-1, 2*j/ny-1, 2*k/nz-1))
        return cache[key]

    def panel(count_a, count_b, index):
        for a in range(count_a):
            for b in range(count_b):
                faces.append(tuple(vert(*index(i, j)) for i, j in
                                   ((a,b), (a+1,b), (a+1,b+1), (a,b+1))))
    for k in (0, nz):
        panel(nx, ny, lambda i, j: (i, j, k))
    for j in (0, ny):
        panel(nx, nz, lambda i, k: (i, j, k))
    for i in (0, nx):
        panel(ny, nz, lambda j, k: (i, j, k))
    _mesh(col, name+" • boxed oat canvas", points, faces, canvas)
    rails = []
    for side in (1, -1):
        # At a rolled edge, solve the projection for the actual 8 mm drop.
        dz = radius-.008
        edge_w = side*(hz-radius+radius*dz/(radius*radius-dz*dz)**.5)/hz
        loop = [surface(-1+2*i/nx, -1, edge_w) for i in range(nx)]
        loop += [surface(1, -1+2*j/ny, edge_w) for j in range(ny)]
        loop += [surface(1-2*i/nx, 1, edge_w) for i in range(nx)]
        loop += [surface(-1, 1-2*j/ny, edge_w) for j in range(ny)]
        rails.append(loop)
    _tube(col, name+" • linen welts", rails, .00225, piping)


def build_terrace_chair(ctx, variant=0) -> bpy.types.Collection:
    col = bpy.data.collections.new("TerraceChair")
    _tag(col)
    ash = (.128, .094, .071)
    wicker = _material("Ash brown • alternating PE wicker", ash, .43, weave=True)
    binding = _material("Ash brown • rolled PE binding", ash, .43)
    oat = _material("Oat • solution-dyed canvas", (.69, .59, .49), .80, canvas=True)
    linen = _material("Linen • bias-cut piping", (.52, .43, .35), .77, canvas=True)
    metal = _material("Charcoal • coated aluminium", (.043, .049, .050), .38, .12)
    _shell(col, "Recessed plinth", (.780, .660), (.780, .660), 0,
           lambda y: .055, lambda f: (0, -.018), .006, metal, concealed=True)
    _shell(col, "Tapered wicker seat chest", (.840, .714), (.950, .800), .055,
           lambda y: .305, lambda f: (0, -.034), .019, wicker, binding)
    for side, label in ((-1, "Left"), (1, "Right")):
        _shell(col, label+" arm", (.080, .774), (.092, .774), .279,
               lambda y: .490+.120*y/.774,
               lambda f: (side*(.433+.011*f), -.046), .016, wicker, binding)
    lean = (.830-.281)*tan(radians(12))
    _shell(col, "Raked rear shell", (.943, .085), (.970, .085), .281,
           lambda y: .830, lambda f: (0, .3925-lean*(1-f)), .019, wicker, binding)
    phase = .48*int(variant)
    _cushion(col, False, oat, linen, phase)
    _cushion(col, True, oat, linen, phase)
    return col
