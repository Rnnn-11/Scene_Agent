"""Six courses of split slate with three recessed stainless sheet weirs."""
import bmesh
import bpy


OUTLETS = (-0.53, 0.0, 0.53)
COURSES = (0.0, 0.091, 0.198, 0.292, 0.391, 0.480, 0.606)


def _tag(item, inferred=False):
    item["c3d_lod"] = "L1" if inferred else "L2"
    item["c3d_provenance"] = "inferred" if inferred else "observed"


def _finish(bm, ctx, name, materials, inferred=False, bevel=0):
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    for mat in materials:
        mesh.materials.append(mat)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    ctx.collection.objects.link(obj)
    _tag(obj, inferred)
    if bevel:
        mod = obj.modifiers.new("Eased edges", 'BEVEL')
        mod.width = bevel
        mod.segments = 2
        mod = obj.modifiers.new("Planar highlights", 'WEIGHTED_NORMAL')
    return obj


def _material(name, rgb, metallic, roughness, frequency, depth, variation):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*rgb, 1)
    tree = mat.node_tree
    nodes, link = tree.nodes, tree.links.new
    shader = nodes.get("Principled BSDF")
    shader.inputs["Metallic"].default_value = metallic
    shader.inputs["Roughness"].default_value = roughness
    coord = nodes.new("ShaderNodeTexCoord")
    scale = nodes.new("ShaderNodeVectorMath")
    scale.operation = 'MULTIPLY'
    scale.inputs[1].default_value = frequency
    link(coord.outputs["Object"], scale.inputs[0])
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 1
    noise.inputs["Detail"].default_value = 3
    noise.inputs["Roughness"].default_value = 0.63
    link(scale.outputs[0], noise.inputs["Vector"])
    color = nodes.new("ShaderNodeValToRGB")
    for elem, factor in zip(color.color_ramp.elements, (1-variation, 1+variation)):
        elem.color = (*(v*factor for v in rgb), 1)
    link(noise.outputs["Fac"], color.inputs["Fac"])
    link(color.outputs["Color"], shader.inputs["Base Color"])
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = depth
    bump.inputs["Strength"].default_value = 0.38
    link(noise.outputs["Fac"], bump.inputs["Height"])
    link(bump.outputs["Normal"], shader.inputs["Normal"])
    return mat, shader, coord


def _slate_material():
    mat, shader, coord = _material("Slate | cleft laminae", (0.133, 0.164, 0.172),
                                   0, 0.68, (19, 19, 280), 0.0034, 0.13)
    nodes, link = mat.node_tree.nodes, mat.node_tree.links.new
    tint = nodes.new("ShaderNodeVertexColor")
    tint.layer_name = "Cleavage tint"
    mix = nodes.new("ShaderNodeMixRGB")
    mix.blend_type = 'MULTIPLY'
    mix.inputs[0].default_value = 1
    base = shader.inputs["Base Color"].links[0].from_socket
    link(base, mix.inputs[1])
    link(tint.outputs["Color"], mix.inputs[2])
    link(mix.outputs[0], shader.inputs["Base Color"])

    # Slightly uneven tide mark along the pool-facing bed course.
    separate = nodes.new("ShaderNodeSeparateXYZ")
    link(coord.outputs["Object"], separate.inputs[0])
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 28
    link(coord.outputs["Object"], noise.inputs["Vector"])
    edge = nodes.new("ShaderNodeMath")
    edge.operation = 'MULTIPLY_ADD'
    link(noise.outputs["Fac"], edge.inputs[0])
    edge.inputs[1].default_value = 0.024
    edge.inputs[2].default_value = 0.055
    low = nodes.new("ShaderNodeMath")
    low.operation = 'LESS_THAN'
    link(separate.outputs["Z"], low.inputs[0])
    link(edge.outputs[0], low.inputs[1])
    front = nodes.new("ShaderNodeMath")
    front.operation = 'LESS_THAN'
    link(separate.outputs["Y"], front.inputs[0])
    front.inputs[1].default_value = -0.248
    wet = nodes.new("ShaderNodeMath")
    wet.operation = 'MULTIPLY'
    link(low.outputs[0], wet.inputs[0])
    link(front.outputs[0], wet.inputs[1])
    rough = nodes.new("ShaderNodeMath")
    rough.operation = 'MULTIPLY_ADD'
    link(wet.outputs[0], rough.inputs[0])
    rough.inputs[1].default_value = -0.32
    rough.inputs[2].default_value = 0.68
    link(rough.outputs[0], shader.inputs["Roughness"])
    return mat


def _loop(bm, coords):
    return [bm.verts.new(co) for co in coords]


def _bridge(bm, a, b):
    for i in range(len(a)):
        bm.faces.new((a[i-1], a[i], b[i], b[i-1]))


def _box(bm, x0, x1, y0, y1, z0, z1):
    rings = [_loop(bm, [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)])
             for z in (z0, z1)]
    for ring in rings:
        bm.faces.new(ring)
    _bridge(bm, *rings)


def _cap(ctx, limestone):
    bm = bmesh.new()
    # Cross section sweeps the four sides, including a recessed soffit kerf.
    section = [(0.827, 0.297, 0.680), (0.830, 0.300, 0.677),
               (0.830, 0.300, 0.609), (0.827, 0.297, 0.606),
               (0.820, 0.290, 0.606), (0.819, 0.289, 0.607),
               (0.819, 0.289, 0.611), (0.815, 0.285, 0.611),
               (0.815, 0.285, 0.607), (0.814, 0.284, 0.606)]
    rings = [_loop(bm, [(-x, -y, z), (x, -y, z), (x, y, z), (-x, y, z)])
             for x, y, z in section]
    bm.faces.new(rings[0])
    for a, b in zip(rings, rings[1:]):
        _bridge(bm, a, b)
    bm.faces.new(rings[-1])
    _finish(bm, ctx, "Honed coping • continuous drip kerf", [limestone])


def _mortar(ctx, mortar):
    # Grid cells sharing vertices leave three blind channels in the front bed.
    bm = bmesh.new()
    xs = [-0.804] + [c+d for c in OUTLETS for d in (-0.108, 0.108)] + [0.804]
    ys = (-0.254, -0.157, 0.254)
    zs = (0, 0.460, 0.480, 0.606)
    cells = {(i, j, k) for i in range(7) for j in range(2) for k in range(3)
             if not (i % 2 and j == 0 and k == 1)}
    vertices = {}
    for cell in sorted(cells):
        for axis in range(3):
            for step in (-1, 1):
                neighbor = list(cell)
                neighbor[axis] += step
                if tuple(neighbor) in cells:
                    continue
                face = []
                for u, v in ((0, 0), (1, 0), (1, 1), (0, 1)):
                    p = list(cell)
                    p[axis] += int(step > 0)
                    p[(axis+1) % 3] += u
                    p[(axis+2) % 3] += v
                    key = tuple(p)
                    if key not in vertices:
                        vertices[key] = bm.verts.new((xs[p[0]], ys[p[1]], zs[p[2]]))
                    face.append(vertices[key])
                bm.faces.new(face)
    _finish(bm, ctx, "Graphite mortar • recessed beds", [mortar])


def _lengths(rng, a, b, count):
    # Conditional limits also reserve enough stone for the last unit.
    for left in range(count-1, 0, -1):
        lo = max(0.136, b-a-left*0.426)
        hi = min(0.426, b-a-left*0.136)
        end = a + rng.uniform(lo, hi)
        yield a, end
        a = end
    yield a, b


def _block(bm, layer, rng, side, a, b, bottom, top):
    """A dressed bed and an individually split, subtly foliated show face."""
    a += 0.0016
    b -= 0.0016
    along_x = side in ('front', 'rear')
    radius = 0.26 if along_x else 0.81
    sign = -1 if side in ('front', 'left') else 1

    def point(u, depth, z):
        normal = sign * (radius + depth)
        return (u, normal, z) if along_x else (normal, u, z)

    # The corners retreat at each bed, with small chips of different widths.
    chips = [rng.uniform(0.0012, 0.007) for _ in range(4)]
    middle = rng.uniform(0.34, 0.68)
    grain = rng.uniform(0.32, 0.66)
    pitch = rng.uniform(-0.07, 0.07)
    lean = rng.uniform(-0.0022, 0.0022)
    relief = rng.uniform(0.0012, 0.004)
    value = rng.uniform(0.85, 1.15)
    hue = rng.uniform(-0.023, 0.023)

    def facet(verts, factor=1):
        face = bm.faces.new(verts)
        for loop in face.loops:
            loop[layer] = (factor*value*(1-hue), factor*value,
                           factor*value*(1+hue), 1)

    rows = []
    for row in range(6):
        line = []
        for u in (0, middle, 1):
            s = grain + (u-0.5)*pitch + (0.025 if u == middle else 0)
            f = (0, 0.055, s, s+0.015, 0.945, 1)[row]
            lo = a + (chips[0] if row == 0 else chips[2] if row == 5 else 0)
            hi = b - (chips[1] if row == 0 else chips[3] if row == 5 else 0)
            depth = (-0.0028, 0, relief, 0.0002, 0.0014, -0.0018)[row]
            depth += lean*(u-0.5) + rng.uniform(-0.0007, 0.0007)
            z = bottom + f*(top-bottom)
            line.append(bm.verts.new(point(lo+(hi-lo)*u, depth, z)))
        rows.append(line)
    for i in range(5):
        for j in range(2):
            v = [rows[i][j], rows[i][j+1], rows[i+1][j+1], rows[i+1][j]]
            tint = 1.28 if i == 2 else 1
            facet(v[:3], tint)
            facet((v[0], v[2], v[3]), tint)
    border = rows[0] + [r[-1] for r in rows[1:-1]] + rows[-1][::-1]
    border += [r[0] for r in rows[-2:0:-1]]
    backing = []
    for vertex in border:
        co = vertex.co
        backing.append(bm.verts.new(point(co.x if along_x else co.y, -0.033, co.z)))
    facet(backing)
    for i in range(len(border)):
        facet((border[i-1], border[i], backing[i], backing[i-1]))


def _cladding(ctx, rng, slate):
    bm = bmesh.new()
    tint = bm.loops.layers.float_color.new("Cleavage tint")
    for n, (bed, ceiling) in enumerate(zip(COURSES, COURSES[1:])):
        # Through stones alternate direction at the external quoins.
        long_end = 0.81 if n % 2 == 0 else 0.776
        short_end = 0.226 if n % 2 == 0 else 0.26
        z0 = bed + (0.0018 if n else 0)
        z1 = ceiling - 0.0018
        for side in ('front', 'rear', 'left', 'right'):
            end = long_end if side in ('front', 'rear') else short_end
            if side == 'front' and n in (4, 5):
                half = 0.108 if n == 4 else 0.142
                bounds = [-end] + [c+d for c in OUTLETS for d in (-half, half)] + [end]
                for i, (a, b) in enumerate(zip(bounds, bounds[1:])):
                    sill = n == 4 and i % 2 == 1
                    lintel = n == 5 and i % 2 == 1
                    _block(bm, tint, rng, side, a, b, bed if lintel else z0,
                           0.460 if sill else z1)
            else:
                count = (6 if n % 2 == 0 else 5) if end == long_end else 2
                for a, b in _lengths(rng, -end, end, count):
                    _block(bm, tint, rng, side, a, b, z0, z1)
    _finish(bm, ctx, "Blue slate • bonded split-face courses", [slate])


def _outlets(ctx, steel):
    bm, plates = bmesh.new(), bmesh.new()
    for c in OUTLETS:
        # One continuous folded sheet, extruded along the flow direction.
        profile = [(-0.105, 0.460), (0.105, 0.460), (0.105, 0.469),
                   (0.103, 0.469), (0.103, 0.462), (-0.103, 0.462),
                   (-0.103, 0.469), (-0.105, 0.469)]
        a, b = [_loop(bm, [(c+x, y, z) for x, z in profile])
                for y in (-0.342, -0.159)]
        bm.faces.new(a)
        bm.faces.new(b)
        _bridge(bm, a, b)
        _box(plates, c-0.107, c+0.107, -0.159, -0.1572, 0.460, 0.480)
    _finish(bm, ctx, "Three weirs • folded 2 mm stainless", [steel], bevel=0.00025)
    _finish(plates, ctx, "Weir backplates", [steel], inferred=True)


def build_spillway_wall(ctx, variant=0) -> bpy.types.Collection:
    rng = ctx.rng(4199 + int(variant))
    _tag(ctx.collection)
    slate = _slate_material()
    cap, _, _ = _material("Limestone | ivory hone", (0.68, 0.61, 0.50),
                          0, 0.43, (87, 87, 105), 0.00042, 0.065)
    mortar, _, _ = _material("Mortar | graphite", (0.078, 0.086, 0.086),
                             0, 0.83, (440, 440, 440), 0.00085, 0.12)
    steel, shader, _ = _material("316 stainless | linear brush", (0.62, 0.66, 0.68),
                                 1, 0.24, (2600, 62, 2600), 0.000064, 0.035)
    # Directional bump supplies the brushed grain even without an anisotropy input.
    for socket_name in ("Anisotropy", "Anisotropic", "Anisotropy Weight",
                        "Anisotropic IOR Level"):
        anisotropy = shader.inputs.get(socket_name)
        if anisotropy is not None:
            anisotropy.default_value = 0.32
            break
    _mortar(ctx, mortar)
    _cladding(ctx, rng, slate)
    _cap(ctx, cap)
    _outlets(ctx, steel)
    return ctx.collection
