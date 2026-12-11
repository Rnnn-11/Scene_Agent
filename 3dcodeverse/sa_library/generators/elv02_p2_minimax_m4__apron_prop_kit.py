"""src/assets/apron_prop_kit.py - Asset `ApronPropKit` (L1, inferred).

Reusable apron prop family.  Every part is built at the origin (base z = 0,
front on -Y) as its own multi-material mesh object so zones can instance the
parts individually by name:

    Tank        6.0 x 2.6 x 2.9  horizontal propellant tank on saddles
    Container   6.0 x 2.4 x 2.6  corrugated cargo box, doors on -X
    Crane       crawler base + slew ring, with child `Crane_Boom` (origin on
                the slew ring so a zone can rotate it about Z)
    Building    6.0 x 2.6 x 2.6  corrugated shed module, doors on -Y

All geometry is procedural bmesh; all materials are layered procedural PBR.
"""
import math

import bmesh
import bpy
from mathutils import Matrix, Vector

MATS = ("TankSteel", "CryoWhite", "HazardRed", "SteelDark", "ContainerPaint",
        "StencilWhite", "CraneYellow", "GlassDark", "ShedPanel", "Concrete",
        "DoorGrey", "AmberLamp")
SLEW_Z = 1.02                      # crane boom pivot origin (top of slew ring)
_BOX_CACHE = {}


# ------------------------------------------------------------------ geometry
def _box_geo(sx, sy, sz, bev):
    key = (round(sx, 4), round(sy, 4), round(sz, 4), round(bev, 4))
    geo = _BOX_CACHE.get(key)
    if geo is None:
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0)
        for v in bm.verts:
            v.co = Vector((v.co.x * sx, v.co.y * sy, v.co.z * sz))
        if bev > 0.0:
            bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bev, segments=1,
                            affect='EDGES', profile=0.5)
        bm.verts.index_update()
        geo = ([v.co.copy() for v in bm.verts], [[v.index for v in f.verts] for f in bm.faces])
        bm.free()
        _BOX_CACHE[key] = geo
    return geo


def add_box(dst, center, size, rot=None, bev=0.006):
    """Chamfered box at `center`, optional 3x3 rotation matrix."""
    cos, faces = _box_geo(size[0], size[1], size[2], bev)
    m = Matrix.Translation(Vector(center))
    if rot is not None:
        m = m @ rot.to_4x4()
    vs = [dst.verts.new(m @ c) for c in cos]
    for f in faces:
        dst.faces.new([vs[i] for i in f])


def add_beam(dst, p0, p1, w, h, bev=0.004):
    """Rectangular bar between two points."""
    p0, p1 = Vector(p0), Vector(p1)
    d = p1 - p0
    if d.length < 1e-6:
        return
    add_box(dst, (p0 + p1) * 0.5, (w, h, d.length), d.to_track_quat('Z', 'Y').to_matrix(), bev)


def add_rod(dst, p0, p1, r, sides=10, smooth=True, r2=None):
    """Cylinder (optionally tapered) between two points."""
    p0, p1 = Vector(p0), Vector(p1)
    d = p1 - p0
    if d.length < 1e-6:
        return
    m = Matrix.Translation((p0 + p1) * 0.5) @ d.to_track_quat('Z', 'Y').to_matrix().to_4x4()
    res = bmesh.ops.create_cone(dst, cap_ends=True, cap_tris=False, segments=sides,
                                radius1=r, radius2=r if r2 is None else r2,
                                depth=d.length, matrix=m)
    if smooth:
        for f in {f for v in res["verts"] for f in v.link_faces}:
            f.smooth = True


def add_tube(dst, pts, r, sides=8, up=(0.0, 0.0, 1.0)):
    """Swept tube along a polyline (parallel-transported frame, capped)."""
    pts = [Vector(p) for p in pts]
    n = len(pts)
    tans = [(pts[min(i + 1, n - 1)] - pts[max(i - 1, 0)]).normalized() for i in range(n)]
    nrm = Vector(up) - tans[0] * tans[0].dot(Vector(up))
    if nrm.length < 1e-4:
        nrm = Vector((1.0, 0.0, 0.0))
    nrm.normalize()
    rings = []
    for i in range(n):
        t = tans[i]
        nrm = (nrm - t * nrm.dot(t)).normalized()
        bi = t.cross(nrm)
        rings.append([dst.verts.new(pts[i] + (nrm * math.cos(a) + bi * math.sin(a)) * r)
                      for a in (k * math.tau / sides for k in range(sides))])
    for i in range(n - 1):
        for k in range(sides):
            k2 = (k + 1) % sides
            dst.faces.new((rings[i][k], rings[i][k2], rings[i + 1][k2], rings[i + 1][k])).smooth = True
    dst.faces.new(list(reversed(rings[0])))
    dst.faces.new(rings[-1])


def add_prism(dst, x0, x1, pts, smooth=False):
    """Extrude a YZ polygon (list of (y, z)) between x0 and x1."""
    a = [dst.verts.new((x0, y, z)) for y, z in pts]
    b = [dst.verts.new((x1, y, z)) for y, z in pts]
    n = len(pts)
    dst.faces.new(list(reversed(a)))
    dst.faces.new(b)
    for i in range(n):
        j = (i + 1) % n
        dst.faces.new([a[i], a[j], b[j], b[i]]).smooth = smooth


def add_lathe_x(dst, prof, cy, cz, seg=32, smooth=True):
    """Revolve an (x, radius) profile about the X axis through (y = cy, z = cz)."""
    rings = []
    for x, r in prof:
        rings.append([dst.verts.new((x, cy + r * math.cos(k * math.tau / seg),
                                     cz + r * math.sin(k * math.tau / seg))) for k in range(seg)])
    for i in range(len(rings) - 1):
        for k in range(seg):
            k2 = (k + 1) % seg
            dst.faces.new((rings[i][k], rings[i + 1][k], rings[i + 1][k2], rings[i][k2])).smooth = smooth
    dst.faces.new(rings[0])
    dst.faces.new(list(reversed(rings[-1])))


def add_wheel(dst, c, axis, r, tube=0.018, spokes=5):
    """Valve hand-wheel: torus rim + hub + spokes, axis = 'X' | 'Y' | 'Z'."""
    c = Vector(c)
    ax = {"X": Vector((1, 0, 0)), "Y": Vector((0, 1, 0)), "Z": Vector((0, 0, 1))}[axis]
    u = {"X": Vector((0, 1, 0)), "Y": Vector((1, 0, 0)), "Z": Vector((1, 0, 0))}[axis]
    v = ax.cross(u)
    add_tube(dst, [c + (u * math.cos(k * math.tau / 16) + v * math.sin(k * math.tau / 16)) * r
                   for k in range(17)], tube, sides=6, up=tuple(ax))
    add_rod(dst, c - ax * 0.04, c + ax * 0.04, 0.035, sides=8)
    for k in range(spokes):
        a = k * math.tau / spokes
        add_rod(dst, c, c + (u * math.cos(a) + v * math.sin(a)) * r, 0.012, sides=6)


# ----------------------------------------------------------------- materials
def _mat(name):
    """Get-or-create a material; returns (mat, nodes, links, bsdf, texcoord, noise)."""
    m = bpy.data.materials.get(name)
    if m is not None:
        return None
    m = bpy.data.materials.new(name)
    N, L = m.node_tree.nodes, m.node_tree.links
    bsdf = next((n for n in N if n.type == 'BSDF_PRINCIPLED'), None)
    if bsdf is None:
        N.clear()
        bsdf = N.new('ShaderNodeBsdfPrincipled')
        out = N.new('ShaderNodeOutputMaterial')
        L.new(bsdf.outputs['BSDF'], out.inputs['Surface'])
    tc = N.new('ShaderNodeTexCoord')
    nz = N.new('ShaderNodeTexNoise')
    nz.inputs['Scale'].default_value = 4.0
    nz.inputs['Detail'].default_value = 7.0
    L.new(tc.outputs['Object'], nz.inputs['Vector'])
    return m, N, L, bsdf, tc, nz


def _bump(N, L, bsdf, height, strength=0.25, dist=0.02):
    bmp = N.new('ShaderNodeBump')
    bmp.inputs['Strength'].default_value = strength
    bmp.inputs['Distance'].default_value = dist
    L.new(height, bmp.inputs['Height'])
    L.new(bmp.outputs['Normal'], bsdf.inputs['Normal'])


def _maprange(N, L, val, fmin, fmax, tmin, tmax, smooth=False):
    mr = N.new('ShaderNodeMapRange')
    if smooth:
        mr.interpolation_type = 'SMOOTHSTEP'
    mr.inputs['From Min'].default_value = fmin
    mr.inputs['From Max'].default_value = fmax
    mr.inputs['To Min'].default_value = tmin
    mr.inputs['To Max'].default_value = tmax
    L.new(val, mr.inputs['Value'])
    return mr.outputs['Result']


def _mixrgb(N, blend, fac, a, b):
    """Colour mix node; `fac` float/socket, `a` / `b` sockets or RGB tuples."""
    mx = N.new('ShaderNodeMix')
    mx.data_type = 'RGBA'
    mx.blend_type = blend
    L = mx.id_data.links
    if isinstance(fac, bpy.types.NodeSocket):
        L.new(fac, mx.inputs[0])
    else:
        mx.inputs[0].default_value = float(fac)
    for sock, val in ((mx.inputs[6], a), (mx.inputs[7], b)):
        if isinstance(val, bpy.types.NodeSocket):
            L.new(val, sock)
        else:
            sock.default_value = (val[0], val[1], val[2], 1.0)
    return mx.outputs[2]


def _pbr(name, base, metallic, rough, bump=0.25, scale=4.0, ribs=None):
    made = _mat(name)
    if made is None:
        return bpy.data.materials[name]
    m, N, L, bsdf, tc, nz = made
    m.diffuse_color = (base[0], base[1], base[2], 1.0)
    nz.inputs['Scale'].default_value = scale
    grime = _maprange(N, L, nz.outputs[0], 0.32, 0.74, 0.60, 1.0)
    L.new(_mixrgb(N, 'MULTIPLY', 0.85, base, grime), bsdf.inputs['Base Color'])
    bsdf.inputs['Metallic'].default_value = metallic
    L.new(_maprange(N, L, nz.outputs[0], 0.25, 0.75, max(0.05, rough - 0.12),
                    min(1.0, rough + 0.12)), bsdf.inputs['Roughness'])
    height = nz.outputs[0]
    if ribs:                                    # vertical rib bump along an axis
        wv = N.new('ShaderNodeTexWave')
        wv.wave_type = 'BANDS'
        wv.bands_direction = ribs
        wv.inputs['Scale'].default_value = 9.0
        L.new(tc.outputs['Object'], wv.inputs['Vector'])
        add = N.new('ShaderNodeMath')
        add.operation = 'ADD'
        L.new(wv.outputs[1], add.inputs[0])
        L.new(height, add.inputs[1])
        height = add.outputs[0]
    if bump > 0.0:
        _bump(N, L, bsdf, height, bump, 0.03 if ribs else 0.02)
    return m


def _tank_shell():
    """TankSteel with a ragged Z-gradient frost blend on the lower third."""
    made = _mat("TankSteel")
    if made is None:
        return bpy.data.materials["TankSteel"]
    m, N, L, bsdf, tc, nz = made
    m.diffuse_color = (0.55, 0.58, 0.62, 1.0)
    sep = N.new('ShaderNodeSeparateXYZ')
    L.new(tc.outputs['Object'], sep.inputs[0])
    frost = _maprange(N, L, sep.outputs['Z'], 1.10, 2.05, 1.0, 0.0, smooth=True)
    fine = N.new('ShaderNodeTexNoise')
    fine.inputs['Scale'].default_value = 14.0
    fine.inputs['Detail'].default_value = 8.0
    L.new(tc.outputs['Object'], fine.inputs['Vector'])
    fz = N.new('ShaderNodeMath')                 # ragged frost line
    fz.operation = 'ADD'
    fz.use_clamp = True
    L.new(frost, fz.inputs[0])
    L.new(_maprange(N, L, fine.outputs[0], 0.3, 0.7, -0.35, 0.35), fz.inputs[1])
    col = _mixrgb(N, 'MIX', fz.outputs[0], (0.55, 0.58, 0.62), (0.86, 0.89, 0.92))
    grime = _maprange(N, L, nz.outputs[0], 0.30, 0.74, 0.72, 1.0)
    L.new(_mixrgb(N, 'MULTIPLY', 0.85, col, grime), bsdf.inputs['Base Color'])
    L.new(_maprange(N, L, fz.outputs[0], 0.0, 1.0, 0.6, 0.0), bsdf.inputs['Metallic'])
    L.new(_maprange(N, L, fz.outputs[0], 0.0, 1.0, 0.45, 0.35), bsdf.inputs['Roughness'])
    _bump(N, L, bsdf, fine.outputs[0], 0.22, 0.02)
    return m


def _container_paint():
    """Per-object paint (Object Info > Random) + rust streaks + edge wear."""
    made = _mat("ContainerPaint")
    if made is None:
        return bpy.data.materials["ContainerPaint"]
    m, N, L, bsdf, tc, nz = made
    m.diffuse_color = (0.42, 0.16, 0.10, 1.0)
    oi = N.new('ShaderNodeObjectInfo')
    ramp = N.new('ShaderNodeValToRGB')
    ramp.color_ramp.interpolation = 'CONSTANT'
    e = ramp.color_ramp.elements
    e[0].position, e[0].color = 0.0, (0.42, 0.16, 0.10, 1.0)
    e[1].position, e[1].color = 0.40, (0.16, 0.28, 0.42, 1.0)
    e2 = e.new(0.72)
    e2.color = (0.45, 0.46, 0.44, 1.0)
    L.new(oi.outputs['Random'], ramp.inputs[0])
    streak = N.new('ShaderNodeMapping')         # vertical rust / dirt streaks
    streak.inputs['Scale'].default_value = (9.0, 9.0, 0.5)
    L.new(tc.outputs['Object'], streak.inputs['Vector'])
    sn = N.new('ShaderNodeTexNoise')
    sn.inputs['Scale'].default_value = 2.0
    sn.inputs['Detail'].default_value = 6.0
    L.new(streak.outputs[0], sn.inputs['Vector'])
    wear = _maprange(N, L, sn.outputs[0], 0.30, 0.72, 0.52, 1.0)
    L.new(_mixrgb(N, 'MULTIPLY', 0.80, ramp.outputs[0], wear), bsdf.inputs['Base Color'])
    bsdf.inputs['Metallic'].default_value = 0.3
    L.new(_maprange(N, L, sn.outputs[0], 0.25, 0.75, 0.50, 0.72), bsdf.inputs['Roughness'])
    _bump(N, L, bsdf, sn.outputs[0], 0.3, 0.015)
    return m


def _emissive(name, base, color, strength):
    made = _mat(name)
    if made is None:
        return bpy.data.materials[name]
    m, N, L, bsdf, tc, nz = made
    m.diffuse_color = (base[0], base[1], base[2], 1.0)
    bsdf.inputs['Base Color'].default_value = (base[0], base[1], base[2], 1.0)
    bsdf.inputs['Roughness'].default_value = 0.35
    bsdf.inputs['Emission Color'].default_value = (color[0], color[1], color[2], 1.0)
    bsdf.inputs['Emission Strength'].default_value = strength
    return m


def _materials():
    return {
        "TankSteel": _tank_shell(),
        "CryoWhite": _pbr("CryoWhite", (0.86, 0.89, 0.92), 0.0, 0.35, bump=0.2, scale=11.0),
        "HazardRed": _pbr("HazardRed", (0.70, 0.10, 0.06), 0.1, 0.55, bump=0.2),
        "SteelDark": _pbr("SteelDark", (0.12, 0.13, 0.14), 0.8, 0.45, bump=0.3),
        "ContainerPaint": _container_paint(),
        "StencilWhite": _pbr("StencilWhite", (0.82, 0.83, 0.80), 0.0, 0.65, bump=0.15, scale=8.0),
        "CraneYellow": _pbr("CraneYellow", (0.80, 0.58, 0.08), 0.3, 0.5, bump=0.25),
        "GlassDark": _pbr("GlassDark", (0.02, 0.03, 0.04), 0.0, 0.1, bump=0.0),
        "ShedPanel": _pbr("ShedPanel", (0.34, 0.37, 0.40), 0.5, 0.55, bump=0.6, ribs='X'),
        "Concrete": _pbr("Concrete", (0.40, 0.41, 0.42), 0.0, 0.85, bump=0.45, scale=6.0),
        "DoorGrey": _pbr("DoorGrey", (0.22, 0.23, 0.25), 0.5, 0.5, bump=0.3),
        "AmberLamp": _emissive("AmberLamp", (0.30, 0.20, 0.10), (1.0, 0.65, 0.25), 5.0),
    }


def _merge(bms, mats, name, origin=(0.0, 0.0, 0.0)):
    """Join the per-material bmeshes into one mesh (only used slots are kept)."""
    out = bmesh.new()
    used = []
    for key in MATS:
        bm = bms[key]
        if len(bm.faces) == 0:
            bm.free()
            continue
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        tmp = bpy.data.meshes.new("tmp_" + key)
        bm.to_mesh(tmp)
        bm.free()
        n0 = len(out.faces)
        out.from_mesh(tmp)
        bpy.data.meshes.remove(tmp)
        out.faces.ensure_lookup_table()
        for f in out.faces[n0:]:
            f.material_index = len(used)
        used.append(key)
    if origin != (0.0, 0.0, 0.0):
        bmesh.ops.translate(out, verts=list(out.verts), vec=-Vector(origin))
    me = bpy.data.meshes.new(name)
    out.to_mesh(me)
    out.free()
    for key in used:
        me.materials.append(mats[key])
    me.update()
    return me


def _new_bms():
    return {k: bmesh.new() for k in MATS}


# ---------------------------------------------------------------------- Tank
def _tank(b):
    """6.0 m horizontal propellant tank: shell, saddles, manifold, ladder platform."""
    S, W, R, D = b["TankSteel"], b["CryoWhite"], b["HazardRed"], b["SteelDark"]
    RT, AZ, HL, DOME = 1.3, 1.6, 2.5, 0.5                     # radius, axis z, half length, dome depth
    prof = [(-HL - DOME * math.cos(k * math.pi / 16), max(0.03, RT * math.sin(k * math.pi / 16)))
            for k in range(9)]
    prof += [(HL + DOME * math.cos(k * math.pi / 16), max(0.03, RT * math.sin(k * math.pi / 16)))
             for k in range(8, -1, -1)]
    add_lathe_x(S, prof, 0.0, AZ, seg=36)
    for sx in (-1.0, 1.0):                                   # hazard bands + weld seams at the domes
        add_rod(R, (sx * 2.42, 0, AZ), (sx * 2.16, 0, AZ), RT + 0.012, sides=36)
        add_rod(D, (sx * 2.52, 0, AZ), (sx * 2.47, 0, AZ), RT + 0.014, sides=36)
        add_rod(D, (sx * 1.72, 0, AZ), (sx * 1.69, 0, AZ), RT + 0.010, sides=36)
    for x in (-1.0, 0.0, 1.0):                               # 3 dark saddle straps + tension lugs
        add_rod(D, (x - 0.07, 0, AZ), (x + 0.07, 0, AZ), RT + 0.02, sides=36)
        for sy in (-1.0, 1.0):
            add_box(D, (x, sy * 1.33, 1.05), (0.20, 0.07, 0.20), bev=0.01)
            add_rod(D, (x - 0.12, sy * 1.33, 1.05), (x + 0.12, sy * 1.33, 1.05), 0.025, sides=8)
    for x in (-1.25, 1.25):                                  # saddles: 0.4 thick, 2.4 wide, z 0..1.2
        for k in range(12):                                  # cradle built from convex strips
            a0 = math.radians(-62.0 + 124.0 * k / 12)
            a1 = math.radians(-62.0 + 124.0 * (k + 1) / 12)
            y0, z0 = RT * math.sin(a0), AZ - RT * math.cos(a0)
            y1, z1 = RT * math.sin(a1), AZ - RT * math.cos(a1)
            add_prism(D, x - 0.2, x + 0.2, [(y0, 0.0), (y1, 0.0), (y1, z1), (y0, z0)])
        add_box(D, (x, 0.0, 0.03), (0.62, 2.56, 0.06), bev=0.01)                 # base plate
        for sy in (-1.0, 1.0):
            add_prism(D, x - 0.03, x + 0.03, [(sy * 0.9, 0.06), (sy * 1.24, 0.06), (sy * 1.24, 0.50)])
            for dx in (-0.25, 0.25):
                add_rod(D, (x + dx, sy * 1.18, 0.06), (x + dx, sy * 1.18, 0.09), 0.022, sides=6, smooth=False)
    my, mz = 0.72, 2.72                                      # top manifold header r 0.15
    add_rod(W, (-1.35, my, mz), (1.35, my, mz), 0.15, sides=14)
    for x in (-1.35, 1.35):
        add_rod(W, (x, my, mz), (x, my, mz - 0.34), 0.15, sides=14)
        add_rod(D, (x, my, mz - 0.02), (x, my, mz + 0.04), 0.20, sides=14)
    for x in (-0.85, 0.0, 0.85):                             # 3 valves, wheel r 0.18
        add_rod(D, (x - 0.16, my, mz), (x + 0.16, my, mz), 0.175, sides=14)
        add_rod(W, (x, my, mz), (x, my - 0.30, mz), 0.08, sides=10)
        add_box(D, (x, my - 0.22, mz), (0.22, 0.20, 0.22), bev=0.03)
        add_rod(D, (x, my - 0.30, mz), (x, my - 0.42, mz), 0.04, sides=8)
        add_wheel(R, (x, my - 0.42, mz), 'Y', 0.18)
    add_rod(W, (0.42, my, mz), (0.42, my, 2.90), 0.07, sides=10)                 # relief stack to 2.9
    add_rod(D, (0.42, my, 2.86), (0.42, my, 2.90), 0.10, sides=10)
    add_rod(D, (0.42, my, 2.68), (0.42, my, 2.72), 0.11, sides=10)
    add_tube(W, [(-0.42, my, mz), (-0.42, my, 2.80), (-0.42, 0.32, 2.84), (-0.42, 0.0, 2.84)],
             0.06, sides=8)                                                      # crown fill nozzle
    add_rod(D, (-0.42, 0.0, 2.84), (-0.42, 0.0, 2.90), 0.11, sides=10)
    add_box(D, (0.42, my - 0.18, 2.52), (0.16, 0.05, 0.14), bev=0.008)           # gauge box
    px, py, pz = -0.45, -1.62, 1.72                            # ladder + platform on -Y
    add_box(D, (px, py, pz), (1.1, 0.62, 0.05), bev=0.006)
    for s in (-1.0, 1.0):
        add_box(D, (px + s * 0.55, py, pz - 0.06), (0.05, 0.62, 0.08), bev=0.004)
        for yy in (py - 0.28, py + 0.28):
            add_rod(D, (px + s * 0.52, yy, pz), (px + s * 0.52, yy, pz + 0.95), 0.022, sides=8)
        add_rod(D, (px + s * 0.52, py - 0.28, pz + 0.95), (px + s * 0.52, py + 0.28, pz + 0.95), 0.022, sides=8)
        add_rod(D, (px + s * 0.52, py - 0.28, pz + 0.50), (px + s * 0.52, py + 0.28, pz + 0.50), 0.016, sides=8)
        add_beam(D, (px + s * 0.50, py + 0.28, pz - 0.05), (px + s * 0.50, -1.12, 0.95), 0.05, 0.07)
        add_beam(D, (px + s * 0.50, py + 0.28, pz - 0.05), (px + s * 0.50, py + 0.28, 0.02), 0.05, 0.05)
    add_rod(D, (px - 0.52, py - 0.28, pz + 0.95), (px + 0.52, py - 0.28, pz + 0.95), 0.022, sides=8)
    add_rod(D, (px - 0.52, py + 0.28, pz + 0.95), (px + 0.52, py + 0.28, pz + 0.95), 0.022, sides=8)
    lx = px + 0.80
    for s in (-1.0, 1.0):
        add_rod(D, (lx + s * 0.2, py - 0.30, 0.02), (lx + s * 0.2, py - 0.30, pz + 0.95), 0.022, sides=8)
    z = 0.30
    while z < pz + 0.9:
        add_rod(D, (lx - 0.2, py - 0.30, z), (lx + 0.2, py - 0.30, z), 0.014, sides=6)
        z += 0.30
    for zz in (0.6, 1.4):
        add_box(D, (lx - 0.2, py - 0.19, zz), (0.04, 0.24, 0.04), bev=0.0)
    add_box(D, (px, py, pz - 0.16), (0.26, 0.26, 0.26), bev=0.02)                # pump / fill box
    add_tube(W, [(px, py, pz - 0.28), (px, py, 0.30), (px + 0.25, py, 0.18), (px + 1.3, py, 0.18)],
             0.06, sides=8)                                                      # fill line to ground
    add_box(D, (px + 1.45, py, 0.16), (0.34, 0.30, 0.30), bev=0.02)
    add_rod(D, (px + 1.62, py, 0.16), (px + 1.70, py, 0.16), 0.09, sides=10)


# ----------------------------------------------------------------- Container
def _container(b):
    """6.0 x 2.4 x 2.6 corrugated cargo box, double doors on the -X end."""
    P, Wt, D = b["ContainerPaint"], b["StencilWhite"], b["SteelDark"]
    L_, W_, H_ = 6.0, 2.4, 2.6
    add_box(P, (0.0, 0.0, 1.34), (L_ - 0.10, W_ - 0.10, H_ - 0.10), bev=0.01)   # inner skin
    for sy in (-1.0, 1.0):                                                      # long sides: 24 ribs
        for k in range(24):
            x = -2.76 + k * 0.24
            add_box(P, (x, sy * 1.165, 1.32), (0.15, 0.04, 2.26), bev=0.014)    # stepped trapezoid
            add_box(P, (x, sy * 1.190, 1.32), (0.07, 0.04, 2.26), bev=0.010)
        for z, h in ((0.09, 0.18), (2.55, 0.10)):                               # bottom / top rails
            add_box(P, (0.0, sy * 1.165, z), (L_, 0.07, h), bev=0.01)
    for sx in (-1.0, 1.0):                                                      # end frames
        for sy in (-1.0, 1.0):
            add_box(P, (sx * 2.95, sy * 1.15, 1.3), (0.10, 0.10, H_), bev=0.012)
        for z in (0.09, 2.55):
            add_box(P, (sx * 2.95, 0.0, z), (0.10, W_, 0.18 if z < 1 else 0.10), bev=0.01)
    for k in range(9):                                                          # +X end ribs
        add_box(P, (2.95, -0.96 + k * 0.24, 1.32), (0.05, 0.10, 2.24), bev=0.01)
    for k in range(11):                                                         # roof ribs
        add_box(P, (-2.5 + k * 0.5, 0.0, 2.57), (0.22, W_ - 0.24, 0.04), bev=0.012)
    add_box(P, (0.0, 0.0, 2.585), (L_ - 0.12, W_ - 0.12, 0.03), bev=0.006)
    for sx in (-1.0, 1.0):                                                      # 8 corner castings
        for sy in (-1.0, 1.0):
            for z in (0.09, 2.51):
                add_box(D, (sx * 2.91, sy * 1.11, z), (0.18, 0.18, 0.18), bev=0.012)
                add_box(P, (sx * 2.92, sy * 1.12, z), (0.19, 0.10, 0.09), bev=0.006)
    for sy in (-1.0, 1.0):                                                      # double doors on -X
        add_box(P, (-2.955, sy * 0.555, 1.32), (0.05, 1.06, 2.22), bev=0.01)
        add_box(P, (-2.985, sy * 0.555, 1.32), (0.02, 0.92, 2.02), bev=0.008)
        for y in (sy * 0.30, sy * 0.80):                                        # 4 lock bars + handles
            add_rod(D, (-3.02, y, 0.22), (-3.02, y, 2.42), 0.022, sides=8)
            for z in (0.26, 2.38):
                add_box(D, (-3.01, y, z), (0.05, 0.09, 0.07), bev=0.006)
            add_box(D, (-3.035, y, 1.20), (0.03, 0.06, 0.10), bev=0.006)
            add_beam(D, (-3.045, y, 1.20), (-3.045, y - sy * 0.20, 1.14), 0.025, 0.035)
        for z in (0.45, 1.30, 2.15):
            add_box(D, (-2.99, sy * 1.085, z), (0.05, 0.06, 0.14), bev=0.008)    # hinges
    add_box(D, (-3.0, 0.0, 1.32), (0.03, 0.04, 2.2), bev=0.006)                 # door gasket
    rot = Matrix.Rotation(math.radians(35.0), 3, 'Y')
    for sy in (-1.0, 1.0):                                                      # stencil block markings
        y = sy * 1.213                                                       # clear of the ribs
        for x, z, w, h in ((1.2, 2.05, 0.55, 0.26), (1.2, 1.70, 0.55, 0.10), (-1.5, 2.10, 0.20, 0.20),
                           (-1.2, 2.10, 0.20, 0.20), (-0.9, 2.10, 0.20, 0.20), (-1.5, 1.80, 0.80, 0.07),
                           (-0.2, 0.80, 0.34, 0.34), (0.3, 0.62, 0.70, 0.08), (0.3, 0.95, 0.70, 0.08)):
            add_box(Wt, (x, y, z), (w, 0.012, h), bev=0.0)
        for k in range(4):                                                      # hazard chevrons
            add_box(Wt, (-2.4 + k * 0.16, y, 0.42), (0.08, 0.012, 0.30), rot, bev=0.0)


# --------------------------------------------------------------------- Crane
def _crane_base(b):
    """Crawler base: two tracks, carbody, slew ring, cab (2.6 x 2.4 footprint)."""
    Y, D, G = b["CraneYellow"], b["SteelDark"], b["GlassDark"]
    for sy in (-1.0, 1.0):                                   # crawler tracks 2.6 x 0.5 x 0.55
        y = sy * 0.9
        add_box(D, (0.0, y, 0.275), (2.6, 0.5, 0.55), bev=0.09)
        for sx in (-1.0, 1.0):                               # drive sprocket + idler hubs
            add_rod(D, (sx * 1.06, y - 0.27, 0.275), (sx * 1.06, y + 0.27, 0.275), 0.21, sides=14)
            add_rod(Y, (sx * 1.06, y - 0.29, 0.275), (sx * 1.06, y + 0.29, 0.275), 0.09, sides=10)
        for k in range(5):                                   # track rollers
            x = -0.8 + k * 0.4
            add_rod(D, (x, y - 0.265, 0.16), (x, y + 0.265, 0.16), 0.10, sides=10)
        for k in range(13):                                  # grouser shoes on top / bottom runs
            x = -1.2 + k * 0.2
            add_box(D, (x, y, 0.555), (0.11, 0.52, 0.03), bev=0.006)
            add_box(D, (x, y, 0.012), (0.11, 0.52, 0.03), bev=0.006)
        add_box(Y, (0.0, y, 0.50), (1.9, 0.54, 0.10), bev=0.02)                # track frame guard
        for k in range(6):                                   # bolt heads on the guard
            add_rod(D, (-0.75 + k * 0.30, y + sy * 0.262, 0.50), (-0.75 + k * 0.30, y + sy * 0.262, 0.52),
                    0.018, sides=6, smooth=False)
    add_box(Y, (0.0, 0.0, 0.725), (2.0, 1.4, 0.35), bev=0.03)                  # carbody z 0.55..0.90
    add_box(D, (0.0, 0.0, 0.57), (2.1, 1.5, 0.05), bev=0.01)
    for sx in (-1.0, 1.0):                                   # tow lugs + access steps
        add_box(D, (sx * 1.02, 0.0, 0.70), (0.10, 0.26, 0.16), bev=0.02)
        add_rod(D, (sx * 1.06, -0.10, 0.70), (sx * 1.06, 0.10, 0.70), 0.03, sides=8)
        for z in (0.30, 0.52):
            add_box(D, (sx * 0.55, -1.19, z), (0.34, 0.08, 0.03), bev=0.006)
    add_rod(D, (0.0, 0.0, 0.90), (0.0, 0.0, SLEW_Z), 0.55, sides=28)           # slew ring r 0.55, h 0.12
    add_rod(Y, (0.0, 0.0, 0.90), (0.0, 0.0, 0.935), 0.60, sides=28)
    for k in range(16):                                      # ring bolts
        a = k * math.tau / 16.0
        add_rod(D, (0.575 * math.cos(a), 0.575 * math.sin(a), 0.93),
                (0.575 * math.cos(a), 0.575 * math.sin(a), 0.955), 0.014, sides=6, smooth=False)
    # upper works: machinery deck, cab offset to -Y beside the boom, counterweight on +Y
    add_box(Y, (0.25, 0.10, 1.10), (2.0, 1.3, 0.16), bev=0.02)                 # deck 1.02..1.18
    cx, cy = 0.75, -0.70                                    # cab 0.9 x 0.8 x 0.9 at z 1.05..1.95
    add_box(Y, (cx, cy, 1.50), (0.9, 0.8, 0.9), bev=0.03)
    add_box(D, (cx, cy, 1.97), (0.94, 0.84, 0.05), bev=0.01)                   # cab roof
    add_box(G, (cx, cy - 0.402, 1.62), (0.74, 0.02, 0.50), bev=0.004)          # windscreen on -Y
    for sx in (-1.0, 1.0):                                   # side windows
        add_box(G, (cx + sx * 0.452, cy, 1.62), (0.02, 0.60, 0.46), bev=0.004)
    add_box(G, (cx, cy + 0.402, 1.62), (0.66, 0.02, 0.40), bev=0.004)          # rear window
    add_box(D, (cx, cy, 1.05), (0.96, 0.86, 0.06), bev=0.01)                   # cab skirt
    add_rod(D, (cx + 0.40, cy - 0.44, 1.95), (cx + 0.40, cy - 0.44, 2.35), 0.012, sides=6)   # antenna
    add_box(D, (cx, cy - 0.48, 1.14), (0.50, 0.10, 0.05), bev=0.006)           # cab step
    add_box(Y, (-0.10, 0.62, 1.38), (1.30, 0.60, 0.56), bev=0.03)              # engine housing
    for k in range(6):                                       # housing louver slats
        add_box(D, (-0.60 + k * 0.2, 0.925, 1.42), (0.14, 0.02, 0.34), bev=0.004)
    add_rod(D, (-0.50, 0.75, 1.66), (-0.50, 0.75, 2.25), 0.045, sides=10)      # exhaust
    add_rod(D, (-0.50, 0.75, 2.22), (-0.50, 0.75, 2.26), 0.06, sides=10)
    add_box(D, (-0.05, 0.98, 1.22), (1.44, 0.34, 0.50), bev=0.03)              # counterweight
    for sx in (-1.0, 1.0):                                   # boom foot brackets + pins
        add_box(Y, (sx * 0.29, -0.05, 1.28), (0.08, 0.16, 0.26), bev=0.012)
        add_rod(D, (sx * 0.30, -0.05, 1.26), (sx * 0.36, -0.05, 1.26), 0.05, sides=10)
    add_rod(D, (-0.62, -0.05, 1.26), (0.62, -0.05, 1.26), 0.04, sides=10)      # boom foot pin
    add_box(D, (-0.30, -0.20, 1.20), (0.40, 0.24, 0.06), bev=0.01)             # winch bed plate


def _crane_boom(b):
    """Lattice boom + A-frame + hook block, built in slew-ring local space."""
    Y, D = b["CraneYellow"], b["SteelDark"]
    ang = math.radians(55.0)
    ax = Vector((0.0, -math.cos(ang), math.sin(ang)))         # boom axis toward -Y
    up = Vector((0.0, math.sin(ang), math.cos(ang)))
    foot = Vector((0.0, -0.05, 0.24))                         # boom foot pin above the slew origin
    tip = foot + ax * 5.0                                     # tip ~ (0, -2.92, 5.36) in world space
    side = Vector((1.0, 0.0, 0.0))
    chords = [side * sx * 0.225 + up * su * 0.225 for sx, su in
              ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0))]   # ring order around the boom
    for c in chords:
        add_beam(Y, foot + c, tip + c, 0.05, 0.05)
    n = 10                                                     # diagonals every 0.5 m
    for i in range(n):
        t0, t1 = i / n, (i + 1) / n
        for k in range(4):
            c0, c1 = chords[k], chords[(k + 1) % 4]
            p0 = foot + ax * 5.0 * t0 + c0
            p1 = foot + ax * 5.0 * t1 + c1
            if i % 2:
                p0, p1 = foot + ax * 5.0 * t0 + c1, foot + ax * 5.0 * t1 + c0
            add_beam(Y, p0, p1, 0.028, 0.028, bev=0.003)
            add_beam(Y, foot + ax * 5.0 * t0 + c0, foot + ax * 5.0 * t0 + c1, 0.03, 0.03, bev=0.003)
    for c in chords:
        add_beam(Y, tip + c, tip + c + ax * 0.12, 0.05, 0.05)
    add_box(D, tip + ax * 0.06, (0.52, 0.16, 0.16), Matrix.Rotation(ang, 3, 'X'))    # tip head
    add_rod(D, tip + ax * 0.10 - side * 0.30, tip + ax * 0.10 + side * 0.30, 0.07, sides=12)  # sheave
    # A-frame mast (0.08 box) + 2 pendant cables + 2 backstays
    mast_top = Vector((0.0, 0.62, 4.30))
    for sx in (-1.0, 1.0):
        top = mast_top + Vector((sx * 0.10, 0.0, 0.0))
        add_beam(Y, (sx * 0.34, -0.20, 0.16), top, 0.08, 0.08)                     # front legs on the deck
        add_beam(Y, (sx * 0.30, 0.70, 0.64), top, 0.08, 0.08)                      # rear legs on the housing
        add_beam(Y, (sx * 0.32, 0.05, 1.60), (sx * 0.32, 0.66, 1.60), 0.05, 0.05)  # cross tie
        add_rod(D, top + Vector((sx * 0.02, 0.0, 0.0)), tip + ax * 0.10 + side * sx * 0.22, 0.014, sides=6)
        add_rod(D, top, (sx * 0.30, 1.05, 0.25), 0.012, sides=6)                   # backstay
    add_rod(D, mast_top - side * 0.16, mast_top + side * 0.16, 0.05, sides=10)
    add_rod(D, (-0.32, 0.05, 1.60), (0.32, 0.05, 1.60), 0.03, sides=8)
    add_box(D, mast_top + Vector((0.0, 0.0, 0.10)), (0.14, 0.14, 0.12), bev=0.01)   # mast head sheave box
    add_rod(D, (0.0, 0.20, 0.18), (0.0, 0.20, 0.95), 0.06, sides=12)                # hoist winch drum
    for z in (0.18, 0.93):
        add_rod(D, (0.0, 0.20, z), (0.0, 0.20, z + 0.03), 0.10, sides=12)
    # hook block + cable 1.5 m below the tip
    hook_top = tip + ax * 0.10 + Vector((0.0, 0.0, -1.5))
    for sx in (-1.0, 0.0, 1.0):
        add_rod(D, tip + ax * 0.10 + side * sx * 0.04, hook_top + side * sx * 0.04, 0.010, sides=6)
    add_box(Y, hook_top + Vector((0.0, 0.0, -0.12)), (0.20, 0.12, 0.26), bev=0.03)
    add_rod(D, hook_top + Vector((0.0, 0.0, -0.26)), hook_top + Vector((0.0, 0.0, -0.36)), 0.03, sides=8)
    add_tube(D, [hook_top + Vector((0.0, 0.0, -0.36)), hook_top + Vector((0.0, 0.0, -0.46)),
                 hook_top + Vector((0.07, 0.0, -0.54)), hook_top + Vector((0.0, 0.0, -0.62)),
                 hook_top + Vector((-0.08, 0.0, -0.56)), hook_top + Vector((-0.08, 0.0, -0.48))],
             0.022, sides=8, up=(0.0, 1.0, 0.0))                                   # hook


# ------------------------------------------------------------------ Building
def _building(b):
    """6.0 x 2.6 x 2.6 corrugated shed module: gable roof, doors, vents, lamp."""
    S, C, Dg, D = b["ShedPanel"], b["Concrete"], b["DoorGrey"], b["SteelDark"]
    A = b["AmberLamp"]
    add_box(C, (0.0, 0.0, 0.075), (6.1, 2.7, 0.15), bev=0.02)                    # footing 0.15
    add_box(S, (0.0, 0.0, 1.25), (5.96, 2.56, 2.20), bev=0.01)                   # walls z 0.15..2.35
    for sy in (-1.0, 1.0):                                                       # ribbed wall panels
        for k in range(25):
            add_box(S, (-2.88 + k * 0.24, sy * 1.285, 1.25), (0.09, 0.03, 2.16), bev=0.012)
    for sx in (-1.0, 1.0):
        for k in range(10):
            add_box(S, (sx * 2.985, -1.08 + k * 0.24, 1.25), (0.03, 0.09, 2.16), bev=0.012)
    for sx in (-1.0, 1.0):                                                       # corner posts
        for sy in (-1.0, 1.0):
            add_box(D, (sx * 2.95, sy * 1.25, 1.25), (0.10, 0.10, 2.22), bev=0.012)
    add_box(D, (0.0, 0.0, 2.36), (6.04, 2.64, 0.06), bev=0.01)                   # eave beam
    add_prism(S, -3.06, 3.06, [(-1.38, 2.38), (1.38, 2.38), (0.0, 2.60)])        # gable roof 0.2 rise
    add_prism(S, -2.99, 2.99, [(-1.29, 2.33), (1.29, 2.33), (0.0, 2.55)])        # gable infill
    for sy in (-1.0, 1.0):                                                       # roof seams + gutters
        rot = Matrix.Rotation(sy * math.radians(-8.2), 3, 'X')
        for k in range(13):
            add_box(D, (-2.88 + k * 0.48, sy * 0.70, 2.50), (0.05, 1.42, 0.02), rot, bev=0.004)
        add_box(D, (0.0, sy * 1.37, 2.37), (6.10, 0.10, 0.08), bev=0.01)
    add_box(D, (0.0, 0.0, 2.605), (6.14, 0.10, 0.03), bev=0.008)                 # ridge cap
    for sx in (-1.0, 1.0):
        add_tube(D, [(sx * 3.06, 1.38, 2.36), (sx * 3.06, 1.40, 2.10), (sx * 3.06, 1.40, 0.20)], 0.04, sides=8)
    # roll-up door 2.2 x 1.9 on -Y with horizontal slats
    dx, dz = -1.15, 0.15
    add_box(D, (dx, -1.30, dz + 0.95), (2.34, 0.08, 1.98), bev=0.01)             # frame
    for k in range(19):
        add_box(Dg, (dx, -1.315, dz + 0.05 + k * 0.10), (2.20, 0.04, 0.09), bev=0.012)
    add_box(D, (dx, -1.34, dz + 1.93), (2.40, 0.12, 0.16), bev=0.02)             # roller housing
    add_box(D, (dx, -1.35, dz + 0.02), (2.30, 0.06, 0.04), bev=0.006)            # sill
    for sx in (-1.0, 1.0):
        add_box(Dg, (dx + sx * 1.16, -1.33, dz + 0.95), (0.08, 0.06, 1.92), bev=0.01)
    add_box(A, (dx - 0.90, -1.405, dz + 1.93), (0.10, 0.02, 0.05), bev=0.004)    # door status lamp
    # personnel door 0.8 x 1.8 + lamp above it
    px = 1.75
    add_box(D, (px, -1.30, 0.15 + 0.92), (0.92, 0.06, 1.88), bev=0.01)
    add_box(Dg, (px, -1.32, 0.15 + 0.90), (0.80, 0.04, 1.80), bev=0.01)
    add_box(D, (px + 0.30, -1.345, 1.05), (0.04, 0.03, 0.14), bev=0.006)         # handle
    add_box(D, (px, -1.35, 0.18), (0.90, 0.14, 0.04), bev=0.006)                 # step
    add_box(D, (px, -1.33, 2.12), (0.30, 0.10, 0.10), bev=0.01)                  # lamp housing
    add_box(A, (px, -1.385, 2.10), (0.22, 0.03, 0.06), bev=0.006)                # amber lamp
    add_box(D, (px, -1.36, 2.19), (0.34, 0.16, 0.03), bev=0.006)                 # lamp hood
    # 2 louvered vents (one per long face)
    for sy, vx in ((-1.0, 0.55), (1.0, -1.20)):
        add_box(D, (vx, sy * 1.30, 1.85), (0.62, 0.06, 0.52), bev=0.01)
        for k in range(6):
            rot = Matrix.Rotation(sy * math.radians(32.0), 3, 'X')
            add_box(Dg, (vx, sy * 1.33, 1.65 + k * 0.08), (0.54, 0.05, 0.015), rot, bev=0.003)
    # 3 roof vent boxes
    for vx, vy in ((-1.9, 0.45), (0.3, -0.35), (2.0, 0.40)):
        add_box(S, (vx, vy, 2.60), (0.52, 0.42, 0.22), bev=0.02)
        add_box(D, (vx, vy, 2.725), (0.60, 0.50, 0.03), bev=0.008)
        for k in range(3):
            add_box(D, (vx - 0.16 + k * 0.16, vy - 0.215, 2.60), (0.10, 0.02, 0.12), bev=0.003)
    # external conduit run + junction box + drop to the ground on -Y
    add_box(D, (0.35, -1.315, 2.26), (2.10, 0.04, 0.05), bev=0.006)
    add_box(D, (1.05, -1.32, 1.72), (0.26, 0.09, 0.32), bev=0.01)
    add_box(Dg, (1.05, -1.37, 1.72), (0.18, 0.012, 0.22), bev=0.003)
    add_rod(D, (1.05, -1.32, 1.88), (1.05, -1.32, 2.26), 0.02, sides=6)
    add_tube(D, [(1.40, -1.32, 2.26), (2.45, -1.32, 2.26), (2.45, -1.32, 0.20)], 0.022, sides=6)
    for k in range(5):
        add_box(D, (-0.55 + k * 0.45, -1.31, 2.26), (0.05, 0.05, 0.07), bev=0.004)
    add_box(D, (-2.62, -1.32, 0.55), (0.36, 0.10, 0.80), bev=0.015)              # gas / electrical cabinet
    add_box(Dg, (-2.62, -1.375, 0.60), (0.26, 0.012, 0.50), bev=0.003)


# --------------------------------------------------------------- entry point
def build_apron_prop_kit(ctx, variant=0):
    """Build the four prop objects at the origin (base z = 0, front on -Y)."""
    mats = _materials()
    col = bpy.data.collections.new("ApronPropKit")
    for name, fn in (("Tank", _tank), ("Container", _container), ("Building", _building)):
        bms = _new_bms()
        fn(bms)
        ob = bpy.data.objects.new(name, _merge(bms, mats, name))
        col.objects.link(ob)
        ob["c3d_lod"] = "L1"
        ob["c3d_provenance"] = "inferred"
        if name == "Building":
            ob["c3d_emissive"] = True
    bms = _new_bms()
    _crane_base(bms)
    crane = bpy.data.objects.new("Crane", _merge(bms, mats, "Crane"))
    col.objects.link(crane)
    crane["c3d_lod"] = "L1"
    crane["c3d_provenance"] = "inferred"
    bms = _new_bms()
    _crane_boom(bms)
    boom = bpy.data.objects.new("Crane_Boom", _merge(bms, mats, "Crane_Boom"))
    col.objects.link(boom)
    boom.parent = crane
    boom.location = (0.0, 0.0, SLEW_Z)
    boom["c3d_lod"] = "L1"
    boom["c3d_provenance"] = "inferred"
    col["variant"] = variant
    assets = getattr(ctx, "assets", None)
    if isinstance(assets, dict):
        assets["apron_prop_kit"] = col
    return col
