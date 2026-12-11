"""Cab-over equipment carrier for the ELV-02 apron, dimensions in metres."""

import math

import bmesh
import bpy
from mathutils import Matrix, Vector


def _finish(name, rgb, metal, rough, grain=135, lamp=False):
    mat = bpy.data.materials.new("Truck • " + name)
    mat.diffuse_color = (*rgb, 1)
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    p = nodes.get("Principled BSDF")
    p.inputs["Base Color"].default_value = (*rgb, 1)
    p.inputs["Metallic"].default_value = metal
    p.inputs["Roughness"].default_value = rough
    if lamp:
        p.inputs["Emission Color"].default_value = (1, .77, .44, 1)
        p.inputs["Emission Strength"].default_value = 2
    if grain:
        coord = nodes.new("ShaderNodeTexCoord")
        n = nodes.new("ShaderNodeTexNoise")
        n.inputs["Scale"].default_value = grain
        n.inputs["Detail"].default_value = 2.5
        links.new(coord.outputs["Object"], n.inputs["Vector"])
        r = nodes.new("ShaderNodeMapRange")
        r.inputs["To Min"].default_value = rough - .09
        r.inputs["To Max"].default_value = min(1, rough + .09)
        links.new(n.outputs["Fac"], r.inputs["Value"])
        links.new(r.outputs[0], p.inputs["Roughness"])
        b = nodes.new("ShaderNodeBump")
        b.inputs["Strength"].default_value = .17
        b.inputs["Distance"].default_value = .0018
        links.new(n.outputs["Fac"], b.inputs["Height"])
        links.new(b.outputs["Normal"], p.inputs["Normal"])
    return mat


class _Fabrication:
    """Collect separate pieces of one assembly into a multi-material mesh."""

    def __init__(self, collection):
        self.collection = collection
        self.bm = bmesh.new()
        self.materials = []

    def _skin(self, verts, mat, radius=0):
        edges = {e for v in verts for e in v.link_edges}
        faces = {f for v in verts for f in v.link_faces}
        if mat not in self.materials:
            self.materials.append(mat)
        idx = self.materials.index(mat)
        for face in faces:
            face.material_index = idx
        if radius:
            bmesh.ops.bevel(self.bm, geom=list(edges), offset=radius,
                            segments=3, affect="EDGES", material=idx,
                            clamp_overlap=True)

    def box(self, loc, size, mat, bevel=0):
        matrix = Matrix.Translation(loc) @ Matrix.Diagonal(Vector((*size, 1)))
        vs = bmesh.ops.create_cube(self.bm, size=1, matrix=matrix)["verts"]
        self._skin(vs, mat, bevel)

    def slab(self, yz, x0, x1, mat, bevel=0):
        rings = [[self.bm.verts.new((x, y, z)) for y, z in yz] for x in (x0, x1)]
        faces = [self.bm.faces.new(ring) for ring in rings]
        a, b = rings
        for i in range(len(a)):
            faces.append(self.bm.faces.new((a[i-1], a[i], b[i], b[i-1])))
        bmesh.ops.recalc_face_normals(self.bm, faces=faces)
        self._skin(a + b, mat, bevel)

    def rod(self, start, end, radius, mat, sides=12, end_radius=None):
        a, b = Vector(start), Vector(end)
        axis = b - a
        matrix = Matrix.Translation((a + b) / 2) @ axis.to_track_quat("Z", "Y").to_matrix().to_4x4()
        vs = bmesh.ops.create_cone(self.bm, cap_ends=True, cap_tris=False,
                                   segments=sides, radius1=radius,
                                   radius2=radius if end_radius is None else end_radius,
                                   depth=axis.length, matrix=matrix)["verts"]
        self._skin(vs, mat)

    def finish(self, name, provenance="observed", emissive=False):
        mesh = bpy.data.meshes.new(name)
        for mat in self.materials:
            mesh.materials.append(mat)
        self.bm.to_mesh(mesh)
        self.bm.free()
        mesh.update()
        obj = bpy.data.objects.new(name, mesh)
        self.collection.objects.link(obj)
        obj["c3d_lod"] = "L1"
        obj["c3d_provenance"] = provenance
        if emissive:
            obj["c3d_emissive"] = True
        self.bm = bmesh.new()
        self.materials = []
        return obj


def build_service_truck(ctx, variant=0) -> bpy.types.Collection:
    coll = bpy.data.collections.new("ServiceTruck")
    coll["c3d_lod"] = "L1"
    coll["c3d_provenance"] = "observed"
    g = _Fabrication(coll)
    olive = _finish("Dusty olive enamel", (.17, .19, .15), .33, .69)
    sage = _finish("Pressed rib stock", (.23, .245, .20), .41, .64)
    steel = _finish("Graphite chassis", (.063, .071, .065), .65, .58)
    zinc = _finish("Dull galvanising", (.34, .355, .32), .78, .46)
    rubber = _finish("Tyre compound", (.029, .032, .031), 0, .82)
    glass = _finish("Smoked glazing", (.045, .09, .093), .30, .2, 0)
    cream = _finish("Ivory fleet stencil", (.69, .67, .52), .12, .65)
    ochre = _finish("Amber reflector", (.57, .265, .047), .25, .34)
    red = _finish("Stop light lens", (.33, .033, .023), .15, .28)
    light = _finish("Halogen lenses", (.77, .72, .57), .13, .21, 0, True)

    # The arch is cut into the cab stamping so daylight shows above the tyre.
    front_axle = -2.85
    arch = [(front_axle + .625 * math.cos(i * math.pi/16),
             .53 + .625 * math.sin(i * math.pi/16)) for i in range(17)]
    lower = [(-4.19, .64), (-4.19, 2.0), (-1.90, 2.0), (-1.90, .64),
             (-2.225, .64)] + arch + [(-3.475, .64)]
    g.slab(lower, -1.275, 1.275, olive, .07)
    upper = [(-4.18, 1.91), (-4.145, 2.11), (-3.93, 3.10),
             (-3.79, 3.20), (-2.00, 3.20), (-1.94, 3.10), (-1.94, 1.91)]
    g.slab(upper, -1.191, 1.191, olive, .07)
    g.box((0, -2.87, 3.195), (2.42, 1.90, .069), sage, .032)
    g.box((0, -4.088, .665), (2.55, .224, .255), steel, .041)
    for s in (-1, 1):
        g.box((s*.82, -4.194, .68), (.57, .012, .052), zinc, .005)
    g.finish("01 • Tilt cab and impact beam")

    def windshield_y(z):
        return -4.145 + (z - 2.11)*(.215/.99)

    for s in (-1, 1):
        for low, high, x_in, x_out, offset, mat in (
                (2.035, 3.05, .013, 1.125, .023, rubber),
                (2.079, 3.008, .033, 1.09, .035, glass)):
            poly = [(windshield_y(z) - d, z) for z, d in
                    ((low, offset), (high, offset), (high, 0), (low, 0))]
            g.slab(poly, s*x_in, s*x_out, mat, .009)
        g.rod((s*.95, windshield_y(2.12)-.049, 2.12),
              (s*.56, windshield_y(2.33)-.048, 2.33), .016, steel)
        g.rod((s*.29, windshield_y(2.29)-.051, 2.29),
              (s*.87, windshield_y(2.38)-.051, 2.38), .018, rubber)
        door = [(-4.105, 2.04), (-3.895, 3.062), (-2.34, 3.062), (-2.34, 2.04)]
        pane = [(-4.046, 2.095), (-3.85, 3.003), (-2.396, 3.003), (-2.396, 2.095)]
        g.slab(door, s*1.182, s*1.207, rubber, .012)
        g.slab(pane, s*1.205, s*1.214, glass, .007)
        g.box((s*1.217, -3.67, 2.55), (.012, .033, .91), steel, .006)
        g.box((s*1.267, -2.54, 1.86), (.016, .22, .052), steel, .006)
        # Folded mirror heads and double stay, contained within the cab width.
        for z in (2.34, 2.69):
            g.rod((s*1.188, -3.97, z), (s*1.244, -4.062, z+.032), .019, steel)
        g.box((s*1.236, -4.055, 2.55), (.076, .21, .405), steel, .033)
        g.box((s*1.236, -3.949, 2.55), (.058, .009, .327), glass, .004)
        g.box((s*1.117, -3.825, .49), (.30, .54, .09), zinc, .023)
        for j in range(5):
            g.box((s*1.117, -4.023+.098*j, .539), (.262, .034, .014), rubber, .004)
    g.finish("02 • Safety glass, wipers and cab hardware")

    g.box((0, -4.177, 1.27), (1.59, .04, .70), steel, .019)
    g.box((0, -4.197, 1.27), (1.49, .005, .61), rubber)
    for j in range(8):
        g.box((0, -4.197, 1.002 + .075*j), (1.44, .006, .025), sage)
    g.box((0, -4.198, 1.766), (.38, .004, .078), zinc)
    for s in (-1, 1):
        g.box((s*.983, -4.165, 1.007), (.422, .068, .233), steel, .030)
        g.box((s*1.136, -4.193, 1.003), (.071, .014, .141), ochre, .006)
    g.finish("03 • Intake surround and sidelights")
    for s in (-1, 1):
        g.box((s*.93, -4.19, .98), (.241, .020, .131), light, .009)
    g.finish("04 • Twin halogen headlamps", emissive=True)

    # A continuous van body with extruded hat-section uprights and clamped rails.
    g.box((0, 1.20, 2.46), (2.432, 5.8, 2.34), olive, .036)
    g.box((0, 1.20, 3.607), (2.54, 5.8, .086), sage, .028)
    g.box((0, 1.20, 1.316), (2.54, 5.8, .152), steel, .021)
    for s in (-1, 1):
        for z in (1.444, 3.45):
            g.box((s*1.235, 1.20, z), (.061, 5.77, .097), sage, .011)
        for j in range(12):
            y = -1.55 + j*.50
            g.box((s*1.223, y, 2.447), (.024, .103, 1.92), sage, .010)
            g.box((s*1.24, y, 2.447), (.032, .048, 1.92), sage, .012)
            for z in (1.447, 3.451):
                g.rod((s*1.261, y, z), (s*1.271, y, z), .017, zinc, 8)
        for y in (-1.657, 4.051):
            g.box((s*1.236, y, 2.45), (.064, .092, 2.21), zinc, .012)
        for y in (-1.47, .67, 3.96):
            g.box((s*1.264, y, 1.341), (.016, .14, .045), ochre, .006)
    g.finish("05 • Fluted equipment body")

    # Screen-painted fleet panel and segmented 02, readable from either side.
    for s in (-1, 1):
        g.box((s*1.255, -1.056, 2.87), (.018, 1.19, .52), steel, .008)
        g.box((s*1.267, -1.056, 3.086), (.006, 1.13, .038), ochre)
        for d, segments in enumerate(("abcdef", "abdeg")):
            cy = -1.056 + s*(d-.5)*.29
            for seg, dy, dz, w, h in (
                    ("a", 0, .143, .162, .03), ("b", .09, .073, .031, .112),
                    ("c", .09, -.073, .031, .112), ("d", 0, -.143, .162, .03),
                    ("e", -.09, -.073, .031, .112), ("f", -.09, .073, .031, .112),
                    ("g", 0, 0, .162, .03)):
                if seg in segments:
                    g.box((s*1.267, cy+s*dy, 2.848+dz), (.006, w, h), cream)
    g.finish("06 • Fleet unit plates", "inferred")

    for s in (-1, 1):
        g.box((s*.606, 4.101, 2.45), (1.191, .051, 2.15), sage, .018)
        g.box((s*.606, 4.128, 2.45), (1.083, .020, 2.00), olive, .009)
        for x in (.262, .90):
            g.rod((s*x, 4.164, 1.51), (s*x, 4.164, 3.397), .023, zinc)
            for z in (1.55, 1.99, 2.93, 3.35):
                g.box((s*x, 4.153, z), (.092, .083, .068), steel, .009)
        g.box((s*.394, 4.177, 2.16), (.294, .041, .047), zinc, .01)
        for z in (1.69, 2.47, 3.21):
            g.box((s*1.09, 4.145, z), (.247, .029, .084), zinc, .010)
        g.box((s*.97, 4.112, 1.18), (.342, .139, .155), steel, .018)
        g.box((s*.97, 4.186, 1.18), (.267, .017, .094), red, .008)
    g.box((0, 4.11, .65), (2.38, .18, .16), zinc, .022)
    for s in (-1, 1):
        g.box((s*.77, 4.03, .881), (.11, .14, .41), steel, .012)
    g.finish("07 • Barn doors, cam locks and underrun frame", "inferred")

    for s in (-1, 1):
        g.box((s*.662, .06, .951), (.164, 7.71, .287), steel, .018)
        for y in (front_axle, 1.55, 2.95):
            for k in range(3):
                g.box((s*.692, y, .63+.042*k), (.13, .79+.19*k, .038), steel, .012)
        g.box((s*.969, -.672, .881), (.52, 1.65, .613), sage, .071)
        for y in (-1.23, -.113):
            g.box((s*.969, y, .881), (.531, .073, .626), zinc, .028)
    for y in (front_axle, 1.55, 2.95):
        g.rod((-1.047, y, .53), (1.047, y, .53), .112, steel, 20)
        g.rod((-.213, y, .53), (.213, y, .53), .214, steel, 16)
    for y in (-1.60, -.20, 1.03, 2.25, 3.8):
        g.box((0, y, 1.193), (2.34, .123, .146), steel, .016)
    g.rod((0, -2.64, .625), (0, 2.91, .55), .071, steel)
    g.finish("08 • Ladder chassis, springs and service tanks", "inferred")

    # Rolled mudguards, with a continuous cover over each tandem.
    for s in (-1, 1):
        lip = []
        for r, indices in ((.607, range(19)), (.571, reversed(range(19)))):
            for i in indices:
                angle = math.radians(9+i*9)
                lip.append((front_axle+r*math.cos(angle), .53+r*math.sin(angle)))
        g.slab(lip, s*.934, s*1.271, steel, .004)
        yz = [(.914, .57), (.957, .944), (1.233, 1.167), (3.31, 1.167),
              (3.57, .942), (3.59, .549), (3.536, .549), (3.518, .908),
              (3.281, 1.112), (1.25, 1.112), (1.012, .917), (.97, .57)]
        g.slab(yz, s*.932, s*1.272, steel, .013)
        g.box((s*1.093, 3.56, .416), (.342, .046, .333), rubber, .010)
    g.finish("09 • Pressed mudguards and spray flaps", "inferred")

    # Revolved shoulder and dished wheel. The linked assembly's +X axis faces out.
    rings = []
    profile = [(-.156, .276), (-.161, .424), (-.146, .487), (-.105, .519),
               (-.063, .53), (.062, .53), (.107, .518), (.144, .491),
               (.16, .436), (.161, .338), (.146, .281)]
    for x, r in profile:
        rings.append([g.bm.verts.new((x, r*math.sin(i*math.tau/64),
                                     r*math.cos(i*math.tau/64))) for i in range(64)])
    for a, b in zip(rings, rings[1:]+rings[:1]):
        for i in range(64):
            face = g.bm.faces.new((a[i-1], a[i], b[i], b[i-1]))
            face.smooth = True
    bmesh.ops.recalc_face_normals(g.bm, faces=list(g.bm.faces))
    g.materials.append(rubber)
    for x0, x1, r0, r1, mat in (
            (-.15, .148, .308, .308, steel), (.145, .17, .307, .308, zinc),
            (.17, .179, .278, .272, steel), (.178, .198, .224, .193, sage),
            (.196, .215, .113, .100, steel)):
        g.rod((x0, 0, 0), (x1, 0, 0), r0, mat, 48, r1)
    for i in range(10):
        angle = i*math.tau/10
        y, z = .153*math.sin(angle), .153*math.cos(angle)
        g.rod((.193, y, z), (.209, y, z), .021, zinc, 6)
        angle += math.pi/10
        y, z = .243*math.sin(angle), .243*math.cos(angle)
        g.rod((.177, y, z), (.181, y, z), .024, rubber, 12)
    for i in range(48):
        for s in (-1, 1):
            a = (i + .4*(s+1))*math.tau/48
            b = a+.048
            g.rod((s*.08, .526*math.sin(a), .526*math.cos(a)),
                  (s*.132, .50*math.sin(b), .50*math.cos(b)), .004, rubber, 5)
    wheel = g.finish("10 • Steer wheel R")
    wheel.location = (1.053, front_axle, .53)
    for axle, y in enumerate((front_axle, 1.55, 2.95)):
        for side in (-1, 1):
            if axle == 0 and side == 1:
                continue
            obj = wheel.copy()
            obj.name = "10 • Wheel %d %s" % (axle+1, "L" if side < 0 else "R")
            obj.location = (side*1.053, y, .53)
            obj.rotation_euler.z = math.pi if side < 0 else 0
            coll.objects.link(obj)
    g.bm.free()
    return coll
