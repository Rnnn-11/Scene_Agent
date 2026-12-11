"""Rigid ELV-02 guide cassette. The launch shaft supplies strands, light and thrust."""

from math import cos, sin, pi
import bmesh
import bpy
from mathutils import Vector


def _finish(name, rgb, metal, rough, grain=7, glow=0):
    mat = bpy.data.materials.new("ELV clamp | " + name)
    mat.diffuse_color = (*rgb, 1)
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    shader = nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = (*rgb, 1)
    shader.inputs["Metallic"].default_value = metal
    shader.inputs["Roughness"].default_value = rough
    if glow:
        shader.inputs["Emission Color"].default_value = (*rgb, 1)
        shader.inputs["Emission Strength"].default_value = glow
        return mat
    tex = nodes.new("ShaderNodeTexNoise")
    coords = nodes.new("ShaderNodeTexCoord")
    links.new(coords.outputs["Object"], tex.inputs["Vector"])
    tex.inputs["Scale"].default_value = grain
    tex.inputs["Detail"].default_value = 3
    ramp = nodes.new("ShaderNodeValToRGB")
    for el, scale, pos in zip(ramp.color_ramp.elements, (.80, 1.10), (.22, .82)):
        el.position = pos
        el.color = (*[v * scale for v in rgb], 1)
    links.new(tex.outputs["Fac"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], shader.inputs["Base Color"])
    remap = nodes.new("ShaderNodeMapRange")
    remap.inputs["To Min"].default_value = rough - .08
    remap.inputs["To Max"].default_value = rough + .09
    links.new(tex.outputs["Fac"], remap.inputs["Value"])
    links.new(remap.outputs["Result"], shader.inputs["Roughness"])
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = .009
    bump.inputs["Strength"].default_value = .16
    links.new(tex.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], shader.inputs["Normal"])
    return mat


def build_clamp_pod(ctx, variant=0) -> bpy.types.Collection:
    col = bpy.data.collections.new("ClampPod")
    col["c3d_lod"] = "L2"
    col["c3d_provenance"] = "observed"
    cream = _finish("fired oyster enamel", (.54, .55, .48), .4, .56, 2)
    graphite = _finish("graphite", (.065, .074, .071), .78, .38)
    alloy = _finish("heat blued alloy", (.13, .095, .077), .84, .39)
    liner = _finish("refractory ceramic", (.22, .14, .085), .5, .6, 28)
    black = _finish("charcoal seals", (.026, .030, .029), .36, .49)
    edge = _finish("machined lands", (.29, .32, .30), .84, .34, 32)
    ochre = _finish("oxide safety yellow", (.54, .375, .108), .32, .55)
    white = _finish("opal task lamp", (.90, .78, .60), .12, .29, glow=2)
    batches = {}
    inferred = False

    def batch(label, material, bevel=0):
        key = (label, material, bevel, inferred)
        if key not in batches:
            batches[key] = bmesh.new()
        return batches[key]

    def box(label, mat, center, size, bevel=.025):
        bm = batch(label, mat, bevel)
        verts = bmesh.ops.create_cube(bm, size=1)["verts"]
        for v in verts:
            v.co = tuple(center[i] + v.co[i] * size[i] for i in range(3))

    def rod(label, mat, a, b, r, n=16, bevel=.008):
        bm = batch(label, mat, bevel)
        a, b = Vector(a), Vector(b)
        span = b - a
        rot = span.to_track_quat('Z', 'Y')
        verts = bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False,
                                      segments=n, radius1=r, radius2=r,
                                      depth=span.length)["verts"]
        for v in verts:
            v.co = (a + b) / 2 + rot @ v.co
        for v in verts:
            for f in v.link_faces:
                if len(f.verts) == 4 and n >= 12:
                    f.smooth = True

    def turn(label, mat, cy, profile, start=0, sweep=2*pi, segments=64):
        # Profiles follow the outside upwards and return down the inner wall.
        bm = batch(label, mat)
        closed = abs(sweep - 2*pi) < 1e-6
        count = segments if closed else segments + 1
        loops = []
        for radius, z in profile:
            loops.append([bm.verts.new((radius*cos(start+sweep*i/segments),
                                        cy+radius*sin(start+sweep*i/segments), z))
                          for i in range(count)])
        for k, ring in enumerate(loops):
            nxt = loops[(k+1) % len(loops)]
            for i in range(segments):
                j = (i+1) % count
                f = bm.faces.new((ring[i], ring[j], nxt[j], nxt[i]))
                f.smooth = abs(profile[k][1]-profile[(k+1) % len(loops)][1]) > .001
        if not closed:
            bm.faces.new(tuple(r[0] for r in loops))
            bm.faces.new(tuple(r[-1] for r in reversed(loops)))

    def deck(cy, z, depth, label):
        # Rectangular end-deck with a circular through-hole. Radial rays hit
        # the rectangle corners exactly so the four rim edges stay straight.
        bm = batch(label, cream, .024)
        y0, y1 = sorted((1.6 if cy > 0 else -1.6, 7.12 if cy > 0 else -7.12))
        corners = [(-2.02, y0), (2.02, y0), (2.02, y1), (-2.02, y1)]
        outline = []
        for i, p in enumerate(corners):
            q = corners[(i+1) % 4]
            for j in range(24):
                outline.append(Vector((p[0]+(q[0]-p[0])*j/24,
                                       p[1]+(q[1]-p[1])*j/24)))
        center = Vector((0, cy))
        hole = [center+(p-center).normalized()*.325 for p in outline]
        rings = [[bm.verts.new((p.x, p.y, height)) for p in points]
                 for height, points in ((z, outline), (z+depth, outline),
                                        (z+depth, hole), (z, hole))]
        for k, loop in enumerate(rings):
            nxt = rings[(k+1) % 4]
            for i in range(len(loop)):
                j = (i+1) % len(loop)
                bm.faces.new((loop[i], loop[j], nxt[j], nxt[i]))

    def marking(label, mat, poly, y, side):
        bm = batch(label, mat)
        face = bm.faces.new([bm.verts.new((x, y, z)) for x, z in poly])
        face.normal_update()
        if face.normal.y * side < 0:
            face.normal_flip()

    for s in (-1, 1):
        inferred = s > 0
        cy, gy = s*3.35, s*5.6
        profile = [(1.78, 0), (1.80, .18), (1.59, .7), (1.31, 1.4),
                   (1.04, 2.2), (.86, 3.1), (1.02, 3.7)]
        # The liner occupies the inner third of the .09 m exit wall.
        turn("spun bell jacket", alloy, cy,
             profile + [(r-.06, z) for r, z in reversed(profile)])
        turn("bonded refractory lining", liner, cy,
             [(r-.06, z) for r, z in profile] +
             [(r-.09, z) for r, z in reversed(profile)])
        def radius_at(h):
            for (r0, h0), (r1, h1) in zip(profile, profile[1:]):
                if h0 <= h <= h1:
                    return r0 + (r1-r0)*(h-h0)/(h1-h0)

        for z in (.22, .62, 1.16, 1.87, 2.75):
            r, t = radius_at(z), radius_at(z+.10)
            turn("rolled bell hoops", graphite, cy,
                 [(r-.012,z),(r+.044,z),(r+.058,z+.025),
                  (t+.05,z+.08),(t+.025,z+.10),(t-.012,z+.10)])
        for z, r, thick, mat in ((3.40,1.13,.12,edge),(3.53,1.23,.17,black),
                                  (3.70,1.31,.14,graphite)):
            turn("throat isolators", mat, cy, [(r,z),(r,z+thick),
                                                (.88,z+thick),(.88,z)])
        for i in range(4):
            a = pi*.25 + i*pi*.5
            points = [(r*cos(a),cy+r*sin(a),z) for r,z in
                      ((1.40,3.75),(1.40,3.14),(1.15,2.84),(1.15,2.23),(1.05,2.16))]
            for p,q in zip(points,points[1:]):
                rod("turbopump returns", edge,p,q,.073)
            p = points[1]
            rod("feed unions", graphite,p,(p[0],p[1],p[2]+.16),.115,6)

        deck(gy,3.7,.46,"lower casting")
        deck(gy,15.84,.36,"roof casting")
        turn("guide well", graphite, gy, [(.47,3.7),(.47,16.25),(.32,16.25),(.32,3.7)])
        turn("guide collar", graphite, gy, [(.85,16.2),(.85,16.34),(.74,16.39),
                                             (.74,16.68),(.69,16.8),(.32,16.8),(.32,16.2)])
        for z in (3.70,16.48):
            for i in range(2):
                turn("split clamp shoes",edge,gy,[(.77,z),(.77,z+.105),
                     (.69,z+.105),(.69,z)],i*pi+.07,pi-.14,28)
        for x in (-.99,.99):
            box("roller yokes",graphite,(x,gy,16.37),(.40,.78,.34))
            rod("guide rollers",edge,(x,gy-.26,16.59),(x,gy+.26,16.59),.15)
        # End shields stand proud of a deep, open equipment pocket.
        for x in (-1,1):
            box("end stiles",cream,(x*1.77,s*6.82,10.03),(.62,.70,12.22),.10)
            for z in (4.62,9.95,15.36):
                box("segmented corner guards",edge,(x*1.998,s*6.81,z),
                    (.204,.72,1.12),.065)
            box("access pocket jamb",graphite,(x*1.41,s*6.83,10.04),
                (.12,.44,8.94))
            for z in (5.7,7.8,10.0,12.2,14.25):
                rod("captive end screws",edge,(x*1.68,s*7.162,z),
                    (x*1.68,s*7.194,z),.059,6)
        box("number fascia",cream,(0,s*6.84,15.19),(3.48,.712,1.85),.08)
        box("toe casting",cream,(0,s*6.83,4.87),(3.50,.71,1.56),.085)
        box("recess backplate",black,(0,s*6.32,9.97),(3.33,.24,9.0),.07)
        for x in (-1.03,1.03):
            rod("recess slide rods",edge,(x,s*6.55,6.02),(x,s*6.55,13.93),.076)
            for z in (6.5,9.35,13.60):
                box("slide bearings",graphite,(x,s*6.54,z),(.36,.31,.48))
        for z in (7.6,12.85):
            box("clamp carriage",graphite,(0,s*6.50,z),(1.99,.32,1.26),.11)
            for rad, y, deep, mat in ((.50,6.64,.18,black),(.38,6.81,.13,edge),
                                       (.28,6.93,.10,graphite),(.13,7.02,.06,alloy)):
                rod("inspection hub",mat,(0,s*y,z),(0,s*(y+deep),z),rad,32)
        for z in (5.61,14.19):
            box("hazard sill",ochre,(0,s*7.076,z),(2.85,.13,.16),.018)
            for i in range(10):
                x = -1.42+i*.283
                marking("sill chevrons",black,[(x,z-.078),(x+.12,z-.078),
                        (x+.24,z+.078),(x+.12,z+.078)],s*7.143,s)
        # Broken bridges in the zero leave visible stencil cuts in the ink.
        polys = [[(.04,.18),(.04,.80),(.18,.96),(.48,.96),(.48,.80),
                  (.25,.80),(.20,.74),(.20,.24),(.25,.18),(.48,.18),(.48,.02),(.18,.02)],
                 [(.54,.96),(.63,.96),(.76,.80),(.76,.18),(.62,.02),(.54,.02),
                  (.54,.18),(.60,.24),(.60,.74),(.54,.80)],
                 [(.90,.74),(.90,.83),(1.03,.96),(1.48,.96),(1.62,.82),
                  (1.62,.62),(1.51,.48),(1.09,.19),(1.62,.19),(1.62,.02),
                  (.90,.02),(.90,.24),(1.43,.63),(1.45,.68),(1.45,.75),
                  (1.40,.80),(1.12,.80),(1.07,.74)]]
        for poly in polys:
            marking("02 inspection stencil", black, [((-s)*(x-.83)*1.1,14.76+z)
                    for x,z in poly],s*7.198,s)
        for side in (-1,1):
            box("side skin gasket",graphite,(side*1.89,s*4.25,10.05),
                (.19,5.26,11.82),.04)
            for y, length in ((2.60,1.88),(4.60,1.96),(6.19,1.15)):
                for z,height in ((6.48,4.57),(12.31,6.99)):
                    box("service cladding",cream,(side*1.984,s*y,z),(.14,length,height),.046)
            box("boarding jamb",edge,(side*1.95,s*1.70,7.05),(.28,.20,4.10))
            for z in (9.40,10.02,10.64,11.26,11.88,12.50):
                box("step pocket",black,(side*2.058,s*2.60,z),(.014,.72,.31),.006)
                rod("inset rungs",edge,(side*2.065,s*2.33,z-.045),
                    (side*2.065,s*2.87,z-.045),.035,12)
            for i in range(10):
                box("radiator fins",graphite,(side*2.052,s*4.62,13.05+i*.16),
                    (.088,1.43,.076),.022)
        inferred = True
        box("passage lining",graphite,(0,s*1.69,7.12),(3.91,.18,4.24))
        for x in (-1.25,0,1.25):
            box("tunnel access covers",edge,(x,s*1.618,7.14),(1.18,.036,3.68))
        rod("hydraulic riser",alloy,(.94,s*4.82,4.15),(.94,s*4.82,15.85),.145)

    inferred = False
    box("boarding floor",graphite,(0,0,4.35),(4.08,3.24,1.30),.04)
    box("boarding ceiling",cream,(0,0,9.45),(4.08,3.24,.48),.04)
    box("central overhead module",cream,(0,0,12.94),(3.98,3.24,6.48),.065)
    for side in (-1,1):
        for z in (5.0,9.22,15.87):
            box("portal edge extrusion",graphite,(side*2.02,0,z+(-.10 if z==5 else .10)),
                (.16,3.40,.20))
    for y in (-1.10,-.55,0,.55,1.10):
        box("threshold tread",edge,(0,y,5.003),(3.92,.059,.006),.002)
    box("lintel fitting",black,(2.051,0,9.55),(.098,2.80,.26))
    box("boarding utility strip",white,(2.09,0,9.55),(.020,2.56,.118),.009)

    for (label, mat, bevel, hidden), bm in batches.items():
        mesh = bpy.data.meshes.new("Cassette / " + label)
        bm.normal_update()
        bm.to_mesh(mesh)
        bm.free()
        mesh.materials.append(mat)
        mesh.update()
        obj = bpy.data.objects.new("ClampPod / " + label, mesh)
        col.objects.link(obj)
        obj["c3d_lod"] = "L2"
        obj["c3d_provenance"] = "inferred" if hidden else "observed"
        if mat == white:
            obj["c3d_emissive"] = True
        if bevel:
            mod = obj.modifiers.new("Machined arrises", 'BEVEL')
            mod.width, mod.segments = bevel, 2
            mod.limit_method = 'ANGLE'
            mod.harden_normals = True
            mod = obj.modifiers.new("Face weighted normals", 'WEIGHTED_NORMAL')
            mod.keep_sharp = True
    return col
