"""Segmented polar engine, including its integral discharge and furnace lamps."""
from math import cos, sin, pi, tau
import bmesh
import bpy


def _material(name):
    mat = bpy.data.materials.new("PE | " + name)
    if mat.node_tree is None:
        # Older preview installations ship a node-enabled default material.
        template = next(m for m in bpy.data.materials if m.node_tree
                        and m.node_tree.nodes.get("Principled BSDF")
                        and m.node_tree.nodes.get("Material Output"))
        bpy.data.materials.remove(mat)
        mat = template.copy()
        mat.name = "PE | " + name
    return mat


def _metal(name, color, metallic, rough):
    mat = _material(name)
    mat.diffuse_color = (*color, 1)
    tree = mat.node_tree
    nodes, link = tree.nodes, tree.links.new
    shader = nodes.get("Principled BSDF")
    shader.inputs["Metallic"].default_value = metallic
    coords = nodes.new("ShaderNodeTexCoord")
    stretch = nodes.new("ShaderNodeVectorMath")
    stretch.operation = 'MULTIPLY'
    stretch.inputs[1].default_value = (.45, .45, .085)
    link(coords.outputs["Object"], stretch.inputs[0])
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 1.6
    noise.inputs["Detail"].default_value = 5
    link(stretch.outputs[0], noise.inputs["Vector"])
    ramp = nodes.new("ShaderNodeValToRGB")
    for stop, pos, gain in zip(ramp.color_ramp.elements, (.22, .8), (.68, 1.36)):
        stop.position = pos
        stop.color = (*[min(.9, v * gain) for v in color], 1)
    link(noise.outputs["Fac"], ramp.inputs[0])
    link(ramp.outputs[0], shader.inputs["Base Color"])
    vary = nodes.new("ShaderNodeMapRange")
    vary.inputs["To Min"].default_value = rough - .11
    vary.inputs["To Max"].default_value = min(1, rough + .16)
    link(noise.outputs[0], vary.inputs[0])
    link(vary.outputs[0], shader.inputs["Roughness"])
    pits = nodes.new("ShaderNodeTexNoise")
    pits.inputs["Scale"].default_value = 5.5
    link(coords.outputs["Object"], pits.inputs[0])
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = .24
    bump.inputs["Distance"].default_value = .065
    link(pits.outputs[0], bump.inputs["Height"])
    link(bump.outputs[0], shader.inputs["Normal"])
    return mat


def _light_surface(name, color, strength, opacity=None):
    mat = _material(name)
    tree = mat.node_tree
    nodes, link = tree.nodes, tree.links.new
    emission = nodes.new("ShaderNodeEmission")
    emission.inputs[0].default_value = (*color, 1)
    emission.inputs[1].default_value = strength
    result = emission
    if opacity is not None:
        coord = nodes.new("ShaderNodeTexCoord")
        stretch = nodes.new("ShaderNodeVectorMath")
        stretch.operation = 'MULTIPLY'
        stretch.inputs[1].default_value = (.6, .6, .032)
        link(coord.outputs["Object"], stretch.inputs[0])
        noise = nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 1
        link(stretch.outputs[0], noise.inputs[0])
        remap = nodes.new("ShaderNodeMapRange")
        remap.inputs["From Min"].default_value = .22
        remap.inputs["From Max"].default_value = .77
        remap.inputs["To Max"].default_value = opacity
        link(noise.outputs[0], remap.inputs[0])
        facing = nodes.new("ShaderNodeLayerWeight")
        falloff = nodes.new("ShaderNodeMath")
        falloff.operation = 'MULTIPLY'
        link(facing.outputs["Fresnel"], falloff.inputs[0])
        falloff.inputs[1].default_value = -.98
        profile = nodes.new("ShaderNodeMath")
        profile.operation = 'ADD'
        profile.inputs[1].default_value = 1
        link(falloff.outputs[0], profile.inputs[0])
        alpha = nodes.new("ShaderNodeMath")
        alpha.operation = 'MULTIPLY'
        link(profile.outputs[0], alpha.inputs[0])
        link(remap.outputs[0], alpha.inputs[1])
        result = nodes.new("ShaderNodeMixShader")
        link(alpha.outputs[0], result.inputs[0])
        link(nodes.new("ShaderNodeBsdfTransparent").outputs[0], result.inputs[1])
        link(emission.outputs[0], result.inputs[2])
    link(result.outputs[0], nodes.get("Material Output").inputs["Surface"])
    return mat, emission.inputs[1]


def build_planetary_engine(ctx, variant=0) -> bpy.types.Collection:
    collection = bpy.data.collections.new("PlanetaryEngine")
    armor = _metal("Graphite rolled armor", (.062, .082, .095), .72, .46)
    plate = _metal("Salt-scoured plates", (.117, .15, .162), .65, .52)
    seam = _metal("Recess black iron", (.025, .033, .038), .65, .52)
    alloy = _metal("Machined steel", (.29, .33, .35), .88, .35)
    concrete = _metal("Cast footing", (.16, .19, .20), 0, .86)
    snow = _metal("Rimed ledges", (.55, .69, .77), 0, .76)
    amber, _ = _light_surface("Furnace amber", (1, .32, .04), 5)
    cyan, _ = _light_surface("Ferrule telltale", (.04, .68, .86), 4)
    batches = {}

    def batch(label, material, bevel=0, rear=False):
        key = label, material, bevel, rear
        if key not in batches:
            batches[key] = bmesh.new()
        return batches[key]

    def finish(label, material, bm, bevel=0, rear=False, luminous=False):
        if bevel:
            bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bevel,
                            segments=1, affect='EDGES', clamp_overlap=True)
        bm.normal_update()
        mesh = bpy.data.meshes.new(label)
        bm.to_mesh(mesh)
        bm.free()
        mesh.materials.append(material)
        obj = bpy.data.objects.new("PE | " + label, mesh)
        collection.objects.link(obj)
        obj["c3d_lod"] = "L2"
        obj["c3d_provenance"] = "inferred" if rear else "observed"
        if luminous:
            obj["c3d_emissive"] = True
        return obj

    def stack(bm, rows, caps=True, smooth=False):
        last = None
        for row in rows:
            ring = [bm.verts.new(v) for v in row]
            if last is None and caps:
                bm.faces.new(ring[::-1])
            if last is not None:
                for j in range(len(ring)):
                    k = (j + 1) % len(ring)
                    face = bm.faces.new((last[j], last[k], ring[k], ring[j]))
                    face.smooth = smooth
            last = ring
        if caps:
            bm.faces.new(last)

    def radial(angle, r, t, z):
        return (r*cos(angle)-t*sin(angle), r*sin(angle)+t*cos(angle), z)

    def wedge(bm, angle, sections, offset=0):
        rows = []
        for z, r, w, d in sections:
            rows.append([radial(angle, r+i*d/2, offset+j*w/2, z)
                         for i, j in ((-1,-1), (1,-1), (1,1), (-1,1))])
        stack(bm, rows)

    def panel(group, a, z, r, w, d, h, t=0):
        wedge(group, a, [(z,r,w,d), (z+h,r,w,d)], t)

    def shell(group, n, sections):
        stack(group, [[radial(-pi/2+(j+.5)*tau/n, r/cos(pi/n), 0, z)
                       for j in range(n)] for z, r in sections])

    cast = batch("Octagonal caissons", concrete, .32)
    for z, r, h in ((0,77,4), (4,73,4.8), (8.8,68,3.2)):
        shell(cast, 8, [(z,r), (z+h-.8,r), (z+h,r-.9)])
    legs = batch("Flying reaction struts", armor, .7)
    shields = batch("Segmented spine armor", plate, .37)
    sockets = batch("Abutment saddles", seam, .42)
    rivets = batch("Anchor bolt heads", alloy, .05)
    for i in range(8):
        a = -pi/2 + (i+.5)*pi/4
        wedge(cast, a, [(0,100,32,29.466), (3,100,32,29.466), (7,100,27,23)])
        wedge(sockets, a, [(5,102,25,21), (10,100,24,22)])
        wedge(legs, a, [(1,102,22,20), (106,50,15,15), (116,45,14,13)])
        for j in range(8):
            def spine(z):
                f = (z-1)/115
                return z, 102-57*f+(20-7*f)/2, 16-6*f, 1.65
            z = 6+15*j
            wedge(shields, a, [spine(z), spine(min(116,z+14.45))])
        panel(batch("Foot locator lamps", amber), a, 7.5, 111.65, 9, .25, .44)
        for side in (-1, 1):
            for t in (-1, 1):
                panel(rivets, a, 6.9, 100+side*9, .85, .85, .48, t*11.4)

    drum = batch("Pressure drum", seam, .24)
    drumplates = batch("Lift shaft cladding", armor, .22)
    belts = batch("Structural flanges", plate, .22)
    for z, r, h in ((10,36.5,36), (46,34.8,32), (78,36.1,45)):
        shell(drum, 16, [(z,r), (z+h,r)])
        for j in range(16):
            a = -pi/2+j*tau/16
            for k in range(2):
                panel(drumplates,a,z+2+k*(h-4)/2,r+.45,10.6,1.35,(h-5)/2)
            panel(belts,a,z+1,r+.75,2,2,h-2,6.5)
        shell(belts,16,[(z,r+1.8),(z+1.8,r+1.8)])
    shell(drum,12,[(106,43),(112,50),(151,51),(155,48)])
    for z,r,h in ((109,49,2.2),(117.5,51,2.3),(126,51,.9),(149,51,2)):
        shell(belts,12,[(z,r),(z+h,r)])
    shell(drumplates,16,[(153,40.5),(156,41),(166.8,41),(169,38)])
    seats = batch("Nozzle compression rings", seam,.19)
    shell(seats,24,
          [(168,21),(171,20.5),(181,18.5),(184,17.2)])
    facets = batch("Crown armor tiles", armor,.24)
    cheeks = batch("Armored vent pylons", plate,.47)
    grille = batch("Louver blade nosings", alloy,.055)
    recess = batch("Furnace bay reveals", seam,.16)
    hot = batch("Furnace apertures", amber)
    frost = batch("Windward ice shelves", snow,.08)
    rail = batch("Inspection gallery rail", plate,.07)
    for j in range(12):
        a = -pi/2+j*tau/12
        for t in (-6.6,6.6):
            panel(facets,a,128,51,12.9,1.45,13.6,t)
            panel(facets,a,142,50.9,12.9,1.65,8.7,t)
            panel(facets,a,112,50.5,12.9,2.2,8.5,t)
            panel(hot,a,122.7,51.25,11.7,.45,.84,t)
        if j%2:
            wedge(cheeks,a,[(106,49,10,7),(112,51,14,9),(148,51,14,9),
                            (156,47.6,13,10),(164.4,40,12,7)])
            panel(recess,a,120.5,55.6,8.7,1.5,17)
            panel(hot,a,121.6,56.42,7.6,.15,14.8)
            for k in range(12):
                wedge(grille,a,[(121.8+k*1.22,56.8,8,.95),
                                (122.53+k*1.22,56.55,8,.95)])
            panel(frost,a,164.36,40,11.4,6.5,.18)
        else:
            panel(rail,a,119.5,52,24,3.7,.54)
            for t in (-11.4,-5.7,0,5.7,11.4):
                panel(rail,a,120,53.45,.17,.18,1.36,t)
                for z in (112.7,119.8,148.8):
                    panel(rivets,a,z,51.7,.43,.33,.43,t)
            panel(rail,a,121.26,53.45,23,.18,.16)
            panel(frost,a,151,50.9,19,1.2,.29)
    for i in range(16):
        a = -pi/2+i*tau/16
        panel(facets,a,156.7,41,14.9,1.1,8.6)
        panel(batch("Ionized ferrule gasket",cyan),a,166,41.25,15.2,.25,.46)
    for i in range(24):
        a = i*tau/24
        wedge(belts,a,[(169,19.9,1.5,1.1),(182.8,18.2,1.2,.9)])
    shell(seats,32,[(182.6,18.1),(184,17.8)])
    for i in range(3):
        a = pi/2+(i-1)*pi/4
        service = batch("Service bulkheads",plate,.13,True)
        pipes = batch("Coolant return plumbing",alloy,.21,True)
        panel(service,a,20,37.6,8,1.8,13)
        for t in (-5.4,5.4):
            wedge(pipes,a,[(14,36,1.3,1.3),(17,39,1.3,1.3),
                           (63,39,1.3,1.3),(67,34.8,1.3,1.3)],t)
        ladder = batch("Access ladder",plate,.04,True)
        for t in (8.4,9.6):
            panel(ladder,a,13,38.8,.15,.19,89,t)
        for k in range(104):
            panel(ladder,a,13.45+k*.85,38.8,1.25,.17,.13,9)
    for (label, mat, bevel, rear), bm in batches.items():
        finish(label,mat,bm,bevel,rear,mat in (amber,cyan))

    core, strength = _light_surface("Arc white",(.63,.95,1),35)
    for t, value in ((0,35),(2,39),(4,35)):
        strength.default_value = value
        strength.keyframe_insert(data_path="default_value",frame=ctx.frame(t))
    sheath, _ = _light_surface("Confined plasma",(.008,.66,1),8,.67)
    halo, _ = _light_surface("Corona scatter",(.008,.6,1),3,.055)
    filament, _ = _light_surface("Axial filaments",(.16,.88,1),10,.64)
    for label, mat, radius in (("Arc core",core,6.5),("Magnetic sheath",sheath,11.9),
                               ("Inner corona",halo,15.5),("Outer corona",halo,21.1)):
        bm = bmesh.new()
        rows = []
        for k in range(97):
            z = 182+k*418/96
            ring = []
            for j in range(64):
                a = tau*j/64
                wave = .45*sin(7*a+.051*z)+.34*cos(4*a-.083*z)+.21*sin(13*a+.026*z)
                r = radius+(1.8 if mat == sheath else .87)*wave
                ring.append(radial(a,r,0,z))
            rows.append(ring)
        stack(bm,rows,smooth=True)
        finish(label,mat,bm,luminous=True)
    bm = bmesh.new()
    for j in range(42):
        previous = None
        for k in range(81):
            f = k/80
            z = 182+f*418
            a = tau*j/42+.084*sin(z*.039+j*2)+.036*sin(z*.091-j)
            r = 8.8+2.3*sin(4.1*j+z*.034)+.8*sin(z*.07+j)
            width = .008+.043*(.5+.5*sin(z*.049+2*j))**2
            pair = [bm.verts.new(radial(a+h*width,r,0,z)) for h in (-1,1)]
            if previous:
                bm.faces.new((*previous,pair[1],pair[0]))
            previous = pair
    finish("Field-aligned streamers",filament,bm,luminous=True)
    ctx.assets["PlanetaryEngine"] = collection
    return collection
