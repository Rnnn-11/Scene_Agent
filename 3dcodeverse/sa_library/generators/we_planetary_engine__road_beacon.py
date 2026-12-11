"""Steady amber shoulder beacon for the arctic convoy corridor."""

import math

import bmesh
import bpy


def _finish(label, rgb, metal, rough, grain, depth):
    name = "Beacon | " + label
    mat = bpy.data.materials.get(name)
    if mat:
        return mat
    mat = bpy.data.materials.new(name)
    # Older Blender previews can provide their node graph via the startup material.
    if mat.node_tree is None:
        template = next((m for m in bpy.data.materials if m.node_tree and
                         any(n.type == 'BSDF_PRINCIPLED' for n in m.node_tree.nodes)), None)
        if template:
            bpy.data.materials.remove(mat)
            mat = template.copy()
            mat.name = name
    mat.diffuse_color = (*rgb, 1)
    mat.metallic = metal
    mat.roughness = rough
    tree = mat.node_tree
    if tree is None:
        return mat
    bs = next(n for n in tree.nodes if n.type == 'BSDF_PRINCIPLED')
    bs.inputs["Base Color"].default_value = (*rgb, 1)
    bs.inputs["Metallic"].default_value = metal
    bs.inputs["Roughness"].default_value = rough
    if label == "pressed amber glass":
        bs.inputs["Emission Color"].default_value = (1, .26, .028, 1)
        bs.inputs["Emission Strength"].default_value = 7
        bs.inputs["Coat Weight"].default_value = .42
        bs.inputs["Coat Roughness"].default_value = .16
        return mat
    coords = tree.nodes.new("ShaderNodeTexCoord")
    noise = tree.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = grain
    noise.inputs["Detail"].default_value = 4
    tree.links.new(coords.outputs["Object"], noise.inputs["Vector"])
    tone = tree.nodes.new("ShaderNodeValToRGB")
    for stop, pos, factor in zip(tone.color_ramp.elements, (.2, .8), (.70, 1.22)):
        stop.position = pos
        stop.color = (*(c * factor for c in rgb), 1)
    tree.links.new(noise.outputs["Fac"], tone.inputs["Fac"])
    tree.links.new(tone.outputs["Color"], bs.inputs["Base Color"])
    finish = tree.nodes.new("ShaderNodeMapRange")
    finish.inputs["To Min"].default_value = rough - .09
    finish.inputs["To Max"].default_value = rough + .09
    tree.links.new(noise.outputs["Fac"], finish.inputs["Value"])
    tree.links.new(finish.outputs["Result"], bs.inputs["Roughness"])
    bump = tree.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = .22
    bump.inputs["Distance"].default_value = depth
    tree.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    tree.links.new(bump.outputs["Normal"], bs.inputs["Normal"])
    return mat


def _tag(obj, inferred=False):
    obj["c3d_lod"] = "L1"
    obj["c3d_provenance"] = "inferred" if inferred else "observed"


def _circle(n, flutes=0):
    outline = []
    for i in range(n):
        angle = math.tau * i / n
        r = 1 - .035 * (1 - math.cos(flutes * angle))
        outline.append((r * math.cos(angle), r * math.sin(angle)))
    return outline


# Square tubing with four clipped corners; flat side towards the approach.
_SQUARE = [(1, .83), (.83, 1), (-.83, 1), (-1, .83),
           (-1, -.83), (-.83, -1), (.83, -1), (1, -.83)]
_ROUND = _circle(48)


class _Part:
    """Join closed, bevel-profiled metal or glass pressings into one mesh."""
    def __init__(self):
        self.bm = bmesh.new()

    def profile(self, levels, outline=_ROUND, center=(0, 0), aspect=(1, 1),
                smooth=False):
        rows = []
        for z, radius in levels:
            rows.append([self.bm.verts.new((center[0] + x * radius * aspect[0],
                                            center[1] + y * radius * aspect[1], z))
                         for x, y in outline])
        self.bm.faces.new(rows[0][::-1])
        for lo, hi in zip(rows, rows[1:]):
            for i in range(len(outline)):
                j = (i + 1) % len(outline)
                face = self.bm.faces.new((lo[i], lo[j], hi[j], hi[i]))
                face.smooth = smooth
        self.bm.faces.new(rows[-1])

    def emit(self, family, name, mat, inferred=False):
        name = "Beacon | " + name
        mesh = bpy.data.meshes.new(name)
        self.bm.normal_update()
        self.bm.to_mesh(mesh)
        self.bm.free()
        mesh.materials.append(mat)
        mesh.update()
        obj = bpy.data.objects.new(name, mesh)
        family.objects.link(obj)
        _tag(obj, inferred)
        return obj


def _mount(family, steel, ochre, zinc):
    socket = _Part()
    socket.profile([(0, .267), (.009, .28), (.042, .28), (.052, .269),
                    (.057, .234), (.079, .23), (.087, .204), (.096, .20),
                    (.168, .18), (.187, .177), (.2, .16)])
    socket.profile([(.19, .112), (.198, .125), (.222, .125), (.232, .11)], _SQUARE)
    socket.emit(family, "cast anchor socket and compression shoe", steel)

    post = _Part()
    post.profile([(.191, .071), (.203, .075), (1.73, .075), (1.74, .068)], _SQUARE)
    post.emit(family, "blackened square mast", steel)
    paint = _Part()
    for z in (1.235, 1.348):
        paint.profile([(z, .0751), (z + .001, .0754),
                       (z + .056, .0754), (z + .057, .0751)], _SQUARE)
    paint.emit(family, "twin ochre mast bands", ochre)

    bolts = _Part()
    for i in range(4):
        angle = math.tau * (i + .5) / 4
        xy = (.249 * math.cos(angle), .249 * math.sin(angle))
        bolts.profile([(.049, .019), (.054, .019), (.055, .017)], _circle(16), xy)
        bolts.profile([(.054, .014), (.065, .014), (.067, .012)], _circle(6), xy)
    bolts.emit(family, "foundation stud washers and nuts", zinc)


def _lantern(family, steel, zinc, glass):
    case = _Part()
    case.profile([(1.675, .088), (1.687, .098), (1.735, .098),
                  (1.764, .146), (1.777, .18), (1.792, .19),
                  (1.824, .19), (1.836, .179), (1.843, .154)])
    case.profile([(2.236, .152), (2.244, .184), (2.259, .197),
                  (2.28, .197), (2.287, .183), (2.303, .182),
                  (2.352, .134), (2.367, .103), (2.371, .08)])
    for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1)):
        xy = (.118 * sx, .118 * sy)
        case.profile([(1.817, .018), (1.844, .018), (1.856, .012),
                      (2.223, .012), (2.234, .018), (2.256, .018)],
                     _SQUARE, xy)
    case.emit(family, "bonnet, lampholder and four guard stanchions", steel)

    trim = _Part()
    for z, radius in ((1.8, .191), (1.838, .155), (2.238, .155)):
        trim.profile([(z, radius - .002), (z + .002, radius),
                      (z + .006, radius), (z + .008, radius - .002)])
    trim.emit(family, "rolled bezel lips", zinc)

    lens = _Part()
    levels = [(1.83, .129), (1.839, .14), (1.853, .148)]
    for i in range(6):
        z = 1.868 + i * .058
        levels.extend([(z, .147), (z + .008, .15), (z + .019, .149),
                       (z + .026, .145)])
    levels.extend([(2.224, .147), (2.24, .141), (2.25, .131)])
    lens.profile(levels, _circle(128, 32), smooth=True)
    obj = lens.emit(family, "fluted amber signal lens", glass)
    obj["c3d_emissive"] = True
    obj.visible_shadow = False

    service = _Part()
    for sx in (-1, 1):
        service.profile([(2.279, .012), (2.29, .012), (2.293, .01)],
                        _circle(6), (.086 * sx, .153))
    service.emit(family, "rear bonnet retaining screws", zinc, inferred=True)


def _drifts(family, snow):
    # Wind-scoured edge and thicker lee side, in the same direction on both castings.
    edge = []
    for i in range(40):
        a = math.tau * i / 40
        r = 1 + .055 * math.sin(3 * a + .8) + .035 * math.cos(5 * a)
        edge.append((r * math.cos(a), r * math.sin(a)))
    drift = _Part()
    drift.profile([(.126, .13), (.146, .149), (.166, .142), (.187, .113),
                   (.201, .083), (.211, .046), (.214, .021)],
                  edge, (.088, .027), (1, .77), smooth=True)
    drift.profile([(2.318, .134), (2.333, .148), (2.355, .134),
                   (2.379, .103), (2.394, .069), (2.4, .026)],
                  edge, (.026, .017), (1, .89), smooth=True)
    drift.emit(family, "windpacked snow on shoe and hood", snow)


def build_road_beacon(ctx, variant=0) -> bpy.types.Collection:
    """Create the local master. ConvoyCorridor seats its instances on the shoulders."""
    family = bpy.data.collections.new("RoadBeacon")
    steel = _finish("blackened steel", (.042, .053, .059), .74, .50, 40, .0009)
    ochre = _finish("aged ochre enamel", (.36, .194, .049), .21, .63, 53, .0005)
    zinc = _finish("worn zinc", (.29, .33, .35), .88, .35, 83, .0004)
    snow = _finish("granular snow", (.55, .69, .77), 0, .76, 105, .0014)
    glass = _finish("pressed amber glass", (.73, .225, .031), 0, .22, 0, 0)
    _mount(family, steel, ochre, zinc)
    _lantern(family, steel, zinc, glass)
    _drifts(family, snow)

    light = bpy.data.lights.new("Beacon | amber filament", 'POINT')
    light.energy = 48
    light.color = (1, .39, .075)
    light.shadow_soft_size = .20
    light.use_shadow = False
    lamp = bpy.data.objects.new(light.name, light)
    lamp.location.z = 2.04
    family.objects.link(lamp)
    _tag(lamp)
    lamp["c3d_emissive"] = True
    ctx.assets["RoadBeacon"] = family
    return family
