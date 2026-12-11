"""
R3_alpine_village — Alpine Chalet Village & Valley Path
100% Pure Procedural Blender 4.5 LTS (bpy) Scene for XM-World.

Usage:
    blender --background --python build_scene.py -- --output scene.blend
"""

import argparse
import math
import random
import sys
import bpy
import bmesh
from mathutils import Vector, Euler, Matrix


# ==============================================================================
# 0. CLI & Scene Initialization
# ==============================================================================

def parse_output_path() -> str:
    argv = sys.argv
    if "--" in argv:
        args = argv[argv.index("--") + 1 :]
    else:
        args = []
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="scene.blend")
    ns, _ = parser.parse_known_args(args)
    return ns.output


bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "BLENDER_EEVEE_NEXT"
scene.render.fps = 24
scene.frame_start = 1
scene.frame_end = 120
scene.render.resolution_x = 1280
scene.render.resolution_y = 720

# EEVEE Next clean settings
if hasattr(scene, "eevee"):
    if hasattr(scene.eevee, "taa_render_samples"):
        scene.eevee.taa_render_samples = 32
    if hasattr(scene.eevee, "use_shadows"):
        scene.eevee.use_shadows = True
    if hasattr(scene.eevee, "use_raytracing"):
        scene.eevee.use_raytracing = False

# Color Management: AgX for natural golden sunlight without harsh highlight clipping
scene.view_settings.view_transform = "AgX"
try:
    scene.view_settings.look = "AgX - Base Contrast"
except Exception:
    try:
        scene.view_settings.look = "None"
    except Exception:
        pass
scene.view_settings.exposure = -0.35

# Organize scene collections cleanly
root_col = scene.collection


def make_collection(name: str, parent=root_col):
    col = bpy.data.collections.new(name)
    parent.children.link(col)
    return col


COL_TERRAIN = make_collection("Terrain_And_Water")
COL_BRIDGE = make_collection("Timber_Bridge")
COL_CHALETS = make_collection("Alpine_Chalets")
COL_NATURE = make_collection("Forest_And_Mountains")
COL_PROPS = make_collection("Fences_And_Props")
COL_ACTORS = make_collection("Dynamic_Actors")
COL_LIGHTS = make_collection("Lights_And_Camera")


def tag_semantic(obj, label: str):
    obj["semantic"] = label


def link_obj(obj, col=root_col, semantic: str = None):
    if obj.name not in col.objects:
        col.objects.link(obj)
    if semantic is not None:
        tag_semantic(obj, semantic)
    return obj


def set_smooth_shading(mesh, smooth: bool = True):
    if mesh.polygons:
        mesh.polygons.foreach_set("use_smooth", [smooth] * len(mesh.polygons))
    mesh.update()


def set_action_interpolation(obj, interp: str = "LINEAR"):
    """Safely configure keyframe interpolation in Blender 4.5 (handles legacy & layered Actions)."""
    ad = obj.animation_data
    if not ad or not ad.action:
        return
    act = ad.action
    # Blender 4.4/4.5 layered action channelbags
    if hasattr(act, "layers") and len(act.layers) > 0:
        for layer in act.layers:
            for strip in getattr(layer, "strips", []):
                for cb in getattr(strip, "channelbags", []):
                    for fc in cb.fcurves:
                        for kp in fc.keyframe_points:
                            kp.interpolation = interp
    # Legacy fcurves fallback
    if hasattr(act, "fcurves"):
        for fc in act.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = interp


# ==============================================================================
# 1. Analytical Valley Heightfield, Winding Road, Stream & Bridge Surface
# ==============================================================================

BRIDGE_Y0 = 2.2
BRIDGE_Y1 = 9.8


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 == edge0:
        return 0.0 if x < edge0 else 1.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def road_x(y: float) -> float:
    """Smooth winding Alpine village dirt lane centerline."""
    dy = y - 6.0
    return 3.8 * math.sin(0.042 * dy) + 1.2 * math.sin(0.018 * dy)


def road_dx_dy(y: float) -> float:
    dy = y - 6.0
    return 3.8 * 0.042 * math.cos(0.042 * dy) + 1.2 * 0.018 * math.cos(0.018 * dy)


def road_tangent_xy(y: float) -> Vector:
    v = Vector((road_dx_dy(y), 1.0, 0.0))
    v.normalize()
    return v


def road_left_normal_xy(y: float) -> Vector:
    """Unit vector perpendicular to road pointing toward -X (left when facing +Y)."""
    t = road_tangent_xy(y)
    return Vector((-t.y, t.x, 0.0))


def stream_y(x: float) -> float:
    """Meandering alpine brook crossing almost perpendicular under the bridge at (0, 6)."""
    bend = 1.0 - math.exp(-((x / 11.0) ** 2))
    return 6.0 - 0.18 * x + 2.8 * math.sin(0.062 * x) * bend


def stream_water_z(x: float) -> float:
    """Water surface elevation sloping gently from left (-X) upstream to right (+X) downstream."""
    return 0.96 - 0.012 * x + 0.0020 * (max(0.0, -x) ** 1.20)


def road_base_z(y: float) -> float:
    """Smooth uphill longitudinal grade along the village lane."""
    return 1.72 + 0.054 * y + 0.00042 * (max(0.0, y) ** 2)


def get_ground_height(x: float, y: float) -> float:
    """
    Master analytical heightfield (+Z up) for the Alpine valley terrain.
    - Flattens smoothly along the winding village lane (outside the stream cut).
    - Carves a scenic Alpine brook basin along stream_y(x) that opens gracefully on both sides of the bridge.
    - Rises into rolling green Alpine hillsides on -X and +X and uphill in +Y.
    """
    rx = road_x(y)
    dx_road = x - rx
    abs_dx = abs(dx_road)

    # Base longitudinal valley elevation
    z_valley = road_base_z(y)

    # U-shaped glacial valley walls rising gently through village terraces and steeply on outer slopes
    valley_wall = (
        0.0058 * (dx_road * dx_road) / (1.0 + 0.00024 * (dx_road * dx_road))
        + 0.115 * (max(0.0, abs_dx - 11.5) ** 1.16)
    )
    # Extra amphitheater uplift in the far back (+Y > 88)
    back_uplift = 0.0038 * (max(0.0, y - 88.0) ** 1.75)

    # Rolling organic Alpine pasture undulations
    rolling = (
        0.55 * math.sin(0.072 * x + 0.048 * y) * math.cos(0.044 * y - 0.028 * x)
        + 0.26 * math.sin(0.135 * x - 0.105 * y + 0.7)
        + 0.12 * math.cos(0.24 * x + 0.19 * y)
    )

    # Flatten rolling undulations and lateral slope cleanly across the road corridor
    road_mask = smoothstep(2.60, 6.6, abs_dx)
    z_raw = z_valley + (valley_wall + rolling) * road_mask + back_uplift

    # Carve the stream channel smoothly along stream_y(x)
    # Narrower right under the bridge (for clean stone abutments), wider sunlit brook to the left & right!
    sy = stream_y(x)
    dist_stream = abs(y - sy)
    meadow_flare = smoothstep(3.2, 11.0, abs(x))
    half_w = 2.40 + 1.55 * meadow_flare + 0.40 * math.sin(0.09 * x + 0.5) * meadow_flare
    bank_outer = half_w + 3.20 + 1.60 * meadow_flare

    if dist_stream < bank_outer:
        w_z = stream_water_z(x)
        # Concave stream bed dropping 0.72m below water surface at center
        bed_profile = 1.0 - smoothstep(0.0, half_w, dist_stream)
        z_bed = w_z - 0.10 - 0.65 * (bed_profile ** 0.85)
        t_bank = smoothstep(half_w * 0.78, bank_outer, dist_stream)
        z_channel = min(z_raw, z_bed)
        z_final = z_channel * (1.0 - t_bank) + z_raw * t_bank
        return z_final

    return z_raw


# Precompute exact bridge endpoints on the road
BRIDGE_X0 = road_x(BRIDGE_Y0)
BRIDGE_X1 = road_x(BRIDGE_Y1)
BRIDGE_Z0 = get_ground_height(BRIDGE_X0, BRIDGE_Y0) + 0.04
BRIDGE_Z1 = get_ground_height(BRIDGE_X1, BRIDGE_Y1) + 0.04
BRIDGE_P0 = Vector((BRIDGE_X0, BRIDGE_Y0, BRIDGE_Z0))
BRIDGE_P1 = Vector((BRIDGE_X1, BRIDGE_Y1, BRIDGE_Z1))
BRIDGE_VEC_XY = Vector((BRIDGE_X1 - BRIDGE_X0, BRIDGE_Y1 - BRIDGE_Y0, 0.0))
BRIDGE_LEN = BRIDGE_VEC_XY.length
BRIDGE_FWD = BRIDGE_VEC_XY.normalized()
BRIDGE_LEFT = Vector((-BRIDGE_FWD.y, BRIDGE_FWD.x, 0.0))
BRIDGE_YAW = math.atan2(BRIDGE_FWD.y, BRIDGE_FWD.x)
BRIDGE_ARCH_H = 0.44  # Smooth arch rise above abutment chord


def bridge_deck_z(u: float) -> float:
    """Smooth zero-slope-discontinuity arched deck elevation for u in [0, 1]."""
    u_c = max(0.0, min(1.0, u))
    chord = (1.0 - u_c) * BRIDGE_Z0 + u_c * BRIDGE_Z1
    arch = BRIDGE_ARCH_H * (0.5 - 0.5 * math.cos(2.0 * math.pi * u_c))
    return chord + arch


def get_road_or_bridge_height(x: float, y: float) -> float:
    """Exact walking/driving surface elevation on the dirt lane or arched bridge deck."""
    rel = Vector((x - BRIDGE_X0, y - BRIDGE_Y0, 0.0))
    proj_along = rel.dot(BRIDGE_FWD)
    proj_lat = abs(rel.dot(BRIDGE_LEFT))
    if 0.0 <= proj_along <= BRIDGE_LEN and proj_lat <= 2.6:
        u = proj_along / BRIDGE_LEN
        return bridge_deck_z(u)
    # Dirt lane sits +0.035m above underlying terrain on the road strip
    abs_dx = abs(x - road_x(y))
    road_crown = 0.038 * (1.0 - smoothstep(1.8, 2.7, abs_dx))
    return get_ground_height(x, y) + road_crown


def get_road_point(y: float, lateral_offset: float = 0.0) -> Vector:
    """
    Point along the village lane at coordinate y with signed lateral_offset:
    positive = left (-X side), negative = right (+X side).
    """
    cx = road_x(y)
    left_n = road_left_normal_xy(y)
    px = cx + left_n.x * lateral_offset
    py = y + left_n.y * lateral_offset
    pz = get_road_or_bridge_height(px, py)
    return Vector((px, py, pz))


# ==============================================================================
# 2. Procedural Blender 4.5 ShaderNode Materials
# ==============================================================================

def create_material(name: str):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (650, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (320, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat, nt, bsdf


def mix_rgba(nt, fac_in, col_a, col_b, loc=(0, 0)):
    """Blender 4.x safe RGBA Mix node helper."""
    m = nt.nodes.new("ShaderNodeMix")
    m.data_type = "RGBA"
    m.location = loc
    if hasattr(fac_in, "node"):
        nt.links.new(fac_in, m.inputs[0])
    else:
        m.inputs[0].default_value = fac_in
    if hasattr(col_a, "node"):
        nt.links.new(col_a, m.inputs[6])
    else:
        m.inputs[6].default_value = col_a
    if hasattr(col_b, "node"):
        nt.links.new(col_b, m.inputs[7])
    else:
        m.inputs[7].default_value = col_b
    return m.outputs[2]


def add_bump(nt, bsdf, height_out, strength=0.18, distance=0.05, loc=(120, -220)):
    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = loc
    bump.inputs["Strength"].default_value = strength
    bump.inputs["Distance"].default_value = distance
    nt.links.new(height_out, bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return bump


def build_materials():
    mats = {}

    # 1. Lush Alpine Meadow Grass (world-position blended rich greens + sunlit clover hints)
    mat, nt, bsdf = create_material("Mat_Alpine_Grass")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-750, 0)
    n1 = nt.nodes.new("ShaderNodeTexNoise")
    n1.location = (-480, 120)
    n1.inputs["Scale"].default_value = 0.08
    n1.inputs["Detail"].default_value = 6.0
    n1.inputs["Roughness"].default_value = 0.62
    nt.links.new(tc.outputs["Object"], n1.inputs["Vector"])

    n2 = nt.nodes.new("ShaderNodeTexNoise")
    n2.location = (-480, -140)
    n2.inputs["Scale"].default_value = 0.85
    n2.inputs["Detail"].default_value = 8.0
    n2.inputs["Roughness"].default_value = 0.72
    nt.links.new(tc.outputs["Object"], n2.inputs["Vector"])

    c_mid = mix_rgba(
        nt,
        n1.outputs["Fac"],
        (0.11, 0.25, 0.06, 1.0),  # Deep alpine pasture green
        (0.26, 0.39, 0.10, 1.0),  # Sunlit golden meadow green
        loc=(-180, 140),
    )
    c_final = mix_rgba(
        nt,
        n2.outputs["Fac"],
        c_mid,
        (0.18, 0.29, 0.08, 1.0),
        loc=(40, 120),
    )
    nt.links.new(c_final, bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.88
    add_bump(nt, bsdf, n2.outputs["Fac"], strength=0.22, distance=0.06)
    mats["grass"] = mat

    # 2. Winding Dirt & Gravel Village Lane
    mat, nt, bsdf = create_material("Mat_Dirt_Road")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-750, 0)
    n_dirt = nt.nodes.new("ShaderNodeTexNoise")
    n_dirt.location = (-480, 100)
    n_dirt.inputs["Scale"].default_value = 0.45
    n_dirt.inputs["Detail"].default_value = 8.0
    n_dirt.inputs["Roughness"].default_value = 0.68
    nt.links.new(tc.outputs["Object"], n_dirt.inputs["Vector"])

    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.location = (-480, -140)
    vor.inputs["Scale"].default_value = 6.5
    nt.links.new(tc.outputs["Object"], vor.inputs["Vector"])

    c_road = mix_rgba(
        nt,
        n_dirt.outputs["Fac"],
        (0.28, 0.21, 0.14, 1.0),  # Damp alpine earth brown
        (0.44, 0.36, 0.26, 1.0),  # Sun-dried gravel ochre
        loc=(-120, 120),
    )
    c_road2 = mix_rgba(
        nt,
        vor.outputs["Distance"],
        (0.35, 0.31, 0.26, 1.0),  # Pebbles
        c_road,
        loc=(80, 120),
    )
    nt.links.new(c_road2, bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.91
    add_bump(nt, bsdf, vor.outputs["Distance"], strength=0.24, distance=0.03)
    mats["road"] = mat

    # 3. Alpine Stream Water (crystalline turquoise-blue with crisp specular sky reflection)
    mat, nt, bsdf = create_material("Mat_Stream_Water")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-800, 0)
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.location = (-600, 0)
    mp.inputs["Scale"].default_value = (1.6, 3.2, 1.0)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    # Animate water flow along +X downstream across frames 1..120
    mp.inputs["Location"].default_value = (0.0, 0.0, 0.0)
    mp.inputs["Location"].keyframe_insert("default_value", frame=1)
    mp.inputs["Location"].default_value = (-7.5, 1.2, 0.0)
    mp.inputs["Location"].keyframe_insert("default_value", frame=120)

    n_rip = nt.nodes.new("ShaderNodeTexNoise")
    n_rip.location = (-360, 40)
    n_rip.inputs["Scale"].default_value = 2.8
    n_rip.inputs["Detail"].default_value = 7.0
    n_rip.inputs["Roughness"].default_value = 0.58
    nt.links.new(mp.outputs["Vector"], n_rip.inputs["Vector"])

    c_wat = mix_rgba(
        nt,
        n_rip.outputs["Fac"],
        (0.06, 0.23, 0.29, 1.0),  # Deep glacial stream teal
        (0.24, 0.45, 0.52, 1.0),  # Sunlit turquoise foam shimmer
        loc=(-60, 120),
    )
    nt.links.new(c_wat, bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.05
    bsdf.inputs["IOR"].default_value = 1.333
    add_bump(nt, bsdf, n_rip.outputs["Fac"], strength=0.16, distance=0.04)
    mats["water"] = mat

    # 4. Timber Variants (Honey Larch, Dark Barn Cedar, Weathered Bridge Timber)
    wood_specs = {
        "wood_honey": ((0.38, 0.22, 0.10, 1.0), (0.54, 0.34, 0.16, 1.0), 0.72),
        "wood_dark": ((0.14, 0.08, 0.045, 1.0), (0.24, 0.14, 0.075, 1.0), 0.78),
        "wood_bridge": ((0.28, 0.19, 0.11, 1.0), (0.40, 0.29, 0.18, 1.0), 0.80),
        "wood_fence": ((0.26, 0.18, 0.11, 1.0), (0.37, 0.28, 0.19, 1.0), 0.84),
        "bark": ((0.12, 0.08, 0.05, 1.0), (0.20, 0.14, 0.09, 1.0), 0.90),
    }
    for key, (c1, c2, rough) in wood_specs.items():
        mat, nt, bsdf = create_material(f"Mat_{key}")
        tc = nt.nodes.new("ShaderNodeTexCoord")
        tc.location = (-740, 0)
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.location = (-540, 0)
        mp.inputs["Scale"].default_value = (1.2, 6.0, 6.0)
        nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
        nw = nt.nodes.new("ShaderNodeTexNoise")
        nw.location = (-340, 60)
        nw.inputs["Scale"].default_value = 2.6
        nw.inputs["Detail"].default_value = 7.0
        nw.inputs["Roughness"].default_value = 0.65
        nt.links.new(mp.outputs["Vector"], nw.inputs["Vector"])
        col = mix_rgba(nt, nw.outputs["Fac"], c1, c2, loc=(-60, 100))
        nt.links.new(col, bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = rough
        add_bump(nt, bsdf, nw.outputs["Fac"], strength=0.18, distance=0.025)
        mats[key] = mat

    # 5. Chalet Whitewashed Plaster
    mat, nt, bsdf = create_material("Mat_Chalet_Plaster")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-600, 0)
    np_ = nt.nodes.new("ShaderNodeTexNoise")
    np_.location = (-360, 0)
    np_.inputs["Scale"].default_value = 4.0
    np_.inputs["Detail"].default_value = 6.0
    nt.links.new(tc.outputs["Object"], np_.inputs["Vector"])
    col = mix_rgba(nt, np_.outputs["Fac"], (0.76, 0.72, 0.64, 1.0), (0.87, 0.84, 0.77, 1.0))
    nt.links.new(col, bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.86
    add_bump(nt, bsdf, np_.outputs["Fac"], strength=0.09, distance=0.015)
    mats["plaster"] = mat

    # 6. Dressed Alpine Stone (3D Voronoi stonework — seamless on ALL vertical & horizontal faces!)
    mat, nt, bsdf = create_material("Mat_Stone_Masonry")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-780, 0)
    mp_st = nt.nodes.new("ShaderNodeMapping")
    mp_st.location = (-600, 0)
    mp_st.inputs["Scale"].default_value = (1.1, 1.1, 2.2)  # Horizontal coursed alpine cobble courses
    nt.links.new(tc.outputs["Object"], mp_st.inputs["Vector"])

    vor_edge = nt.nodes.new("ShaderNodeTexVoronoi")
    vor_edge.location = (-380, 140)
    vor_edge.feature = "DISTANCE_TO_EDGE"
    vor_edge.inputs["Scale"].default_value = 3.0
    vor_edge.inputs["Randomness"].default_value = 0.65
    nt.links.new(mp_st.outputs["Vector"], vor_edge.inputs["Vector"])

    vor_col = nt.nodes.new("ShaderNodeTexVoronoi")
    vor_col.location = (-380, -80)
    vor_col.feature = "F1"
    vor_col.inputs["Scale"].default_value = 3.0
    vor_col.inputs["Randomness"].default_value = 0.65
    nt.links.new(mp_st.outputs["Vector"], vor_col.inputs["Vector"])

    ramp_mort = nt.nodes.new("ShaderNodeValToRGB")
    ramp_mort.location = (-160, 140)
    ramp_mort.color_ramp.elements[0].position = 0.04
    ramp_mort.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    ramp_mort.color_ramp.elements[1].position = 0.12
    ramp_mort.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    nt.links.new(vor_edge.outputs["Distance"], ramp_mort.inputs["Fac"])

    stone_var = mix_rgba(
        nt,
        vor_col.outputs["Distance"],
        (0.30, 0.28, 0.25, 1.0),
        (0.47, 0.43, 0.37, 1.0),
        loc=(-160, -80),
    )
    stone_final = mix_rgba(
        nt,
        ramp_mort.outputs["Color"],
        (0.16, 0.15, 0.14, 1.0),  # Dark mortar lines
        stone_var,
        loc=(70, 100),
    )
    nt.links.new(stone_final, bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.88
    add_bump(nt, bsdf, ramp_mort.outputs["Color"], strength=0.32, distance=0.04)
    mats["stone"] = mat

    # 7. Chalet Roof Shingles (3D layered Wave + Noise shingles — crisp from every roof slope angle!)
    for rkey, c1, c2, mort in [
        ("roof_slate", (0.16, 0.18, 0.21, 1.0), (0.26, 0.28, 0.32, 1.0), (0.08, 0.09, 0.10, 1.0)),
        ("roof_cedar", (0.30, 0.15, 0.08, 1.0), (0.44, 0.22, 0.12, 1.0), (0.14, 0.07, 0.04, 1.0)),
        ("roof_terracotta", (0.46, 0.17, 0.09, 1.0), (0.60, 0.25, 0.13, 1.0), (0.20, 0.08, 0.04, 1.0)),
    ]:
        mat, nt, bsdf = create_material(f"Mat_{rkey}")
        tc = nt.nodes.new("ShaderNodeTexCoord")
        tc.location = (-720, 0)
        wv = nt.nodes.new("ShaderNodeTexWave")
        wv.location = (-460, 120)
        wv.wave_type = "BANDS"
        wv.bands_direction = "Z"
        wv.wave_profile = "SAW"
        wv.inputs["Scale"].default_value = 4.2
        wv.inputs["Distortion"].default_value = 0.6
        nt.links.new(tc.outputs["Object"], wv.inputs["Vector"])

        nr = nt.nodes.new("ShaderNodeTexNoise")
        nr.location = (-460, -120)
        nr.inputs["Scale"].default_value = 5.5
        nr.inputs["Detail"].default_value = 6.0
        nt.links.new(tc.outputs["Object"], nr.inputs["Vector"])

        c_tile = mix_rgba(nt, nr.outputs["Fac"], c1, c2, loc=(-180, -60))
        c_sh = mix_rgba(nt, wv.outputs["Fac"], mort, c_tile, loc=(60, 80))
        nt.links.new(c_sh, bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = 0.72
        add_bump(nt, bsdf, wv.outputs["Fac"], strength=0.26, distance=0.03)
        mats[rkey] = mat

    # 8. Chalet Windows (warm amber cozy interior glow + reflective pane)
    mat, nt, bsdf = create_material("Mat_Chalet_Window")
    bsdf.inputs["Base Color"].default_value = (0.12, 0.16, 0.20, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.08
    bsdf.inputs["Metallic"].default_value = 0.15
    bsdf.inputs["Emission Color"].default_value = (1.0, 0.68, 0.30, 1.0)
    bsdf.inputs["Emission Strength"].default_value = 0.75
    mats["window"] = mat

    # 9. Shutters (Alpine Forest Green & Barn Red)
    for skey, col in [
        ("shutter_green", (0.09, 0.25, 0.12, 1.0)),
        ("shutter_red", (0.48, 0.10, 0.09, 1.0)),
    ]:
        mat, nt, bsdf = create_material(f"Mat_{skey}")
        bsdf.inputs["Base Color"].default_value = col
        bsdf.inputs["Roughness"].default_value = 0.65
        mats[skey] = mat

    # 10. Conifer Pine Foliage (3 lush evergreen Alpine spruce/fir tones)
    for pkey, c1, c2 in [
        ("pine_deep", (0.015, 0.115, 0.038, 1.0), (0.038, 0.195, 0.058, 1.0)),
        ("pine_sun", (0.028, 0.165, 0.045, 1.0), (0.070, 0.275, 0.072, 1.0)),
        ("pine_blue", (0.018, 0.135, 0.095, 1.0), (0.048, 0.215, 0.135, 1.0)),
    ]:
        mat, nt, bsdf = create_material(f"Mat_{pkey}")
        tc = nt.nodes.new("ShaderNodeTexCoord")
        tc.location = (-600, 0)
        np_ = nt.nodes.new("ShaderNodeTexNoise")
        np_.location = (-360, 0)
        np_.inputs["Scale"].default_value = 3.5
        np_.inputs["Detail"].default_value = 7.0
        nt.links.new(tc.outputs["Object"], np_.inputs["Vector"])
        col = mix_rgba(nt, np_.outputs["Fac"], c1, c2)
        nt.links.new(col, bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = 0.76
        add_bump(nt, bsdf, np_.outputs["Fac"], strength=0.28, distance=0.05)
        mats[pkey] = mat

    # 11. River Boulders / Alpine Granite
    mat, nt, bsdf = create_material("Mat_Rock_Granite")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-640, 0)
    nr = nt.nodes.new("ShaderNodeTexNoise")
    nr.location = (-380, 0)
    nr.inputs["Scale"].default_value = 2.8
    nr.inputs["Detail"].default_value = 8.0
    nr.inputs["Roughness"].default_value = 0.72
    nt.links.new(tc.outputs["Object"], nr.inputs["Vector"])
    col = mix_rgba(nt, nr.outputs["Fac"], (0.22, 0.22, 0.23, 1.0), (0.44, 0.43, 0.41, 1.0))
    nt.links.new(col, bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.82
    add_bump(nt, bsdf, nr.outputs["Fac"], strength=0.35, distance=0.06)
    mats["rock"] = mat

    # 12. Towering Snow-Capped Alpine Mountain Peaks (Elevation + Slope driven Snow & Granite!)
    mat, nt, bsdf = create_material("Mat_Snow_Mountain")
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    geo.location = (-950, 120)
    sep_pos = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep_pos.location = (-720, 220)
    nt.links.new(geo.outputs["Position"], sep_pos.inputs["Vector"])

    sep_nor = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep_nor.location = (-720, 20)
    nt.links.new(geo.outputs["Normal"], sep_nor.inputs["Vector"])

    nm = nt.nodes.new("ShaderNodeTexNoise")
    nm.location = (-720, -200)
    nm.inputs["Scale"].default_value = 0.045
    nm.inputs["Detail"].default_value = 9.0
    nm.inputs["Roughness"].default_value = 0.68
    nt.links.new(geo.outputs["Position"], nm.inputs["Vector"])

    # Combine Z height + slope Normal.Z + noise into crisp granite-vs-snow Alpine peak mask
    mr_h = nt.nodes.new("ShaderNodeMapRange")
    mr_h.location = (-480, 240)
    mr_h.inputs["From Min"].default_value = 30.0
    mr_h.inputs["From Max"].default_value = 54.0
    nt.links.new(sep_pos.outputs["Z"], mr_h.inputs["Value"])

    # Steep rock cliffs (Normal.Z < 0.56) shed snow and expose dramatic dark Alpine granite!
    mr_s = nt.nodes.new("ShaderNodeMapRange")
    mr_s.location = (-480, 20)
    mr_s.inputs["From Min"].default_value = 0.48
    mr_s.inputs["From Max"].default_value = 0.78
    nt.links.new(sep_nor.outputs["Z"], mr_s.inputs["Value"])

    # snow_score = height_factor * slope_factor + 0.32 * noise
    m_mul1 = nt.nodes.new("ShaderNodeMath")
    m_mul1.operation = "MULTIPLY"
    m_mul1.location = (-260, 160)
    nt.links.new(mr_h.outputs["Result"], m_mul1.inputs[0])
    nt.links.new(mr_s.outputs["Result"], m_mul1.inputs[1])

    m_add = nt.nodes.new("ShaderNodeMath")
    m_add.operation = "ADD"
    m_add.location = (-260, -40)
    nt.links.new(m_mul1.outputs["Value"], m_add.inputs[0])
    m_mul_n = nt.nodes.new("ShaderNodeMath")
    m_mul_n.operation = "MULTIPLY"
    m_mul_n.location = (-480, -200)
    m_mul_n.inputs[1].default_value = 0.42
    nt.links.new(nm.outputs["Fac"], m_mul_n.inputs[0])
    nt.links.new(m_mul_n.outputs["Value"], m_add.inputs[1])

    ramp_snow = nt.nodes.new("ShaderNodeValToRGB")
    ramp_snow.location = (-80, 140)
    ramp_snow.color_ramp.elements[0].position = 0.44
    ramp_snow.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    ramp_snow.color_ramp.elements[1].position = 0.64
    ramp_snow.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    nt.links.new(m_add.outputs["Value"], ramp_snow.inputs["Fac"])

    # Lower rock vs dark alpine slate
    rock_col = mix_rgba(
        nt,
        nm.outputs["Fac"],
        (0.18, 0.19, 0.22, 1.0),
        (0.32, 0.31, 0.30, 1.0),
        loc=(-120, -140),
    )
    # Blend rock to crisp alpine snow (subtle cool tint that catches golden sunlight)
    mtn_col = mix_rgba(
        nt,
        ramp_snow.outputs["Color"],
        rock_col,
        (0.91, 0.93, 0.97, 1.0),
        loc=(110, 120),
    )
    nt.links.new(mtn_col, bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.72
    add_bump(nt, bsdf, nm.outputs["Fac"], strength=0.35, distance=0.8)
    mats["mountain"] = mat

    # 13. Wildflowers & Shrubs + Lanterns
    simple_mats = {
        "flower_red": ((0.76, 0.12, 0.14, 1.0), 0.72, 0.0, None, 0.0),
        "flower_yellow": ((0.88, 0.68, 0.10, 1.0), 0.72, 0.0, None, 0.0),
        "flower_violet": ((0.42, 0.22, 0.68, 1.0), 0.75, 0.0, None, 0.0),
        "shrub": ((0.10, 0.24, 0.07, 1.0), 0.84, 0.0, None, 0.0),
        "lantern_glow": ((1.0, 0.82, 0.45, 1.0), 0.20, 0.0, (1.0, 0.74, 0.32, 1.0), 4.5),
        "iron_dark": ((0.09, 0.09, 0.10, 1.0), 0.45, 0.85, None, 0.0),
        # Pickup truck materials
        "truck_body": ((0.08, 0.25, 0.32, 1.0), 0.24, 0.38, None, 0.0),  # Alpine teal-blue
        "truck_bumper": ((0.62, 0.64, 0.67, 1.0), 0.28, 0.85, None, 0.0),
        "truck_glass": ((0.08, 0.12, 0.16, 1.0), 0.06, 0.25, None, 0.0),
        "truck_tire": ((0.04, 0.04, 0.045, 1.0), 0.86, 0.0, None, 0.0),
        "truck_rim": ((0.72, 0.74, 0.77, 1.0), 0.22, 0.90, None, 0.0),
        "truck_headlight": ((1.0, 0.94, 0.78, 1.0), 0.10, 0.0, (1.0, 0.92, 0.72, 1.0), 4.0),
        "truck_taillight": ((0.75, 0.05, 0.04, 1.0), 0.15, 0.0, (0.95, 0.08, 0.05, 1.0), 2.8),
        # Character clothing & skin
        "skin": ((0.72, 0.50, 0.37, 1.0), 0.65, 0.0, None, 0.0),
        "hair_brown": ((0.14, 0.09, 0.05, 1.0), 0.78, 0.0, None, 0.0),
        "hiker_jacket": ((0.68, 0.16, 0.11, 1.0), 0.74, 0.0, None, 0.0),  # Vibrant alpine crimson-rust
        "hiker_pants": ((0.14, 0.16, 0.19, 1.0), 0.82, 0.0, None, 0.0),
        "hiker_pack": ((0.15, 0.30, 0.18, 1.0), 0.78, 0.0, None, 0.0),
        "hiker_roll": ((0.78, 0.58, 0.16, 1.0), 0.76, 0.0, None, 0.0),
        "boots": ((0.22, 0.13, 0.07, 1.0), 0.76, 0.0, None, 0.0),
        "vil1_top": ((0.84, 0.80, 0.71, 1.0), 0.80, 0.0, None, 0.0),
        "vil1_vest": ((0.11, 0.28, 0.15, 1.0), 0.78, 0.0, None, 0.0),
        "vil1_skirt": ((0.20, 0.16, 0.30, 1.0), 0.82, 0.0, None, 0.0),
        "vil2_sweater": ((0.72, 0.49, 0.15, 1.0), 0.84, 0.0, None, 0.0),
        "vil2_pants": ((0.16, 0.22, 0.30, 1.0), 0.84, 0.0, None, 0.0),
        "hat_straw": ((0.76, 0.63, 0.36, 1.0), 0.85, 0.0, None, 0.0),
    }
    for key, (col, rough, metal, em_col, em_str) in simple_mats.items():
        mat, nt, bsdf = create_material(f"Mat_{key}")
        bsdf.inputs["Base Color"].default_value = col
        bsdf.inputs["Roughness"].default_value = rough
        bsdf.inputs["Metallic"].default_value = metal
        if em_col is not None:
            bsdf.inputs["Emission Color"].default_value = em_col
            bsdf.inputs["Emission Strength"].default_value = em_str
        mats[key] = mat

    return mats


# ==============================================================================
# 3. World Sky & Golden Morning Lighting
# ==============================================================================

def setup_world_and_lighting():
    world = bpy.data.worlds.new("Alpine_Morning_World")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputWorld")
    out.location = (420, 0)
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.location = (180, 0)
    bg.inputs["Strength"].default_value = 0.28

    sky = nt.nodes.new("ShaderNodeTexSky")
    sky.location = (-140, 0)
    sky.sky_type = "NISHITA"
    sky.sun_disc = False
    sky.sun_elevation = math.radians(24.0)
    sky.sun_rotation = math.radians(-52.0)
    sky.altitude = 1350.0  # Crisp high-altitude Alpine morning sky
    sky.air_density = 1.10
    sky.dust_density = 1.45  # Warm golden morning horizon scatter
    sky.ozone_density = 1.35

    nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    # Golden Morning Directional Sun: shining FROM East-Southeast (+X, -Y, +Z) TOWARD (-X, +Y, -Z)
    # Completely unobstructed by northern/western peaks — casts crisp dramatic golden morning shadows!
    sun_data = bpy.data.lights.new("Sun_GoldenMorning", type="SUN")
    sun_data.energy = 6.2
    sun_data.color = (1.0, 0.80, 0.50)
    sun_data.angle = math.radians(0.85)
    sun_obj = bpy.data.objects.new("Sun_GoldenMorning", sun_data)
    sun_dir = Vector((-0.70, 0.48, -0.53)).normalized()  # ~32 deg elevation, warm raking morning light
    sun_obj.rotation_euler = sun_dir.to_track_quat("-Z", "Y").to_euler()
    sun_obj.location = (55.0, -40.0, 60.0)
    link_obj(sun_obj, COL_LIGHTS)

    # Subtle cool Alpine sky bounce fill from opposite shadow side (shadowless)
    fill_data = bpy.data.lights.new("Sun_SkyFill", type="SUN")
    fill_data.energy = 0.45
    fill_data.color = (0.68, 0.82, 1.0)
    fill_data.angle = math.radians(18.0)
    if hasattr(fill_data, "use_shadow"):
        fill_data.use_shadow = False
    fill_obj = bpy.data.objects.new("Sun_SkyFill", fill_data)
    fill_dir = Vector((0.65, -0.35, -0.68)).normalized()
    fill_obj.rotation_euler = fill_dir.to_track_quat("-Z", "Y").to_euler()
    link_obj(fill_obj, COL_LIGHTS)


# ==============================================================================
# 4. Terrain, Winding Dirt Road, Sparkling Stream & River Boulders
# ==============================================================================

def build_terrain(mats):
    """Single seamless non-uniform valley heightfield dense near village/stream and sweeping to horizon."""
    nx, ny = 176, 184

    def warp_x(t: float) -> float:
        # t in [-1, 1] -> dense in [-32, 32], expanding to [-210, 210]
        return 42.0 * t + 168.0 * (t ** 3)

    def warp_y(t: float) -> float:
        # t in [-1, 1] -> centered around y=24, dense in [-14, 72], expanding to [-75, 220]
        return 24.0 + 54.0 * t + 115.0 * (t ** 3) + 25.0 * (t ** 2)

    xs = [warp_x(-1.0 + 2.0 * i / (nx - 1)) for i in range(nx)]
    ys = [warp_y(-1.0 + 2.0 * j / (ny - 1)) for j in range(ny)]

    bm = bmesh.new()
    grid = []
    for j, y in enumerate(ys):
        row = []
        for i, x in enumerate(xs):
            z = get_ground_height(x, y)
            row.append(bm.verts.new((x, y, z)))
        grid.append(row)

    for j in range(ny - 1):
        for i in range(nx - 1):
            v00 = grid[j][i]
            v10 = grid[j][i + 1]
            v11 = grid[j + 1][i + 1]
            v01 = grid[j + 1][i]
            f = bm.faces.new((v00, v10, v11, v01))
            f.smooth = True

    mesh = bpy.data.meshes.new("Alpine_Valley_Terrain_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    set_smooth_shading(mesh, True)
    mesh.materials.append(mats["grass"])
    obj = bpy.data.objects.new("Alpine_Valley_Terrain", mesh)
    link_obj(obj, COL_TERRAIN, semantic="grass")
    return obj


def build_dirt_road(mats):
    """Winding dirt lane ribbon split cleanly at the bridge abutments so it never cuts over the stream."""
    segments = [
        ("Village_Lane_South", -36.0, BRIDGE_Y0 + 0.15, 76),
        ("Village_Lane_North", BRIDGE_Y1 - 0.15, 118.0, 165),
    ]
    cross_offsets = [-2.70, -2.15, -1.20, 0.0, 1.20, 2.15, 2.70]
    cross_z_bias = [-0.055, 0.025, 0.042, 0.055, 0.042, 0.025, -0.055]

    objs = []
    for name, y_start, y_end, steps in segments:
        bm = bmesh.new()
        rows = []
        for s in range(steps + 1):
            t = s / steps
            y = y_start + (y_end - y_start) * t
            cx = road_x(y)
            left_n = road_left_normal_xy(y)
            row = []
            for lat, zb in zip(cross_offsets, cross_z_bias):
                px = cx + left_n.x * lat
                py = y + left_n.y * lat
                pz = get_ground_height(px, py) + zb
                row.append(bm.verts.new((px, py, pz)))
            rows.append(row)

        nc = len(cross_offsets)
        for s in range(steps):
            for c in range(nc - 1):
                f = bm.faces.new((rows[s][c], rows[s][c + 1], rows[s + 1][c + 1], rows[s + 1][c]))
                f.smooth = True

        mesh = bpy.data.meshes.new(f"{name}_Mesh")
        bm.to_mesh(mesh)
        bm.free()
        set_smooth_shading(mesh, True)
        mesh.materials.append(mats["road"])
        obj = bpy.data.objects.new(name, mesh)
        link_obj(obj, COL_TERRAIN, semantic="road")
        objs.append(obj)
    return objs


def build_stream_and_boulders(mats):
    """Clear Alpine valley brook surface + natural granite river cobbles & bank boulders."""
    bm = bmesh.new()
    nx = 140
    nw = 9
    rows = []
    for i in range(nx + 1):
        x = -82.0 + 164.0 * (i / nx)
        sy = stream_y(x)
        wz = stream_water_z(x)
        meadow_flare = smoothstep(3.2, 11.0, abs(x))
        half_w = 2.65 + 1.65 * meadow_flare + 0.40 * math.sin(0.09 * x + 0.5) * meadow_flare
        row = []
        for j in range(nw):
            u = -1.0 + 2.0 * j / (nw - 1)
            py = sy + u * (half_w + 0.65)
            # Subtle surface ripple height variation
            rip = 0.015 * math.sin(0.9 * x + 1.7 * u) * (1.0 - u * u)
            row.append(bm.verts.new((x, py, wz + rip)))
        rows.append(row)

    for i in range(nx):
        for j in range(nw - 1):
            f = bm.faces.new((rows[i][j], rows[i + 1][j], rows[i + 1][j + 1], rows[i][j + 1]))
            f.smooth = True

    mesh = bpy.data.meshes.new("Alpine_Stream_Water_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    set_smooth_shading(mesh, True)
    mesh.materials.append(mats["water"])
    water_obj = bpy.data.objects.new("Alpine_Stream_Water", mesh)
    link_obj(water_obj, COL_TERRAIN, semantic="water")

    # Sculpted granite river boulders merged into one clean rock mesh
    rng = random.Random(303)
    bm_r = bmesh.new()
    for idx in range(95):
        x = rng.uniform(-52.0, 52.0)
        sy = stream_y(x)
        # Avoid blocking right under bridge center roadway approach
        if abs(x) < 2.9:
            side = rng.choice([-1.0, 1.0])
            # Place only low cobbles in water under bridge, not tall boulders
            y = sy + rng.uniform(-1.8, 1.8)
            rx = rng.uniform(0.28, 0.52)
            ry = rng.uniform(0.25, 0.48)
            rz = rng.uniform(0.18, 0.34)
        else:
            side = rng.choice([-1.0, 1.0])
            dist = rng.uniform(0.4, 3.6) if rng.random() < 0.72 else rng.uniform(-1.5, 1.5)
            y = sy + side * dist
            rx = rng.uniform(0.32, 1.15)
            ry = rng.uniform(0.28, 0.95)
            rz = rng.uniform(0.24, 0.72)

        gz = get_ground_height(x, y)
        # Create displaced icosphere boulder
        ret = bmesh.ops.create_icosphere(bm_r, subdivisions=2, radius=1.0)
        verts = ret["verts"]
        yaw = rng.uniform(0.0, math.tau)
        ca, sa = math.cos(yaw), math.sin(yaw)
        ph1, ph2 = rng.uniform(0, 6.28), rng.uniform(0, 6.28)
        for v in verts:
            p = v.co
            n_bump = 1.0 + 0.18 * math.sin(3.1 * p.x + ph1) * math.cos(2.7 * p.y + ph2)
            lx = p.x * rx * n_bump
            ly = p.y * ry * n_bump
            lz = p.z * rz * (0.72 if p.z < 0 else 1.0) * n_bump
            wx = x + lx * ca - ly * sa
            wy = y + lx * sa + ly * ca
            wz = gz + lz + rz * 0.25
            v.co = Vector((wx, wy, wz))

    for f in bm_r.faces:
        f.smooth = True
    rmesh = bpy.data.meshes.new("Stream_Boulders_Mesh")
    bm_r.to_mesh(rmesh)
    bm_r.free()
    set_smooth_shading(rmesh, True)
    rmesh.materials.append(mats["rock"])
    rock_obj = bpy.data.objects.new("Stream_Boulders", rmesh)
    link_obj(rock_obj, COL_TERRAIN, semantic="rock")
    return water_obj, rock_obj


# ==============================================================================
# 5. Hero Arched Timber Bridge
# ==============================================================================

def add_box_bm(bm, center: Vector, size: Vector, rot_mat: Matrix = None):
    """Append an oriented box to a bmesh."""
    m = Matrix.Translation(center)
    if rot_mat is not None:
        m = m @ rot_mat.to_4x4()
    m = m @ Matrix.Diagonal((size.x, size.y, size.z, 1.0))
    bmesh.ops.create_cube(bm, size=1.0, matrix=m)


def build_timber_bridge(mats):
    """Crafted arched Alpine timber bridge with stone abutments, curved arch stringers, deck planks, and truss railings."""
    bridge_root = bpy.data.objects.new("Timber_Bridge_Root", None)
    link_obj(bridge_root, COL_BRIDGE, semantic="bridge")

    def bridge_pt(u: float, lat: float, dz: float = 0.0) -> Vector:
        px = BRIDGE_X0 + BRIDGE_FWD.x * (u * BRIDGE_LEN) + BRIDGE_LEFT.x * lat
        py = BRIDGE_Y0 + BRIDGE_FWD.y * (u * BRIDGE_LEN) + BRIDGE_LEFT.y * lat
        pz = bridge_deck_z(u) + dz
        return Vector((px, py, pz))

    rot_z = Matrix.Rotation(BRIDGE_YAW, 3, "Z")

    # 1. Heavy Masonry Stone Abutments + Flared Wing Walls
    bm_stone = bmesh.new()
    for end_u, dir_sign in [(0.0, -1.0), (1.0, 1.0)]:
        base_pt = bridge_pt(end_u, 0.0, 0.0)
        # Main abutment pier descending deep into bank (-2.8m)
        abut_center = base_pt + BRIDGE_FWD * (dir_sign * 0.42) + Vector((0, 0, -1.48))
        add_box_bm(bm_stone, abut_center, Vector((1.15, 5.25, 2.90)), rot_z)
        # Stone wing walls on left/right
        for side in (-1.0, 1.0):
            wing_c = base_pt + BRIDGE_FWD * (dir_sign * 0.92) + BRIDGE_LEFT * (side * 2.52) + Vector((0, 0, -1.05))
            add_box_bm(bm_stone, wing_c, Vector((1.35, 0.52, 2.35)), rot_z)
            # Stone pier cap post at bridge entry corners
            cap_c = base_pt + BRIDGE_FWD * (dir_sign * 0.15) + BRIDGE_LEFT * (side * 2.36) + Vector((0, 0, 0.56))
            add_box_bm(bm_stone, cap_c, Vector((0.46, 0.46, 1.18)), rot_z)

    m_stone = bpy.data.meshes.new("Bridge_Stone_Abutments_Mesh")
    bm_stone.to_mesh(m_stone)
    bm_stone.free()
    m_stone.materials.append(mats["stone"])
    o_stone = bpy.data.objects.new("Bridge_Stone_Abutments", m_stone)
    o_stone.parent = bridge_root
    link_obj(o_stone, COL_BRIDGE, semantic="bridge")

    # 2. Structural Timber Arches, Deck Planks, Curbs & Truss Railings
    bm_wood = bmesh.new()
    deck_half_w = 2.30

    # 4 Curved under-deck timber arch stringers + lower compression arch
    n_seg = 24
    for lat in (-2.05, -0.72, 0.72, 2.05):
        for i in range(n_seg):
            u0 = i / n_seg
            u1 = (i + 1) / n_seg
            p0 = bridge_pt(u0, lat, -0.22)
            p1 = bridge_pt(u1, lat, -0.22)
            mid = (p0 + p1) * 0.5
            seg_v = p1 - p0
            seg_len = seg_v.length
            pitch = -math.atan2(seg_v.z, math.hypot(seg_v.x, seg_v.y))
            rmat = rot_z @ Matrix.Rotation(pitch, 3, "Y")
            add_box_bm(bm_wood, mid, Vector((seg_len + 0.05, 0.22, 0.28)), rmat)

            # Lower graceful parabolic arch rib on the two outer beams
            if abs(lat) > 1.5:
                arch_drop0 = 0.72 * (1.0 - 4.0 * u0 * (1.0 - u0))
                arch_drop1 = 0.72 * (1.0 - 4.0 * u1 * (1.0 - u1))
                q0 = bridge_pt(u0, lat, -0.34 - arch_drop0)
                q1 = bridge_pt(u1, lat, -0.34 - arch_drop1)
                qmid = (q0 + q1) * 0.5
                qv = q1 - q0
                qpitch = -math.atan2(qv.z, math.hypot(qv.x, qv.y))
                qrmat = rot_z @ Matrix.Rotation(qpitch, 3, "Y")
                add_box_bm(bm_wood, qmid, Vector((qv.length + 0.05, 0.24, 0.24)), qrmat)

    # 36 Individual transverse timber deck planks
    n_planks = 36
    plank_step = BRIDGE_LEN / n_planks
    for i in range(n_planks):
        u = (i + 0.5) / n_planks
        u_a = max(0.0, u - 0.015)
        u_b = min(1.0, u + 0.015)
        pa = bridge_pt(u_a, 0.0, 0.0)
        pb = bridge_pt(u_b, 0.0, 0.0)
        dv = pb - pa
        pitch = -math.atan2(dv.z, math.hypot(dv.x, dv.y))
        rmat = rot_z @ Matrix.Rotation(pitch, 3, "Y")
        c = bridge_pt(u, 0.0, -0.045)
        add_box_bm(bm_wood, c, Vector((plank_step * 0.90, deck_half_w * 2.0, 0.09)), rmat)

    # Wheel-guard timber curbs & Alpine post-and-truss railings on both sides
    n_bays = 6
    for side in (-1.0, 1.0):
        lat_rail = side * (deck_half_w - 0.08)
        # Posts
        for k in range(n_bays + 1):
            u = k / n_bays
            p_base = bridge_pt(u, lat_rail, 0.0)
            post_h = 1.08
            add_box_bm(bm_wood, p_base + Vector((0, 0, post_h * 0.5 - 0.08)), Vector((0.15, 0.15, post_h + 0.16)), rot_z)
            # Cap ornament on top of each post
            add_box_bm(bm_wood, p_base + Vector((0, 0, post_h + 0.03)), Vector((0.20, 0.20, 0.06)), rot_z)

        # Rails & X-truss braces between posts
        for k in range(n_bays):
            u0 = k / n_bays
            u1 = (k + 1) / n_bays
            for h_rail, thick in [(0.08, 0.14), (0.54, 0.09), (1.03, 0.12)]:
                p0 = bridge_pt(u0, lat_rail, h_rail)
                p1 = bridge_pt(u1, lat_rail, h_rail)
                mid = (p0 + p1) * 0.5
                dv = p1 - p0
                pitch = -math.atan2(dv.z, math.hypot(dv.x, dv.y))
                rmat = rot_z @ Matrix.Rotation(pitch, 3, "Y")
                add_box_bm(bm_wood, mid, Vector((dv.length + 0.04, thick + 0.02, thick)), rmat)

            # Diagonal X braces inside each bay
            for (za, zb) in [(0.14, 0.96), (0.96, 0.14)]:
                p0 = bridge_pt(u0 + 0.015, lat_rail, za)
                p1 = bridge_pt(u1 - 0.015, lat_rail, zb)
                mid = (p0 + p1) * 0.5
                dv = p1 - p0
                pitch = -math.atan2(dv.z, math.hypot(dv.x, dv.y))
                rmat = rot_z @ Matrix.Rotation(pitch, 3, "Y")
                add_box_bm(bm_wood, mid, Vector((dv.length, 0.07, 0.08)), rmat)

    m_wood = bpy.data.meshes.new("Bridge_Timber_Structure_Mesh")
    bm_wood.to_mesh(m_wood)
    bm_wood.free()
    m_wood.materials.append(mats["wood_bridge"])
    o_wood = bpy.data.objects.new("Bridge_Timber_Structure", m_wood)
    o_wood.parent = bridge_root
    link_obj(o_wood, COL_BRIDGE, semantic="bridge")

    return bridge_root


# ==============================================================================
# 6. Procedural Alpine Chalets & Timber Barns (8 Varied Detailed Buildings)
# ==============================================================================

def build_chalet(
    name: str,
    cx: float,
    cy: float,
    yaw_deg: float,
    width: float,
    depth: float,
    stories: float,
    roof_mat_key: str,
    is_barn: bool,
    mats: dict,
    shutter_key: str = "shutter_green",
):
    """
    Build an authentic Swiss/Tyrolean Alpine chalet or timber barn seated cleanly on sloped terrain:
    - Deep stone masonry cellar plinth descending well below the lowest footprint corner.
    - Plaster or timber ground floor + warm honey-larch upper timber story.
    - Deep overhanging gabled roof with exposed ridge beam, purlins, fascia boards, and shingles.
    - Front porch / cantilevered wooden balcony with carved balustrade & flower boxes.
    - Stone chimney rising cleanly through the roof slope.
    - Recessed lit windows with mullions & painted alpine shutters, front door, and entry stairs.
    """
    yaw = math.radians(yaw_deg)
    ca, sa = math.cos(yaw), math.sin(yaw)

    def local_to_world_xy(lx: float, ly: float):
        return cx + lx * ca - ly * sa, cy + lx * sa + ly * ca

    # Sample terrain at 4 corners + center + front porch to ensure zero floating or buried doors
    hw, hd = width * 0.5, depth * 0.5
    sample_pts = [
        (-hw, -hd), (hw, -hd), (hw, hd), (-hw, hd),
        (0.0, 0.0), (hw + 1.5, 0.0),
    ]
    zs = [get_ground_height(*local_to_world_xy(lx, ly)) for lx, ly in sample_pts]
    z_min = min(zs)
    z_max = max(zs[:5])
    # Seat ground floor snugly into the hillside slope (low stone cellar visible downhill, porch flush!)
    z_front = zs[5]
    z_floor = max(z_front + 0.35, 0.55 * z_max + 0.45 * z_min + 0.20)
    # Stone plinth drops 2.4m below lowest ground corner so no corner can ever float
    plinth_bottom = z_min - 2.4 - z_floor  # local Z relative to chalet origin (cx, cy, z_floor)

    root = bpy.data.objects.new(name, None)
    root.location = (cx, cy, z_floor)
    root.rotation_euler = (0.0, 0.0, yaw)
    link_obj(root, COL_CHALETS, semantic="building")

    # Separate bmeshes by material for clean multi-material architectural look
    bms = {
        "stone": bmesh.new(),
        "wall_lower": bmesh.new(),
        "wood_upper": bmesh.new(),
        "wood_trim": bmesh.new(),
        "roof": bmesh.new(),
        "window": bmesh.new(),
        "shutter": bmesh.new(),
        "flower": bmesh.new(),
    }

    # --- 1. Stone Foundation Plinth ---
    plinth_h = abs(plinth_bottom) + 0.12
    add_box_bm(
        bms["stone"],
        Vector((0.0, 0.0, plinth_bottom + plinth_h * 0.5)),
        Vector((width + 0.24, depth + 0.24, plinth_h)),
    )

    # --- 2. Ground Story + Upper Story Walls ---
    h_ground = 2.65
    h_upper = 2.35 if stories >= 2.0 else 1.15
    wall_top = h_ground + h_upper

    if is_barn:
        add_box_bm(bms["wood_upper"], Vector((0.0, 0.0, wall_top * 0.5)), Vector((width, depth, wall_top)))
    else:
        add_box_bm(bms["wall_lower"], Vector((0.0, 0.0, h_ground * 0.5)), Vector((width, depth, h_ground)))
        add_box_bm(
            bms["wood_upper"],
            Vector((0.0, 0.0, h_ground + h_upper * 0.5)),
            Vector((width + 0.10, depth + 0.10, h_upper)),
        )
        # Decorative horizontal timber belt course between stories
        add_box_bm(bms["wood_trim"], Vector((0.0, 0.0, h_ground)), Vector((width + 0.22, depth + 0.22, 0.22)))

    # Corner timber quoins / log-ends
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            add_box_bm(
                bms["wood_trim"],
                Vector((sx * (hw + 0.04), sy * (hd + 0.04), wall_top * 0.5)),
                Vector((0.24, 0.24, wall_top + 0.08)),
            )

    # --- 3. Gable Triangles (Front +X and Back -X) & Overhanging Sloped Roof ---
    # Ridge runs along local X (front facade is +X, giving iconic broad Alpine chalet gable face!)
    roof_pitch_h = depth * 0.34  # Classic ~34 deg Alpine gable pitch
    ridge_z = wall_top + roof_pitch_h
    eave_overhang_x = 1.35 if not is_barn else 1.05  # Deep front/back chalet overhang
    eave_overhang_y = 1.10

    # Solid gable end walls (+X and -X)
    for sx in (-1.0, 1.0):
        gx = sx * hw
        thick = 0.22
        x_in = gx - sx * thick
        v0 = bms["wood_upper"].verts.new((gx, -hd - 0.04, wall_top))
        v1 = bms["wood_upper"].verts.new((gx, hd + 0.04, wall_top))
        v2 = bms["wood_upper"].verts.new((gx, 0.0, ridge_z))
        v3 = bms["wood_upper"].verts.new((x_in, -hd - 0.04, wall_top))
        v4 = bms["wood_upper"].verts.new((x_in, hd + 0.04, wall_top))
        v5 = bms["wood_upper"].verts.new((x_in, 0.0, ridge_z))
        if sx > 0:
            bms["wood_upper"].faces.new((v0, v1, v2))
            bms["wood_upper"].faces.new((v4, v3, v5))
        else:
            bms["wood_upper"].faces.new((v1, v0, v2))
            bms["wood_upper"].faces.new((v3, v4, v5))
        bms["wood_upper"].faces.new((v0, v3, v5, v2))
        bms["wood_upper"].faces.new((v1, v2, v5, v4))

    # Sloped Roof Panels (Left +Y and Right -Y slopes)
    half_span_y = hd + eave_overhang_y
    slope_drop = (half_span_y / hd) * roof_pitch_h
    eave_z = ridge_z - slope_drop
    slope_len = math.hypot(half_span_y, slope_drop)
    slope_angle = math.atan2(slope_drop, half_span_y)
    roof_len_x = width + 2.0 * eave_overhang_x

    for sy in (-1.0, 1.0):
        mid_y = sy * (half_span_y * 0.5)
        mid_z = (ridge_z + eave_z) * 0.5 + 0.14
        rot_x = Matrix.Rotation(-sy * slope_angle, 3, "X")
        # Shingled roof slab
        add_box_bm(bms["roof"], Vector((0.0, mid_y, mid_z)), Vector((roof_len_x, slope_len + 0.18, 0.22)), rot_x)
        # Under-eave timber soffit/fascia & purlins
        add_box_bm(bms["wood_trim"], Vector((0.0, mid_y, mid_z - 0.13)), Vector((roof_len_x - 0.08, slope_len, 0.08)), rot_x)
        # Exposed horizontal timber purlins sticking out past gable walls
        for frac in (0.28, 0.62, 0.92):
            py = sy * (half_span_y * frac)
            pz = ridge_z - slope_drop * frac - 0.14
            add_box_bm(bms["wood_trim"], Vector((0.0, py, pz)), Vector((roof_len_x + 0.18, 0.18, 0.22)))

    # Ridge beam & metal/wood ridge cap
    add_box_bm(bms["wood_trim"], Vector((0.0, 0.0, ridge_z - 0.10)), Vector((roof_len_x + 0.24, 0.24, 0.28)))
    add_box_bm(bms["roof"], Vector((0.0, 0.0, ridge_z + 0.24)), Vector((roof_len_x + 0.06, 0.36, 0.14)))

    # --- 4. Stone Chimney rising through roof ---
    chim_x = -width * 0.18
    chim_y = depth * 0.22
    chim_top = ridge_z + 1.05
    chim_base = wall_top - 0.4
    add_box_bm(
        bms["stone"],
        Vector((chim_x, chim_y, (chim_top + chim_base) * 0.5)),
        Vector((0.88, 0.88, chim_top - chim_base)),
    )
    # Chimney crown cap + flue rim
    add_box_bm(bms["stone"], Vector((chim_x, chim_y, chim_top + 0.07)), Vector((1.06, 1.06, 0.14)))
    add_box_bm(bms["roof"], Vector((chim_x, chim_y, chim_top + 0.24)), Vector((0.96, 0.96, 0.08)))

    # --- 5. Front Porch (+X), Entry Steps & Second-Floor Alpine Balcony ---
    porch_depth = 1.45 if not is_barn else 0.95
    porch_w = depth * 0.86
    px_mid = hw + porch_depth * 0.5

    # Ground porch deck & support piers extending down into terrain
    add_box_bm(bms["wood_trim"], Vector((px_mid, 0.0, -0.04)), Vector((porch_depth, porch_w, 0.14)))
    for sy in (-1.0, 0.0, 1.0):
        py_post = sy * (porch_w * 0.46)
        px_front = hw + porch_depth - 0.12
        # Support leg beneath porch deck
        add_box_bm(
            bms["stone"],
            Vector((px_front, py_post, plinth_bottom * 0.5)),
            Vector((0.28, 0.28, abs(plinth_bottom) + 0.05)),
        )
        # Porch vertical timber column up to upper floor/balcony
        if abs(sy) > 0.5 or not is_barn:
            col_h = h_ground if not is_barn else h_ground + 0.3
            add_box_bm(bms["wood_trim"], Vector((px_front, py_post, col_h * 0.5)), Vector((0.16, 0.16, col_h)))

    # Entry stairs stepping down from porch (+X) to actual ground height
    stair_wx, stair_wy = local_to_world_xy(hw + porch_depth + 0.55, 0.0)
    stair_ground_local = get_ground_height(stair_wx, stair_wy) - z_floor
    drop = max(0.25, -stair_ground_local)
    n_steps = max(2, min(7, int(drop / 0.20) + 1))
    for st in range(n_steps):
        frac = (st + 1) / n_steps
        sx_step = hw + porch_depth + 0.16 + st * 0.28
        sz_step = -frac * drop
        step_h = max(0.18, drop - (st * (drop / n_steps)) + 0.20)
        add_box_bm(
            bms["wood_trim"],
            Vector((sx_step, 0.0, sz_step + 0.08 - step_h * 0.5)),
            Vector((0.30, 1.35, step_h)),
        )

    # Upper-floor cantilevered Alpine balcony with carved railing & red geranium flower boxes
    if not is_barn and stories >= 2.0:
        bal_d = 1.28
        bal_w = depth + 0.55
        bx = hw + bal_d * 0.5
        bz = h_ground
        # Balcony floor & cantilevered joists
        add_box_bm(bms["wood_trim"], Vector((bx, 0.0, bz - 0.04)), Vector((bal_d, bal_w, 0.14)))
        for by_j in (-bal_w * 0.42, -bal_w * 0.15, bal_w * 0.15, bal_w * 0.42):
            add_box_bm(bms["wood_trim"], Vector((bx - 0.15, by_j, bz - 0.16)), Vector((bal_d + 0.3, 0.14, 0.16)))
        # Balcony handrail + slatted wooden parapet panels
        rail_h = 0.96
        bx_f = hw + bal_d - 0.06
        add_box_bm(bms["wood_trim"], Vector((bx_f, 0.0, bz + rail_h)), Vector((0.12, bal_w, 0.09)))
        add_box_bm(bms["wood_trim"], Vector((bx_f, 0.0, bz + 0.14)), Vector((0.10, bal_w, 0.08)))
        n_slats = int(bal_w / 0.24)
        for sl in range(n_slats + 1):
            sy_pos = -bal_w * 0.48 + (bal_w * 0.96) * (sl / max(1, n_slats))
            add_box_bm(bms["wood_upper"], Vector((bx_f, sy_pos, bz + rail_h * 0.52)), Vector((0.05, 0.15, rail_h - 0.12)))
        # Side balcony railings
        for side in (-1.0, 1.0):
            add_box_bm(bms["wood_trim"], Vector((bx, side * (bal_w * 0.48), bz + rail_h)), Vector((bal_d, 0.10, 0.09)))
            add_box_bm(bms["wood_upper"], Vector((bx, side * (bal_w * 0.48), bz + rail_h * 0.52)), Vector((bal_d - 0.1, 0.06, rail_h - 0.14)))
        # Iconic Alpine wooden flower boxes overflowing with red geraniums
        for fy in (-bal_w * 0.28, bal_w * 0.28):
            add_box_bm(bms["wood_trim"], Vector((bx_f + 0.12, fy, bz + rail_h - 0.10)), Vector((0.22, 1.25, 0.18)))
            add_box_bm(bms["flower"], Vector((bx_f + 0.15, fy, bz + rail_h + 0.06)), Vector((0.26, 1.18, 0.20)))

    # --- 6. Door & Windows with Recessed Glowing Panes + Alpine Shutters ---
    def add_window(pos: Vector, normal_axis: str, sign: float, w_win=0.92, h_win=1.08, shutters=True):
        if normal_axis == "X":
            # Frame, glowing glass, center mullion cross, sill
            add_box_bm(bms["wood_trim"], pos + Vector((sign * 0.04, 0, 0)), Vector((0.12, w_win + 0.14, h_win + 0.14)))
            add_box_bm(bms["window"], pos + Vector((sign * 0.07, 0, 0)), Vector((0.08, w_win - 0.06, h_win - 0.06)))
            add_box_bm(bms["wood_trim"], pos + Vector((sign * 0.10, 0, 0)), Vector((0.04, 0.06, h_win)))
            add_box_bm(bms["wood_trim"], pos + Vector((sign * 0.10, 0, 0)), Vector((0.04, w_win, 0.06)))
            add_box_bm(bms["wood_trim"], pos + Vector((sign * 0.12, 0, -h_win * 0.52)), Vector((0.18, w_win + 0.22, 0.08)))
            if shutters:
                for ss in (-1.0, 1.0):
                    add_box_bm(
                        bms["shutter"],
                        pos + Vector((sign * 0.07, ss * (w_win * 0.5 + 0.24), 0)),
                        Vector((0.06, 0.34, h_win)),
                    )
        else:
            add_box_bm(bms["wood_trim"], pos + Vector((0, sign * 0.04, 0)), Vector((w_win + 0.14, 0.12, h_win + 0.14)))
            add_box_bm(bms["window"], pos + Vector((0, sign * 0.07, 0)), Vector((w_win - 0.06, 0.08, h_win - 0.06)))
            add_box_bm(bms["wood_trim"], pos + Vector((0, sign * 0.10, 0)), Vector((0.06, 0.04, h_win)))
            add_box_bm(bms["wood_trim"], pos + Vector((0, sign * 0.10, 0)), Vector((w_win, 0.04, 0.06)))
            add_box_bm(bms["wood_trim"], pos + Vector((0, sign * 0.12, -h_win * 0.52)), Vector((w_win + 0.22, 0.18, 0.08)))
            if shutters:
                for ss in (-1.0, 1.0):
                    add_box_bm(
                        bms["shutter"],
                        pos + Vector((ss * (w_win * 0.5 + 0.24), sign * 0.07, 0)),
                        Vector((0.34, 0.06, h_win)),
                    )

    # Front door (+X facade)
    door_w = 1.95 if is_barn else 1.05
    door_h = 2.25 if is_barn else 2.08
    add_box_bm(bms["wood_trim"], Vector((hw + 0.04, 0.0, door_h * 0.5)), Vector((0.14, door_w + 0.16, door_h + 0.10)))
    add_box_bm(bms["shutter" if is_barn else "wood_upper"], Vector((hw + 0.07, 0.0, door_h * 0.5)), Vector((0.09, door_w, door_h)))

    # Front facade windows
    if not is_barn:
        for sy in (-1.0, 1.0):
            add_window(Vector((hw, sy * (depth * 0.30), 1.42)), "X", 1.0, 0.88, 1.02, True)
            if stories >= 2.0:
                add_window(Vector((hw + 0.05, sy * (depth * 0.25), h_ground + 1.25)), "X", 1.0, 0.90, 1.06, True)
        # Attic gable window
        add_window(Vector((hw, 0.0, wall_top + roof_pitch_h * 0.42)), "X", 1.0, 0.72, 0.78, False)
    else:
        # Barn hayloft door in gable
        add_box_bm(bms["wood_trim"], Vector((hw + 0.06, 0.0, wall_top + 0.35)), Vector((0.12, 1.25, 1.35)))
        add_window(Vector((hw + 0.05, 0.0, wall_top + 0.35)), "X", 1.0, 0.80, 0.85, False)

    # Side facade windows (+Y and -Y)
    for sy in (-1.0, 1.0):
        for wx in (-width * 0.26, width * 0.26):
            add_window(Vector((wx, sy * hd, 1.42)), "Y", sy, 0.90, 1.00, not is_barn)
            if stories >= 2.0 and not is_barn:
                add_window(Vector((wx, sy * (hd + 0.05), h_ground + 1.25)), "Y", sy, 0.86, 0.98, True)

    # Back facade windows (-X)
    for sy in (-1.0, 1.0):
        add_window(Vector((-hw, sy * (depth * 0.26), 1.42)), "X", -1.0, 0.86, 0.98, not is_barn)

    # Convert non-empty bmeshes into child objects of the chalet
    mat_map = {
        "stone": mats["stone"],
        "wall_lower": mats["plaster"],
        "wood_upper": mats["wood_dark"] if is_barn else mats["wood_honey"],
        "wood_trim": mats["wood_dark"],
        "roof": mats[roof_mat_key],
        "window": mats["window"],
        "shutter": mats[shutter_key],
        "flower": mats["flower_red"],
    }
    for part_key, bm in bms.items():
        if len(bm.verts) == 0:
            bm.free()
            continue
        mesh = bpy.data.meshes.new(f"{name}_{part_key}_Mesh")
        bm.to_mesh(mesh)
        bm.free()
        mesh.materials.append(mat_map[part_key])
        part_obj = bpy.data.objects.new(f"{name}_{part_key}", mesh)
        part_obj.parent = root
        link_obj(part_obj, COL_CHALETS, semantic="building")

    return root


def build_all_chalets(mats):
    """Place 8 varied Alpine chalets and barns framing both sides of the winding valley lane."""
    # Specs: (name, side_offset_from_road, y, yaw_deg, width, depth, stories, roof_key, is_barn, shutter_key)
    chalet_specs = [
        ("Chalet_01_SouthWest", -12.6, -2.5, -14.0, 6.8, 7.6, 2.0, "roof_cedar", False, "shutter_green"),
        ("Chalet_02_SouthEast_Barn", 12.2, -3.2, 164.0, 6.4, 8.2, 1.5, "roof_slate", True, "shutter_red"),
        ("Chalet_03_BridgeHeroWest", -12.8, 19.2, -16.0, 7.6, 8.6, 2.0, "roof_terracotta", False, "shutter_green"),
        ("Chalet_04_BridgeHeroEast", 12.4, 17.5, 166.0, 6.8, 7.8, 2.0, "roof_cedar", False, "shutter_red"),
        ("Chalet_05_MidHillWest", -14.0, 31.0, -20.0, 7.4, 8.2, 2.0, "roof_slate", False, "shutter_green"),
        ("Chalet_06_MidBarnEast", 12.2, 31.8, 160.0, 6.8, 8.8, 1.5, "roof_cedar", True, "shutter_red"),
        ("Chalet_07_UpperWest", -11.5, 45.5, -15.0, 7.6, 8.4, 2.0, "roof_terracotta", False, "shutter_green"),
        ("Chalet_08_UpperRidgeEast", 14.2, 50.0, 156.0, 7.2, 8.0, 2.0, "roof_slate", False, "shutter_green"),
    ]
    chalet_centers = []
    for name, dx_off, y, yaw_deg, w, d, st, rkey, is_barn, skey in chalet_specs:
        cx = road_x(y) + dx_off
        build_chalet(name, cx, y, yaw_deg, w, d, st, rkey, is_barn, mats, skey)
        chalet_centers.append((cx, y, max(w, d) * 0.72 + 2.5))
    return chalet_centers


# ==============================================================================
# 7. Procedural Conifer Forests & Towering Snow-Capped Alpine Peaks
# ==============================================================================

def create_conifer_mesh_variants(mats):
    """Build 3 detailed multi-whorl Alpine spruce/pine mesh prototypes (shared across forest instances)."""
    variants = []
    pine_mat_keys = ["pine_deep", "pine_sun", "pine_blue"]

    for v_idx in range(3):
        rng = random.Random(700 + v_idx * 37)
        bm_trunk = bmesh.new()
        bm_fol = bmesh.new()

        total_h = [10.5, 8.6, 12.2][v_idx]
        n_whorls = [7, 6, 8][v_idx]
        base_r = [2.45, 2.15, 2.65][v_idx]

        # Tapered trunk descending -0.8m below origin so it seats cleanly on steep hills
        n_sides = 8
        trunk_h = total_h * 0.86
        r_bot = 0.24
        r_top = 0.05
        bot_ring = [
            bm_trunk.verts.new((r_bot * math.cos(a), r_bot * math.sin(a), -0.85))
            for a in [math.tau * k / n_sides for k in range(n_sides)]
        ]
        top_ring = [
            bm_trunk.verts.new((r_top * math.cos(a), r_top * math.sin(a), trunk_h))
            for a in [math.tau * k / n_sides for k in range(n_sides)]
        ]
        for k in range(n_sides):
            kn = (k + 1) % n_sides
            f = bm_trunk.faces.new((bot_ring[k], bot_ring[kn], top_ring[kn], top_ring[k]))
            f.smooth = True

        # Multi-tiered star-lobed drooping spruce branch whorls
        n_lobes = 9 + (v_idx % 2) * 2
        n_ring = n_lobes * 2
        for w in range(n_whorls):
            frac = w / max(1, n_whorls - 1)
            z_base = total_h * (0.14 + 0.72 * frac)
            tier_h = total_h * (0.24 - 0.09 * frac)
            outer_r = base_r * ((1.0 - 0.82 * frac) ** 0.92)
            inner_r = outer_r * 0.56
            droop = 0.38 * (1.0 - 0.65 * frac)
            phase = rng.uniform(0.0, math.tau)

            # Build serrated skirt ring + apex vertex
            ring_verts = []
            for k in range(n_ring):
                ang = phase + math.tau * k / n_ring
                is_tip = (k % 2 == 0)
                rad = (outer_r if is_tip else inner_r) * rng.uniform(0.90, 1.10)
                z_pt = z_base - (droop if is_tip else droop * 0.35) + rng.uniform(-0.08, 0.08)
                ring_verts.append(bm_fol.verts.new((rad * math.cos(ang), rad * math.sin(ang), z_pt)))

            apex = bm_fol.verts.new((rng.uniform(-0.06, 0.06), rng.uniform(-0.06, 0.06), z_base + tier_h))
            center_bot = bm_fol.verts.new((0.0, 0.0, z_base + 0.06))
            for k in range(n_ring):
                kn = (k + 1) % n_ring
                f_top = bm_fol.faces.new((ring_verts[k], ring_verts[kn], apex))
                f_top.smooth = False
                f_bot = bm_fol.faces.new((ring_verts[kn], ring_verts[k], center_bot))
                f_bot.smooth = False

        # Merge trunk (mat slot 0) and foliage (mat slot 1) into one clean mesh
        mesh = bpy.data.meshes.new(f"Alpine_Conifer_Proto_{v_idx}")
        m_t = bpy.data.meshes.new(f"tmp_tr_{v_idx}")
        bm_trunk.to_mesh(m_t)
        bm_trunk.free()
        m_f = bpy.data.meshes.new(f"tmp_fo_{v_idx}")
        bm_fol.to_mesh(m_f)
        bm_fol.free()

        bm_comb = bmesh.new()
        bm_comb.from_mesh(m_t)
        for f in bm_comb.faces:
            f.material_index = 0
        n_tr_faces = len(bm_comb.faces)
        bm_comb.from_mesh(m_f)
        for idx_f, f in enumerate(bm_comb.faces):
            if idx_f >= n_tr_faces:
                f.material_index = 1

        bm_comb.to_mesh(mesh)
        bm_comb.free()
        bpy.data.meshes.remove(m_t)
        bpy.data.meshes.remove(m_f)

        mesh.materials.append(mats["bark"])
        mesh.materials.append(mats[pine_mat_keys[v_idx]])
        variants.append(mesh)

    return variants


def populate_conifer_forest(mats, chalet_centers):
    """Scatter ~190 Alpine spruce & pine trees clothing hillsides, stream banks, and upper ridges."""
    variants = create_conifer_mesh_variants(mats)
    rng = random.Random(2026)

    def is_clear(x: float, y: float) -> bool:
        # Keep winding village lane & camera corridor open
        if abs(x - road_x(y)) < 6.4 and -24.0 < y < 80.0:
            return False
        # Keep stream channel open
        if abs(y - stream_y(x)) < 3.8:
            return False
        # Keep bridge view window clean
        if -9.0 < x < 9.0 and -12.0 < y < 14.0:
            return False
        # Keep chalet footprints & porches clear
        for cx, cy, rad in chalet_centers:
            if math.hypot(x - cx, y - cy) < rad:
                return False
        return True

    placed = []
    # Curated hero framing trees (midground banks & chalet borders)
    hero_trees = [
        (-8.2, 6.2, 1.05),
        (9.2, 8.5, 0.95),
        (-15.5, 11.5, 1.18),
        (15.2, 10.2, 1.12),
        (-16.5, 21.5, 1.25),
        (16.8, 22.0, 1.15),
        (-14.5, 36.5, 1.22),
        (17.5, 37.5, 1.28),
        (-17.0, 4.5, 1.10),
        (16.0, 1.8, 1.08),
    ]
    for idx, (tx, ty, sc) in enumerate(hero_trees):
        if is_clear(tx, ty):
            placed.append((tx, ty, sc, idx % 3))

    # Procedural hillside & upper-valley forest clusters
    attempts = 0
    while len(placed) < 195 and attempts < 2200:
        attempts += 1
        # Bias density toward left/right slopes and upper valley backdrop
        zone = rng.random()
        if zone < 0.36:
            # Left hillside (-X)
            y = rng.uniform(-22.0, 92.0)
            x = road_x(y) - rng.uniform(13.5, 58.0)
        elif zone < 0.72:
            # Right hillside (+X)
            y = rng.uniform(-22.0, 92.0)
            x = road_x(y) + rng.uniform(13.5, 58.0)
        else:
            # Upper valley & framing ridge behind village
            y = rng.uniform(50.0, 108.0)
            x = rng.uniform(-68.0, 68.0)

        if not is_clear(x, y):
            continue
        # Avoid overlapping trunks
        if any(math.hypot(x - px, y - py) < 3.4 for px, py, _, _ in placed):
            continue

        sc = rng.uniform(0.75, 1.48)
        placed.append((x, y, sc, rng.randint(0, 2)))

    for idx, (x, y, sc, v_idx) in enumerate(placed):
        gz = get_ground_height(x, y)
        obj = bpy.data.objects.new(f"Alpine_Spruce_{idx:03d}", variants[v_idx])
        obj.location = (x, y, gz)
        obj.rotation_euler = (
            rng.uniform(-0.04, 0.04),
            rng.uniform(-0.04, 0.04),
            rng.uniform(0.0, math.tau),
        )
        obj.scale = (sc * rng.uniform(0.90, 1.10), sc * rng.uniform(0.90, 1.10), sc * rng.uniform(0.92, 1.15))
        link_obj(obj, COL_NATURE, semantic="tree")


def build_snow_peaks(mats):
    """
    Sculpt a dramatic, non-conical Bernese-Oberland Alpine massif panorama using ridged-multifractal
    displacement across a curved horizon mountain range with sharp arêtes, glacial cirques, and
    a sunlit central sky pass.
    """
    # Sculpt a continuous sweeping Alpine mountain range curving behind the valley (y ~ 135..290)
    nx, ny = 150, 56
    bm = bmesh.new()

    # Major Alpine horn massifs (cx, cy, sx, sy, height, skew_x)
    horns = [
        (-52.0, 218.0, 54.0, 46.0, 88.0, 0.25),   # West iconic Matterhorn-like ridge
        (-28.0, 232.0, 34.0, 36.0, 66.0, -0.15),  # Secondary sub-peak on West shoulder
        (60.0, 222.0, 56.0, 48.0, 85.0, -0.22),   # East grand Alpine massif
        (32.0, 238.0, 38.0, 38.0, 64.0, 0.18),    # East sub-summit
        (4.0, 268.0, 68.0, 48.0, 74.0, 0.05),     # Distant snow-clad saddle ridge in V-pass
        (-125.0, 188.0, 64.0, 56.0, 92.0, 0.20),  # Far West massif
        (134.0, 192.0, 66.0, 58.0, 90.0, -0.20),  # Far East massif
        (-192.0, 145.0, 68.0, 64.0, 80.0, 0.12),  # Flanking West wall
        (198.0, 148.0, 70.0, 64.0, 78.0, -0.12),  # Flanking East wall
    ]

    def ridged_noise(x: float, y: float) -> float:
        # Multi-octave ridged trig multifractal (zero external deps, crisp glacial arêtes!)
        n1 = 1.0 - abs(math.sin(0.036 * x + 0.022 * y + 0.5) * math.cos(0.028 * y - 0.019 * x))
        n2 = 1.0 - abs(math.sin(0.082 * x - 0.064 * y + 1.4))
        n3 = 1.0 - abs(math.cos(0.165 * x + 0.132 * y - 0.8))
        n4 = 0.5 + 0.5 * math.sin(0.31 * x - 0.27 * y + 2.1)
        return 0.52 * (n1 ** 2.2) + 0.27 * (n2 ** 2.0) + 0.14 * (n3 ** 1.8) + 0.07 * n4

    grid = []
    for j in range(ny):
        v = j / (ny - 1)
        row = []
        for i in range(nx):
            u = -1.0 + 2.0 * (i / (nx - 1))
            # Gently curved amphitheater wrapping around far valley horizon
            x = 245.0 * u
            y_front = 128.0 - 28.0 * (u * u)
            y_back = 295.0 - 35.0 * (u * u)
            y = y_front + (y_back - y_front) * v

            # Smooth envelope fading mountain skirts cleanly underground at front/back/side borders
            edge_fade = smoothstep(0.0, 0.22, v) * (1.0 - smoothstep(0.84, 1.0, v)) * (1.0 - smoothstep(0.88, 1.0, abs(u)))

            # Sum sharp Alpine horns (max-blend with smooth shoulder overlap)
            h_peaks = 0.0
            for hx, hy, sx, sy, hh, skew in horns:
                dx = (x - hx) + skew * (y - hy)
                dy = (y - hy)
                d2 = (dx / sx) ** 2 + (dy / sy) ** 2
                # Sharp exponential-ridge peak profile
                contrib = hh * math.exp(-1.15 * (d2 ** 0.72))
                h_peaks = max(h_peaks, contrib) + 0.18 * min(h_peaks, contrib)

            rn = ridged_noise(x, y)
            # Modulate mountain elevation with crisp glacial ridges & cirque carvings
            z_mtn = (h_peaks * (0.68 + 0.48 * rn) + 18.0 * rn * smoothstep(0.15, 0.55, v)) * edge_fade
            base_z = get_ground_height(x, y) - 5.5
            z_final = base_z + z_mtn
            row.append(bm.verts.new((x, y, z_final)))
        grid.append(row)

    for j in range(ny - 1):
        for i in range(nx - 1):
            f = bm.faces.new((grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i]))
            f.smooth = False  # Crisp faceted Alpine rock faces catch dramatic golden morning light!

    mesh = bpy.data.meshes.new("Alpine_Snow_Peaks_Massif_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    set_smooth_shading(mesh, False)
    mesh.materials.append(mats["mountain"])
    obj = bpy.data.objects.new("Alpine_Snow_Peaks_Massif", mesh)
    link_obj(obj, COL_NATURE, semantic="mountain")


# ==============================================================================
# 8. Rustic Split-Rail Fences, Signpost, Benches, Lanterns, Firewood & Shrubs
# ==============================================================================

def build_fences_and_props(mats, chalet_centers):
    # --- 1. Rustic Split-Rail Wooden Fences along the winding village lane ---
    bm_fence = bmesh.new()
    fence_runs = [
        (-16.0, 1.3, 3.35),   # South-left roadside fence
        (-16.0, 1.3, -3.35),  # South-right roadside fence
        (10.8, 36.0, 3.45),   # North-left pasture fence
        (10.8, 38.0, -3.55),  # North-right pasture fence
        (40.0, 62.0, 3.55),   # Upper-left lane fence
    ]
    for y0, y1, lat in fence_runs:
        n_posts = max(3, int((y1 - y0) / 2.6))
        pts = []
        for i in range(n_posts + 1):
            y = y0 + (y1 - y0) * (i / n_posts)
            cx = road_x(y)
            ln = road_left_normal_xy(y)
            px = cx + ln.x * lat
            py = y + ln.y * lat
            # Skip any post right in the stream
            if abs(py - stream_y(px)) < 3.4:
                pts.append(None)
                continue
            pz = get_ground_height(px, py)
            pts.append(Vector((px, py, pz)))
            # Fence post planted 0.35m below ground, rising 1.02m above
            add_box_bm(bm_fence, Vector((px, py, pz + 0.34)), Vector((0.12, 0.12, 1.38)))

        for i in range(len(pts) - 1):
            p0, p1 = pts[i], pts[i + 1]
            if p0 is None or p1 is None:
                continue
            for rz in (0.42, 0.84):
                a = p0 + Vector((0, 0, rz))
                b = p1 + Vector((0, 0, rz))
                mid = (a + b) * 0.5
                dv = b - a
                yaw = math.atan2(dv.y, dv.x)
                pitch = -math.atan2(dv.z, math.hypot(dv.x, dv.y))
                rmat = Matrix.Rotation(yaw, 3, "Z") @ Matrix.Rotation(pitch, 3, "Y")
                add_box_bm(bm_fence, mid, Vector((dv.length + 0.08, 0.06, 0.09)), rmat)

    m_fence = bpy.data.meshes.new("Alpine_SplitRail_Fences_Mesh")
    bm_fence.to_mesh(m_fence)
    bm_fence.free()
    m_fence.materials.append(mats["wood_fence"])
    o_fence = bpy.data.objects.new("Alpine_SplitRail_Fences", m_fence)
    link_obj(o_fence, COL_PROPS, semantic="fence")

    # --- 2. Alpine Wooden Village Signpost near north bridge exit ---
    sp_pt = get_road_point(10.6, 3.05)
    sp_gz = get_ground_height(sp_pt.x, sp_pt.y)
    bm_sp = bmesh.new()
    add_box_bm(bm_sp, Vector((sp_pt.x, sp_pt.y, sp_gz + 1.10)), Vector((0.14, 0.14, 2.55)))
    add_box_bm(
        bm_sp,
        Vector((sp_pt.x + 0.32, sp_pt.y + 0.08, sp_gz + 2.08)),
        Vector((0.88, 0.05, 0.22)),
        Matrix.Rotation(math.radians(14.0), 3, "Z"),
    )
    add_box_bm(
        bm_sp,
        Vector((sp_pt.x - 0.28, sp_pt.y + 0.16, sp_gz + 1.78)),
        Vector((0.82, 0.05, 0.22)),
        Matrix.Rotation(math.radians(-22.0), 3, "Z"),
    )
    m_sp = bpy.data.meshes.new("Village_Signpost_Mesh")
    bm_sp.to_mesh(m_sp)
    bm_sp.free()
    m_sp.materials.append(mats["wood_honey"])
    o_sp = bpy.data.objects.new("Village_Signpost", m_sp)
    link_obj(o_sp, COL_PROPS, semantic="signboard")

    # --- 3. Wooden Viewing Benches near stream & Chalet 3 ---
    bm_bench = bmesh.new()
    bench_locs = [
        (road_x(1.2) - 4.2, 1.2, 22.0),
        (road_x(12.8) + 4.4, 12.8, 165.0),
    ]
    for bx, by, byaw in bench_locs:
        bgz = get_ground_height(bx, by)
        rmat = Matrix.Rotation(math.radians(byaw), 3, "Z")
        base = Vector((bx, by, bgz))
        # Seat plank & backrest
        add_box_bm(bm_bench, base + rmat @ Vector((0.0, 0.0, 0.46)), Vector((0.46, 1.65, 0.07)), rmat)
        add_box_bm(
            bm_bench,
            base + rmat @ Vector((-0.20, 0.0, 0.80)),
            Vector((0.07, 1.65, 0.36)),
            rmat @ Matrix.Rotation(math.radians(-12.0), 3, "Y"),
        )
        for sy in (-0.65, 0.65):
            add_box_bm(bm_bench, base + rmat @ Vector((0.0, sy, 0.15)), Vector((0.42, 0.10, 0.66)), rmat)
    m_bench = bpy.data.meshes.new("Wooden_Benches_Mesh")
    bm_bench.to_mesh(m_bench)
    bm_bench.free()
    m_bench.materials.append(mats["wood_bridge"])
    o_bench = bpy.data.objects.new("Wooden_Benches", m_bench)
    link_obj(o_bench, COL_PROPS, semantic="bench")

    # --- 4. Rustic Alpine Timber Lantern Posts flanking bridge & village lane ---
    lantern_ys = [(10.4, 3.20), (10.4, -3.15), (21.5, 3.35), (32.0, -3.35)]
    for idx, (ly, llat) in enumerate(lantern_ys):
        lp = get_road_point(ly, llat)
        lgz = get_ground_height(lp.x, lp.y)
        lroot = bpy.data.objects.new(f"Alpine_Lantern_{idx:02d}", None)
        lroot.location = (lp.x, lp.y, lgz)
        link_obj(lroot, COL_PROPS, semantic="streetlight")

        bm_lp = bmesh.new()
        add_box_bm(bm_lp, Vector((0, 0, 1.32)), Vector((0.13, 0.13, 3.00)))
        add_box_bm(bm_lp, Vector((0.24, 0, 2.66)), Vector((0.64, 0.09, 0.09)))
        add_box_bm(bm_lp, Vector((0.44, 0, 2.55)), Vector((0.34, 0.34, 0.09)))
        m_lp = bpy.data.meshes.new(f"Lantern_Post_{idx}_Mesh")
        bm_lp.to_mesh(m_lp)
        bm_lp.free()
        m_lp.materials.append(mats["wood_dark"])
        o_lp = bpy.data.objects.new(f"Lantern_Post_{idx}", m_lp)
        o_lp.parent = lroot
        link_obj(o_lp, COL_PROPS, semantic="streetlight")

        bm_lg = bmesh.new()
        add_box_bm(bm_lg, Vector((0.44, 0, 2.36)), Vector((0.21, 0.21, 0.30)))
        m_lg = bpy.data.meshes.new(f"Lantern_Glow_{idx}_Mesh")
        bm_lg.to_mesh(m_lg)
        bm_lg.free()
        m_lg.materials.append(mats["lantern_glow"])
        o_lg = bpy.data.objects.new(f"Lantern_Glow_{idx}", m_lg)
        o_lg.parent = lroot
        link_obj(o_lg, COL_PROPS, semantic="streetlight")

    # --- 5. Stacked Firewood Piles & Timber Crates beside chalets ---
    bm_woodp = bmesh.new()
    pile_locs = [
        (road_x(16.5) - 5.2, 13.8, 12.0),
        (road_x(14.8) + 5.6, 17.5, -18.0),
        (road_x(-1.8) - 6.0, 1.5, 5.0),
    ]
    for fx, fy, fyaw in pile_locs:
        fgz = get_ground_height(fx, fy)
        rmat = Matrix.Rotation(math.radians(fyaw), 3, "Z")
        add_box_bm(bm_woodp, Vector((fx, fy, fgz + 0.42)), Vector((0.95, 2.15, 0.98)), rmat)
    m_wp = bpy.data.meshes.new("Firewood_Piles_Mesh")
    bm_woodp.to_mesh(m_wp)
    bm_woodp.free()
    m_wp.materials.append(mats["wood_bridge"])
    o_wp = bpy.data.objects.new("Firewood_Piles", m_wp)
    link_obj(o_wp, COL_PROPS, semantic="box")

    # --- 6. Meadow Shrubs & Colorful Alpine Wildflower Tufts ---
    rng = random.Random(909)
    bm_shrub = bmesh.new()
    bm_fl_y = bmesh.new()
    bm_fl_v = bmesh.new()
    for _ in range(85):
        y = rng.uniform(-10.0, 52.0)
        side = rng.choice([-1.0, 1.0])
        lat = side * rng.uniform(3.2, 14.5)
        cx = road_x(y)
        ln = road_left_normal_xy(y)
        px = cx + ln.x * lat
        py = y + ln.y * lat
        if abs(py - stream_y(px)) < 2.6:
            continue
        if any(math.hypot(px - ccx, py - ccy) < 5.6 for ccx, ccy, _ in chalet_centers):
            continue
        pz = get_ground_height(px, py)
        rad = rng.uniform(0.32, 0.72)
        ret = bmesh.ops.create_icosphere(bm_shrub, subdivisions=1, radius=rad)
        for v in ret["verts"]:
            v.co = Vector((px + v.co.x * 1.15, py + v.co.y * 1.15, pz + v.co.z * 0.65 + rad * 0.25))
        # Wildflower cluster nearby
        target_fl = bm_fl_y if rng.random() < 0.62 else bm_fl_v
        for _k in range(3):
            fx = px + rng.uniform(-0.8, 0.8)
            fy = py + rng.uniform(-0.8, 0.8)
            fz = get_ground_height(fx, fy)
            ret_f = bmesh.ops.create_icosphere(target_fl, subdivisions=1, radius=rng.uniform(0.09, 0.16))
            for v in ret_f["verts"]:
                v.co = Vector((fx + v.co.x, fy + v.co.y, fz + v.co.z * 0.6 + 0.14))

    for name, bm, mkey in [
        ("Alpine_Shrubs", bm_shrub, "shrub"),
        ("Alpine_Wildflowers_Gold", bm_fl_y, "flower_yellow"),
        ("Alpine_Wildflowers_Violet", bm_fl_v, "flower_violet"),
    ]:
        for f in bm.faces:
            f.smooth = True
        mesh = bpy.data.meshes.new(f"{name}_Mesh")
        bm.to_mesh(mesh)
        bm.free()
        set_smooth_shading(mesh, True)
        mesh.materials.append(mats[mkey])
        obj = bpy.data.objects.new(name, mesh)
        link_obj(obj, COL_NATURE, semantic="plant")


# ==============================================================================
# 9. Articulated Characters (Ego Hiker + 2 Roadside Villagers)
#    Local Convention: +X = Forward, +Y = Left, +Z = Up
# ==============================================================================

def make_mesh_part(name: str, bm: bmesh.types.BMesh, mat, parent, loc=(0, 0, 0), semantic="person", smooth=True):
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    set_smooth_shading(mesh, smooth)
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    obj.parent = parent
    obj.location = loc
    link_obj(obj, COL_ACTORS, semantic=semantic)
    return obj


def make_capsule_bm(radius_top: float, radius_bot: float, length: float, center_z: float):
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=12,
        radius1=radius_bot,
        radius2=radius_top,
        depth=length,
        matrix=Matrix.Translation((0.0, 0.0, center_z)),
    )
    return bm


def build_articulated_person(
    name: str,
    mats: dict,
    torso_mat_key: str,
    legs_mat_key: str,
    has_backpack: bool = False,
    has_hat: bool = True,
    hat_mat_key: str = "hat_straw",
    has_trek_pole: bool = False,
    has_basket: bool = False,
    scale_h: float = 1.0,
):
    """
    Create an expressive articulated pedestrian/hiker facing local +X, standing with boot soles at Z=0.
    Returns dict of rig pivots for smooth walking limb swing animation.
    """
    root = bpy.data.objects.new(name, None)
    root.scale = (scale_h, scale_h, scale_h)
    link_obj(root, COL_ACTORS, semantic="person")

    # Pelvis / Hips pivot (for subtle vertical bob and stride twist)
    hips = bpy.data.objects.new(f"{name}_Hips", None)
    hips.parent = root
    hips.location = (0.0, 0.0, 0.90)
    link_obj(hips, COL_ACTORS, semantic="person")

    # Pelvis geometry
    bm_pel = make_capsule_bm(0.155, 0.145, 0.18, 0.0)
    make_mesh_part(f"{name}_Pelvis", bm_pel, mats[legs_mat_key], hips)

    # Torso jacket / sweater
    bm_tor = bmesh.new()
    bmesh.ops.create_cone(
        bm_tor,
        cap_ends=True,
        segments=14,
        radius1=0.16,
        radius2=0.20,
        depth=0.52,
        matrix=Matrix.Translation((0.0, 0.0, 0.34)) @ Matrix.Diagonal((0.76, 1.08, 1.0, 1.0)),
    )
    make_mesh_part(f"{name}_Torso", bm_tor, mats[torso_mat_key], hips)

    # Head + neck + hair/hat
    bm_neck = make_capsule_bm(0.055, 0.062, 0.10, 0.62)
    make_mesh_part(f"{name}_Neck", bm_neck, mats["skin"], hips)

    bm_head = bmesh.new()
    bmesh.ops.create_uvsphere(
        bm_head,
        u_segments=14,
        v_segments=10,
        radius=0.115,
        matrix=Matrix.Translation((0.01, 0.0, 0.75)) @ Matrix.Diagonal((1.05, 0.94, 1.12, 1.0)),
    )
    # Subtle nose pointing +X so heading is crystal clear
    bmesh.ops.create_cone(
        bm_head,
        cap_ends=True,
        segments=6,
        radius1=0.024,
        radius2=0.008,
        depth=0.045,
        matrix=Matrix.Translation((0.12, 0.0, 0.74)) @ Matrix.Rotation(math.radians(90), 4, "Y"),
    )
    make_mesh_part(f"{name}_Head", bm_head, mats["skin"], hips)

    if has_hat:
        bm_hat = bmesh.new()
        if has_backpack:
            # Hiking cap/beanie with front visor pointing +X
            bmesh.ops.create_uvsphere(
                bm_hat,
                u_segments=12,
                v_segments=8,
                radius=0.122,
                matrix=Matrix.Translation((0.0, 0.0, 0.80)) @ Matrix.Diagonal((1.05, 0.98, 0.75, 1.0)),
            )
            add_box_bm(bm_hat, Vector((0.11, 0.0, 0.80)), Vector((0.11, 0.16, 0.025)))
            make_mesh_part(f"{name}_Cap", bm_hat, mats["hiker_pack"], hips)
        else:
            # Traditional Alpine felt/straw hat with brim
            bmesh.ops.create_cone(
                bm_hat,
                cap_ends=True,
                segments=16,
                radius1=0.22,
                radius2=0.20,
                depth=0.025,
                matrix=Matrix.Translation((0.0, 0.0, 0.82)),
            )
            bmesh.ops.create_cone(
                bm_hat,
                cap_ends=True,
                segments=14,
                radius1=0.125,
                radius2=0.105,
                depth=0.11,
                matrix=Matrix.Translation((0.0, 0.0, 0.88)),
            )
            make_mesh_part(f"{name}_Hat", bm_hat, mats[hat_mat_key], hips)
    else:
        bm_hair = bmesh.new()
        bmesh.ops.create_uvsphere(
            bm_hair,
            u_segments=12,
            v_segments=8,
            radius=0.122,
            matrix=Matrix.Translation((-0.015, 0.0, 0.78)) @ Matrix.Diagonal((1.04, 1.0, 0.95, 1.0)),
        )
        make_mesh_part(f"{name}_Hair", bm_hair, mats["hair_brown"], hips)

    # Hiking Backpack + Rolled Sleeping Pad on back (-X side)
    if has_backpack:
        bm_pk = bmesh.new()
        add_box_bm(bm_pk, Vector((-0.20, 0.0, 0.36)), Vector((0.20, 0.32, 0.46)))
        add_box_bm(bm_pk, Vector((-0.26, 0.0, 0.28)), Vector((0.10, 0.24, 0.24)))
        # Shoulder straps
        for sy in (-0.11, 0.11):
            add_box_bm(bm_pk, Vector((0.0, sy, 0.39)), Vector((0.26, 0.055, 0.36)))
        make_mesh_part(f"{name}_Backpack", bm_pk, mats["hiker_pack"], hips, smooth=False)

        bm_rl = bmesh.new()
        bmesh.ops.create_cone(
            bm_rl,
            cap_ends=True,
            segments=12,
            radius1=0.068,
            radius2=0.068,
            depth=0.38,
            matrix=Matrix.Translation((-0.22, 0.0, 0.61)) @ Matrix.Rotation(math.radians(90), 4, "X"),
        )
        make_mesh_part(f"{name}_Bedroll", bm_rl, mats["hiker_roll"], hips)

    # Articulated Legs (Hip -> Thigh -> Knee -> Shin + Boot)
    # Total leg length = 0.90m (0.44m thigh + 0.40m shin + 0.06m boot sole -> touches Z=0!)
    leg_pivots = {}
    for side_name, sy in [("L", 0.105), ("R", -0.105)]:
        hip_p = bpy.data.objects.new(f"{name}_Hip_{side_name}", None)
        hip_p.parent = hips
        hip_p.location = (0.0, sy, -0.02)
        link_obj(hip_p, COL_ACTORS, semantic="person")

        bm_th = make_capsule_bm(0.078, 0.064, 0.44, -0.22)
        make_mesh_part(f"{name}_Thigh_{side_name}", bm_th, mats[legs_mat_key], hip_p)

        knee_p = bpy.data.objects.new(f"{name}_Knee_{side_name}", None)
        knee_p.parent = hip_p
        knee_p.location = (0.0, 0.0, -0.43)
        link_obj(knee_p, COL_ACTORS, semantic="person")

        bm_sh = make_capsule_bm(0.060, 0.048, 0.39, -0.195)
        make_mesh_part(f"{name}_Shin_{side_name}", bm_sh, mats[legs_mat_key], knee_p)

        # Sturdy Alpine boot pointing forward (+X)
        bm_bt = bmesh.new()
        add_box_bm(bm_bt, Vector((0.045, 0.0, -0.415)), Vector((0.23, 0.105, 0.09)))
        make_mesh_part(f"{name}_Boot_{side_name}", bm_bt, mats["boots"], knee_p, smooth=False)

        leg_pivots[side_name] = (hip_p, knee_p)

    # Articulated Arms (Shoulder -> Upper Arm -> Elbow -> Forearm + Hand)
    arm_pivots = {}
    for side_name, sy in [("L", 0.24), ("R", -0.24)]:
        sh_p = bpy.data.objects.new(f"{name}_Shoulder_{side_name}", None)
        sh_p.parent = hips
        sh_p.location = (0.0, sy, 0.52)
        link_obj(sh_p, COL_ACTORS, semantic="person")

        bm_ua = make_capsule_bm(0.056, 0.048, 0.30, -0.15)
        make_mesh_part(f"{name}_UpperArm_{side_name}", bm_ua, mats[torso_mat_key], sh_p)

        el_p = bpy.data.objects.new(f"{name}_Elbow_{side_name}", None)
        el_p.parent = sh_p
        el_p.location = (0.0, 0.0, -0.29)
        link_obj(el_p, COL_ACTORS, semantic="person")

        bm_fa = make_capsule_bm(0.045, 0.036, 0.27, -0.135)
        make_mesh_part(f"{name}_ForeArm_{side_name}", bm_fa, mats[torso_mat_key], el_p)

        bm_hd = bmesh.new()
        bmesh.ops.create_uvsphere(bm_hd, u_segments=8, v_segments=6, radius=0.042, matrix=Matrix.Translation((0, 0, -0.29)))
        make_mesh_part(f"{name}_Hand_{side_name}", bm_hd, mats["skin"], el_p)

        # Optional trekking pole in right hand for hiker
        if has_trek_pole and side_name == "R":
            bm_pl = bmesh.new()
            bmesh.ops.create_cone(
                bm_pl,
                cap_ends=True,
                segments=8,
                radius1=0.010,
                radius2=0.014,
                depth=1.18,
                matrix=Matrix.Translation((0.18, 0.0, -0.62)) @ Matrix.Rotation(math.radians(-18), 4, "Y"),
            )
            make_mesh_part(f"{name}_TrekPole", bm_pl, mats["wood_bridge"], el_p)

        # Optional woven basket in left hand for villager
        if has_basket and side_name == "L":
            bm_bk = bmesh.new()
            bmesh.ops.create_cone(
                bm_bk,
                cap_ends=True,
                segments=12,
                radius1=0.11,
                radius2=0.15,
                depth=0.22,
                matrix=Matrix.Translation((0.0, 0.03, -0.44)),
            )
            make_mesh_part(f"{name}_Basket", bm_bk, mats["hat_straw"], el_p)

        arm_pivots[side_name] = (sh_p, el_p)

    return {
        "root": root,
        "hips": hips,
        "L_hip": leg_pivots["L"][0],
        "L_knee": leg_pivots["L"][1],
        "R_hip": leg_pivots["R"][0],
        "R_knee": leg_pivots["R"][1],
        "L_sh": arm_pivots["L"][0],
        "L_el": arm_pivots["L"][1],
        "R_sh": arm_pivots["R"][0],
        "R_el": arm_pivots["R"][1],
    }


def animate_person_along_lane(
    rig: dict,
    y_start: float,
    y_end: float,
    lateral_offset: float,
    stride_cycles: float,
    phase_offset: float = 0.0,
):
    """Keyframe root position, exact forward yaw (atan2(dy, dx)), bob, and natural limb swing across frames 1..120."""
    frames = list(range(1, 121, 3))
    if frames[-1] != 120:
        frames.append(120)

    root = rig["root"]
    hips = rig["hips"]

    for f in frames:
        t = (f - 1) / 119.0
        y = y_start + (y_end - y_start) * t
        pt = get_road_point(y, lateral_offset)

        # Forward tangent computed directly from trajectory step
        dt_eps = 0.004
        y_a = y_start + (y_end - y_start) * max(0.0, t - dt_eps)
        y_b = y_start + (y_end - y_start) * min(1.0, t + dt_eps)
        pa = get_road_point(y_a, lateral_offset)
        pb = get_road_point(y_b, lateral_offset)
        dv = pb - pa
        yaw = math.atan2(dv.y, dv.x)

        root.location = pt
        root.rotation_euler = (0.0, 0.0, yaw)
        root.keyframe_insert("location", frame=f)
        root.keyframe_insert("rotation_euler", frame=f)

        # Natural walking gait kinematics (local +X forward => -rot_y swings limb forward!)
        ph = math.tau * stride_cycles * t + phase_offset
        swing = math.sin(ph)
        # Double-frequency vertical hip bounce + gentle hip twist
        bob = 0.032 * abs(math.sin(ph))
        hips.location = (0.0, 0.0, 0.90 + bob)
        hips.rotation_euler = (0.03 * swing, 0.04, 0.06 * swing)
        hips.keyframe_insert("location", frame=f)
        hips.keyframe_insert("rotation_euler", frame=f)

        # Legs: opposite phase left/right; knee bends only backward (+rot_y > 0) during swing recovery
        l_hip_rot = -0.44 * swing
        r_hip_rot = 0.44 * swing
        l_knee_rot = max(0.0, 0.56 * math.cos(ph - 0.35))
        r_knee_rot = max(0.0, -0.56 * math.cos(ph - 0.35))

        rig["L_hip"].rotation_euler = (0.0, l_hip_rot, 0.0)
        rig["R_hip"].rotation_euler = (0.0, r_hip_rot, 0.0)
        rig["L_knee"].rotation_euler = (0.0, l_knee_rot, 0.0)
        rig["R_knee"].rotation_euler = (0.0, r_knee_rot, 0.0)

        # Arms swing opposite to legs; elbows maintain natural slight forward bend (-rot_y < 0)
        l_sh_rot = 0.36 * swing
        r_sh_rot = -0.36 * swing
        l_el_rot = -0.24 - 0.16 * max(0.0, -swing)
        r_el_rot = -0.24 - 0.16 * max(0.0, swing)

        rig["L_sh"].rotation_euler = (0.0, l_sh_rot, 0.0)
        rig["R_sh"].rotation_euler = (0.0, r_sh_rot, 0.0)
        rig["L_el"].rotation_euler = (0.0, l_el_rot, 0.0)
        rig["R_el"].rotation_euler = (0.0, r_el_rot, 0.0)

        for k in ("L_hip", "R_hip", "L_knee", "R_knee", "L_sh", "R_sh", "L_el", "R_el"):
            rig[k].keyframe_insert("rotation_euler", frame=f)

    for obj in rig.values():
        set_action_interpolation(obj, "LINEAR")


# ==============================================================================
# 10. Dynamic Agent: Alpine Utility Pickup Truck with Rotating Wheels
#     Local Convention: +X = Forward, +Y = Left, +Z = Up
# ==============================================================================

def build_and_animate_pickup_truck(mats):
    """
    Build a detailed Alpine utility pickup truck with cab, windshield, cargo bed loaded with timber logs,
    bumpers, headlights/taillights, and 4 articulated rotating wheels.
    Drives smoothly uphill along the winding lane ahead of the bridge (y: 14.5 -> 29.5, ~3.1 m/s).
    """
    wheel_r = 0.38
    wheel_w = 0.25
    wheelbase_half = 1.48  # Front axle +1.48m, Rear axle -1.48m
    track_half = 0.84      # Left +0.84m, Right -0.84m

    root = bpy.data.objects.new("Alpine_Pickup_Truck_Root", None)
    link_obj(root, COL_ACTORS, semantic="truck")

    # --- Truck Body (Chassis, Hood, Cab, Cargo Bed walls) ---
    bm_body = bmesh.new()
    # Lower body tub (from -2.28 rear to +2.24 front, z: 0.42..1.08)
    add_box_bm(bm_body, Vector((0.0, 0.0, 0.76)), Vector((4.48, 1.84, 0.64)))
    # Slightly raised front hood (+X)
    add_box_bm(bm_body, Vector((1.42, 0.0, 1.10)), Vector((1.56, 1.76, 0.22)))
    # Cab upper frame (center-front, x: -0.35 .. +0.85, z: 1.08 .. 1.86)
    add_box_bm(bm_body, Vector((0.20, 0.0, 1.48)), Vector((1.35, 1.72, 0.74)))
    # Roof cap
    add_box_bm(bm_body, Vector((0.16, 0.0, 1.87)), Vector((1.30, 1.66, 0.08)))
    # Rear cargo bed side walls & tailgate (x: -2.24 .. -0.52)
    for sy in (-1.0, 1.0):
        add_box_bm(bm_body, Vector((-1.36, sy * 0.84, 1.15)), Vector((1.76, 0.12, 0.34)))
    add_box_bm(bm_body, Vector((-2.20, 0.0, 1.15)), Vector((0.10, 1.74, 0.34)))
    make_mesh_part("Truck_Body", bm_body, mats["truck_body"], root, semantic="truck", smooth=False)

    # --- Cab Windows (Windshield, Side Windows, Rear Window) ---
    bm_gl = bmesh.new()
    # Sloped windshield (+X)
    add_box_bm(
        bm_gl,
        Vector((0.86, 0.0, 1.48)),
        Vector((0.08, 1.54, 0.56)),
        Matrix.Rotation(math.radians(-20.0), 3, "Y"),
    )
    # Rear cab window (-X)
    add_box_bm(bm_gl, Vector((-0.47, 0.0, 1.50)), Vector((0.06, 1.44, 0.44)))
    # Side cab windows
    for sy in (-1.0, 1.0):
        add_box_bm(bm_gl, Vector((0.22, sy * 0.87, 1.48)), Vector((1.04, 0.05, 0.46)))
    make_mesh_part("Truck_Glass", bm_gl, mats["truck_glass"], root, semantic="truck", smooth=False)

    # --- Chrome Bumpers, Grille, Wheel Arches & Cargo Logs ---
    bm_bmp = bmesh.new()
    add_box_bm(bm_bmp, Vector((2.30, 0.0, 0.50)), Vector((0.18, 1.92, 0.20)))
    add_box_bm(bm_bmp, Vector((-2.30, 0.0, 0.50)), Vector((0.18, 1.92, 0.20)))
    add_box_bm(bm_bmp, Vector((2.26, 0.0, 0.88)), Vector((0.08, 1.24, 0.32)))  # Grille
    # Side mirrors
    for sy in (-1.0, 1.0):
        add_box_bm(bm_bmp, Vector((0.68, sy * 1.00, 1.32)), Vector((0.10, 0.16, 0.16)))
    make_mesh_part("Truck_Bumpers", bm_bmp, mats["truck_bumper"], root, semantic="truck", smooth=False)

    # Headlights & Taillights
    bm_hl = bmesh.new()
    for sy in (-0.68, 0.68):
        add_box_bm(bm_hl, Vector((2.26, sy, 0.88)), Vector((0.08, 0.26, 0.18)))
    make_mesh_part("Truck_Headlights", bm_hl, mats["truck_headlight"], root, semantic="truck", smooth=False)

    bm_tl = bmesh.new()
    for sy in (-0.74, 0.74):
        add_box_bm(bm_tl, Vector((-2.25, sy, 0.88)), Vector((0.08, 0.22, 0.24)))
    make_mesh_part("Truck_Taillights", bm_tl, mats["truck_taillight"], root, semantic="truck", smooth=False)

    # Stacked Alpine firewood logs inside cargo bed!
    bm_cargo = bmesh.new()
    for ly, lz in [(-0.42, 1.18), (0.0, 1.18), (0.42, 1.18), (-0.22, 1.40), (0.22, 1.40)]:
        bmesh.ops.create_cone(
            bm_cargo,
            cap_ends=True,
            segments=10,
            radius1=0.14,
            radius2=0.13,
            depth=1.62,
            matrix=Matrix.Translation((-1.36, ly, lz)) @ Matrix.Rotation(math.radians(90), 4, "Y"),
        )
    make_mesh_part("Truck_CargoLogs", bm_cargo, mats["wood_bridge"], root, semantic="truck", smooth=True)

    # --- 4 Articulated Rotating Wheels (Axle along local Y) ---
    wheel_pivots = []
    wheel_coords = [
        ("FL", wheelbase_half, track_half),
        ("FR", wheelbase_half, -track_half),
        ("RL", -wheelbase_half, track_half),
        ("RR", -wheelbase_half, -track_half),
    ]
    for wname, wx, wy in wheel_coords:
        wp = bpy.data.objects.new(f"Truck_Wheel_{wname}", None)
        wp.parent = root
        wp.location = (wx, wy, wheel_r)
        link_obj(wp, COL_ACTORS, semantic="truck")

        # Rubber tire cylinder aligned along Y
        bm_t = bmesh.new()
        bmesh.ops.create_cone(
            bm_t,
            cap_ends=True,
            segments=20,
            radius1=wheel_r,
            radius2=wheel_r,
            depth=wheel_w,
            matrix=Matrix.Rotation(math.radians(90), 4, "X"),
        )
        make_mesh_part(f"Truck_Tire_{wname}", bm_t, mats["truck_tire"], wp, semantic="truck", smooth=True)

        # Rim + visible cross spokes so wheel rotation reads sharply!
        bm_rm = bmesh.new()
        bmesh.ops.create_cone(
            bm_rm,
            cap_ends=True,
            segments=16,
            radius1=wheel_r * 0.58,
            radius2=wheel_r * 0.58,
            depth=wheel_w + 0.025,
            matrix=Matrix.Rotation(math.radians(90), 4, "X"),
        )
        side_s = 1.0 if wy > 0 else -1.0
        for sp_ang in (0.0, 60.0, 120.0):
            add_box_bm(
                bm_rm,
                Vector((0.0, side_s * (wheel_w * 0.5 + 0.015), 0.0)),
                Vector((wheel_r * 1.12, 0.03, 0.075)),
                Matrix.Rotation(math.radians(sp_ang), 3, "Y"),
            )
        make_mesh_part(f"Truck_Rim_{wname}", bm_rm, mats["truck_rim"], wp, semantic="truck", smooth=False)
        wheel_pivots.append(wp)

    # --- Animate Truck Smoothly Along Winding Uphill Lane (y: 14.5 -> 29.5) ---
    y_start = 14.5
    y_end = 29.5
    lat_truck = -0.32  # Right-of-center lane, cleanly separated from left & right roadside villagers
    frames = list(range(1, 121, 3))
    if frames[-1] != 120:
        frames.append(120)

    cum_dist = 0.0
    prev_pos = None

    for f in frames:
        t = (f - 1) / 119.0
        y = y_start + (y_end - y_start) * t
        pos = get_road_point(y, lat_truck)
        if prev_pos is not None:
            cum_dist += (pos - prev_pos).length
        prev_pos = pos.copy()

        # Sample front and rear axles on road to compute exact heading yaw AND uphill pitch!
        p_rear = get_road_point(y - wheelbase_half, lat_truck)
        p_front = get_road_point(y + wheelbase_half, lat_truck)
        dv = p_front - p_rear
        yaw = math.atan2(dv.y, dv.x)
        horiz = math.hypot(dv.x, dv.y)
        # +X forward => negative pitch around Y tilts nose (+X) UP!
        pitch = -math.atan2(dv.z, max(0.01, horiz))

        # Place root cleanly at midpoint of front & rear road contact
        z_mid = 0.5 * (p_front.z + p_rear.z)
        root.location = (pos.x, pos.y, z_mid)
        root.rotation_euler = Euler((0.0, pitch, yaw), "XYZ")
        root.keyframe_insert("location", frame=f)
        root.keyframe_insert("rotation_euler", frame=f)

        # Forward wheel rolling: +rot_y rolls top of wheel (+Z) toward forward (+X)!
        spin_angle = cum_dist / wheel_r
        for wp in wheel_pivots:
            wp.rotation_euler = (0.0, spin_angle, 0.0)
            wp.keyframe_insert("rotation_euler", frame=f)

    set_action_interpolation(root, "LINEAR")
    for wp in wheel_pivots:
        set_action_interpolation(wp, "LINEAR")

    return root


# ==============================================================================
# 11. Ego Hiker + Third-Person Chase Camera
# ==============================================================================

def build_ego_and_camera(mats):
    # --- Ego Hiker walking uphill (~2.08 m/s) across the arched timber bridge ---
    hiker_y0 = 0.4
    hiker_y1 = 10.6
    hiker_lat = -0.45

    hiker_rig = build_articulated_person(
        "Ego_Hiker",
        mats,
        torso_mat_key="hiker_jacket",
        legs_mat_key="hiker_pants",
        has_backpack=True,
        has_hat=True,
        has_trek_pole=True,
        scale_h=1.0,
    )
    animate_person_along_lane(
        hiker_rig,
        y_start=hiker_y0,
        y_end=hiker_y1,
        lateral_offset=hiker_lat,
        stride_cycles=4.6,
        phase_offset=0.75,
    )

    # --- Third-Person Chase Camera behind and slightly above the Ego Hiker ---
    cam_data = bpy.data.cameras.new("Ego_Chase_Camera")
    cam_data.lens = 24.0
    cam_data.clip_start = 0.1
    cam_data.clip_end = 1000.0
    cam_obj = bpy.data.objects.new("Ego_Chase_Camera", cam_data)
    link_obj(cam_obj, COL_LIGHTS)
    scene.camera = cam_obj

    frames = list(range(1, 121, 3))
    if frames[-1] != 120:
        frames.append(120)

    for f in frames:
        t = (f - 1) / 119.0
        hy = hiker_y0 + (hiker_y1 - hiker_y0) * t
        h_pos = get_road_point(hy, hiker_lat)

        # Place camera 5.85m behind hiker along the lane, slightly left (+0.52m) & elevated cleanly
        cam_y = hy - 5.85
        cam_ground_pt = get_road_point(cam_y, hiker_lat + 0.52)
        cam_z = max(cam_ground_pt.z + 1.85, h_pos.z + 1.55)
        cam_loc = Vector((cam_ground_pt.x, cam_ground_pt.y, cam_z))

        # Look smoothly uphill across the hiker, bridge, village chalets, pickup truck, peaks & sky
        look_y = hy + 14.0
        look_pt = get_road_point(look_y, 0.0)
        look_target = Vector((look_pt.x, look_pt.y, look_pt.z + 2.18))

        direction = look_target - cam_loc
        rot_quat = direction.to_track_quat("-Z", "Y")
        cam_obj.location = cam_loc
        cam_obj.rotation_mode = "QUATERNION"
        cam_obj.rotation_quaternion = rot_quat
        cam_obj.keyframe_insert("location", frame=f)
        cam_obj.keyframe_insert("rotation_quaternion", frame=f)

    set_action_interpolation(cam_obj, "LINEAR")
    return hiker_rig, cam_obj


def build_roadside_villagers(mats):
    # Villager 1: Walking downhill along left grassy roadside (y: 17.8 -> 10.6, ~1.45 m/s)
    vil1_rig = build_articulated_person(
        "Villager_01_Stroller",
        mats,
        torso_mat_key="vil1_vest",
        legs_mat_key="vil1_skirt",
        has_backpack=False,
        has_hat=True,
        hat_mat_key="hat_straw",
        has_basket=True,
        scale_h=0.95,
    )
    animate_person_along_lane(
        vil1_rig,
        y_start=17.8,
        y_end=10.6,
        lateral_offset=1.95,
        stride_cycles=4.0,
        phase_offset=1.2,
    )

    # Villager 2: Walking uphill along right roadside garden edge (y: 12.2 -> 19.6, ~1.50 m/s)
    vil2_rig = build_articulated_person(
        "Villager_02_Farmer",
        mats,
        torso_mat_key="vil2_sweater",
        legs_mat_key="vil2_pants",
        has_backpack=False,
        has_hat=True,
        hat_mat_key="boots",
        scale_h=1.02,
    )
    animate_person_along_lane(
        vil2_rig,
        y_start=12.2,
        y_end=19.6,
        lateral_offset=-2.35,
        stride_cycles=4.1,
        phase_offset=2.7,
    )
    return vil1_rig, vil2_rig


# ==============================================================================
# 12. Master Assembly & Save .blend
# ==============================================================================

def main():
    mats = build_materials()
    setup_world_and_lighting()

    # Environment & Architecture
    build_terrain(mats)
    build_dirt_road(mats)
    build_stream_and_boulders(mats)
    build_timber_bridge(mats)
    chalet_centers = build_all_chalets(mats)
    populate_conifer_forest(mats, chalet_centers)
    build_snow_peaks(mats)
    build_fences_and_props(mats, chalet_centers)

    # Ego Hiker, Chase Camera & Dynamic Agents (1 pickup truck + 2 villagers)
    build_ego_and_camera(mats)
    build_and_animate_pickup_truck(mats)
    build_roadside_villagers(mats)

    # Set initial timeline frame
    scene.frame_set(1)

    out_path = parse_output_path()
    bpy.ops.wm.save_as_mainfile(filepath=out_path)
    print(f"[R3_alpine_village] Successfully built and saved: {out_path}")


if __name__ == "__main__":
    main()
