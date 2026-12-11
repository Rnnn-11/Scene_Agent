---
name: xm-world-blender-contract
description: Thin delivery contract for XM-World pure-procedural Blender 4.5 LTS scenes (build_scene.py -> scene.blend, animated Ego camera & 2-8 dynamic agents, and ADE20K semantic custom properties). Read this first before authoring any Blender scene.
---

# XM-World Scene Contract (Pure Procedural Blender 4.5 LTS / `bpy`)

You are authoring a pure-procedural 3D world in **Blender 4.5 LTS Python (`bpy`)** whose rendered multi-condition streams (`Shaded RGB`, `Clay Greybox`, `Depth`, `Normal`, `ADE20K Semantic Map`, `Camera Poses`) condition a downstream Diffusion Transformer (DiT) video renderer.

## 1. Freedom of Modeling (Pure Procedural `bpy` — Zero External Assets!)
- **100% Pure Procedural Blender Python**: Write a self-contained `build_scene.py` using native `bpy`, `bmesh`, `mathutils`, curves, modifiers (`BEVEL`, `SUBSURF`, `SOLIDIFY`, `ARRAY`, `MIRROR`, `DISPLACE`, etc.), and procedural `ShaderNode` materials. Do NOT import external `.blend`/`.glb`/`.obj`/image textures or make network requests.
- **Clean Structural Geometry & Articulation**: Build expressive architectural silhouettes, terrain heightfields, vegetation, vehicles, and articulated characters at real-world metric scale (`1 unit = 1 meter`, **`+Z` up** in Blender!).
- **Focused Rigid Dynamics Scope**:
  - **1 Main Ego Trajectory & Camera (`scene.camera`)**: Smoothly keyframed across the entire 5-second timeline (`frame 1..120` at `24 fps`) following a curated, collision-free showcase path (`1.5–2.5 m/s` walking, `7–15 m/s` driving). For `third_person` scenes, also build and animate the Ego character/vehicle moving ahead of the chase camera.
  - **2–8 Rigid / Hierarchical Dynamic Agents**: Articulated pedestrians (with swinging limb pivots), vehicles (with rotating wheel pivots), boats, or drones animated smoothly via keyframes across `frame 1..120` with accurate forward heading alignment (never crab-walking or teleporting).
  - **Out of Scope**: Do NOT add HUD overlays, text/debug markers in the viewport, fluid/cloth/smoke bakes, or physics simulations that require external cache files.

---

## 2. Delivery Contract (3 Hard Boundaries Only)

### Boundary A: Self-Contained `build_scene.py` Saving `scene.blend`
Your script will be executed headlessly as:
```bash
blender --background --python build_scene.py -- --output scene.blend
```
Follow this clean boilerplate at the top and bottom of `build_scene.py`:

```python
import argparse
import math
import sys
import bpy
import bmesh
from mathutils import Vector, Euler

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

# 1. Reset to an empty scene
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "BLENDER_EEVEE_NEXT"
scene.render.fps = 24
scene.frame_start = 1
scene.frame_end = 120

# ... build terrain, architecture, lighting, world sky, Ego, camera, dynamic agents ...

# Save final .blend file
out_path = parse_output_path()
bpy.ops.wm.save_as_mainfile(filepath=out_path)
```

### Boundary B: Animated Camera, Timeline & Lighting (Blender 4.5 Compatibility)
- **Timeline**: `fps = 24`, `frame_start = 1`, `frame_end = 120` (`5.0` seconds). Use `LINEAR` or smooth `BEZIER` interpolation on keyframes so motion is continuous from frame 1 to frame 120 (including non-zero camera travel!).
- **Active Camera**: Assign `scene.camera = cam_obj`, set sensible optics (`cam_obj.data.lens = 28..35`, `clip_start = 0.1`, `clip_end = 1000.0`). Ensure the camera is NEVER inside the Ego avatar's head, vehicle roof, terrain, or solid wall.
- **Lighting & World**: Always configure a valid World shader (`ShaderNodeTexSky` / gradient sky / dusk sky) and directional `SUN` light (plus area/point accent lights for dusk/night or interior scenes) so `BLENDER_EEVEE_NEXT` produces crisp shaded RGB with shadows.
- **Blender 4.5 API Notes**:
  - Use `scene.render.engine = 'BLENDER_EEVEE_NEXT'` (NOT legacy `'BLENDER_EEVEE'`).
  - On `Principled BSDF`, use `'Base Color'`, `'Roughness'`, `'Metallic'`, `'Emission Color'`, `'Emission Strength'` (do NOT use deprecated `'Specular'` or `'Subsurface Color'`).
  - Do NOT call `mesh.use_auto_smooth = True` (removed in Blender 4.1+; smooth shading is set via `poly.use_smooth = True` or `bmesh`).

### Boundary C: Semantic Tagging (`obj["semantic"]`)
Our external multi-pass extractor automatically renders a zero-AA **ADE20K Color150 Semantic Map** by reading the custom property `obj["semantic"]` on mesh objects (children automatically inherit `parent["semantic"]`!). Tag every visible mesh or parent Empty using standard category names:
- **Ground**: `'road'`, `'sidewalk'`, `'terrain'`, `'grass'`, `'earth'`, `'sand'`, `'floor'`, `'runway'`
- **Architecture**: `'building'`, `'wall'`, `'ceiling'`, `'bridge'`, `'fence'`, `'railing'`, `'column'`, `'stairs'`, `'pier'`, `'tent'`
- **Nature**: `'tree'`, `'plant'`, `'mountain'`, `'rock'`, `'water'`, `'sea'`, `'sky'`
- **Dynamic Actors & Vehicles**: `'car'`, `'truck'`, `'bus'`, `'van'`, `'bicycle'`, `'motorcycle'`, `'boat'`, `'airplane'`, `'person'`, `'animal'`
- **Street & Interior Props**: `'streetlight'`, `'signboard'`, `'traffic_light'`, `'bench'`, `'chair'`, `'table'`, `'sculpture'`, `'box'`

```python
def tag_semantic(obj, label: str):
    obj["semantic"] = label
```

---

## 3. Essential Spatial Sanity Checks
1. **Z-Up Metric Grounding**: Remember Blender is **`+Z` up** (`(x, y)` is horizontal ground, `z = get_ground_height(x, y)` is elevation). Seat buildings, trees, wheels, and feet accurately on `get_ground_height(x, y)`; offset road markings by `+0.02m` in `+Z` to prevent z-fighting.
2. **No Camera Occlusion**: Verify the camera view along frames `1..120` is unobstructed and shows the Ego (if third-person), environment depth, and dynamic agents.
3. **True Forward Orientation**: Compute heading yaw from trajectory tangent `math.atan2(dy, dx)` consistently with each character/vehicle's local forward axis so agents never slide sideways or backwards.
