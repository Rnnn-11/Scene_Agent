---
name: xm-world-contract
description: Thin runtime delivery contract for XM-World interactive 3D scenes (entry HTML/importmap, WASD + deterministic step hook, and ADE20K semantic tags). Read this first before authoring any scene.
---

# XM-World Thin Scene Contract (Pure Procedural Three.js)

You are authoring an interactive 3D world (`index.html`) whose live visual and geometric streams (`Shaded RGB`, `Clay Greybox`, `Depth`, `Normal`, `ADE20K Semantic Map`) condition a downstream Diffusion Transformer (DiT) renderer.

## 1. Freedom of Modeling (No Prefab Placement — Flex Your Full 3D Capabilities!)
- **100% Pure Procedural Three.js**: There are NO external prefab libraries or pre-made asset packs to place. Design and construct every architectural form, terrain surface, bridge, tree, prop, vehicle, and character directly using Three.js (`three@0.186.1`) and its official `three/addons/` utilities (e.g., `ExtrudeGeometry`, `LatheGeometry`, `TubeGeometry`, `CatmullRomCurve3`, `RoundedBoxGeometry`, `BufferGeometryUtils`, `InstancedMesh`, hierarchical `THREE.Group` rigs, etc.).
- **Clean Structural Geometry & Articulation**: Expressive silhouettes, accurate real-world metric scale (`1 unit = 1 meter`, `+Y` up), coherent directional lighting with shadows, and articulated rigid/hierarchical motion (e.g., rotating wheel groups on vehicles, swinging limb groups on walking pedestrians, swaying sails/rotors) produce far richer geometric cues for downstream DiT rendering than featureless single boxes.
- **Focused Rigid Dynamics Scope**:
  - **1 Main Controller (Ego)**: Controllable person or vehicle (`WASD` / Arrow keys + mouse/key look in live browser play, AND externally steerable via `window.__WORLD__.step(dt, input)`).
  - **2–8 Rigid / Hierarchical Dynamic Agents**: Other pedestrians, vehicles, watercraft, or aircraft moving smoothly along curves, lanes, or waypoint loops without teleport jumps or sideways sliding.
  - **Out of Scope**: Do NOT add game win/loss UI, health/score HUDs, destructible physics, fluids, or external network requests. Keep ground contact clean via a shared analytical height function `getGroundHeight(x, z)` and simple planar/AABB collision bounds.

---

## 2. Thin Delivery Contract (3 Hard Boundaries Only)

### Boundary A: Self-Contained `index.html` with Official Local `importmap`
Use `WebGLRenderer` (required by the multi-pass buffer extractor). Map `"three"` and `"three/addons/"` to `/vendor/three/...`:

```html
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>XM-World Scene</title>
  <style>
    html, body { margin: 0; width: 100%; height: 100%; overflow: hidden; background: #0d1117; }
    #app { position: absolute; inset: 0; }
    #app canvas { display: block; width: 100%; height: 100%; }
    #fatal {
      position: absolute; left: 12px; bottom: 12px; z-index: 20; display: none;
      padding: 10px 12px; color: #ffd9d9; background: rgba(120,20,20,0.92);
      font: 12px/1.4 monospace; white-space: pre-wrap; border-radius: 6px;
    }
  </style>
  <script type="importmap">
  {
    "imports": {
      "three": "/vendor/three/build/three.module.js",
      "three/addons/": "/vendor/three/examples/jsm/"
    }
  }
  </script>
</head>
<body>
  <div id="app"></div>
  <div id="fatal"></div>
  <script type="module">
    const showFatal = (err) => {
      const el = document.getElementById('fatal');
      el.style.display = 'block';
      el.textContent = err?.stack || String(err);
    };
    window.addEventListener('error', (e) => showFatal(e.error || e.message));
    window.addEventListener('unhandledrejection', (e) => showFatal(e.reason));

    import * as THREE from 'three';
    // Build your world freely here (you may also split local ES modules like ./world.js if desired)...
  </script>
</body>
</html>
```

### Boundary B: Live `WASD` Control + `window.__WORLD__` Deterministic Step Hook
Expose `window.__WORLD__` so both interactive human players and the headless multi-condition recorder can drive the scene:

```javascript
window.__WORLD__ = {
  scene,
  camera,
  renderer, // Must be THREE.WebGLRenderer
  meta: {
    title: "Scene Title",
    egoType: "person", // "person" | "car" | "boat" | "aircraft"
    prompt: "Concise visual appearance prompt for the downstream DiT renderer"
  },
  /**
   * Advance world state by dt seconds and render one frame.
   * @param {number} dt - Delta time in seconds (e.g., 1/24)
   * @param {object|null} input - External control packet when driven by harness:
   *   {
   *     forward: number,    // -1..+1
   *     strafe: number,     // -1..+1
   *     turn: number,       // -1 (right) .. +1 (left)
   *     pitchDelta: number, // radians (optional)
   *     autopilot: boolean  // When true, follow a smooth, collision-free showcase path through the scene!
   *   }
   */
  step(dt, input = null) {
    updateWorld(dt, input);
    renderer.render(scene, camera);
  },
  getState() {
    return {
      time: elapsedTime,
      egoPosition: [egoPos.x, egoPos.y, egoPos.z],
      egoYaw: egoYaw
    };
  }
};
```
- **Interactive Browser Play**: Run a standard `requestAnimationFrame` loop reading `WASD` / Arrow keys + pointer drag look; if the user hasn't pressed movement keys yet, either idle or gently cruise until they take over with `WASD`.
- **Autopilot Showcase (`input?.autopilot === true`)**: Smoothly advance the Ego along a curated, collision-free trajectory (`1.5–2.5 m/s` walking, `7–15 m/s` driving) with natural forward-looking camera framing so recorded multi-condition streams showcase the scene's depth and moving agents.

### Boundary C: Semantic Tagging (`obj.userData.semantic`)
Our external pass injector automatically renders a zero-MSAA **ADE20K Color150 Semantic Map** by reading `userData.semantic` on meshes (children automatically inherit `userData.semantic` from parent `THREE.Group`s!). Tag your scene groups/meshes using standard category names:
- **Ground**: `'road'`, `'sidewalk'`, `'terrain'`, `'grass'`, `'earth'`, `'sand'`, `'floor'`, `'runway'`
- **Architecture**: `'building'`, `'wall'`, `'ceiling'`, `'bridge'`, `'fence'`, `'railing'`, `'column'`, `'stairs'`, `'pier'`, `'tent'`
- **Nature**: `'tree'`, `'plant'`, `'mountain'`, `'rock'`, `'water'`, `'sea'`, `'sky'`
- **Dynamic Actors & Vehicles**: `'car'`, `'truck'`, `'bus'`, `'van'`, `'bicycle'`, `'motorcycle'`, `'boat'`, `'airplane'`, `'person'`, `'animal'`
- **Street & Interior Props**: `'streetlight'`, `'signboard'`, `'traffic_light'`, `'bench'`, `'chair'`, `'table'`, `'sculpture'`, `'box'`

---

## 3. Essential Spatial Sanity Checks
1. **No Floating / Sinking / Coplanar Flicker**: Seat structures, trees, wheels, and feet accurately on `getGroundHeight(x, z)`; offset road markings/rugs by `+0.02m` to prevent z-fighting.
2. **Camera Clear of Self-Geometry**: Ensure first-person / dashcam cameras are never placed inside the ego avatar's head or vehicle cabin roof mesh.
3. **True Forward Orientation**: Verify `Math.atan2` yaw signs so moving pedestrians, vehicles, and boats always face along their velocity tangent rather than crab-walking sideways or backwards.
