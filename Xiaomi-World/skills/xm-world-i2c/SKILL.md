---
name: xm-world-i2c
description: Image-to-Code World (I2C) spatial alignment guide for XM-World. Read this alongside `xm-world-contract` whenever a `reference_frame.png` target image is provided so Frame 0 (`t = 0`) matches the reference camera framing, spatial layout, lighting, and palette while extrapolating a full 3D playable world forward.
---

# XM-World Image-to-Code (`I2C`) Alignment Specification

In **Image-to-Code (`I2C`)** mode, you are given BOTH a natural-language scene brief AND a **target Frame-0 reference image (`reference_frame.png`)**. Downstream, a conditional Image-to-Video Diffusion Transformer (`I2V + Control-DiT`) uses `reference_frame.png` as Frame 0 alongside your synchronized `Depth`, `Normal`, `Clay`, and `ADE20K Semantic` streams (`t = 0.0s ... 5.0s`).

Therefore, **spatial & perspective alignment at Frame 0 (`t = 0.0s`, before any forward movement)** is critical!

---

## 1. Frame-0 Pinhole Camera & Perspective Calibration (`t = 0`)

1. **Match Camera Mode, Height, Pitch & Horizon Ratio**:
   - Measure where the **horizon / road vanishing point** sits vertically in `reference_frame.png` (e.g., `50%` = level pitch `0°`; higher horizon `~40%` from top = slight downward look pitch; lower horizon `~60%` from top = slight upward look).
   - Set `PerspectiveCamera(fov, aspect, near, far)` (typically `fov = 55–62` degrees for `16:9` natural wide-angle) and position/lookAt so the rendered horizon line and road/street vanishing point land at the **same `(u, v)` screen coordinates** as `reference_frame.png` at `t = 0`!
   - **Foreground Ego Footprint (`t = 0`)**:
     - If `third_person` (e.g., hiker or cyber-runner): place the Ego character at the same lower-center / center-right screen position and scale (`~3.8–4.8m` in front of the chase camera) wearing matching silhouette/gear (e.g., backpack, jacket).
     - If `ego_hood` dashcam: model the sleek visible top edge of the ego car hood along the very bottom of the frame (`~10–15%` bottom screen height) without blocking the windshield view.

2. **Project 2D Reference Landmarks into 3D Metric Space `(x, y, z)`**:
   For a camera near `(0, h, 0)` looking toward `-Z` with vertical FOV $\theta$ (`aspect = 16/9`), an object at forward distance $Z_d$ that appears at normalized screen offset $(u, v) \in [-1, 1]^2$ (`u < 0` left, `u > 0` right, `v > 0` upper, `v < 0` lower) has world coordinates:
   $$X \approx u \cdot Z_d \cdot \text{aspect} \cdot \tan(\theta / 2), \qquad Y \approx h + v \cdot Z_d \cdot \tan(\theta / 2), \qquad Z \approx -Z_d$$
   Use this mapping so key structural landmarks line up cleanly at `t = 0`:
   - **Road / Lane / Stream Curvature**: Match whether the road curves left-to-right or right-to-left, lane count, lane markings, barriers, or fences.
   - **Midground Spanning Structures**: Place bridges, highway signboard gantries, or overhead skybridges at the matching forward distance $Z_d$ (`~18–40m`) and vertical clearance so their silhouette spans the same screen region.
   - **Left vs. Right Architecture & Horizon**: Match the massing, roof styles, heights, and setbacks of left-side vs. right-side buildings/chalets/skyscrapers, plus distant mountain peaks or skyline silhouettes.
   - **Dynamic Actors' Initial Placement (`t = 0`)**: Initialize trucks, sedans, pedestrians, or flying spinners at the same lanes/sides and approximate depths seen in `reference_frame.png` at `t = 0`, then animate them smoothly for `t > 0`!

3. **Match Lighting Direction, Atmosphere & Color Palette**:
   - Align `DirectionalLight` azimuth/elevation with the shadows and sunlit facades visible in `reference_frame.png` (e.g., warm golden morning raking light vs. crisp midday vs. indigo dusk with cyan/magenta/amber neon emissives and wet specular road roughness).

---

## 2. True 3D World Extrapolation (Never Fake a Flat 2D Backdrop!)

- At `t > 0`, `window.__WORLD__.step(dt, { autopilot: true })` (and live `WASD`) moves the Ego forward for `5.0+` seconds (`10m` walking up to `75m` highway driving).
- Build **continuous, full-depth 3D corridor geometry** extending well past the midground structures (`100–250m` corridor length) so moving forward produces physically accurate 3D parallax, clean `Depth` / `Normal` maps, and 100% `userData.semantic` ADE20K coverage without running off the edge of the world.
- **Crucial Frame-0 Rule**: Render the initial `t = 0` frame cleanly on startup (`step(0, { autopilot: false })`), and only advance positions proportionally to `dt` when `dt > 0` — so Frame 0 (`t = 0`) stays locked to your calibrated `reference_frame.png` pose!

---

## 3. Closed-Loop I2C Visual Self-Check (`i2c_alignment.png`)

When you run `verify_scene`, the harness generates **`i2c_alignment.png`** in your workspace showing a direct 2×2 comparison at **exact `t = 0.0s`**:
- **Top-Left**: `Target Reference (Frame 0)` (`reference_frame.png`)
- **Top-Right**: `Rendered Frame 0 (Shaded RGB)`
- **Bottom-Left**: `Rendered Frame 0 (Depth)`
- **Bottom-Right**: `Rendered Frame 0 (ADE20K Semantic)`

Always inspect **`i2c_alignment.png`** (and `diagnostic_grid.png` for `+1.0s` motion) with `view_image`, checking:
1. Does the horizon height, road/bridge/gantry position, and ego placement in **Top-Right** match **Top-Left**?
2. Do left/right building silhouettes, distant mountains/skyline, and foreground dynamic actors sit in the same screen regions?
3. Are `Depth` and `ADE20K Semantic` crisp and 100% covered? Use `edit_file` (up to 2 repair cycles) to tighten Frame-0 alignment!
