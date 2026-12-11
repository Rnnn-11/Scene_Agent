// Non-invasive multi-condition pass injector for XM-World (Three.js r161+).
// Attaches window.__XM_CAPTURE__ onto any page exposing window.__WORLD__ (or window.__scene).
// Extracts pixel-aligned:
//   1. shaded_rgb      (native lit & shadowed scene)
//   2. clay_greybox    (neutral matte greybox with scene lighting & shadows)
//   3. depth           (smooth perceptual inverse-linear depth, closer=bright, sky=black)
//   4. normal          (standard OpenGL view-space normal map, +Z=[128,128,255])
//   5. semantic_ade20k (unlit, zero-MSAA exact ADE20K Color150 segmentation map)
//   6. camera_pose     (4x4 camera matrixWorld + projectionMatrix + state metadata)

(function () {
  // Official ControlNet / ADE20K Color150 RGB Palette Subset covering indoor, street & open worlds
  const ADE20K_PALETTE = {
    wall: [120, 120, 120],
    building: [180, 120, 120],
    sky: [6, 230, 230],
    floor: [80, 50, 50],
    tree: [4, 200, 3],
    ceiling: [120, 120, 80],
    road: [140, 140, 140],
    runway: [140, 140, 140],
    grass: [4, 250, 7],
    sidewalk: [235, 255, 7],
    person: [150, 5, 61],
    earth: [120, 120, 70],
    terrain: [120, 120, 70],
    mountain: [143, 255, 140],
    plant: [204, 255, 4],
    water: [61, 230, 250],
    sea: [9, 7, 230],
    car: [0, 102, 200],
    van: [0, 102, 200],
    rock: [255, 5, 153],
    fence: [255, 184, 6],
    railing: [255, 184, 6],
    sand: [204, 70, 3],
    bridge: [194, 255, 0],
    truck: [255, 0, 20],
    bus: [0, 255, 245],
    streetlight: [224, 255, 8],
    signboard: [0, 235, 255],
    traffic_light: [255, 61, 0],
    boat: [71, 0, 255],
    bicycle: [0, 255, 112],
    motorcycle: [0, 255, 112],
    scooter: [0, 255, 112],
    airplane: [0, 173, 255],
    animal: [255, 122, 8],
    bench: [255, 9, 224],
    chair: [204, 5, 255],
    table: [255, 160, 5],
    sculpture: [0, 112, 255],
    column: [250, 10, 15],
    pier: [0, 255, 194],
    tent: [255, 245, 0],
    stairs: [255, 194, 7],
    slope: [255, 194, 7],
    box: [0, 255, 20],
    default_prop: [160, 150, 20]
  };

  const NAME_HEURISTICS = [
    [/road|street|lane|asphalt|highway/i, 'road'],
    [/sidewalk|curb|walkway|promenade|pavement/i, 'sidewalk'],
    [/bldg|building|tower|skyscraper|house|chalet|cabin|dome|shop|castle/i, 'building'],
    [/wall|tunnel/i, 'wall'],
    [/floor|ground_indoor/i, 'floor'],
    [/ceil|roof_indoor/i, 'ceiling'],
    [/tree|trunk|crown|leaf|pine|oak|palm|willow|shrub/i, 'tree'],
    [/grass|lawn/i, 'grass'],
    [/terrain|ground|hill|valley|regolith/i, 'terrain'],
    [/mountain|peak/i, 'mountain'],
    [/water|pond|river|moat/i, 'water'],
    [/sea|ocean|bay/i, 'sea'],
    [/sand|beach/i, 'sand'],
    [/bridge|overpass|ramp/i, 'bridge'],
    [/pier|dock|boardwalk/i, 'pier'],
    [/fence|rail|barrier|guardrail/i, 'fence'],
    [/truck|tanker|tipper/i, 'truck'],
    [/bus|minibus/i, 'bus'],
    [/bike|bicycle|scooter|motorcycle/i, 'bicycle'],
    [/boat|ship|vessel|sail/i, 'boat'],
    [/plane|aircraft|drone|heli/i, 'airplane'],
    [/car|sedan|suv|taxi|coupe|pickup|vehicle|rover|wheel|chassis/i, 'car'],
    [/person|ped|human|visitor|walker|guard|runner|worker|actor|torso|limb|head/i, 'person'],
    [/animal|horse|bird|dog|fish/i, 'animal'],
    [/rock|boulder|cliff|crater|stone/i, 'rock'],
    [/lamp|light|pole/i, 'streetlight'],
    [/traffic/i, 'traffic_light'],
    [/sign|billboard|gantry/i, 'signboard'],
    [/bench|seat/i, 'bench'],
    [/sculpt|statue|monument|pedestal|obelisk/i, 'sculpture'],
    [/tent|stall|canopy/i, 'tent']
  ];

  function resolveSemanticLabel(obj) {
    let cur = obj;
    let explicitlyTagged = false;
    while (cur) {
      const tag = cur.userData && cur.userData.semantic;
      if (typeof tag === 'string' && tag.trim()) {
        const key = tag.trim().toLowerCase();
        explicitlyTagged = true;
        if (ADE20K_PALETTE[key]) return { label: key, explicit: true };
        for (const [regex, mapped] of NAME_HEURISTICS) {
          if (regex.test(key)) return { label: mapped, explicit: true };
        }
        return { label: 'default_prop', explicit: true };
      }
      cur = cur.parent;
    }
    // Heuristic fallback from object/parent names
    cur = obj;
    while (cur) {
      if (cur.name) {
        for (const [regex, mapped] of NAME_HEURISTICS) {
          if (regex.test(cur.name)) return { label: mapped, explicit: explicitlyTagged };
        }
      }
      cur = cur.parent;
    }
    return { label: 'default_prop', explicit: false };
  }

  window.__XM_CAPTURE__ = {
    ready: false,

    async init(options = {}) {
      const THREE = await import('three');
      const world = window.__WORLD__ || window.__scene;
      if (!world || !world.scene || !world.camera) {
        throw new Error('Scene does not expose window.__WORLD__ = { scene, camera, renderer, step }');
      }

      this.THREE = THREE;
      this.world = world;
      this.width = options.width || 1280;
      this.height = options.height || 720;
      this.nearClip = options.nearClip || 0.25;
      this.farDepth = options.farDepth || 150.0;

      // Ensure renderer exists & pause autonomous requestAnimationFrame if needed
      let renderer = world.renderer;
      if (!renderer) {
        const canvas = document.querySelector('canvas');
        throw new Error('window.__WORLD__.renderer is missing (found canvas: ' + Boolean(canvas) + ')');
      }
      renderer.setAnimationLoop(null);
      window.requestAnimationFrame = () => 0; // Freeze autonomous RAF so external stepping is 100% deterministic!

      renderer.setPixelRatio(1);
      renderer.setSize(this.width, this.height, false);
      if (world.camera.isPerspectiveCamera) {
        world.camera.aspect = this.width / this.height;
        world.camera.updateProjectionMatrix();
      }

      // Reusable Materials
      this.clayMaterial = new THREE.MeshStandardMaterial({
        color: 0xb8bec6,
        roughness: 0.82,
        metalness: 0.04,
        flatShading: false
      });

      this.normalMaterial = new THREE.MeshNormalMaterial({
        flatShading: false
      });

      this.depthMaterial = new THREE.ShaderMaterial({
        uniforms: {
          uNear: { value: this.nearClip },
          uFar: { value: this.farDepth }
        },
        vertexShader: `
          varying float vViewZ;
          void main() {
            vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
            vViewZ = -mvPos.z;
            gl_Position = projectionMatrix * mvPos;
          }
        `,
        fragmentShader: `
          uniform float uNear;
          uniform float uFar;
          varying float vViewZ;
          void main() {
            float linearNorm = clamp((vViewZ - uNear) / (uFar - uNear), 0.0, 1.0);
            float val = pow(1.0 - linearNorm, 1.55);
            gl_FragColor = vec4(vec3(val), 1.0);
          }
        `
      });

      this.semanticMaterialCache = new Map();
      for (const [key, rgb] of Object.entries(ADE20K_PALETTE)) {
        const c = new THREE.Color().setRGB(rgb[0] / 255, rgb[1] / 255, rgb[2] / 255, THREE.SRGBColorSpace);
        this.semanticMaterialCache.set(key, new THREE.MeshBasicMaterial({ color: c, toneMapped: false }));
      }

      // Offscreen non-antialiased render target for crisp, exact-RGB passes (Semantic, Normal, Depth)
      this.crispTarget = new THREE.WebGLRenderTarget(this.width, this.height, {
        samples: 0,
        minFilter: THREE.NearestFilter,
        magFilter: THREE.NearestFilter,
        format: THREE.RGBAFormat,
        type: THREE.UnsignedByteType,
        depthBuffer: true
      });
      this.pixelBuf = new Uint8Array(this.width * this.height * 4);
      this.flipCanvas = document.createElement('canvas');
      this.flipCanvas.width = this.width;
      this.flipCanvas.height = this.height;
      this.flipCtx = this.flipCanvas.getContext('2d', { willReadFrequently: true });
      this.imgData = this.flipCtx.createImageData(this.width, this.height);

      this.skySemanticColor = new THREE.Color().setRGB(
        ADE20K_PALETTE.sky[0] / 255,
        ADE20K_PALETTE.sky[1] / 255,
        ADE20K_PALETTE.sky[2] / 255,
        THREE.SRGBColorSpace
      );
      this.normalBgColor = new THREE.Color().setRGB(128 / 255, 128 / 255, 255 / 255, THREE.LinearSRGBColorSpace);
      this.depthBgColor = new THREE.Color(0x000000);
      this.clayBgColor = new THREE.Color(0xdce3ec);

      this.ready = true;
      return this.inspectScene();
    },

    inspectScene() {
      const scene = this.world.scene;
      let meshCount = 0;
      let explicitSemanticCount = 0;
      let triangleCount = 0;
      const classesPresent = new Set();

      scene.traverse((obj) => {
        if (obj.isMesh && obj.visible) {
          meshCount++;
          const info = resolveSemanticLabel(obj);
          if (info.explicit) explicitSemanticCount++;
          classesPresent.add(info.label);
          const geo = obj.geometry;
          if (geo) {
            if (geo.index) triangleCount += geo.index.count / 3;
            else if (geo.attributes?.position) triangleCount += geo.attributes.position.count / 3;
          }
        }
      });

      return {
        meshCount,
        explicitSemanticCount,
        semanticCoverageRatio: meshCount > 0 ? Number((explicitSemanticCount / meshCount).toFixed(3)) : 0,
        semanticClasses: Array.from(classesPresent).sort(),
        triangleCount: Math.round(triangleCount),
        hasStepFn: typeof this.world.step === 'function',
        meta: this.world.meta || {}
      };
    },

    _readCrispTargetAsDataURL(colorSpace) {
      const { renderer } = this.world;
      const prevTarget = renderer.getRenderTarget();
      const prevColorSpace = renderer.outputColorSpace;

      renderer.outputColorSpace = colorSpace;
      renderer.setRenderTarget(this.crispTarget);
      renderer.clear();
      renderer.render(this.world.scene, this.world.camera);
      renderer.readRenderTargetPixels(this.crispTarget, 0, 0, this.width, this.height, this.pixelBuf);

      renderer.setRenderTarget(prevTarget);
      renderer.outputColorSpace = prevColorSpace;

      // Flip Y from WebGL bottom-left origin to top-left image origin
      const rowBytes = this.width * 4;
      const dst = this.imgData.data;
      for (let y = 0; y < this.height; y++) {
        const srcOffset = (this.height - 1 - y) * rowBytes;
        const dstOffset = y * rowBytes;
        dst.set(this.pixelBuf.subarray(srcOffset, srcOffset + rowBytes), dstOffset);
      }
      this.flipCtx.putImageData(this.imgData, 0, 0);
      return this.flipCanvas.toDataURL('image/png');
    },

    stepAndCapture(dt, input, channels = {}) {
      const THREE = this.THREE;
      const { scene, camera, renderer } = this.world;

      if (typeof this.world.step === 'function') {
        this.world.step(dt, input);
      } else {
        renderer.render(scene, camera);
      }

      // Enforce target resolution in case scene code resized canvas
      if (renderer.domElement.width !== this.width || renderer.domElement.height !== this.height) {
        renderer.setPixelRatio(1);
        renderer.setSize(this.width, this.height, false);
        if (camera.isPerspectiveCamera) {
          camera.aspect = this.width / this.height;
          camera.updateProjectionMatrix();
        }
      }

      const savedBg = scene.background;
      const savedFog = scene.fog;
      const savedOverride = scene.overrideMaterial;
      const savedToneMapping = renderer.toneMapping;
      const savedShadowEnabled = renderer.shadowMap.enabled;

      const out = {};

      // 1. Shaded RGB (main antialiased WebGL canvas)
      if (channels.shaded_rgb !== false) {
        renderer.render(scene, camera);
        out.shaded_rgb = renderer.domElement.toDataURL('image/jpeg', 0.94);
      }

      // 2. Clay Greybox (lit & shadowed uniform greybox)
      if (channels.clay_greybox) {
        scene.overrideMaterial = this.clayMaterial;
        scene.background = this.clayBgColor;
        if (savedFog && savedFog.isFog) {
          scene.fog = new THREE.Fog(0xdce3ec, savedFog.near, savedFog.far);
        } else if (savedFog && savedFog.isFogExp2) {
          scene.fog = new THREE.FogExp2(0xdce3ec, savedFog.density);
        }
        renderer.render(scene, camera);
        out.clay_greybox = renderer.domElement.toDataURL('image/jpeg', 0.94);
        scene.overrideMaterial = savedOverride;
        scene.background = savedBg;
        scene.fog = savedFog;
      }

      // Disable fog, shadows, and tone mapping for exact geometric/semantic buffers
      scene.fog = null;
      renderer.toneMapping = THREE.NoToneMapping;
      renderer.shadowMap.enabled = false;

      // 3. Depth Map (Linear color space so 0..1 maps directly to 0..255)
      if (channels.depth) {
        scene.background = this.depthBgColor;
        scene.overrideMaterial = this.depthMaterial;
        out.depth = this._readCrispTargetAsDataURL(THREE.LinearSRGBColorSpace);
      }

      // 4. OpenGL View-Space Normal Map (Linear color space so 0.5 -> 128, 1.0 -> 255)
      if (channels.normal) {
        scene.background = this.normalBgColor;
        scene.overrideMaterial = this.normalMaterial;
        out.normal = this._readCrispTargetAsDataURL(THREE.LinearSRGBColorSpace);
      }

      // 5. ADE20K Semantic Segmentation Map (Zero-MSAA exact RGB palette)
      if (channels.semantic_ade20k) {
        scene.overrideMaterial = null;
        scene.background = this.skySemanticColor;
        const originalMaterials = [];
        scene.traverse((obj) => {
          if (obj.isMesh && obj.visible) {
            originalMaterials.push([obj, obj.material]);
            const { label } = resolveSemanticLabel(obj);
            obj.material = this.semanticMaterialCache.get(label) || this.semanticMaterialCache.get('default_prop');
          }
        });
        out.semantic_ade20k = this._readCrispTargetAsDataURL(THREE.SRGBColorSpace);
        for (const [obj, mat] of originalMaterials) {
          obj.material = mat;
        }
      }

      // Restore original scene & renderer state
      scene.background = savedBg;
      scene.fog = savedFog;
      scene.overrideMaterial = savedOverride;
      renderer.toneMapping = savedToneMapping;
      renderer.shadowMap.enabled = savedShadowEnabled;

      // 6. Camera Pose & State Metadata
      camera.updateMatrixWorld(true);
      out.pose = {
        camera_to_world: Array.from(camera.matrixWorld.elements),
        projection_matrix: Array.from(camera.projectionMatrix.elements),
        fov_deg: camera.fov || null,
        aspect: camera.aspect || (this.width / this.height),
        near: camera.near,
        far: camera.far,
        state: typeof this.world.getState === 'function' ? this.world.getState() : null
      };

      return out;
    }
  };
})();
