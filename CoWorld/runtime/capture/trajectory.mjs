/** Verify a native animated camera from freshly loaded scene source. */
import fs from 'node:fs/promises';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {browserOptions, launchCaptureBrowser} from './browser.mjs';

const [workspace, defaultRuntime, output, probeFile] = process.argv.slice(2);
const runtime = process.env.C3D_RUNTIME_JS || defaultRuntime;
if (!workspace || !runtime || !output) {
  throw new Error('usage: node trajectory.mjs WORKSPACE UPSTREAM_RUNTIME OUTPUT [PROBE_JSON]');
}
const probe = probeFile ? JSON.parse(await fs.readFile(probeFile, 'utf8')) : {};
if (probe.track_names !== undefined && (!Array.isArray(probe.track_names) ||
    !probe.track_names.every(name => typeof name === 'string' && name.length) ||
    new Set(probe.track_names).size !== probe.track_names.length)) {
  throw new Error('track_names must contain distinct object names or stable IDs');
}
const {serveDirs, launchBrowser, importMapHtml} = await import(
  pathToFileURL(path.join(runtime, 'lib/host_env.mjs'))
);
const host = await serveDirs({
  mounts: {'/src/': path.join(workspace, 'src'), '/assets/': path.join(workspace, 'public/assets')},
  routes: {'/host': {body: '<!doctype html>' + importMapHtml() + '<body></body>', type: 'text/html'}},
});
let browser;
let page;
try {
  browser = await launchCaptureBrowser(launchBrowser, runtime);
  page = await browser.browser.newPage();
  await page.setRequestInterception(true);
  page.on('request', request => request.url().startsWith(host.base + '/') ||
    request.url().startsWith('data:') ? request.continue() : request.abort());
  await page.goto(host.base + '/host', browserOptions());
  await fs.mkdir(output, {recursive: true});
  const result = await page.evaluate(async (probe) => {
    const THREE = await import('three');
    const {GLTFLoader} = await import('three/addons/loaders/GLTFLoader.js');
    const {createScene} = await import('/src/scene.js');
    const renderer = new THREE.WebGLRenderer({antialias: true, preserveDrawingBuffer: true});
    renderer.setSize(960, 540);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    const manager = new THREE.LoadingManager();
    const loaders = {
      manager, gltf: new GLTFLoader(manager), texture: new THREE.TextureLoader(manager),
      cube: new THREE.CubeTextureLoader(manager),
    };
    const authored = await createScene({THREE, renderer, loaders});
    const {scene} = authored;
    const update = authored.update ?? (probe.survey ? () => {} : undefined);
    const duration = probe.duration_s ?? authored.duration;
    let cameraName = probe.camera_name;
    if ((probe.discover_canal || probe.discover_motion) && !cameraName && !authored.camera?.isPerspectiveCamera && authored.cameras?.length) {
      const earliest = new Map(authored.cameras.map(item => [item.name, item.position.slice()]));
      update?.(duration, duration);
      const displacement = item => new THREE.Vector3().fromArray(item.position)
        .distanceTo(new THREE.Vector3().fromArray(earliest.get(item.name) ?? item.position));
      const candidates = [...authored.cameras].sort((a, b) => displacement(b) - displacement(a));
      cameraName = (candidates.find(item => displacement(item) > 1e-5)
        ?? candidates.find(item => /crane|ascen|rise/i.test(item.name))
        ?? authored.cameras[0]).name;
      update?.(0, 0);
    }
    const authoredCamera = () => authored.cameras?.find(item => item.name === cameraName);
    const descriptor = cameraName && authoredCamera();
    const activeCamera = !cameraName && authored.camera?.isPerspectiveCamera ? authored.camera : null;
    const camera = descriptor ? new THREE.PerspectiveCamera(50, 960 / 540, 0.1, 2000) : activeCamera;
    const matches = new Map((probe.track_names ?? []).map(name => [name, []]));
    if (matches.size) {
      scene.traverse(node => {
        for (const [name, nodes] of matches) {
          if (node.name === name || node.userData.coworldId === name) nodes.push(node);
        }
      });
    } else if (probe.discover_canal) {
      for (const role of (probe.survey ? [/boat|barge|skiff|dinghy|launch|dory|tender|sloop|vessel/i, /bridge|archspan/i]
        : [/boat|barge|skiff/i, /bridge|archspan/i])) {
        const labelFor = node => [node.userData.coworldId, node.name]
          .find(label => typeof label === 'string' && role.test(label));
        const objects = [];
        scene.traverse(node => {
          const label = labelFor(node);
          if (!label || objects.length >= 12) return;
          // Track complete objects so a detailed bridge leaves room for the boats.
          for (let parent = node.parent; parent; parent = parent.parent) {
            if (labelFor(parent)) return;
          }
          objects.push({label, node});
        });
        const counts = new Map();
        for (const {label} of objects) counts.set(label, (counts.get(label) ?? 0) + 1);
        for (const [index, {label, node}] of objects.entries()) {
          const key = counts.get(label) === 1 && !matches.has(label) ? label : `${label} [${index + 1}]`;
          matches.set(key, [node]);
        }
      }
    } else if (probe.discover_motion) {
      // Scene-agnostic motion discovery: track objects with update hooks or measured world displacement.
      const candidates = [];
      scene.traverse(node => {
        const label = node.userData?.coworldId || node.name;
        if (!label) return;
        const isZoneChild = Boolean(node.parent?.userData?.c3d_zone);
        const hasHook = typeof node.userData?.update === 'function';
        if (!isZoneChild && !hasHook && !node.userData?.coworldId) return;
        for (let p = node.parent; p; p = p.parent) {
          if (p.userData?.coworldId || typeof p.userData?.update === 'function') return;
        }
        candidates.push({label: String(label), node, hasHook});
      });
      const centerOf = node => {
        const b = new THREE.Box3().setFromObject(node);
        return b.isEmpty() ? node.getWorldPosition(new THREE.Vector3()) : b.getCenter(new THREE.Vector3());
      };
      update?.(0, 0);
      scene.updateMatrixWorld(true);
      const startPos = candidates.map(c => centerOf(c.node));
      const maxDisp = candidates.map(() => 0);
      for (const sampleT of [duration * 0.5, duration]) {
        update?.(sampleT, sampleT);
        scene.updateMatrixWorld(true);
        candidates.forEach((c, idx) => {
          const d = centerOf(c.node).distanceTo(startPos[idx]);
          if (d > maxDisp[idx]) maxDisp[idx] = d;
        });
      }
      update?.(0, 0);
      scene.updateMatrixWorld(true);
      const movers = candidates
        .map((c, idx) => ({...c, disp: maxDisp[idx]}))
        .filter(c => c.hasHook || c.disp > 1e-3)
        .sort((a, b) => b.disp - a.disp)
        .slice(0, 12);
      const counts = new Map();
      for (const {label} of movers) counts.set(label, (counts.get(label) ?? 0) + 1);
      for (const [index, {label, node}] of movers.entries()) {
        const key = counts.get(label) === 1 && !matches.has(label) ? label : `${label} [${index + 1}]`;
        matches.set(key, [node]);
      }
    }
    if ((!camera && !matches.size && !probe.survey) || typeof update !== 'function' ||
        !Number.isFinite(duration) || duration <= 0 || duration > 120) {
      return {report: {status: 'unverified', reason: 'No supported camera or object track with a finite observation window.'}, visuals: []};
    }
    const syncDescriptor = () => {
      if (!descriptor) return;
      const current = authoredCamera();
      if (!current) throw new Error('selected authored camera disappeared during update');
      camera.name = current.name;
      camera.fov = current.fov;
      camera.position.fromArray(current.position);
      camera.lookAt(new THREE.Vector3().fromArray(current.lookAt));
      camera.updateProjectionMatrix();
    };
    syncDescriptor();
    scene.updateMatrixWorld(true);
    const thresholdOpacity = 0.25;
    const solid = [];
    const sides = new Map();
    scene.traverseVisible(o => {
      if (!o.isMesh) return;
      const materials = [].concat(o.material);
      if (!materials.some(m => m.visible && (!m.transparent || m.opacity >= thresholdOpacity))) return;
      // Cache local bounds, then update transformed boxes for each sampled pose.
      if (o.isInstancedMesh) o.computeBoundingBox();
      else o.geometry.computeBoundingBox();
      solid.push({mesh: o, local: o.isInstancedMesh ? o.boundingBox : o.geometry.boundingBox});
      for (const m of materials) sides.set(m, m.side);
    });
    const fps = probe.fps ?? 10;
    if (!Number.isInteger(fps) || fps < 1 || fps > 60) throw new Error('fps must be an integer between 1 and 60');
    const count = Math.ceil(duration * fps);
    const keyframes = new Set([0, Math.round(count / 3), Math.round(2 * count / 3), count]);
    const corner = camera ? Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) : 0;
    const radius = camera ? camera.near * Math.hypot(1, corner, corner * camera.aspect) : 0;
    const previous = new THREE.Vector3();
    const delta = new THREE.Vector3();
    const extent = new THREE.Box3();
    const bounds = new THREE.Box3();
    const ray = new THREE.Raycaster();
    const axes = [
      new THREE.Vector3(1,0,0), new THREE.Vector3(-1,0,0),
      new THREE.Vector3(0,1,0), new THREE.Vector3(0,-1,0),
      new THREE.Vector3(0,0,1), new THREE.Vector3(0,0,-1),
    ];
    const rows = [], tracks = [], visuals = [];
    // Use plan dimensions only for framing. Auxiliary views never replace an authored camera.
    const survey = probe.survey;
    const extraFrames = [];
    const passageFrames = new Set((survey?.passage_s ?? []).map(t => Math.round(t * fps)));
    function inspect(name, center, direction, width, t) {
      const [x, y, z] = center;
      const h = width * 9 / 16;
      const view = new THREE.OrthographicCamera(-width/2, width/2, h/2, -h/2, 0.05, 500);
      view.position.set(x, y, z).addScaledVector(new THREE.Vector3(...direction).normalize(), name === 'channel.png' ? width : Math.min(width * 0.54, survey.width * 0.73));
      view.lookAt(x, y, z);
      view.updateMatrixWorld();
      renderer.render(scene, view);
      extraFrames.push({name, center_m: center, eye_m: view.position.toArray(), width_m: width, t_s: t});
      visuals.push({name, png: renderer.domElement.toDataURL('image/png').split(',')[1]});
    }
    const inspectCanal = (i, t) => {
      const {x, y, z, length, width, crossing} = survey;
      if (!i) {
        inspect('channel.png', [x, y, z], [0.01, 1, 0], Math.max(length * 1.06, (width+8)*1.8), t);
        for (const sign of [-1, 1]) {
          for (let j=0; j<4; j++) {
            inspect('bank-' + (sign < 0 ? 'a' : 'b') + '-' + j + '.png',
              [x + sign * width / 2, y + 0.9, z + (j-1.5) * length / 4],
              [-sign, 0.85, 0], Math.max(14, length * 0.29), t);
          }
        }
      }
      if (passageFrames.has(i)) {
        inspect('span-' + i + '.png', [x, y + 1, crossing], [0.46, 0.68, 1],
          Math.max(20, width * 1.65), t);
      }
    };
    const objectBox = new THREE.Box3();
    const overhead = [];
    // Names select possible moving hulls only. Intersect actual visible triangles above
    // the top of their bounds, not the bridge's solid bounding box (which fills the arch).
    function overheadSample(t, name, node) {
      const origin = objectBox.getCenter(new THREE.Vector3());
      origin.y = objectBox.max.y + 0.001;
      const candidates = [];
      for (const {mesh, local} of solid) {
        if (!mesh.visible || !local) continue;
        bounds.copy(local).applyMatrix4(mesh.matrixWorld);
        if (bounds.max.y < origin.y || bounds.min.x > origin.x || bounds.max.x < origin.x ||
            bounds.min.z > origin.z || bounds.max.z < origin.z) continue;
        let ancestor = mesh;
        while (ancestor && ancestor !== node) ancestor = ancestor.parent;
        if (!ancestor) candidates.push(mesh);
      }
      for (const m of sides.keys()) m.side = THREE.DoubleSide;
      ray.set(origin, axes[2]); ray.near = 0; ray.far = 15;
      const hit = ray.intersectObjects(candidates, false)[0];
      for (const [m, side] of sides) m.side = side;
      overhead.push({t_s:t, name, origin:origin.toArray(), hit_m:hit?.distance ?? null});
    }
    const end = Math.max(count, ...passageFrames);
    for (let i = 0; i <= end; i++) {
      const t = duration * i / count;
      update(t, i ? duration / count : 0);
      scene.updateMatrixWorld(true);
      if (survey && (!i || passageFrames.has(i))) inspectCanal(i, t);
      if (matches.size && (i <= count || passageFrames.has(i))) {
        const subjects = {};
        for (const [name, nodes] of matches) {
          if (nodes.length !== 1) continue;
          const node = nodes[0];
          objectBox.setFromObject(node);
          if (survey && passageFrames.has(i) && !objectBox.isEmpty() &&
              /boat|barge|skiff|dinghy|launch|dory|tender|sloop|vessel/i.test(name)) {
            overheadSample(t, name, node);
          }
          subjects[name] = {position_m: node.getWorldPosition(new THREE.Vector3()).toArray(),
            world_aabb_m: objectBox.isEmpty() ? null : [objectBox.min.toArray(), objectBox.max.toArray()]};
        }
        tracks.push({t_s: t, subjects});
      }
      if (!camera || i > count) continue;
      syncDescriptor();
      const eye = camera.getWorldPosition(new THREE.Vector3());
      if (i === 0) previous.copy(eye);
      extent.setFromPoints([eye, previous]).expandByScalar(radius);
      const near = [];
      for (const {mesh, local} of solid) {
        if (mesh.visible && local && bounds.copy(local).applyMatrix4(mesh.matrixWorld).intersectsBox(extent)) {
          near.push(mesh);
        }
      }
      for (const m of sides.keys()) m.side = THREE.DoubleSide;
      delta.subVectors(eye, previous);
      const distance = delta.length();
      let crossed = null;
      if (distance > 1e-6 && near.length) {
        ray.set(previous, delta.normalize()); ray.near = 0; ray.far = distance;
        const hit = ray.intersectObjects(near, false)[0];
        if (hit) crossed = hit.object.name || hit.object.type;
      }
      const proximity = [];
      for (let a = 0; a < axes.length && near.length; a++) {
        ray.set(eye, axes[a]); ray.near = 0; ray.far = radius;
        const hit = ray.intersectObjects(near, false)[0];
        if (hit) proximity.push({axis: a, distance_m: hit.distance, mesh: hit.object.name || hit.object.type});
      }
      // Also test the volume from the eye to nine points on the actual near plane.
      if (survey && near.length) {
        camera.updateMatrixWorld(true);
        for (const u of [-1, 0, 1]) for (const v of [-1, 0, 1]) {
          delta.set(u, v, -1).unproject(camera).sub(eye);
          ray.far = delta.length(); ray.near = 0; ray.set(eye, delta.normalize());
          const hit = ray.intersectObjects(near, false)[0];
          if (hit) proximity.push({near_plane_uv:[u,v], distance_m:hit.distance, mesh:hit.object.name || hit.object.type});
        }
      }
      for (const [m, side] of sides) m.side = side;
      rows.push({t_s: t, eye_m: eye.toArray(), swept_intersection: crossed, proximity});
      previous.copy(eye);
      if (keyframes.has(i)) {
        renderer.render(scene, camera);
        visuals.push({index: i, png: renderer.domElement.toDataURL('image/png').split(',')[1]});
      }
    }
    const report = {
      status: !camera ? 'camera_unverified' : rows.some(r => r.swept_intersection || r.proximity.length) ? 'potential_collision' : 'sampled_clear',
      camera: camera?.name ?? null, duration_s: duration, samples: rows.length, nominal_fps: fps,
      probe_radius_m: radius, opacity_cutoff: thresholdOpacity, meshes_considered: solid.length,
      net_elevation_gain_m: rows.length ? rows.at(-1).eye_m[1] - rows[0].eye_m[1] : null,
      method: 'Double-sided segment intersection and six axial probes within the near-frustum radius.',
      limits: ['Discrete poses and line segments between them.', 'Instanced local bounds are taken at initialization.',
        'This records the camera trajectory; it does not verify narrative or semantic requirements.'],
      trajectory: rows,
      ...(survey ? {auxiliary: extraFrames, overhead, update_present: typeof authored.update === "function", near_plane_grid: '3x3 rays per pose', boat_window_s: end/fps} : {}),
      ...(matches.size ? {
        tracked_objects: Array.from(matches, ([name, nodes]) => ({name, matched_nodes: nodes.length})),
        object_tracks: tracks,
      } : {}),
    };
    return {report, visuals};
  }, probe);
  result.report.frames = [];
  for (const {index, png, name: extra} of result.visuals) {
    const name = extra ?? `route-${String(index).padStart(4, '0')}.png`;
    await fs.writeFile(path.join(output, name), Buffer.from(png, 'base64'));
    if (!extra) result.report.frames.push(name);
  }
  await fs.writeFile(path.join(output, 'trajectory.json'), JSON.stringify(result.report, null, 2) + '\n');
  process.stdout.write(JSON.stringify({
    status: result.report.status, samples: result.report.samples, frames: result.report.frames,
  }) + '\n');
} finally {
  if (page) await page.close();
  if (browser) await browser.release();
  await host.close();
}
