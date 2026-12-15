"""Three.js symmetric 6-method backend implementing multi-style parametric compilation, assembly and gates."""
import json
import subprocess
from pathlib import Path

from ..capture import Capture
from ..scene_adapter import ThreeSceneAdapter
from ..workspace import Failure, copy_source, filehash, read, write
from ..world.ir import WorldIR
from ..world.massing import save_ir_whitebox
from .base import (
    AssembleResult,
    CameraSpec,
    CaptureBundle,
    CompileResult,
    DeliverableManifest,
    GateResult,
    build_inspection_cameras,
)

PARAMETRIC_KIT_JS = """// CoWorld V5 generic multi-style parametric builders (Three.js, scene-agnostic).
export function buildParametric(THREE, spec, proto) {
  const group = new THREE.Group();
  group.name = spec.id;
  const s = [spec.size[0] * spec.scale[0], spec.size[1] * spec.scale[1], spec.size[2] * spec.scale[2]];
  const style = (proto && proto.parametric) || {};
  const v = spec.variation || {};
  const primary = v.primary_color || style.primary_color || '#b89f87';
  const trim = v.trim_color || style.trim_color || '#e6dfd3';
  const accent = v.accent_color || style.accent_color || '#4a5c68';
  const rough = Math.min(0.95, Math.max(0.25, 0.68 + (v.weathering || 0.15) * 0.25));
  const matMain = new THREE.MeshStandardMaterial({ color: primary, roughness: rough, metalness: style.material_family === 'metal' ? 0.65 : 0.05 });
  const matTrim = new THREE.MeshStandardMaterial({ color: trim, roughness: 0.72, metalness: 0.05 });
  const matAccent = new THREE.MeshStandardMaterial({ color: accent, roughness: 0.55, metalness: 0.1 });

  const archetype = style.archetype || 'prop_solid';
  const roofStyle = (v.roof_style && v.roof_style !== 'default') ? v.roof_style : (
    archetype === 'flat_building' ? 'flat' : archetype === 'hip_building' ? 'hip' : 'pitched'
  );

  if (archetype === 'pitched_building' || archetype === 'flat_building' || archetype === 'hip_building') {
    const roofH = roofStyle === 'flat' ? Math.min(0.35, s[1] * 0.08) : Math.min(s[1] * 0.32, Math.max(1.0, s[0] * 0.35));
    const bodyH = Math.max(0.5, s[1] - roofH);
    const body = new THREE.Mesh(new THREE.BoxGeometry(s[0], bodyH, s[2]), matMain);
    body.position.y = bodyH / 2;
    body.castShadow = body.receiveShadow = true;
    group.add(body);

    // Base plinth
    const plinthH = Math.min(0.45, bodyH * 0.12);
    const plinth = new THREE.Mesh(new THREE.BoxGeometry(s[0] + 0.08, plinthH, s[2] + 0.08), matTrim);
    plinth.position.y = plinthH / 2;
    group.add(plinth);

    // Roof silhouette
    if (roofStyle === 'flat') {
      const parapet = new THREE.Mesh(new THREE.BoxGeometry(s[0] + 0.12, roofH, s[2] + 0.12), matTrim);
      parapet.position.y = bodyH + roofH / 2;
      group.add(parapet);
    } else if (roofStyle === 'hip') {
      const roof = new THREE.Mesh(new THREE.ConeGeometry(Math.max(s[0], s[2]) * 0.72, roofH, 4), matAccent);
      roof.rotation.y = Math.PI / 4;
      roof.position.y = bodyH + roofH / 2;
      group.add(roof);
    } else {
      const roof = new THREE.Mesh(new THREE.CylinderGeometry(0.02, Math.max(s[0], s[2]) * 0.72, roofH, 4), matAccent);
      roof.rotation.y = Math.PI / 4;
      roof.position.y = bodyH + roofH / 2;
      group.add(roof);
    }

    // Window bays across front and back facades so rear views are also articulated.
    const bays = Math.max(1, Math.min(8, v.window_bays || Math.round(s[0] / 1.8)));
    const floors = Math.max(1, Math.min(6, v.floors || Math.round(bodyH / 3.0)));
    const winColor = v.interior_hint === 'warm_lit' ? '#d9a45b' : '#24303c';
    const matWin = new THREE.MeshStandardMaterial({ color: winColor, roughness: 0.25, metalness: 0.1 });
    for (const side of [-1, 1]) {
      for (let f = 0; f < floors; f++) {
        const wy = plinthH + (f + 0.55) * ((bodyH - plinthH) / floors);
        for (let b = 0; b < bays; b++) {
          const wx = -s[0] / 2 + (b + 0.5) * (s[0] / bays);
          const pane = new THREE.Mesh(new THREE.BoxGeometry(Math.min(0.9, s[0] / (bays * 1.9)), 1.1, 0.08), matWin);
          pane.position.set(wx, wy, side * (s[2] / 2 + 0.01));
          group.add(pane);
        }
      }
    }
  } else if (archetype === 'tree_foliage') {
    const trunkH = s[1] * 0.42;
    const trunk = new THREE.Mesh(new THREE.CylinderGeometry(s[0] * 0.09, s[0] * 0.14, trunkH, 8), matTrim);
    trunk.position.y = trunkH / 2;
    group.add(trunk);
    const crown = new THREE.Mesh(new THREE.DodecahedronGeometry(Math.max(s[0], s[2]) * 0.45, 1), matMain);
    crown.position.y = trunkH + (s[1] - trunkH) * 0.45;
    group.add(crown);
  } else if (archetype === 'lamp_fixture') {
    const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.05, 0.09, s[1] * 0.85, 8), matAccent);
    pole.position.y = s[1] * 0.425;
    group.add(pole);
    const head = new THREE.Mesh(new THREE.SphereGeometry(Math.max(0.14, s[0] * 0.35), 10, 8), matTrim);
    head.position.y = s[1] * 0.9;
    group.add(head);
  } else if (archetype === 'furniture_set') {
    const top = new THREE.Mesh(new THREE.BoxGeometry(s[0], Math.max(0.08, s[1] * 0.15), s[2]), matMain);
    top.position.y = s[1] * 0.85;
    group.add(top);
    for (const sx of [-0.42, 0.42]) {
      for (const sz of [-0.42, 0.42]) {
        const leg = new THREE.Mesh(new THREE.BoxGeometry(0.08, s[1] * 0.82, 0.08), matAccent);
        leg.position.set(sx * s[0], s[1] * 0.41, sz * s[2]);
        group.add(leg);
      }
    }
  } else {
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(s[0], s[1], s[2]), matMain);
    mesh.position.y = s[1] / 2;
    mesh.castShadow = mesh.receiveShadow = true;
    group.add(mesh);
  }
  return group;
}
"""


def _node_check(path: Path) -> tuple[bool, str]:
    proc = subprocess.run(['node', '--check', str(path)], capture_output=True, text=True, timeout=30)
    return proc.returncode == 0, (proc.stderr or proc.stdout).strip()


class ThreeJSBackend:
    """Symmetric Three.js implementation of the 6-method SceneBackend contract."""

    backend = 'threejs'

    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or {}

    def render_proxy(self, ir: WorldIR, plan, out_dir: Path, *, cameras=None) -> dict:
        out_dir = Path(out_dir)
        files = save_ir_whitebox(out_dir, ir, plan, cameras=cameras)
        return {
            'backend': self.backend,
            'obj': str(files[0]),
            'review': str(files[1]),
            'summary': read(files[1]),
        }

    def compile_parametric(self, ir: WorldIR, plan, workspace: Path) -> CompileResult:
        ws = Path(workspace)
        proto_dir = ws / 'src/prototypes'
        proto_dir.mkdir(parents=True, exist_ok=True)
        kit_path = proto_dir / 'parametric_kit.js'
        kit_path.write_text(PARAMETRIC_KIT_JS, encoding='utf-8')

        compiled: dict[str, str] = {}
        hashes: dict[str, str] = {}
        for proto in ir.prototypes:
            if proto.authoring_mode != 'parametric':
                continue
            rel = f'src/prototypes/{proto.id}.js'
            target = ws / rel
            meta = json.dumps(proto.model_dump(), ensure_ascii=False, sort_keys=True)
            code = (
                "import { buildParametric } from './parametric_kit.js';\n"
                f"export const prototypeSpec = {meta};\n"
                "export function build(THREE, instanceSpec) {\n"
                "  return buildParametric(THREE, instanceSpec, prototypeSpec);\n"
                "}\n"
            )
            target.write_text(code, encoding='utf-8')
            compiled[proto.id] = rel
            hashes[proto.id] = filehash(target)

        return CompileResult(
            backend=self.backend,
            compiled_prototypes=compiled,
            source_hashes=hashes,
            shared_library='src/prototypes/parametric_kit.js',
        )

    def assemble(
        self,
        ir: WorldIR,
        plan,
        workspace: Path,
        custom_sources: dict[str, str] | None = None,
    ) -> AssembleResult:
        ws = Path(workspace)
        ws.mkdir(parents=True, exist_ok=True)
        custom = custom_sources or {}
        comp = self.compile_parametric(ir, plan, ws)

        proto_refs: dict[str, dict[str, str]] = {}
        for pid, rel in comp.compiled_prototypes.items():
            proto_refs[pid] = {'source_ref': rel, 'source_sha256': comp.source_hashes[pid]}

        # Write native hero_code / motion_code modules into backend workspace; IR holds only ref + sha256.
        for proto in ir.prototypes:
            if proto.authoring_mode == 'parametric':
                continue
            rel = f'src/prototypes/{proto.id}.js'
            target = ws / rel
            if proto.id in custom:
                target.write_text(custom[proto.id], encoding='utf-8')
            elif not target.exists():
                # Fallback clean stub module so assembly never breaks before Hero authoring completes.
                meta = json.dumps(proto.model_dump(), ensure_ascii=False, sort_keys=True)
                stub = (
                    "import { buildParametric } from './parametric_kit.js';\n"
                    f"export const prototypeSpec = {meta};\n"
                    "export function build(THREE, instanceSpec) {\n"
                    "  const root = buildParametric(THREE, instanceSpec, prototypeSpec);\n"
                    "  if (prototypeSpec.authoring_mode === 'motion_code') {\n"
                    "    const baseZ = instanceSpec.base[2];\n"
                    "    root.userData.update = (t) => { root.position.z = baseZ + Math.sin(t * 0.5) * 0.5; };\n"
                    "  }\n"
                    "  return root;\n"
                    "}\n"
                )
                target.write_text(stub, encoding='utf-8')
            proto_refs[proto.id] = {'source_ref': rel, 'source_sha256': filehash(target)}

        ordered = ir.validate_tree(plan)
        leaves = [n for n in ordered if n.authoring_mode != 'group']
        imports = []
        registry_lines = []
        for idx, proto in enumerate(ir.prototypes):
            rel = proto_refs[proto.id]['source_ref']
            imports.append(f"import {{ build as build_{idx} }} from './prototypes/{Path(rel).name}';")
            registry_lines.append(f"  {json.dumps(proto.id)}: build_{idx},")

        zones = {r.id: r.zone for r in plan.regions}
        _, cams = build_inspection_cameras(ir, interior=ir.interior)
        plan_payload = {
            'zones': [{'name': r.zone, 'bbox': {'center': r.center, 'extents': r.extents}} for r in plan.regions],
            'cameras': [{'name': c.name, 'position': c.position, 'lookAt': c.target, 'fov': c.fov} for c in cams],
            'acceptance': [{'id': a.id, 'text': a.text} for a in plan.acceptance],
        }
        write(ws / 'plan.json', plan_payload)
        write(ws / 'spec.json', {'style': ir.style, 'interior': ir.interior, 'constraints': {'must_have': []}})

        nodes_json = json.dumps([n.model_dump() for n in leaves], ensure_ascii=False)
        zones_json = json.dumps(zones, ensure_ascii=False)
        cams_json = json.dumps(plan_payload['cameras'], ensure_ascii=False)
        scene_js = '\n'.join([
            *imports,
            'const BUILDERS = {',
            *registry_lines,
            '};',
            f'const INSTANCES = {nodes_json};',
            f'const ZONES = {zones_json};',
            f'const CAMERAS = {cams_json};',
            '',
            'export function createScene({ THREE }) {',
            '  const scene = new THREE.Scene();',
            '  scene.userData.scene_id = "coworld-v5";',
            '  const hemi = new THREE.HemisphereLight(0xdce8ff, 0x5c5346, 0.85);',
            '  scene.add(hemi);',
            '  const sun = new THREE.DirectionalLight(0xfff1d6, 1.8);',
            '  sun.position.set(18, 24, 14);',
            '  scene.add(sun);',
            '  const zoneGroups = new Map();',
            '  for (const zname of new Set(Object.values(ZONES))) {',
            '    const zg = new THREE.Group();',
            '    zg.name = zname;',
            '    zg.userData.c3d_zone = zname;',
            '    scene.add(zg);',
            '    zoneGroups.set(zname, zg);',
            '  }',
            '  const updates = [];',
            '  for (const inst of INSTANCES) {',
            '    const fn = BUILDERS[inst.prototype_id];',
            '    if (!fn) continue;',
            '    const obj = fn(THREE, inst);',
            '    const anchor = new THREE.Group();',
            '    anchor.name = inst.id;',
            '    anchor.position.fromArray(inst.base);',
            '    anchor.rotation.y = (inst.yaw || 0) * Math.PI / 180;',
            '    anchor.userData.coworldId = inst.id;',
            '    anchor.add(obj);',
            '    (zoneGroups.get(ZONES[inst.region]) || scene).add(anchor);',
            '    if (typeof obj.userData?.update === "function") updates.push((t, dt) => obj.userData.update(t, dt));',
            '  }',
            '  return { scene, cameras: CAMERAS, update(t, dt) { updates.forEach((fn) => fn(t, dt)); } };',
            '}',
            '',
        ])
        entry = ws / 'src/scene.js'
        entry.parent.mkdir(parents=True, exist_ok=True)
        entry.write_text(scene_js, encoding='utf-8')

        return AssembleResult(
            backend=self.backend,
            workspace=str(ws),
            entrypoint='src/scene.js',
            mounted_nodes=[n.id for n in leaves],
            prototype_refs=proto_refs,
            ir_sha256=ir.fingerprint(),
        )

    def validate_gates(self, workspace: Path, out_dir: Path, *, ir: WorldIR | None = None) -> GateResult:
        ws = Path(workspace)
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        checks: dict[str, dict] = {}
        errors: list[str] = []

        # 1. Syntax check every JS module in workspace.
        syntax_errors = []
        js_files = sorted(ws.rglob('*.js'))
        for jf in js_files:
            ok, msg = _node_check(jf)
            if not ok:
                syntax_errors.append(f'{jf.relative_to(ws)}: {msg}')
        checks['js_syntax'] = {'status': 'pass' if not syntax_errors else 'fail', 'files': len(js_files), 'errors': syntax_errors}
        errors.extend(syntax_errors)

        # 2. If full 3DCodeVerse harness config is available, run native ThreeSceneAdapter gates.
        l4 = {'status': 'unverified', 'conflicts': []}
        if self.cfg.get('verse') and Path(self.cfg['verse']).exists() and not syntax_errors:
            native = ThreeSceneAdapter(self.cfg).validate(ws, out)
            checks.update(native)
            for tool, res in native.items():
                if res.get('status') != 'pass':
                    errors.append(f'{tool}: {res.get("status")}')
            if 'check-placement' in native:
                l4 = {
                    'status': 'verified' if native['check-placement'].get('status') == 'pass' else 'failed',
                    'source': '3dcodeverse_check_placement',
                    'conflicts': [],
                }
        else:
            checks['native_harness'] = {'status': 'unverified', 'reason': 'verse harness not configured'}

        passed = len(errors) == 0
        report = GateResult(backend=self.backend, passed=passed, checks=checks, l4_mesh_check=l4, errors=errors)
        write(out / 'v5-gates.json', report.model_dump())
        return report

    def capture_views_and_masks(
        self,
        workspace: Path,
        out_dir: Path,
        *,
        ir: WorldIR | None = None,
        cameras: list[CameraSpec] | None = None,
        interior: bool = False,
        hero_target: str | None = None,
    ) -> CaptureBundle:
        ws = Path(workspace)
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        if cameras is None and ir is not None:
            mode, cams = build_inspection_cameras(ir, interior=interior, hero_target=hero_target)
        else:
            mode = 'hero_multiview' if hero_target else ('interior_ring' if interior else 'exterior')
            cams = list(cameras or [])

        rgb_paths: dict[str, str] = {}
        mask_paths: dict[str, str] = {}
        coverage: dict[str, dict] = {}
        if self.cfg.get('verse') and self.cfg.get('solar_profile'):
            profile = {**self.cfg['solar_profile'], 'mode': 'survey', 'frames': max(1, len(cams))}
            manifest = Capture(self.cfg).export(ws, out, 'v5-capture', profile=profile)
            for idx, ref in enumerate(manifest.get('rgb', [])):
                rgb_paths[f'view_{idx}'] = str(out / Path(ref['path']).name)
            for idx, ref in enumerate(manifest.get('instance_masks', [])):
                mask_paths[f'view_{idx}'] = str(out / Path(ref['path']).name)
            for row in manifest.get('coverage', []):
                oid = row.get('object_id') or row.get('id')
                if oid:
                    coverage[oid] = {'pixels': int(row.get('pixels', 0)), 'views': int(row.get('views', 1)), 'coverage_ratio': float(row.get('ratio', 0.0))}

        bundle = CaptureBundle(
            backend=self.backend,
            capture_mode=mode,
            cameras=cams,
            rgb_paths=rgb_paths,
            mask_paths=mask_paths,
            coverage=coverage,
            out_dir=str(out),
        )
        write(out / 'capture-bundle.json', bundle.model_dump())
        return bundle

    def export_deliverable(self, workspace: Path, out_dir: Path) -> DeliverableManifest:
        ws = Path(workspace).resolve()
        dest = Path(out_dir).resolve()
        dest.mkdir(parents=True, exist_ok=True)
        reopen_ws = dest / 'workspace'
        copy_source(ws, reopen_ws)
        gate = self.validate_gates(reopen_ws, dest / 'reopen-gates')
        artifacts = sorted(str(p.relative_to(dest)) for p in reopen_ws.rglob('*') if p.is_file())
        hashes = {rel: filehash(dest / rel) for rel in artifacts}
        unverified = []
        if gate.checks.get('native_harness', {}).get('status') == 'unverified':
            unverified.append('runtime_webgl_reopen')
        manifest = DeliverableManifest(
            backend=self.backend,
            status='reopened' if gate.passed else 'failed',
            deliverable_dir=str(dest),
            primary_file='workspace/src/scene.js',
            artifacts=artifacts,
            hashes=hashes,
            unverified=unverified,
        )
        write(dest / 'manifest.json', manifest.model_dump())
        return manifest
