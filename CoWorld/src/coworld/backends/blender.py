"""Native editable Blender Python (bpy) symmetric 6-method backend with Level-4 BVH & Cycles capture."""
import json
import py_compile
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from ..workspace import Failure, filehash, read, write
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

BLENDER_RUNNER = Path(__file__).resolve().parents[3] / 'runtime/blender/v5_runner.py'

PARAMETRIC_KIT_PY = '''"""CoWorld V5 generic multi-style parametric builders (native Blender Python / bpy)."""
import math
import bmesh
import bpy
from mathutils import Matrix, Vector


def _hex_to_rgba(hex_color):
    h = str(hex_color or '#b89f87').lstrip('#')
    if len(h) != 6:
        return (0.72, 0.62, 0.53, 1.0)
    return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0, 1.0)


def _make_material(name, hex_color, roughness=0.68, metallic=0.05):
    mat = bpy.data.materials.new(name)
    rgba = _hex_to_rgba(hex_color)
    mat.diffuse_color = rgba
    mat.use_nodes = True
    bsdf = next((n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if bsdf:
        if 'Base Color' in bsdf.inputs:
            bsdf.inputs['Base Color'].default_value = rgba
        if 'Roughness' in bsdf.inputs:
            bsdf.inputs['Roughness'].default_value = float(roughness)
        if 'Metallic' in bsdf.inputs:
            bsdf.inputs['Metallic'].default_value = float(metallic)
    return mat


def _add_box(name, size, center, mat, parent, collection, coworld_id):
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector((float(size[0]), float(size[1]), float(size[2]))), verts=bm.verts)
    bmesh.ops.translate(bm, vec=Vector((float(center[0]), float(center[1]), float(center[2]))), verts=bm.verts)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    obj.parent = parent
    obj['coworld_id'] = coworld_id
    collection.objects.link(obj)
    return obj


def _add_prism_roof(name, width, depth, height, base_y, mat, parent, collection, coworld_id):
    mesh = bpy.data.meshes.new(name)
    hw, hd = width / 2.0, depth / 2.0
    verts = [
        (-hw, base_y, -hd), (hw, base_y, -hd), (hw, base_y, hd), (-hw, base_y, hd),
        (0.0, base_y + height, -hd), (0.0, base_y + height, hd),
    ]
    faces = [
        (0, 1, 2, 3),
        (0, 4, 5, 3),
        (1, 2, 5, 4),
        (0, 1, 4),
        (2, 3, 5),
    ]
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    obj.parent = parent
    obj['coworld_id'] = coworld_id
    collection.objects.link(obj)
    return obj


def build_parametric(spec, proto, collection, root_origin):
    """Build an editable native Blender object hierarchy in CoWorld +Y-up local coordinates."""
    nid = spec['id']
    s = [spec['size'][i] * spec['scale'][i] for i in range(3)]
    style = (proto or {}).get('parametric') or {}
    v = spec.get('variation') or {}
    primary = v.get('primary_color') or style.get('primary_color') or '#b89f87'
    trim = v.get('trim_color') or style.get('trim_color') or '#e6dfd3'
    accent = v.get('accent_color') or style.get('accent_color') or '#4a5c68'
    rough = min(0.95, max(0.25, 0.68 + float(v.get('weathering') or 0.15) * 0.25))
    metallic = 0.65 if style.get('material_family') == 'metal' else 0.05

    mat_main = _make_material(f'{nid}_main', primary, roughness=rough, metallic=metallic)
    mat_trim = _make_material(f'{nid}_trim', trim, roughness=0.72, metallic=0.05)
    mat_accent = _make_material(f'{nid}_accent', accent, roughness=0.55, metallic=0.1)

    anchor = bpy.data.objects.new(nid, None)
    anchor.parent = root_origin
    anchor.location = Vector((float(spec['base'][0]), float(spec['base'][1]), float(spec['base'][2])))
    anchor.rotation_euler = (0.0, math.radians(float(spec.get('yaw') or 0.0)), 0.0)
    anchor['coworld_id'] = nid
    collection.objects.link(anchor)

    archetype = style.get('archetype') or 'prop_solid'
    roof_style = v.get('roof_style')
    if not roof_style or roof_style == 'default':
        roof_style = 'flat' if archetype == 'flat_building' else 'pitched'

    if archetype in ('pitched_building', 'flat_building', 'hip_building'):
        roof_h = min(0.35, s[1] * 0.08) if roof_style == 'flat' else min(s[1] * 0.30, max(0.8, s[0] * 0.32))
        body_h = max(0.5, s[1] - roof_h)
        _add_box(f'{nid}_body', (s[0], body_h, s[2]), (0.0, body_h / 2.0, 0.0), mat_main, anchor, collection, nid)
        if roof_style == 'flat':
            _add_box(f'{nid}_parapet', (s[0], roof_h, s[2]), (0.0, body_h + roof_h / 2.0, 0.0), mat_trim, anchor, collection, nid)
        else:
            _add_prism_roof(f'{nid}_roof', s[0], s[2], roof_h, body_h, mat_accent, anchor, collection, nid)
    elif archetype == 'furniture_set':
        top_h = max(0.06, s[1] * 0.14)
        _add_box(f'{nid}_top', (s[0], top_h, s[2]), (0.0, s[1] - top_h / 2.0, 0.0), mat_main, anchor, collection, nid)
        leg_h = max(0.1, s[1] - top_h)
        for sx in (-0.42, 0.42):
            for sz in (-0.42, 0.42):
                _add_box(
                    f'{nid}_leg_{sx}_{sz}',
                    (0.08, leg_h, 0.08),
                    (sx * s[0], leg_h / 2.0, sz * s[2]),
                    mat_accent, anchor, collection, nid,
                )
    elif archetype == 'tree_foliage':
        trunk_h = s[1] * 0.42
        _add_box(f'{nid}_trunk', (s[0] * 0.22, trunk_h, s[2] * 0.22), (0.0, trunk_h / 2.0, 0.0), mat_trim, anchor, collection, nid)
        crown_h = s[1] - trunk_h
        _add_box(f'{nid}_crown', (s[0], crown_h, s[2]), (0.0, trunk_h + crown_h / 2.0, 0.0), mat_main, anchor, collection, nid)
    else:
        _add_box(f'{nid}_solid', (s[0], s[1], s[2]), (0.0, s[1] / 2.0, 0.0), mat_main, anchor, collection, nid)
    return anchor
'''


def _compute_mask_coverage(mask_paths: dict[str, str], id_palette: dict[str, list[int]]) -> dict[str, dict]:
    """Compute exact per-node pixel count, visible view count and coverage ratio from Blender instance masks."""
    stats = {nid: {'pixels': 0, 'views': 0, 'coverage_ratio': 0.0} for nid in id_palette}
    total_pixels_all = 0
    for mpath in mask_paths.values():
        p = Path(mpath)
        if not p.is_file():
            continue
        arr = np.asarray(Image.open(p).convert('RGB'), dtype=np.int16)
        total_pixels_all += arr.shape[0] * arr.shape[1]
        for nid, rgb in id_palette.items():
            # Allow tiny 2-level tolerance for PNG quantization.
            match = np.all(np.abs(arr - np.array(rgb, dtype=np.int16)) <= 2, axis=-1)
            px = int(match.sum())
            if px > 0:
                stats[nid]['pixels'] += px
                stats[nid]['views'] += 1
    for nid, row in stats.items():
        if total_pixels_all > 0:
            row['coverage_ratio'] = round(row['pixels'] / total_pixels_all, 6)
    return stats


class BlenderNativeBackend:
    """Symmetric native Blender Python (bpy) implementation of the 6-method SceneBackend contract."""

    backend = 'blender'

    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or {}
        self.blender_bin = shutil.which(self.cfg.get('blender_binary', 'blender'))

    def _require_blender(self) -> str:
        if not self.blender_bin:
            raise Failure('missing_backend', 'Blender executable not found on PATH')
        return self.blender_bin

    def _run_blender(self, args: list[str], log_path: Path, timeout_s: int = 300) -> None:
        blender = self._require_blender()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            blender, '-b', '-t', '2', '--factory-startup', '--disable-autoexec',
            '--python-exit-code', '1', '--python', str(BLENDER_RUNNER), '--', *args,
        ]
        with log_path.open('w', encoding='utf-8') as fh:
            proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, timeout=timeout_s)
        if proc.returncode != 0:
            tail = log_path.read_text(encoding='utf-8', errors='replace')[-1200:]
            raise Failure('blender_failed', f'Blender failed (rc={proc.returncode}): {tail}')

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
        assets_dir = ws / 'assets'
        assets_dir.mkdir(parents=True, exist_ok=True)
        (assets_dir / '__init__.py').write_text('', encoding='utf-8')
        kit_path = assets_dir / 'parametric_kit.py'
        kit_path.write_text(PARAMETRIC_KIT_PY, encoding='utf-8')

        compiled: dict[str, str] = {}
        hashes: dict[str, str] = {}
        for proto in ir.prototypes:
            if proto.authoring_mode != 'parametric':
                continue
            rel = f'assets/{proto.id}.py'
            target = ws / rel
            meta = repr(proto.model_dump())
            code = (
                "from assets.parametric_kit import build_parametric\n"
                f"PROTOTYPE_SPEC = {meta}\n\n"
                "def build(instance_spec, collection, root_origin):\n"
                "    return build_parametric(instance_spec, PROTOTYPE_SPEC, collection, root_origin)\n"
            )
            target.write_text(code, encoding='utf-8')
            compiled[proto.id] = rel
            hashes[proto.id] = filehash(target)

        return CompileResult(
            backend=self.backend,
            compiled_prototypes=compiled,
            source_hashes=hashes,
            shared_library='assets/parametric_kit.py',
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

        for proto in ir.prototypes:
            if proto.authoring_mode == 'parametric':
                continue
            rel = f'assets/{proto.id}.py'
            target = ws / rel
            if proto.id in custom:
                target.write_text(custom[proto.id], encoding='utf-8')
            elif not target.exists():
                meta = repr(proto.model_dump())
                stub = (
                    "from assets.parametric_kit import build_parametric\n"
                    f"PROTOTYPE_SPEC = {meta}\n\n"
                    "def build(instance_spec, collection, root_origin):\n"
                    "    return build_parametric(instance_spec, PROTOTYPE_SPEC, collection, root_origin)\n"
                )
                target.write_text(stub, encoding='utf-8')
            proto_refs[proto.id] = {'source_ref': rel, 'source_sha256': filehash(target)}

        ordered = ir.validate_tree(plan)
        leaves = [n for n in ordered if n.authoring_mode != 'group']
        zones = {r.id: r.zone for r in plan.regions}
        imports = [f"from assets import {p.id} as proto_{idx}" for idx, p in enumerate(ir.prototypes)]
        builders_map = '{\n' + '\n'.join(f"    {p.id!r}: proto_{idx}.build," for idx, p in enumerate(ir.prototypes)) + '\n}'
        bg_rgb = (0.35, 0.34, 0.33, 1.0) if ir.interior else (0.52, 0.65, 0.84, 1.0)

        scene_py = '\n'.join([
            '"""Editable native Blender Python scene entrypoint generated by CoWorld V5."""',
            'import math',
            'import bpy',
            'from mathutils import Matrix',
            *imports,
            '',
            f'BUILDERS = {builders_map}',
            f'ZONES = {zones!r}',
            f'INSTANCES = {[n.model_dump() for n in leaves]!r}',
            '',
            'def build_scene(scene):',
            '    world = scene.world = bpy.data.worlds.new("CoWorldV5World")',
            '    world.use_nodes = True',
            f'    world.node_tree.nodes.get("Background").inputs[0].default_value = {bg_rgb!r}',
            '    sun_data = bpy.data.lights.new("Sun", "SUN")',
            '    sun_data.energy = 3.0',
            '    sun_obj = bpy.data.objects.new("Sun", sun_data)',
            '    sun_obj.rotation_euler = (0.65, 0.15, 0.45)',
            '    scene.collection.objects.link(sun_obj)',
            '    origin = bpy.data.objects.new("CoWorld_Y_Up", None)',
            '    origin.matrix_world = Matrix.Rotation(math.pi / 2.0, 4, "X")',
            '    scene.collection.objects.link(origin)',
            '    collections = {}',
            '    for zname in sorted(set(ZONES.values())):',
            '        col = bpy.data.collections.new(zname)',
            '        scene.collection.children.link(col)',
            '        collections[zname] = col',
            '    mounted = []',
            '    for inst in INSTANCES:',
            '        fn = BUILDERS.get(inst["prototype_id"])',
            '        if fn is None:',
            '            continue',
            '        col = collections.get(ZONES.get(inst["region"]), scene.collection)',
            '        fn(inst, col, origin)',
            '        mounted.append(inst["id"])',
            '    return {"mounted": mounted}',
            '',
        ])
        (ws / 'scene_main.py').write_text(scene_py, encoding='utf-8')
        write(ws / 'world-ir-meta.json', {
            'ir_sha256': ir.fingerprint(),
            'expected_nodes': [n.id for n in leaves],
            'exempt_pairs': [
                sorted([rel.subject, rel.target])
                for rel in ir.spatial_relations
                if rel.relation in ('embedded_in', 'floats_on', 'attached_to', 'contained_in', 'passes_through')
            ],
        })

        # Build native .blend immediately if Blender is available.
        if self.blender_bin:
            self._run_blender(['build', str(ws.resolve()), str((ws / 'build.json').resolve())], ws / 'build.log')

        return AssembleResult(
            backend=self.backend,
            workspace=str(ws),
            entrypoint='scene_main.py',
            mounted_nodes=[n.id for n in leaves],
            prototype_refs=proto_refs,
            ir_sha256=ir.fingerprint(),
        )

    def validate_gates(self, workspace: Path, out_dir: Path, *, ir: WorldIR | None = None) -> GateResult:
        ws = Path(workspace).resolve()
        out = Path(out_dir).resolve()
        out.mkdir(parents=True, exist_ok=True)
        checks: dict[str, dict] = {}
        errors: list[str] = []

        # 1. Python syntax verification across all native .py modules.
        py_files = sorted(ws.rglob('*.py'))
        syntax_errors = []
        for pf in py_files:
            try:
                py_compile.compile(str(pf), doraise=True)
            except py_compile.PyCompileError as exc:
                syntax_errors.append(str(exc))
        checks['py_syntax'] = {'status': 'pass' if not syntax_errors else 'fail', 'files': len(py_files), 'errors': syntax_errors}
        errors.extend(syntax_errors)

        l4 = {'status': 'unverified', 'conflicts': []}
        if not syntax_errors and self.blender_bin:
            if not (ws / 'scene.blend').is_file():
                self._run_blender(['build', str(ws), str((out / 'build.json'))], out / 'build.log')
            spec_path = ws / 'world-ir-meta.json'
            if ir is not None:
                spec_path = out / 'validate-spec.json'
                leaves = [n.id for n in ir.nodes if n.authoring_mode != 'group']
                exempt = [
                    sorted([rel.subject, rel.target])
                    for rel in ir.spatial_relations
                    if rel.relation in ('embedded_in', 'floats_on', 'attached_to', 'contained_in', 'passes_through')
                ]
                write(spec_path, {'expected_nodes': leaves, 'exempt_pairs': exempt})
            val_report = out / 'blender-validate.json'
            self._run_blender(['validate', str(ws), str(spec_path), str(val_report)], out / 'validate.log')
            data = read(val_report)
            checks['blender_reopen_and_bvh'] = data
            l4 = data['l4_mesh_check']
            if data['status'] != 'pass':
                if data.get('missing_nodes'):
                    errors.append(f"missing_nodes: {data['missing_nodes']}")
                if l4.get('conflicts'):
                    errors.append(f"l4_mesh_conflicts: {len(l4['conflicts'])}")
        elif not self.blender_bin:
            checks['blender_reopen_and_bvh'] = {'status': 'unverified', 'reason': 'blender binary unavailable'}

        report = GateResult(backend=self.backend, passed=len(errors) == 0, checks=checks, l4_mesh_check=l4, errors=errors)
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
        width: int = 256,
        height: int = 192,
        samples: int = 6,
    ) -> CaptureBundle:
        ws = Path(workspace).resolve()
        out = Path(out_dir).resolve()
        out.mkdir(parents=True, exist_ok=True)
        if cameras is None and ir is not None:
            mode, cams = build_inspection_cameras(ir, interior=interior, hero_target=hero_target)
        else:
            mode = 'hero_multiview' if hero_target else ('interior_ring' if interior else 'exterior')
            cams = list(cameras or [])

        rgb_paths: dict[str, str] = {}
        mask_paths: dict[str, str] = {}
        coverage: dict[str, dict] = {}

        if self.blender_bin and (ws / 'scene.blend').is_file() and cams:
            req_path = out / 'capture-request.json'
            cap_report = out / 'blender-capture.json'
            write(req_path, {
                'cameras': [c.model_dump() for c in cams],
                'width': width,
                'height': height,
                'samples': samples,
            })
            self._run_blender(['capture', str(ws), str(req_path), str(out), str(cap_report)], out / 'capture.log')
            data = read(cap_report)
            rgb_paths = data['rgb_paths']
            mask_paths = data['mask_paths']
            coverage = _compute_mask_coverage(mask_paths, data['id_palette'])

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
        for item in sorted(ws.rglob('*')):
            if not item.is_file() or '__pycache__' in item.parts or item.suffix == '.pyc':
                continue
            rel = item.relative_to(ws)
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(item, target)

        unverified = []
        status = 'reopened'
        blend_path = dest / 'scene.blend'
        if self.blender_bin and blend_path.is_file():
            reopen_report = dest / 'reopen.json'
            self._run_blender(['reopen', str(blend_path), str(reopen_report)], dest / 'reopen.log')
            if read(reopen_report).get('status') != 'pass':
                status = 'failed'
        else:
            unverified.append('blender_isolated_reopen')

        artifacts = sorted(str(p.relative_to(dest)) for p in dest.rglob('*') if p.is_file() and p.name != 'manifest.json')
        hashes = {rel: filehash(dest / rel) for rel in artifacts}
        manifest = DeliverableManifest(
            backend=self.backend,
            status=status,
            deliverable_dir=str(dest),
            primary_file='scene.blend' if blend_path.is_file() else 'scene_main.py',
            artifacts=artifacts,
            hashes=hashes,
            unverified=unverified,
        )
        write(dest / 'manifest.json', manifest.model_dump())
        return manifest
