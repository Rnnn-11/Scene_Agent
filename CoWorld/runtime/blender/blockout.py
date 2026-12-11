"""Native Blender representation probe, not a finished scene generator."""
import json
import sys
from pathlib import Path

import bpy

args = sys.argv[sys.argv.index('--') + 1:]
mode, spec_path, blend_path, report_path = args
spec = json.loads(Path(spec_path).read_text())
if mode == 'create':
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)
    for region in spec['regions']:
        bpy.ops.mesh.primitive_cube_add(size=1)
        obj = bpy.context.object
        obj.name = region['id']
        # Native plans are Y-up; Blender is Z-up (right-handed rotation).
        x, y, z = region['center']
        w, h, d = region['extents']
        obj.location = (x, -z, y)
        obj.dimensions = (w, d, h)
        obj['coworld_region'] = region['id']
        obj['representation'] = 'region_bounds_only'
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(Path(blend_path).resolve()))
elif mode == 'reopen':
    bpy.ops.wm.open_mainfile(filepath=str(Path(blend_path).resolve()))
else:
    raise ValueError(mode)
objects = {o.get('coworld_region'): o for o in bpy.context.scene.objects if o.get('coworld_region')}
findings = []
for region in spec['regions']:
    obj = objects.get(region['id'])
    expected = [region['extents'][i] for i in (0, 2, 1)]
    center = [region['center'][0], -region['center'][2], region['center'][1]]
    ok = obj is not None and all(abs(a-b) < 1e-5 for a,b in zip(obj.dimensions,expected))
    ok = ok and all(abs(a-b) < 1e-5 for a,b in zip(obj.location,center))
    findings.append({'region': region['id'], 'status': 'pass' if ok else 'fail',
                     'dimensions': list(obj.dimensions) if obj else None})
Path(report_path).write_text(json.dumps({'blender': bpy.app.version_string, 'mode': mode,
    'status': 'pass' if all(f['status']=='pass' for f in findings) else 'fail',
    'findings': findings, 'unverified': ['appearance', 'motion', 'camera clearance', 'prompt fulfillment'],
    'capabilities': ['native .blend save/reopen', 'independent region objects', 'region scale measurement']}, indent=2))
