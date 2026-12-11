# SceneVerse-SA Reuse Lessons (Le)

## elv02_space_elevator
- Give coastal haze a finite vertical depth so a long harbor sightline can fade into mist while an upward launch shot still shows blue sky and distinct clouds.

## elv02_p2_qwen4_max
- Before judging silhouette/scale from renders, check bpy_build.json zones_failed/errors: in Blender 5.x a single removed API (Action.fcurves on slotted actions) or a 4-component value on a 3-D Vector socket silently deletes an entire hero zone, producing an all-red overlay that looks like a scale bug but is a build crash — use version-safe fcurve helpers and 3-component vector assignments, and when restoring geometry, pre-merge supported/stacked parts into ground-reaching parent meshes to keep BVH defect counts monotonic.

## elv02_p2_gpt62_astra
- When a foreground worker matches the reference in height but the surrounding platform obscures too much of the cabin, use the worker’s feet as the pivot for correcting the platform footprint.

## elv02_p2_gpt62_astra
- Match exhaust width and opacity against the hardware it obscures, then anchor the density field to the moving vent so the occlusion stays coherent across camera views.

## elv02_p2_minimax_m4
- Atmosphere should be authored as density lobes inside an existing volume-only object (shader math on Position) rather than as new plume meshes: plume meshes near the hero assets are counted by the BVH audit as floating/interpenetrating and trip the monotonic gate, whereas shader-only volumetrics add zero audit surface.
- When the render is geometrically aligned (edge IoU ~0.8) but SSIM is near zero and luma_delta is negative, the dominant error is missing bright volumetrics and albedo, not geometry — fix atmosphere and paint before touching placements.
- Any revision that must not regress the gate should state 'no new objects, no moved/resized instances' as a hard constraint in the instructions, and add surface detail through procedural material masks instead of extra mesh instances.

