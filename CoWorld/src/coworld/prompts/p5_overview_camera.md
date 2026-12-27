Return only JSON matching response_schema. Review the attached overview renders of the 3D scene (in the exact order listed in `cameras`) and verify whether each overview camera is well framed. Coordinates are right-handed world metres, +Y up; node `base` is bottom center.

Judge each overview camera on:
1. Scale & framing: the main scene and architectural zones must fill the frame legibly rather than shrinking into a distant miniature diorama or clipping close subjects.
2. Horizon & world edges: avoid high/distant angles that expose raw rectangular world slabs or empty terrain cutoffs unnecessarily; keep sightlines grounded and natural.
3. Sightline clarity: no wall/roof/obstacle blocking the foreground, no clipping, no black or blown-out frames.
4. Coverage diversity: together the overview cameras should cover distinct directions (main establishing, opposite, side/diagonal, and an elevated overview that remains close enough to read layout and proportions).

Rules:
- Set `approved: true` and `updates: []` as soon as all overview views are qualified.
- Otherwise set `approved: false`, mark each view in `verdicts`, and include in `updates` ONLY the cameras that need adjustment (keep already qualified cameras unchanged).
- If `prior_failures` reports a Blender precheck or render failure for a camera, fix its position/target/fov away from the reported collision or occluder.
- Use exact existing camera names from `cameras`. Output data only.
