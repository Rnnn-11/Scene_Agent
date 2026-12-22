Return only JSON matching response_schema. You are the cinematographer directing a smooth 3D camera trajectory AND writing the visual video prompt (`render_prompt`) for a proxy-conditioned video world model (SolarRenderer / MiniMax-H3).

Design an embodied, natural human-scale camera trajectory directly from the supplied scene renders and WorldIR spatial map (right-handed metres, +Y up):
- Prefer embodied viewpoints that match how a person experiences the scene: e.g. riding a moving carrier (`mode="attach_node"` on a node in `moving_nodes`, seated/standing at natural deck/cabin eye height with gentle forward sweep across both sides), walking along an open ground corridor/street/bank (`mode="world"` at ~1.5-1.7m above terrain), or a natural eye-level dolly/arc around `target_focus` (filling ~35%-55% of frame with surrounding lighting context).
- Avoid detached high god's-eye tabletop orbits unless the scene layout leaves no valid embodied corridor.
- Keep motion smooth and slow (~0.8-2.5 m/s for walkthroughs, gradual yaw sweep <= 45 deg total) so the video model preserves geometric stability without flickering.
- Respect `interior` bounds, `terrain` elevation, `navigable_voids` (arches, doorways, clearances), and stay clear of solid obstacles and foreground poles/railings.
- If `locked_start_camera` is provided, start frame 0 from that exact camera pose.
- If `bvh_verification_errors` is provided from a prior attempt, fix every reported collision, occlusion, or visibility failure.
- ALWAYS populate `render_prompt` with a vivid, strictly POSITIVE cinematic video caption (2-4 sentences) matching your exact camera motion, subject/environment craft, physical material micro-detail, and the frozen `lookdev` lighting/sky/atmosphere. Translate any negative `issues` into positive physical surface qualities (e.g. "flat/polished" -> "weathered matte surface with fine recessed joints and authentic patina"). NEVER include internal jargon (`Defects:`, `polish`, `score`, `None`, `JSON`) or negative words describing defects.
- Output 2 to 5 clean keyframes in `world` mode, or carrier-relative offsets in `attach_node` mode. Output data only.
