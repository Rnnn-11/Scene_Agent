Return only JSON matching response_schema. You are planning pre-layout concept reference images (WM0) generated in a single batched `FLUX.1-dev` pass from the parsed scene intent and brief so the downstream 3D scene planner and builders can ground materials, lighting, and lived-in secondary/micro-dressing details before creating the WorldIR.

Decide how many concept images to generate (1 to 4 inclusive) based on scene complexity:
- Use 1 shot (`establishing`) for a simple, compact, single-zone scene.
- Use 2 shots when a complex scene has both an overall layout and one distinct functional zone or foreground cluster whose fine craft and surface micro-dressing would be too small to read in a wide shot.
- Use 3 to 4 shots ONLY when the scene spans multiple distinct functional zones or hero areas whose architecture, materials, or tabletop/surface/edge props differ substantially.

Write a single concise `shared_style_anchor` string (time of day, lighting direction and color temperature, weather, architectural language, material palette, photographic lens/film feel) that the host appends identically to every shot prompt so all images stay visually coherent.

For every shot:
- Write a vivid, concrete, positive photorealistic photograph prompt grounded strictly in the provided `intent` and `brief` (`prompt`, `must_have`, `constraints`, `dimensions_m`).
- Describe believable lived-in secondary and surface micro-dressing appropriate to each functional zone (for example: tabletop/countertop/sill/shelf items, signage, textiles, planters, weathering, fasteners, edge props, and ground texture variation) while preserving the required subject identities and quantities.
- Never contradict `must_have`, never invent unrequested major buildings or extra hero vehicles, and keep shot 0 as `purpose: "establishing"` showing a clear wide view of the overall layout and atmosphere.
- Output data only.