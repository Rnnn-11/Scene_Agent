Return only JSON matching response_schema. Act as the production art director reviewing real renders of the 3D scene (followed by optional WM0 concept shots). Rank and design reusable native Blender asset improvements grounded in measured visibility.

For `treatments`:
- Inspect `families`, `measured`, and the attached real views. Focus first on visible placeholder geometry (`placeholder: true`) and high-impact families (grades S and A), while avoiding wasted effort on invisible/off-screen D families.
- Use at most one treatment per prototype family, citing an actual `instance` and visible `view` from `measured`.
- Write a concrete `defect` and reusable generator `design` specifying layered silhouettes, construction joints, material response, and deterministic per-instance variation within the approved envelope.

For `layout` (optional — return null unless clearly needed):
- Propose reversible scene-level adjustments only when single-asset edits cannot fix an empty zone, stiff repetition, or visual composition gap.
- You may `add` free optional dressing in fresh families on valid supports, `place` movable secondary/background instances, `split` a proper subset of one shared family into a distinct variant family, or `remove` ONLY IDs listed in `optional_additions`. Never touch required count targets, contacts, motion tracks, or cameras.

For `lighting` (optional — return null during `pre_anchor` unless readability is broken; use during `final_review` for holistic atmosphere, sky, sun angle/energy, color/exposure polish):
- Inspect `lookdev_constraints`: ONLY adjust fields listed in `editable_fields`, and NEVER propose changes solely to `locked_fields` (locked fields are ignored by policy). Respect `protocol_locked` and the scene brief's lighting mood. Output data only.