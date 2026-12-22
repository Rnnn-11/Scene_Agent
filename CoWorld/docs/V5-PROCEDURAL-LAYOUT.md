# Stage 1 procedural layout

Fresh V5 plan requests accept an optional `layout` next to `plan`, `ir` and
`style`. A compact response still includes the first instance of each asset
in `ir.nodes`. The host expands the response in Python. It never evaluates
model-authored expressions. All dimensions including region extents are full
XYZ sizes in metres. Bases are world bottom centers with Y up.

## Repeating assemblies

For a grid of twelve identical two-part workstations, define one desk and its
lamp in the IR. Give the lamp `support: "desk"` and include any contact
relations on those seed nodes. Add this field to the proposal.

```json
{
  "layout": {
    "arrays": [
      {"members": ["desk", "lamp"], "count_x": 4, "count_z": 3, "gap_x": 1, "gap_z": 1.5}
    ],
    "seat_on_support": ["lamp"]
  }
}
```

The existing pair occupies cell (0,0). Each pitch equals the projected width
or depth of the entire cell, including rotated and explicit volumes, plus the
edge gap. Copies advance in positive X and Z. The lamp in the last cell is
`lamp_3_2` and rests on `desk_3_2`. Relations repeat from member subjects.
External targets stay fixed. Give incoming relations from outside the array
explicit targets. Use short, unique IDs and prototype-local geometry.
Keep groups and moving objects explicit. Arrays share prototypes and copy
the seed variation. A repeating cell can contain several different designs.

Seating is optional. For each requested seed and copy, the host sets the
base and translates its explicit volumes together. A named host must be a
single static rectangular solid that contains the horizontal footprint.
Terrain uses the elevation at the base. A contradictory locked elevation
or a chain of seating requests is rejected.

## Local placement

For an individually movable static prop, add a rule such as
`"slides": [{"member": "stool", "axis": "x", "step_m": 0.1, "steps": 3}]`
inside `layout`. This permits each instance to move up to 0.3 m either way
along X. Seating and sliding are mutually exclusive for one seed. The solver
tries discrete offsets only on conflicting, editable leaves, respecting the
support and motion locks. A shift must clear all conflicts involving the
instance and strictly reduce the complete conflict set, including cameras.
The search has a shared budget of 64 candidate evaluations. Unresolved
conflicts continue through the existing repair and validation flow.

## Physical links

On an indirect `attached_to` conflict, the local repair response may provide
`paths` in place of hand-authored `connections`. A path specifies a fresh
`id`, `relation_id`, material and construction `brief`, `diameter_m`, and
2–16 world-space XYZ `points` from subject surface to target surface. Use
waypoints to clear obstacles. The host checks the endpoints, derives
segment boxes and records the centerline in an editable hero prototype.
Blender asset authoring and evaluated mesh validation still follow.

## Resume and verification

The original request key is tried first for existing receipts. A saved
explicit proposal stays explicit. Fresh eligible attachment repair requests
can use paths even for an old proposal. Completed initial-stage receipts
retain their expanded WorldIR. The console records expansion counts and
successful shifts. Check a saved plan patch offline from the repository root
with `CoWorld/.venv/bin/python experiments/v5-xiaomi/check_plan.py --run RUN_ID`.
This diagnostic reads the saved expanded proposal and reports normalization
effects. It does not generate links or invoke models.
