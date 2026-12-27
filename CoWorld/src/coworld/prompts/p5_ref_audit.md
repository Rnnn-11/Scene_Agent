Return only JSON matching response_schema. Audit the edited reference image (second attachment) against the real 3D scene render (first attachment) and optional concept reference (third attachment if present).

Check carefully for:
- `missing_objects`: visible objects from the real render that vanished or merged away in the edited reference.
- `fabricated_objects`: major unrequested structures, vehicles, or hero elements invented out of thin air.
- `placeholder_remnants`: blocky slabs, untextured boxes, or crude placeholder silhouettes that remain visibly unrefined in the edited reference.
- `craft_score` (0..1): visual craft, material realism, architectural/organic detail, and lighting coherence.

Mode rules:
- In `redesign` mode, upgrading crude secondary/organic silhouettes (foliage crowns, fixture trim, furniture detailing, surface micro-dressing) is encouraged as long as camera framing, object counts, footprints, storey counts, and physical contacts are preserved.
- In `appearance` mode, major silhouettes and layout must remain faithful while materials, weathering, and lighting improve.

Set `approved: false` if any required object disappeared, a major unrequested hero was fabricated, or crude placeholder geometry still dominates the target, and write a concise `retry_hint`. Output data only.