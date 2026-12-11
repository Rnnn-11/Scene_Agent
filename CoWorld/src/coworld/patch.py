from .contracts import PatchPlan
from .patch_permissions import authorize
from .workspace import Failure, contained, inventory


def fixture_plan(snap, registry, evidence, intents):
    target = next(x for x in registry if x["editable"])
    return PatchPlan(
        base_revision=snap["revision"],
        protected_ids=[x["object_id"] for x in registry if x != target],
        stop_reason=None,
        edits=[
            dict(
                object_id=target["object_id"],
                intent=intent,
                expected_change="Continuous timber rail or window framing."
                if intent == "geometry"
                else "Visible wood grain and roughness.",
                evidence_ids=[e.evidence_id for e in evidence if e.intent == intent],
                allowed_paths=target["edit_paths"],
                geometry_check="Local mesh fingerprint, triangle count and silhouette in two views."
                if intent == "geometry"
                else None,
            )
            for intent in intents
        ],
    )


def scope(snap, plan, registry, evidence, ws, confidence=0.75, permissions=()):
    if snap["revision"] != plan.base_revision:
        raise Failure("stale_revision", plan.base_revision)
    sites = authorize(plan, registry, evidence, permissions)
    if sites is not None:
        return {sites[edit.object_id].path for edit in plan.edits}
    protected = set(plan.protected_ids)
    objects = {o["object_id"]: o for o in registry}
    allowed = set()
    for edit in plan.edits:
        obj = objects.get(edit.object_id)
        if (
            not obj
            or not obj["editable"]
            or edit.object_id in protected
            or set(edit.allowed_paths) - set(obj["edit_paths"])
        ):
            raise Failure("scope_violation", edit.object_id)
        refs = [
            e
            for e in evidence
            if e.evidence_id in edit.evidence_ids
            and e.object_id == edit.object_id
            and e.confidence >= confidence
            and e.intent == edit.intent
        ]
        if set(edit.evidence_ids) != {e.evidence_id for e in refs}:
            raise Failure("invalid_evidence", edit.object_id)
        if edit.intent == "geometry" and (
            not edit.geometry_check
            or len(
                {
                    e.capture_frame_id
                    for e in refs
                    if e.bbox_px and e.evidence_id.startswith("local-")
                }
            )
            < 2
        ):
            raise Failure("review", "two local views and measurement required")
        for path in edit.allowed_paths:
            contained(ws, path)
            if not path.startswith(("src/", "public/assets/")) or path.startswith(
                "src/lib/"
            ):
                raise Failure("scope_violation", path)
            allowed.add(path)
    return allowed


def changed_paths(base, ws):
    before, after = inventory(base), inventory(ws)
    return sorted(
        k for k in before.keys() | after.keys() if before.get(k) != after.get(k)
    )


def check_diff(base, ws, allowed):
    changed = changed_paths(base, ws)
    if set(changed) - allowed or not changed:
        raise Failure("scope_violation", str(changed))
    return changed


def fixture_edit(ws, plan):
    for e in plan.edits:
        path = contained(ws, e.allowed_paths[0])
        src = path.read_text()
        bridge = e.object_id == "bridge"
        if e.intent == "geometry":
            if bridge:
                code = """
  for (const side of [-1, 1]) {
    for (let n = -9; n <= 9; n += 2) {
      const x = n * .29, y = .92 + .74 * (1 - (n / 10) ** 2);
      box(g, .61, .10, .12, 0x70472d, x, y, side * .61).rotation.z = -.48 * n / 10;
    }
  }
"""
            else:
                code = """
  for (const x of [-1, 1]) {
    for (const side of [-1, 1]) {
      box(house,.09,1.02,.12,0x594638,x + side*.41,1.67,1.36);
      box(house,.90,.09,.15,0x745641,x,1.67 + side*.48,1.36);
    }
    box(house,.055,.90,.10,0x755744,x,1.67,1.36);
  }
"""
            head, tail = src.rsplit("}", 1)
            src = head + code + "}" + tail
        else:
            src = "import {weatheredWood} from './lib/materials.js';\n" + src
            needle = (
                "export function buildBridge(g) {"
                if bridge
                else "export function detail(house) {"
            )
            color = "0x926443" if bridge else "0x685044"
            src = src.replace(
                needle,
                needle
                + "\n  const wood = weatheredWood({color:0x9a6941});\n  wood.roughness = .62;",
            )
            src = src.replace(color, "wood")
            if not bridge:
                head, tail = src.rsplit("}", 1)
                src = (
                    head
                    + """
  // The recessed door and sill timbers share the salt-weathered finish.
  for (const piece of house.children) {
    if ([0x544541,0x594638,0x745641,0x755744].includes(piece.material?.color?.getHex())) {
      piece.material=wood;
    }
  }
}"""
                    + tail
                )
        path.write_text(src)
