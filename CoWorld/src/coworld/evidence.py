from PIL import Image, ImageOps, ImageDraw

from .contracts import VisualEvidence
from .workspace import read


def collect(capture_dir, refs):
    cap = read(capture_dir / "manifest.json")
    registry = read(capture_dir / "registry.json")["registry"]
    obj = next(o for o in registry if o["object_id"] == cap["object_ids"][0])
    evidence = []
    for e in cap["coverage"]:
        if not e["pixels"]:
            continue
        name = f"rgb-{e['frame']:03d}.png"
        for intent in ("geometry", "appearance"):
            evidence.append(
                VisualEvidence(
                    evidence_id=f"local-{e['frame']}-{intent}",
                    ref_sha256=cap["passes"][name]["sha256"],
                    capture_frame_id=name,
                    bbox_px=e["bbox_px"],
                    object_id=obj["object_id"],
                    confidence=1.0,
                    intent=intent,
                    observation=f"{obj['node_name']} covers {e['pixels']} pixels; mesh {obj['geometry_sha256']}, {obj['triangles']} triangles.",
                )
            )
    for result in refs:
        has_keyframes = result.get("mode") == "video" and any(
            ref["mime"] == "image/png"
            and ref["metadata"].get("reference_frame") is not None
            and not ref["metadata"].get("invalid_as_evidence")
            for ref in result.get("artifacts", [])
        )
        for ref in result.get("artifacts", []):
            if (
                result["status"] == "succeeded"
                and ref["mime"] == "image/png"
                and not ref["metadata"].get("invalid_as_evidence")
                and (
                    not has_keyframes
                    or ref["metadata"].get("reference_frame") is not None
                )
            ):
                evidence.append(
                    VisualEvidence(
                        evidence_id="ref-" + ref["sha256"][:16],
                        ref_sha256=ref["sha256"],
                        capture_frame_id=cap["coverage"] and "rgb-000.png",
                        bbox_px=None,
                        object_id=obj["object_id"],
                        confidence=0.8,
                        intent="appearance",
                        observation="Reference appearance for the visible target; verify against registered geometry.",
                    )
                )
    return evidence


def contact_sheet(inputs, out):
    sheet = Image.new("RGB", (320 * len(inputs), 205), "white")
    for i, p in enumerate(inputs):
        with Image.open(p) as im:
            sheet.paste(ImageOps.contain(im.convert("RGB"), (320, 180)), (320 * i, 0))
        ImageDraw.Draw(sheet).text((320 * i + 6, 184), p.stem, fill="black")
    sheet.save(out)


def anchor_alignment(reference, instance_path, object_code, radius=3, minimum=0.55):
    """Fraction of the target's silhouette within a small radius of an image edge."""
    import numpy as np
    from PIL import ImageFilter

    with Image.open(reference) as src, Image.open(instance_path) as labels:
        if src.size != labels.size:
            return {
                "eligible": False,
                "reason": "frame_size_mismatch",
                "size": list(src.size),
            }
        data = np.asarray(labels).astype(np.uint32)
        mask = (
            data[:, :, 0] + 256 * data[:, :, 1] + 65536 * data[:, :, 2]
        ) == object_code
        # Use the inner boundary only, ignoring the canvas edges.
        binary = Image.fromarray(mask.astype("uint8") * 255)
        border = mask & (np.asarray(binary.filter(ImageFilter.MinFilter(3))) == 0)
        border[[0, -1], :] = False
        border[:, [0, -1]] = False
        edges = (
            src.convert("L")
            .filter(ImageFilter.FIND_EDGES)
            .point(lambda x: 255 if x >= 24 else 0)
        )
        near = np.asarray(edges.filter(ImageFilter.MaxFilter(radius * 2 + 1))) > 0
        hits = int((border & near).sum())
        total = int(border.sum())
        fraction = hits / max(1, total)
        return {
            "eligible": total >= 16 and fraction >= minimum,
            "edge_fraction": fraction,
            "edge_hits": hits,
            "anchor_pixels": total,
            "radius_px": radius,
            "threshold": minimum,
        }
