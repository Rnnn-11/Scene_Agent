import difflib
import subprocess

import numpy as np
from PIL import Image

from .capture import Capture
from .contracts import ValidationReport
from .harness import Harness
from .patch import changed_paths, scope
from .patch_permissions import compile_translations
from .workspace import (
    Failure,
    read,
    verified,
    write,
    describe,
    canonical,
    digest,
    contained,
)


class Validator:
    def __init__(self, cfg):
        self.cfg = cfg

    def check(self, run, base, ws, plan, evidence, folder, round):
        folder.mkdir(parents=True, exist_ok=True)
        base_ws = verified(run, base)
        registry = read(contained(run, base["registry_ref"]))["registry"]
        r = dict(
            base_revision=base["revision"],
            candidate_revision=None,
            verdict="pending",
            findings=[],
            diff_ref="changes.diff",
            gate_ref=None,
            render_refs=[],
            measurements={},
            score_ref=None,
        )
        try:
            paths = changed_paths(base_ws, ws)
            diff = []
            for name in paths:
                if name.endswith((".js", ".json", ".frag", ".vert")):
                    before = (
                        (base_ws / name).read_text().splitlines(True)
                        if (base_ws / name).is_file()
                        else []
                    )
                    after = (
                        (ws / name).read_text().splitlines(True)
                        if (ws / name).is_file()
                        else []
                    )
                    diff.extend(
                        difflib.unified_diff(before, after, "a/" + name, "b/" + name)
                    )
                else:
                    diff.append("Changed path " + name + "\n")
            (folder / "changes.diff").write_text("".join(diff))
            allowed = scope(
                base,
                plan,
                registry,
                evidence,
                ws,
                permissions=self.cfg.get("region_permissions", []),
            )
            if set(paths) - allowed or not paths:
                raise Failure("scope_violation", str(paths))
            if plan.permission:
                sites = {site.object_id: site for site in plan.permission.sites}
                expected = compile_translations(plan, sites, base_ws)
                if set(paths) != expected.keys() or any(
                    contained(ws, path).read_bytes() != source.encode()
                    for path, source in expected.items()
                ):
                    raise Failure(
                        "scope_violation", "candidate differs from region compilation"
                    )
                r["measurements"]["permission"] = plan.permission.model_dump()
            r["candidate_revision"] = digest(
                canonical([base["case_id"], describe(ws), base["revision"]])
            )
            harness = Harness(self.cfg["verse"])
            for tool, args in [
                ("check", []),
                ("check-placement", []),
                ("scene-views", ["--cameras", "authored"]),
            ]:
                harness.run(tool, ws, round, args, log=folder / (tool + ".json"))
            r["gate_ref"] = "check.json"
            profile = {"width": 512, "height": 288, "fps": 24, "frames": 3}
            caps = []
            for name, scene, s in [
                ("parent", base_ws, base["revision"]),
                ("candidate", ws, r["candidate_revision"]),
            ]:
                dest = folder / name
                caps.append(
                    Capture(self.cfg).export(
                        scene, dest, s, profile, plan.edits[0].object_id
                    )
                )
            regs = [read(folder / n / "registry.json") for n in ("parent", "candidate")]
            if (
                regs[0]["cameras"] != regs[1]["cameras"]
                or caps[0]["frame_plan_sha256"] != caps[1]["frame_plan_sha256"]
            ):
                raise Failure("camera_drift", "frozen capture changed")
            objects = [{o["object_id"]: o for o in reg["registry"]} for reg in regs]
            edits = {e.object_id: e for e in plan.edits}
            if (
                objects[0].keys() != objects[1].keys()
                or regs[0]["environment"] != regs[1]["environment"]
            ):
                raise Failure("protected_change", "environment or registry")
            for k, a in objects[0].items():
                b = objects[1][k]
                if plan.permission and k in edits:
                    self.check_translation(a, b, edits[k], r["measurements"])
                elif a["transform"] != b["transform"] or (k not in edits and a != b):
                    raise Failure("protected_change", k)
            tris = [
                sum(o["triangles"] for o in reg["registry"])
                + reg["environment"]["triangles"]
                for reg in regs
            ]
            growth = (tris[1] - tris[0]) / max(1, tris[0])
            r["measurements"].update(triangles=tris, triangle_growth=growth)
            if growth > self.cfg["validation"]["triangle_growth"]:
                raise Failure("triangle_budget", str(growth))
            for e in plan.edits:
                if e.intent == "layout":
                    continue
                a, b = [m[e.object_id] for m in objects]
                field = (
                    "geometry_sha256" if e.intent == "geometry" else "material_sha256"
                )
                if a[field] == b[field]:
                    raise Failure("no_measured_change", e.intent)
                pixels = []
                for i in range(3):
                    file = f"rgb-{i:03}.png"
                    rgb = [
                        np.asarray(Image.open(folder / n / file).convert("RGB")).astype(
                            int
                        )
                        for n in ("parent", "candidate")
                    ]
                    ids = np.asarray(
                        Image.open(folder / "candidate" / f"instance-{i:03}.png")
                    ).astype(np.uint32)
                    mask = (
                        ids[:, :, 0] + 256 * ids[:, :, 1] + 65536 * ids[:, :, 2]
                    ) == b["instance_id"]
                    pixels.append(
                        int((mask & (np.abs(rgb[0] - rgb[1]).max(axis=2) > 4)).sum())
                    )
                if sum(n >= 8 for n in pixels) < (2 if e.intent == "geometry" else 1):
                    raise Failure("not_visible", e.intent)
                measurement = {
                    "object_id": e.object_id,
                    "before": a[field],
                    "after": b[field],
                    "changed_pixels": pixels,
                }
                r["measurements"][e.intent] = measurement
                r["measurements"].setdefault("by_object", {}).setdefault(
                    e.object_id, {}
                )[e.intent] = measurement
            r["render_refs"] = [
                f"{n}/rgb-{i:03}.png"
                for n in ("parent", "candidate")
                for i in (0, 1, 2)
            ]
            r["verdict"] = "accept"
        except Failure as exc:
            r["verdict"] = (
                "pending" if exc.code in ("tool_error", "blocked_live") else "reject"
            )
            r["findings"] = [exc.code + ": " + str(exc)]
        except (subprocess.SubprocessError, OSError) as exc:
            r.update(verdict="pending", findings=["tool_error: " + str(exc)])
        if not (folder / "changes.diff").exists():
            (folder / "changes.diff").write_text(
                "Unable to enumerate candidate paths safely.\n"
            )
        result = ValidationReport(**r)
        write(folder / "report.json", result.model_dump())
        return result

    @staticmethod
    def check_translation(before, after, edit, measurements):
        x, z = edit.translation_xz_m
        delta = np.array([x, 0, z])
        changeable = {"transform", "world_aabb_m", "geometry_sha256"}
        if any(before[key] != after[key] for key in before.keys() - changeable):
            raise Failure("protected_change", edit.object_id)
        matrix = np.array(before["transform"], dtype=float)
        matrix[12:15] += delta
        if not np.allclose(
            matrix, after["transform"], atol=1e-7, rtol=0
        ) or not np.allclose(
            np.array(before["world_aabb_m"]) + delta,
            after["world_aabb_m"],
            atol=1e-7,
            rtol=0,
        ):
            raise Failure("transform_mismatch", edit.object_id)
        measurements.setdefault("layout", {})[edit.object_id] = {
            "translation_m": delta.tolist(),
            "before": before["transform"],
            "after": after["transform"],
        }
