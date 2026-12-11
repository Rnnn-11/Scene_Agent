"""Compile a region plan to authorized placement literals and verify its exact source."""

import math
import re

from .contracts import PatchPermission
from .workspace import Failure, contained

NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"


def authorize(plan, registry, evidence, permissions):
    if plan.permission is None:
        if any(
            e.intent == "layout" or e.translation_xz_m is not None for e in plan.edits
        ):
            raise Failure("scope_violation", "layout requires region permission")
        return None
    grant = plan.permission
    if grant not in [PatchPermission.model_validate(raw) for raw in permissions]:
        raise Failure("scope_violation", "region permission was not issued by config")
    objects = {row["object_id"]: row["zone_id"] for row in registry}
    sites = {site.object_id: site for site in grant.sites}
    if len(sites) != len(grant.sites) or len({e.object_id for e in plan.edits}) != len(
        plan.edits
    ):
        raise Failure("scope_violation", "duplicate region targets")
    regional_evidence = {
        e.evidence_id
        for e in evidence
        if e.capture_frame_id
        and e.bbox_px
        and e.evidence_id.startswith("local-")
        and objects.get(e.object_id) == grant.region_id
    }
    for edit in plan.edits:
        site = sites.get(edit.object_id)
        if (
            not site
            or objects.get(edit.object_id) != grant.region_id
            or edit.object_id in plan.protected_ids
            or edit.intent != "layout"
            or edit.allowed_paths != [site.path]
            or edit.translation_xz_m is None
            or not set(edit.evidence_ids) <= regional_evidence
            or not site.path.startswith("src/zones/")
            or not site.path.endswith(".js")
        ):
            raise Failure("scope_violation", edit.object_id)
        distance = math.hypot(*edit.translation_xz_m)
        if not 0 < distance <= site.max_distance_m:
            raise Failure("transform_limit", edit.object_id)
    return sites


def compile_translations(plan, sites, ws):
    updated = {}
    for edit in plan.edits:
        site = sites[edit.object_id]
        source = updated.get(site.path)
        if source is None:
            source = contained(ws, site.path).read_bytes().decode()
        if (
            site.template.count("{x}") != 1
            or site.template.count("{z}") != 1
            or "\n" in site.template
            or "\r" in site.template
        ):
            raise Failure("invalid_placement_site", site.object_id)
        expression = (
            re.escape(site.template)
            .replace(r"\{x\}", f"(?P<x>{NUMBER})")
            .replace(r"\{z\}", f"(?P<z>{NUMBER})")
        )
        matches = list(
            re.finditer("^" + expression + r"(?=\r?$)", source, re.MULTILINE)
        )
        if len(matches) != 1:
            raise Failure("invalid_placement_site", site.object_id)
        match = matches[0]
        x, z = (
            float(match[k]) + d
            for k, d in zip(("x", "z"), edit.translation_xz_m, strict=True)
        )
        replacement = site.template.replace("{x}", repr(x)).replace("{z}", repr(z))
        updated[site.path] = (
            source[: match.start()] + replacement + source[match.end() :]
        )
    return updated
