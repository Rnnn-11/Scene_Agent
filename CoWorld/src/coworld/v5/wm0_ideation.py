"""Dynamic multi-shot WM0 concept ideation powered by single-load batched FLUX.1-dev.

Runs right after Stage 0 intent parsing and before Stage 1 planning so `v5_plan`
(and initial `stage2_coarse` hero authoring) can inspect 1..4 coherent concept
images chosen by the LLM based on scene complexity for materials, lighting mood,
and lived-in secondary/micro-dressing details.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable, Literal

from PIL import Image
from pydantic import Field, field_validator

from ..contracts import Strict
from ..workspace import Failure, canonical, digest, filehash, read, write


def _slug(value: str, fallback: str) -> str:
    cleaned = re.sub(r'[^a-z0-9_]+', '_', value.strip().lower()).strip('_')
    return cleaned[:32] or fallback


class WM0ConceptShot(Strict):
    shot_id: str = Field(min_length=1, max_length=40)
    purpose: Literal['establishing', 'zone_detail', 'hero_craft', 'lighting_mood'] = 'establishing'
    focus_zones: list[str] = Field(default_factory=list, max_length=8)
    prompt: str = Field(min_length=1, max_length=1600)
    aspect: Literal['landscape', 'square'] = 'landscape'

    @field_validator('shot_id')
    @classmethod
    def _clean_shot_id(cls, value: str) -> str:
        return _slug(value, 'shot')


class WM0ConceptPlan(Strict):
    rationale: str = Field(min_length=1, max_length=800)
    shared_style_anchor: str = Field(min_length=1, max_length=600)
    shots: list[WM0ConceptShot] = Field(min_length=1, max_length=4)

    @field_validator('shots')
    @classmethod
    def check_establishing(cls, shots):
        if shots[0].purpose != 'establishing' or any(s.purpose == 'establishing' for s in shots[1:]):
            raise ValueError('First shot must be the sole establishing view')
        return shots


class WM0GeneratedShot(Strict):
    shot_id: str
    purpose: str
    focus_zones: list[str] = Field(default_factory=list)
    prompt: str
    aspect: str
    image_path: str
    image_sha256: str
    size: list[int]
    seed: int
    elapsed_s: float = 0.0


class WM0IdeationBundle(Strict):
    backend_name: str
    mode: Literal['local_single_gpu', 'offline_mock']
    rationale: str
    shared_style_anchor: str = ''
    planner_source: Literal['llm', 'fallback']
    prompt: str
    image_path: str
    image_sha256: str
    shots: list[WM0GeneratedShot] = Field(min_length=1, max_length=4)
    external_api_used: bool = False
    external_media_api_cost: float = 0.0


class P9ConceptPlan(WM0ConceptPlan):
    shots: list[WM0ConceptShot] = Field(min_length=1, max_length=6)


class P9ConceptBundle(WM0IdeationBundle):
    shots: list[WM0GeneratedShot] = Field(min_length=1, max_length=6)


def build_fallback_wm0_plan(prompt: str, must_have: list[str] | None = None) -> WM0ConceptPlan:
    reqs = '; '.join(str(x).strip() for x in (must_have or []) if str(x).strip())
    detail = (
        f' Include grounded secondary dressing and believable surface details consistent with: {reqs}.'
        if reqs
        else ''
    )
    return WM0ConceptPlan(
        rationale='Single establishing shot fallback when no LLM WM0 planner is attached.',
        shared_style_anchor='Photorealistic architectural photography, coherent natural lighting, tactile weathered materials.',
        shots=[
            WM0ConceptShot(
                shot_id='establishing_wide',
                purpose='establishing',
                focus_zones=[],
                prompt=(
                    f'Wide establishing photograph of {prompt.strip()}.{detail} '
                    'Natural atmospheric depth and lived-in everyday details.'
                ),
                aspect='landscape',
            )
        ],
    )


def _normalize_plan(plan: WM0ConceptPlan) -> WM0ConceptPlan:
    seen: set[str] = set()
    shots: list[WM0ConceptShot] = []
    for idx, s in enumerate(plan.shots):
        base_id = _slug(s.shot_id, f'shot_{idx}')
        sid = base_id
        suffix = 2
        while sid in seen:
            sid = f'{base_id[:28]}_{suffix}'
            suffix += 1
        seen.add(sid)
        shots.append(s.model_copy(update={'shot_id': sid}))
    return type(plan)(
        rationale=plan.rationale,
        shared_style_anchor=plan.shared_style_anchor.strip(),
        shots=shots,
    )


def run_flux_wm0_ideation(
    *,
    adapter,
    out_dir: Path,
    brief: dict[str, Any],
    intent: dict[str, Any],
    wm0_plan_fn: Callable[[dict[str, Any]], WM0ConceptPlan] | None = None,
    seed: int = 0,
    p9: bool = False,
) -> dict[str, Any]:
    """Plan coherent concept shots and render them in one FLUX.1-dev GPU load."""
    plan_type = P9ConceptPlan if p9 else WM0ConceptPlan
    bundle_type = P9ConceptBundle if p9 else WM0IdeationBundle
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    prompt_text = str(brief.get('prompt') or intent.get('prompt') or '').strip()
    must_have = list(brief.get('must_have') or [])

    planner_source: Literal['llm', 'fallback'] = 'fallback'
    key = digest(canonical([brief, intent, seed, adapter.cfg.model_dump(), bool(wm0_plan_fn)]))
    manifest = out / 'wm0-cache.json'
    plan_path = out / 'wm0-ideation-plan.json'
    bundle_path = out / 'wm0-ideation.json'
    if manifest.exists():
        cached = read(manifest)
        if cached['key'] != key or not plan_path.exists() or filehash(plan_path) != cached['plan']:
            raise Failure('stale_revision', 'WM0 inputs or shot plan changed')
        concept_plan = plan_type.model_validate(read(plan_path))
        planner_source = cached['source']
        if 'bundle' in cached:
            if not bundle_path.exists() or filehash(bundle_path) != cached['bundle']:
                raise Failure('stale_revision', 'WM0 bundle changed')
            data = bundle_type.model_validate(read(bundle_path)).model_dump()
            wm0_shot_entries(data)
            return data
    elif wm0_plan_fn is not None:
        raw_plan = wm0_plan_fn({'brief': brief, 'intent': intent})
        concept_plan = plan_type.model_validate(raw_plan)
        planner_source = 'llm'
    else:
        concept_plan = build_fallback_wm0_plan(prompt_text, must_have)
    concept_plan = _normalize_plan(concept_plan)
    write(plan_path, concept_plan.model_dump())
    cached = dict(key=key, source=planner_source, plan=filehash(plan_path))
    write(manifest, cached)

    anchor = concept_plan.shared_style_anchor
    batch_jobs: list[dict[str, Any]] = []
    for idx, shot in enumerate(concept_plan.shots):
        full_prompt = shot.prompt.strip()
        if anchor and anchor.lower() not in full_prompt.lower():
            full_prompt = f'{full_prompt} {anchor}'
        batch_jobs.append(
            {
                'shot_id': shot.shot_id,
                'prompt': full_prompt,
                'aspect': shot.aspect,
                'seed': seed + idx * 17,
            }
        )

    receipts = adapter.generate_batch(shots=batch_jobs, out_dir=out, seed=seed)
    generated: list[WM0GeneratedShot] = []
    for shot, job, rcpt in zip(concept_plan.shots, batch_jobs, receipts, strict=True):
        if (
            rcpt.seed != job['seed']
            or rcpt.prompt != job['prompt']
            or not Path(rcpt.image_path).resolve().is_relative_to(out.resolve())
        ):
            raise Failure('invalid_response', 'WM0 receipt does not match the requested shot')
        with Image.open(rcpt.image_path) as im:
            im.load()
            sz = list(im.size)
        generated.append(
            WM0GeneratedShot(
                shot_id=shot.shot_id,
                purpose=shot.purpose,
                focus_zones=list(shot.focus_zones),
                prompt=job['prompt'],
                aspect=shot.aspect,
                image_path=rcpt.image_path,
                image_sha256=rcpt.image_sha256,
                size=sz,
                seed=rcpt.seed,
                elapsed_s=rcpt.elapsed_s,
            )
        )

    first = receipts[0]
    bundle = bundle_type(
        backend_name=first.backend_name,
        mode=first.mode,
        rationale=concept_plan.rationale,
        shared_style_anchor=anchor,
        planner_source=planner_source,
        prompt=generated[0].prompt,
        image_path=generated[0].image_path,
        image_sha256=generated[0].image_sha256,
        shots=generated,
        external_api_used=False,
        external_media_api_cost=0.0,
    )
    data = bundle.model_dump()
    wm0_shot_entries(data)
    write(bundle_path, data)
    write(manifest, dict(cached, bundle=filehash(bundle_path)))
    return data


def wm0_shot_entries(wm0: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Extract existing concept image entries from either multi-shot or legacy single-image WM0 bundles."""
    if not isinstance(wm0, dict):
        return []
    out: list[dict[str, Any]] = []
    raw_shots = wm0.get('shots')
    if isinstance(raw_shots, list) and raw_shots:
        for idx, s in enumerate(raw_shots):
            p = s.get('image_path') if isinstance(s, dict) else None
            if not p or not Path(p).is_file() or filehash(p) != s.get('image_sha256'):
                raise Failure('stale_revision', f'WM0 shot {idx} missing or changed')
            out.append(
                {
                    'shot_id': s.get('shot_id') or f'shot_{idx}',
                    'purpose': s.get('purpose') or 'establishing',
                    'focus_zones': list(s.get('focus_zones') or []),
                    'path': str(p),
                }
            )
        return out
    single = wm0.get('image_path')
    if single and (
        not Path(single).is_file()
        or (wm0.get('image_sha256') and filehash(single) != wm0['image_sha256'])
    ):
        raise Failure('stale_revision', 'WM0 image missing or changed')
    if single:
        out.append(
            {
                'shot_id': 'wm0_ideation',
                'purpose': 'establishing',
                'focus_zones': [],
                'path': str(single),
            }
        )
    return out
