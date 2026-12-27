"""P5 refinement helpers: informative video frame selection & AST-verified helper-function partial retention."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from pydantic import Field

from ..contracts import Strict
from ..guidance.single_gpu_media import decode_video_keyframes
from ..workspace import Failure, write


class VideoFrameSelection(Strict):
    indices: list[int] = Field(min_length=1, max_length=3)
    reason: str = Field(min_length=1, max_length=400)


class PartialHelpers(Strict):
    retain_functions: list[str] = Field(default_factory=list, max_length=12)
    reason: str = Field(min_length=1, max_length=400)


def _frame_vector(path: str | Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB').resize((64, 48), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0


def _novelty_indices(paths: list[str], max_select: int) -> list[int]:
    """Deterministic greedy farthest-point selection in RGB space (always includes frame 0)."""
    if len(paths) <= max_select:
        return list(range(len(paths)))
    vecs = [_frame_vector(p) for p in paths]
    chosen = [0]
    while len(chosen) < max_select:
        best_i = max(
            (i for i in range(len(paths)) if i not in chosen),
            key=lambda i: min(float(np.abs(vecs[i] - vecs[c]).mean()) for c in chosen),
        )
        chosen.append(best_i)
    return sorted(chosen)


def select_video_frames(
    video_ref: dict[str, Any] | None,
    *,
    max_select: int = 3,
    call=None,
    target_id: str = '',
    allowed_paths: list[str] | tuple[str, ...] = (),
    issues: list[str] | tuple[str, ...] = (),
    out_dir: Path | None = None,
) -> list[str]:
    """Choose up to max_select informative, non-redundant video frames via novelty + optional model selection."""
    if not isinstance(video_ref, dict):
        return []
    candidates = [str(p) for p in (video_ref.get('keyframe_paths') or []) if p and Path(p).is_file()]
    mp4 = video_ref.get('output_video')
    if mp4 and Path(mp4).is_file() and len(candidates) < 12:
        extra_dir = Path(mp4).parent / 'decoded-p5-candidates'
        decoded = decode_video_keyframes(mp4, extra_dir, max_frames=12)
        if len(decoded) > len(candidates):
            candidates = decoded
    if not candidates:
        preview = video_ref.get('preview_frame_png')
        return [str(preview)] if preview and Path(preview).is_file() else []
    if len(candidates) <= max_select:
        return candidates

    chosen_idx = _novelty_indices(candidates, max_select)
    source = 'novelty'
    reason = 'Selected maximally distinct frames by visual novelty.'
    if call is not None:
        payload = {
            'target_id': target_id,
            'allowed_paths': list(allowed_paths),
            'issues': list(issues),
            'max_select': max_select,
            'candidate_count': len(candidates),
        }

        def check(sel: VideoFrameSelection):
            uniq = sorted(set(sel.indices))
            if not uniq or len(uniq) > max_select or any(i < 0 or i >= len(candidates) for i in uniq):
                raise Failure('invalid_response', 'out-of-range video frame indices')
            return sel

        try:
            sel = VideoFrameSelection.model_validate(
                call('p5_video_frames', payload, VideoFrameSelection, candidates, check=check, once=True)
            )
            check(sel)
            chosen_idx = sorted(set(sel.indices))[:max_select]
            source = 'model'
            reason = sel.reason
        except Failure as exc:
            if exc.code != 'invalid_response':
                raise
            reason += ' Model selection invalid.'

    selected = [candidates[i] for i in chosen_idx]
    if out_dir is not None:
        write(
            Path(out_dir) / 'p5-video-frames.json',
            {'source': source, 'indices': chosen_idx, 'selected': selected, 'reason': reason},
        )
    return selected


def _top_level_defs(source: str) -> dict[str, tuple[ast.FunctionDef, str]]:
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    out: dict[str, tuple[ast.FunctionDef, str]] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            start = min([node.lineno, *(d.lineno for d in node.decorator_list)]) - 1
            end = node.end_lineno
            out[node.name] = (node, ''.join(lines[start:end]))
    return out


def _top_level_names(source: str) -> dict[str, str]:
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    names: dict[str, str] = {}
    for node in tree.body:
        start = min([node.lineno, *(d.lineno for d in getattr(node, 'decorator_list', []))])
        seg = ''.join(lines[start - 1 : node.end_lineno])
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names[node.name] = seg
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    names[t.id] = seg
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names[node.target.id] = seg
    return names


def changed_top_level_helpers(parent_src: str, cand_src: str) -> dict[str, str]:
    """Return top-level helper functions (excluding build) that exist in parent and changed in candidate."""
    try:
        p_defs = _top_level_defs(parent_src)
        c_defs = _top_level_defs(cand_src)
    except SyntaxError:
        return {}
    changed: dict[str, str] = {}
    for name, (_, c_seg) in c_defs.items():
        if name == 'build' or name not in p_defs:
            continue
        if p_defs[name][1].strip() != c_seg.strip():
            changed[name] = c_seg
    return changed


def independent_helpers(parent_src: str, cand_src: str, keep: list[str]) -> bool:
    """Verify retained helper functions are a strict subset with zero dependency on unretained candidate edits."""
    if not keep or len(keep) != len(set(keep)):
        return False
    try:
        p_defs = _top_level_defs(parent_src)
        c_defs = _top_level_defs(cand_src)
        p_names = _top_level_names(parent_src)
        c_names = _top_level_names(cand_src)
    except SyntaxError:
        return False
    # Imports, destructuring, decorators and conditional module bindings can
    # silently change resolution of a retained function. Splice only if the
    # non-function context is unchanged, including aliases and future imports.
    def context(src):
        return [ast.dump(n) for n in ast.parse(src).body if not isinstance(n, ast.FunctionDef)]
    if context(parent_src) != context(cand_src):
        return False
    changed = set(changed_top_level_helpers(parent_src, cand_src))
    keep_set = set(keep)
    if not keep_set <= changed:
        return False
    # Must be a strict subset of total module changes (either other helpers or build/globals also changed).
    all_changed_names = {
        k for k in set(p_names) | set(c_names) if p_names.get(k, '').strip() != c_names.get(k, '').strip()
    }
    if keep_set >= all_changed_names:
        return False
    unretained_changed = all_changed_names - keep_set
    for fn_name in keep_set:
        fn_node = c_defs[fn_name][0]
        # Verify the helper signature remains compatible with parent callers (same parameter names/counts).
        p_args = p_defs[fn_name][0].args
        c_args = fn_node.args
        if ast.dump(p_args) != ast.dump(c_args):
            return False
        # Reject if the retained helper references any unretained changed/new module-level symbol or mutates globals.
        for sub in ast.walk(fn_node):
            if isinstance(sub, ast.Global):
                return False
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load) and sub.id in unretained_changed:
                return False
    return True


def splice_helpers(parent_src: str, cand_src: str, keep: list[str]) -> str:
    """Splice validated independent top-level helper definitions from candidate into parent source."""
    if not independent_helpers(parent_src, cand_src, keep):
        raise Failure('invalid_partial', 'retained helpers are not independent')
    p_defs = _top_level_defs(parent_src)
    c_defs = _top_level_defs(cand_src)
    lines = parent_src.splitlines(keepends=True)
    # Apply replacements bottom-to-top so line numbers remain valid.
    spans = []
    for name in keep:
        node = p_defs[name][0]
        start = min([node.lineno, *(d.lineno for d in node.decorator_list)]) - 1
        end = node.end_lineno
        replacement = c_defs[name][1]
        if not replacement.endswith('\n'):
            replacement += '\n'
        spans.append((start, end, replacement))
    spans.sort(key=lambda item: item[0], reverse=True)
    for start, end, replacement in spans:
        lines[start:end] = [replacement]
    merged = ''.join(lines)
    compile(merged, '<p5_spliced>', 'exec')
    return merged
