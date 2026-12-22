# Repository Guidelines

## Start Here · 2026-12-16

Continue the **Blender-only CoWorld V5** migration in this checkout on `feat/coworld-v5-recursive`. Read [the handoff](CoWorld/docs/V5-BLENDER-HANDOFF.md) and inspect `git status --short --branch` and `git diff` first. Preserve uncommitted changes beyond `532e65e`. No push, merge or paid runs without explicit approval.

Use native `bpy`, Cycles and editable `.blend` delivery for new V5 work. Keep Node, Chrome and Three.js out of the V5 execution path. Preserve legacy frozen artifacts and upstream repositories. Use `track_only` token accounting, serial model calls and bounded engineering retries.

## Generality of fixes

All future fixes must generalize beyond the reported example. Base repair decisions on declared contracts, geometry, capabilities and validation evidence. Never branch on benchmark IDs, names of scene objects, prompt fragments or expected answers to supply case-specific geometry, prompts, scores or exceptions. Keep reproductions in tests. Preserve acceptance criteria and verify the fix on a distinct example or a renamed or transformed input, including a negative case where appropriate. Report unresolved failures honestly.

## Project Structure

- `CoWorld/src/coworld/` contains the CLI, `v5/` orchestration, `world/` planning, `backends/` compilation, `optimization/` refinement and `adapters/` integrations.
- `CoWorld/runtime/blender/` contains headless workers. Settings and version locks live in `CoWorld/configs/`.
- `experiments/official-canal/` holds historical comparisons and recovery tools. Preserve `CoWorld/vendor/` pins. Read `Xiaomi-World/AGENTS.md` before editing that subtree.

## Local Development

Prepare a fresh run offline from the root.

```bash
cd CoWorld
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
blender --version
coworld generate --v5 --backend blender --ablation C --prompt 'A furnished studio' --run studio-01 --prepare-only
```

## Coding Style

Use four spaces in Python, `snake_case` for modules and functions, and `PascalCase` for classes. Keep stage records compatible with existing Pydantic schemas. For changes under `3dcodeverse/harness/`, run `ruff check .` there using its 100-column configuration.

## Testing

Name pytest files `test_*.py` and functions `test_*`. Keep reusable scenes and media in `tests/fixtures/`.

- `python -m pytest tests/unit -q` runs focused unit checks.
- `python -m pytest -q --import-mode=importlib -m 'not live'` runs the offline suite.
- `python -m pytest -q ../experiments/official-canal/test_continue_v3.py` checks diagnostic recovery.

For `test_native_auth.py`, use the pinned native Python environment with `vendor/3dcodeverse-native/harness` on `PYTHONPATH`. Cover failure and resume paths when changing checkpoints. Keep credentials outside Git.

## General-Purpose Harness Policy

Keep planning, authoring, capture, repair, scoring and comparison independent of benchmark IDs, prompts, object names and architectural styles. Derive tracking, clearance and camera evidence from structured scene data, runtime masks and measured displacement. Parameterize compilers for indoor and outdoor scenes, varied styles and non-flat terrain. Use legacy switches such as `canal-v2` only for historical replay and audits.

## Commits and Pull Requests

Use short, imperative commit subjects such as “Validate scene bindings before capture”. Keep each commit focused. Describe the change, link relevant issues, and list test commands and results. For visual changes, attach before-and-after images from matching cameras. Label diagnostic scores separately from formal comparisons.
