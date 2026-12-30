"""Direct FLUX → Blender projection → Qwen → Solar guidance, with immutable inputs."""

import re
from pathlib import Path

from PIL import Image
from pydantic import Field, model_validator

from ...contracts import Strict
from ...guidance import SingleGPUVideoAdapter, decode_video_keyframes
from ...workspace import Failure, filehash, write
from ..p4_views import compact
from .versions import artifacts, validate


class Caption(Strict):
    summary: str = Field(min_length=1)
    detailed_description: str
    overall_soundscape: str = Field(min_length=1)
    non_diegetic_music: str = "N/A"

    @model_validator(mode="after")
    def continuous_shot(self):
        d = self.detailed_description
        if not 220 <= len(d.split()) <= 600:
            raise ValueError(f"write 220–600 words, got {len(d.split())}")
        if re.findall(r"\[Shot[^\]]*\]", d) != ["[Shot 1]"] or re.search(r"\d+:\d+", d):
            raise ValueError("one continuous [Shot 1] without timestamps")
        for s in self.model_dump(exclude={"schema_version"}).values():
            if not s.strip() or re.search(
                r"<(?:Video|Picture|Image)|[\u3400-\u9fff]|^[a-z_]+:\s*$",
                re.sub(r'"[^"]*"', "", s),
                re.MULTILINE | re.IGNORECASE,
            ):
                raise ValueError("English free fields only, no labels or headers")
        return self

    def full(self):
        body = self.detailed_description.replace(
            "[Shot 1]", "[Shot 1] The shot begins from <Video 2>."
        )
        return f"""subject_definitions:
<Video 1> is a shaded Blender preview of the target camera path and moving geometry.
<Video 2> is the first frame of [Shot 1], held still.

summary:
[keyframe completion + reference generation] Start with <Video 2> and follow the structure of <Video 1> throughout. {self.summary}

retention_analysis:
<Video 1> (layout, shape, pose, timing and camera): attribute_transfer - follow these exactly. Replace preview surfaces with the target materials, reflections and illumination.
<Video 2> ([Shot 1] first frame): fully_preserved - preserve its subjects, composition, lighting and surface appearance.

detailed_description:
{body}

overall_soundscape:
{self.overall_soundscape}

non_diegetic_music:
{self.non_diegetic_music}"""


class StrictCaption(Caption):
    @model_validator(mode="after")
    def strict_word_bounds(self):
        words = len(self.detailed_description.split())
        if not 350 <= words <= 500:
            raise ValueError(f"SolarRenderer requires 350-500 words, got {words}")
        return self


class Direction(Strict):
    prompt: str = Field(min_length=1)
    preserve: list[str]


class Selection(Strict):
    selected: int | None = Field(default=None, ge=0)
    feedback: str = Field(min_length=1)


def reference(
    root, name, versions, key, cap, ask, daemon, adapter, drivers, goal, video
):
    from ..pipeline import _render_and_encode_structure_video

    ir, _, ws = versions.revisions[key]
    cfg = versions.cfg
    out = root / "reference" / name
    out.mkdir(parents=True, exist_ok=True)

    def step(tag, fn):
        return validate(versions.receipt(f"p9-{name}-{key}-{tag}", fn))

    ctx = {
        "goal": goal,
        "revision": key,
        "scene": compact(ir),
        "video": video,
        "lookdev": ir.environment.get("lookdev"),
    }
    if video:
        if cfg.arm != "E3" or adapter is None:
            raise Failure("missing_guidance", "E3 Solar adapter required")

        def structure():
            daemon.close()
            mp4, _, meta = _render_and_encode_structure_video(
                backend=versions.backend,
                ws=ws,
                ir=ir,
                out_dir=out / "structure",
                prompt_text=goal,
                existing_views=cap.rgb_paths,
                plan=versions.plan,
                plan_fn=drivers.plan_video_trajectory_fn,
                review_fn=drivers.review_video_trajectory_fn,
                num_frames=4 if cfg.video_mock else 158,
                fps=8 if cfg.video_mock else 24,
                width=256 if cfg.video_mock else 672,
                height=144 if cfg.video_mock else 384,
                samples=4 if cfg.video_mock else 6,
                denoise=True,
            )
            frames = decode_video_keyframes(mp4, out / "decoded", max_frames=6)
            if not frames:
                raise Failure("video_verify_failed", "missing structural frame zero")
            return {
                "mp4": str(mp4),
                "frames": frames,
                "meta": meta,
                "hashes": artifacts([mp4, *frames]),
            }

        clip = step("structure", structure)
        ctx.update(trajectory=clip["meta"], cameras=ir.camera_graph)
        frames = clip["frames"]
    else:
        frames = [cap.rgb_paths[cap.cameras[0].name]]
    src = Path(frames[0])
    ctx.update(source_sha256=filehash(src))
    choices = []
    feedback = ""
    # A rejected batch must not trap a resumed run in the same cached decision.
    # Replay prior attempts without new inference and open one bounded batch per resume.
    prior = 0
    while (out / f"declined-{prior}.json").is_file():
        prior += 1
    for i in range((prior + 1) * (cfg.max_failed_repairs + 1)):

        def edit(i=i, feedback=feedback):
            direction = ask(
                "p9_qwen", dict(ctx, feedback=feedback), Direction, [str(src)]
            )
            target = out / f"qwen-{i}.png"
            daemon.edit(image=src, prompt=direction.prompt, out=target, seed=42 + i)
            with Image.open(target) as im:
                im.load()
            return {
                "path": str(target),
                "direction": direction.model_dump(),
                "hashes": artifacts([src, target]),
            }

        choices.append(step(f"edit-{i}", edit))

        shortlist = choices[-(cfg.max_failed_repairs + 1) :]

        def check(choice, shortlist=shortlist):
            if choice.selected is not None and choice.selected >= len(shortlist):
                raise ValueError("invalid selection index")
            return choice

        def pick(shortlist=shortlist):
            return ask(
                "p9_pick",
                dict(ctx, candidates=len(shortlist)),
                Selection,
                [str(src), *[c["path"] for c in shortlist]],
                check=check,
                concepts=False,
            ).model_dump()

        decision = versions.receipt(f"p9-{name}-{key}-pick-{i}", pick)
        feedback = decision["feedback"]
        if decision["selected"] is not None:
            break
    else:
        write(
            out / f"declined-{prior}.json",
            {"attempts": len(choices), "reason": feedback},
        )
        raise Failure("missing_guidance", f"no model-selected Qwen output: {feedback}")
    decision = dict(
        decision, selected=len(choices) - len(shortlist) + decision["selected"]
    )
    anchor = Path(choices[decision["selected"]]["path"])
    # Release Qwen immediately after selection so subsequent Blender GPU capture or Solar never blocks on it.
    if hasattr(daemon, "close"):
        daemon.close()
    record = {
        "name": name,
        "revision": key,
        "source": str(src),
        "image": str(anchor),
        "choices": choices,
        "decision": decision,
        "mock": cfg.qwen_mock,
        "frames": frames,
    }
    if video:

        def generate():
            caption = ask(
                "p9_solar",
                dict(ctx, selection=decision),
                Caption,
                [*frames, str(anchor)],
                concepts=False,
            )
            word_count = len(caption.detailed_description.split())
            if not 350 <= word_count <= 500:
                try:
                    caption = ask(
                        "p9_solar_revise",
                        {
                            "goal": goal,
                            "word_count": word_count,
                            "target_words": "350-500",
                            "draft": caption.model_dump(exclude={"schema_version"}),
                        },
                        StrictCaption,
                        (),
                        concepts=False,
                    )
                except Failure as exc:
                    if exc.code != "invalid_response":
                        raise
            prompt = caption.full()
            daemon.close()
            receipt = adapter.generate(
                structure_video=Path(clip["mp4"]),
                prompt=prompt,
                out_dir=out / "solar",
                first_frame=anchor,
                **(
                    {"complete_caption": True}
                    if isinstance(adapter, SingleGPUVideoAdapter)
                    else {}
                ),
            )
            if (
                not receipt.used_first_frame
                or receipt.first_frame_sha256 != filehash(anchor)
                or receipt.structure_video_sha256 != clip["meta"]["sha256"]
                or (receipt.mode == "offline_mock") != cfg.video_mock
                or not receipt.keyframe_paths
            ):
                raise Failure(
                    "missing_guidance", "Solar input binding or output evidence missing"
                )
            return {
                "caption": prompt,
                "receipt": receipt.model_dump(),
                "hashes": artifacts([receipt.output_video, *receipt.keyframe_paths]),
            }

        record.update(solar=step("solar", generate), structure=clip)
    write(out / "reference.json", record)
    return record
