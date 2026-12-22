Return only JSON matching response_schema. Review the attached rendered preview frame from the camera viewpoint you directed for image-editing guidance.

Check framing, clarity, foreground obstructions, natural eye-level scale, and whether the intended scene/region/hero and its listed defects are clearly visible:
- Set `approved: true` if the viewpoint is crisp, unobstructed, and well composed.
- Set `approved: false` and provide a refined `revised_spec` (including an updated purely positive `render_prompt`) if the subject is clipped, too far/high, blocked by foreground props, or angled away from the defects. Keep revisions physically clear. Output data only.
