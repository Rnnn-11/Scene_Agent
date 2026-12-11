from .contracts import QueryDecision
from .workspace import Failure, canonical, digest

ARMS = {
    "code-only": [],
    "skip": [],
    "image": ["image"],
    "video": ["video"],
    "both": ["image", "video"],
    "both-fixed": ["image", "video"],
}


def template(arm, capture, prompt, seed=0):
    modes = ARMS[arm]
    decision = "both" if len(modes) == 2 else next(iter(modes), "skip")
    requests = []
    if modes:
        requests.append(
            dict(
                query_id=digest(canonical([capture["capture_id"], arm, prompt, seed])),
                scene_revision=capture["revision"],
                region_id=capture["region_id"],
                region_sha256=region_hash(capture),
                object_ids=capture["object_ids"],
                goals=["appearance", "geometry"],
                outputs=modes,
                capture_ref=capture["capture_id"],
                views=["rgb-000.png"],
                trajectory_id=capture["frame_plan_sha256"]
                if "video" in modes
                else None,
                prompt=prompt,
                seed=seed,
                budget={},
                constraints={"preserve_camera": True},
            )
        )
    return QueryDecision(
        decision=decision,
        reason="Replay the registered arm with the visible editable object.",
        alternatives_considered=list(ARMS)[:5],
        requests=requests,
    )


def region_hash(capture):
    return digest(
        canonical(
            [
                capture["revision"],
                capture["region_id"],
                capture["object_ids"],
                capture["frame_plan_sha256"],
            ]
        )
    )


def validate_decision(decision, arm, capture):
    for q in decision.requests:
        if q.scene_revision != capture["revision"]:
            raise Failure("stale_revision", q.scene_revision)
        if (
            set(q.outputs) - set(ARMS[arm])
            or q.region_id != capture["region_id"]
            or q.region_sha256 != region_hash(capture)
            or set(q.object_ids) - set(capture["object_ids"])
            or q.capture_ref != capture["capture_id"]
            or set(q.views) - set(capture["passes"])
            or (
                "video" in q.outputs and q.trajectory_id != capture["frame_plan_sha256"]
            )
        ):
            raise Failure("query_scope", q.query_id)


def request_key(query, mode, profile, inputs):
    normalized = query.model_dump(exclude={"query_id", "outputs", "budget"})
    return digest(canonical([1, mode, normalized, profile, inputs]))
