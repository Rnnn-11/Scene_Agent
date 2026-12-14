"""Distill repeated, verified SDK recipes. No model-written code crosses runs."""
from collections import defaultdict
from typing import Literal
from pydantic import Field

from ..contracts import Strict
from ..scene_records import verify_artifact
from ..workspace import Failure, describe, filehash, read, verified, write
from .graph import World
from .compiler import SDK, LIB


class Recipe(Strict):
    kind: Literal['building','tree','path']
    variant: int = Field(ge=0, le=99999)
    color: str = Field(pattern=r'^#[0-9a-fA-F]{6}$')
    independent_sources: int = Field(ge=2)


class Library(Strict):
    sdk_sha256: str
    sources: list[str]
    recipes: list[Recipe]


def learn(roots, dest):
    """Require different sources, technical evidence, approved selections and unchanged recipes."""
    observed = defaultdict(set)
    for root in roots:
        selected=read(root/'completion/delivery.json')
        snap=selected['snapshot']
        source=verified(root,snap)
        for ref in selected['evidence']:
            verify_artifact(root,ref)
        score=read(verify_artifact(root,selected['score_ref']))
        validation=read(verify_artifact(root,selected['validation']))
        passed={f['id'] for f in validation['findings'] if f['status']=='pass' and f['evidence']}
        if (not score.get('passed') or validation['revision']!=snap['revision'] or
            not {'build','check','scene-probe','check-placement','scene-views'}<=passed or
            filehash(source/LIB)!=filehash(SDK)):
            raise Failure('unverified_source',str(root))
        for finding in validation['findings']:
            for ref in finding['evidence']:
                verify_artifact(root,ref)
        if describe(root/selected['reopened'])!=describe(source):
            raise Failure('stale_revision',str(root))
        for ref in read(root/'checkpoints/world.json'):
            verify_artifact(root,ref)
        world=World.model_validate(read(root/'world/graph.json'))
        for node in world.nodes:
            if node.kind not in ('tree','path','building'):
                continue
            if filehash(source/node.path)!=filehash(root/'world/modules'/node.path):
                continue
            observed[(node.kind,node.variant,node.color)].add(snap['tree_sha256'])
    recipes=[Recipe(kind=k,variant=v,color=c,independent_sources=len(sources))
             for (k,v,c),sources in sorted(observed.items()) if len(sources)>=2]
    if not recipes:
        raise Failure('insufficient_evidence','No SDK recipe repeated across distinct approved scenes')
    result=Library(sdk_sha256=filehash(SDK),sources=sorted(set().union(*observed.values())),recipes=recipes)
    dest.mkdir(parents=True, exist_ok=False)
    write(dest/'library.json',result.model_dump())
    return result.model_dump()


def freeze(path):
    data=Library.model_validate(read(path))
    if (data.sdk_sha256!=filehash(SDK) or not data.recipes or
        any(r.independent_sources>len(set(data.sources)) for r in data.recipes)):
        raise Failure('invalid_library',str(path))
    return dict(sha256=filehash(path),recipes=[r.model_dump() for r in data.recipes])
