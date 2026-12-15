"""Typed visual references. Generated content is not measured scene evidence."""
from typing import Literal
from pydantic import Field
from ..contracts import Strict
from ..scene_records import verify_artifact
from ..workspace import Failure, read


class Uses(Strict):
    index: int = Field(ge=1)
    admit: bool
    cue: str = Field(min_length=1)
    roles: list[Literal['palette','material','silhouette','atmosphere','motion_hint']]
    targets: list[str]


class Admission(Strict):
    decisions: list[Uses]


def references(run, images, region=None, motion=False):
    by_path={}
    receipt=run/'layout-proposals/admission.json'
    if receipt.is_file():
        for raw in read(receipt)['decisions']:
            if not raw['admit']:
                continue
            item=Uses.model_validate({k:v for k,v in raw.items() if k!='image'})
            path=verify_artifact(run,raw['image'])
            if not item.roles or (region and item.targets and region not in item.targets):
                continue
            roles=[r for r in item.roles if motion or r!='motion_hint']
            if not roles:
                continue
            if 'motion_hint' in roles and path.parent.name!='video':
                raise Failure('invalid_media_review','motion reference requires sampled video')
            by_path[path]=dict(roles=roles,cue=item.cue,targets=item.targets)
    selected,labels=[],[]
    for path in images:
        label=by_path.get(path.resolve())
        if path.name=='plan-view.png' and path.parent==run/'layout-proposals':
            label=dict(roles=['plan schematic'],cue='assumed bounds only',targets=[])
        if label:
            selected.append(path)
            labels.append(label)
    return selected,labels
