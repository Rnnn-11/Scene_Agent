"""Two-stage StyleBible: V0 established at Stage 1 planning, locked as V1 after Stage 3 anchor admission."""
from typing import Literal

from pydantic import Field, model_validator

from ..contracts import Strict


class StyleBible(Strict):
    """Structured cross-scene visual language shared by coarse build, Qwen prompts, and refinement."""
    version: Literal['V0', 'V1'] = 'V0'
    locked: bool = False
    anchor_sha256: str | None = None
    anchor_ref: str | None = None
    architecture_language: str = Field(min_length=1)
    geometry_vocabulary: list[str] = Field(min_length=1, max_length=24)
    material_palette: list[str] = Field(min_length=1, max_length=24)
    color_palette: list[str] = Field(min_length=1, max_length=24)
    lighting: str = Field(min_length=1)
    weather: str = Field(min_length=1)
    detail_density: Literal['low', 'medium', 'high'] = 'medium'
    age_and_weathering: str = Field(min_length=1)
    vegetation: str = Field(min_length=1)
    forbidden_features: list[str] = Field(default_factory=list, max_length=24)

    @model_validator(mode='after')
    def check_lock_contract(self):
        if self.version == 'V1' and not self.anchor_ref:
            raise ValueError('StyleBible V1 requires an admitted anchor_ref')
        if self.locked and self.version != 'V1':
            raise ValueError('only StyleBible V1 may be locked')
        return self

    def promote_to_v1(self, anchor_ref: str, **updates) -> 'StyleBible':
        """Create the locked Stage 3 V1 StyleBible from an admitted global style anchor."""
        payload = self.model_dump()
        payload.update(updates)
        payload['version'] = 'V1'
        payload['locked'] = True
        payload['anchor_ref'] = anchor_ref
        return StyleBible.model_validate(payload)
