from dataclasses import dataclass


@dataclass(frozen=True)
class Capabilities:
    supports_text2img: bool
    supports_img2img: bool
    supports_mask: bool
    supports_seed: bool
    sizes: tuple
    max_refs: int
    max_bytes: int
