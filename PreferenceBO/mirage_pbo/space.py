"""Parameter space of the preference study. Unity maps the names to bones (PreferenceSpace.cs); keep both in sync.

opacity12: for each of six body regions an opacity DR (0 = no DR, 1 = the region is removed and the inpainted background shows) and a
gradient fade ("<region>_fade") used by every bone of the region. The fades start at 0.1 because the field shader clamps smaller fades
to 0.1 (Skeleton.MinFade), which would leave a flat region of the utility that the model cannot learn from.
"""

from __future__ import annotations

from .optimizer import Parameter

REGIONS = ("head", "torso", "arms", "hands", "legs", "feet")
FADE_SUFFIX = "_fade"
MIN_FADE = 0.1
MAX_FADE = 1.0


def opacity12() -> list[Parameter]:
    return [Parameter(region, 0.0, 1.0) for region in REGIONS] + [
        Parameter(region + FADE_SUFFIX, MIN_FADE, MAX_FADE) for region in REGIONS
    ]


SPACES = {"opacity12": opacity12}
DEFAULT_SPACE = "opacity12"


def space(name: str) -> list[Parameter]:
    if name not in SPACES:
        raise ValueError(f"unknown space {name!r}; known: {', '.join(SPACES)}")
    return SPACES[name]()
