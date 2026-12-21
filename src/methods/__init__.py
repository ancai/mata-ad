"""Method registry for Paper 3.

`ours` is the MATA implementation; baselines are thin wrappers over official
implementations and must be filled in before the corresponding matrix rows can
run (see src/methods/baselines.py).
"""

from __future__ import annotations

from .base import AnomalyMethod
from .baselines import AprilGanBaseline, PatchCoreBaseline
from .ours import OurMethod
from .winclip import WinCLIPBaseline

REGISTRY: dict[str, type[AnomalyMethod]] = {
    "ours": OurMethod,
    "winclip": WinCLIPBaseline,
    "patchcore": PatchCoreBaseline,
    "april_gan": AprilGanBaseline,
}


def make_method(name: str, **kwargs) -> AnomalyMethod:
    key = str(name).lower()
    if key not in REGISTRY:
        raise KeyError(f"unknown method {name!r}; known: {sorted(REGISTRY)}")
    return REGISTRY[key](**kwargs)
