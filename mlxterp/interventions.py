"""
Intervention functions, and nnterp's ``interventions`` module.

``from mlxterp import interventions as iv`` gives the functions for
``model.trace(..., interventions={...})`` (``iv.scale(0.5)``, ``iv.zero_out``,
...). The nnterp functions are importable as in nnterp
(``from mlxterp.interventions import logit_lens``); see :mod:`mlxterp.nnterp`.
"""

from .core.intervention import (
    InterventionComposer,
    add_vector,
    clamp,
    noise,
    replace_at_positions,
    replace_with,
    scale,
    zero_out,
)
from .nnterp import (
    TargetPrompt,
    TargetPromptBatch,
    it_repeat_prompt,
    logit_lens,
    patch_object_attn_lens,
    patchscope_generate,
    patchscope_lens,
    repeat_prompt,
)

compose = InterventionComposer

__all__ = [
    "zero_out",
    "scale",
    "add_vector",
    "replace_with",
    "replace_at_positions",
    "clamp",
    "noise",
    "compose",
    "logit_lens",
    "TargetPrompt",
    "repeat_prompt",
    "it_repeat_prompt",
    "TargetPromptBatch",
    "patchscope_lens",
    "patch_object_attn_lens",
    "patchscope_generate",
]
