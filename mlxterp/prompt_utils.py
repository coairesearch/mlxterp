"""nnterp's ``prompt_utils`` under nnterp's import path; see :mod:`mlxterp.nnterp`."""

from .nnterp import (
    Prompt,
    TokenizationError,
    get_first_tokens,
    next_token_probs_unsqueeze,
    run_prompts,
)

__all__ = [
    "TokenizationError",
    "get_first_tokens",
    "Prompt",
    "next_token_probs_unsqueeze",
    "run_prompts",
]
