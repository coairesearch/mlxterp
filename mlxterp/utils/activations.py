"""
Utility functions for collecting and analyzing activations.
"""

import mlx.core as mx
from typing import List, Dict, Union, Optional

from ..core.module_resolver import find_layer_key_pattern


def _resolve_positions(positions: List[int], lengths: List[int]) -> mx.array:
    """
    Turn (possibly negative) positions into per-sequence indices.

    Negative positions count from each sequence's last real token, so ``-1``
    is the last token of every prompt regardless of padding.

    Returns:
        Integer array of shape (batch, num_positions)
    """
    rows = []
    for seq_idx, length in enumerate(lengths):
        row = []
        for pos in positions:
            index = length + pos if pos < 0 else pos
            if not 0 <= index < length:
                raise ValueError(
                    f"Position {pos} is outside sequence {seq_idx}, which has {length} real "
                    f"tokens; indexing it would return activations computed at padding."
                )
            row.append(index)
        rows.append(row)
    return mx.array(rows)


SAE_COMPONENT_ALIASES = {
    "residual": "resid_post",
    "resid": "resid_post",
    "attn": "attn",
    "self_attn": "attn",
}


def component_token_activations(model, texts, layer: int, component: str) -> mx.array:
    """
    Values of one component for every real (non-padding) token of ``texts``.

    The component is resolved with
    :func:`mlxterp.standardized.component_point` (e.g. ``"mlp"``, ``"attn"``,
    ``"resid_post"``, ``"resid_pre"``, ``"residual"`` or a module path such as
    ``"mlp.gate_proj"``), so names match exactly instead of by substring. Only
    this component is kept in memory (``cache=False``).

    Returns:
        Array of shape (num_real_tokens, dim), sequences concatenated in order.
    """
    from ..standardized import component_point

    point = component_point(model, SAE_COMPONENT_ALIASES.get(component, component), layer)
    captured = {}

    def capture(x):
        captured["value"] = x
        return x

    with model.trace(texts, interventions={point: capture}, cache=False) as trace:
        pass
    acts = captured["value"]
    flat = acts.reshape(-1, acts.shape[-1])
    lengths = trace.sequence_lengths
    seq_len = acts.shape[1]
    if lengths is None or all(length == seq_len for length in lengths):
        return flat
    indices = [b * seq_len + t for b, length in enumerate(lengths) for t in range(length)]
    return flat[mx.array(indices)]


def real_token_activations(trace, key: str) -> mx.array:
    """
    Flatten a traced activation to one row per real (non-padding) token.

    Args:
        trace: Trace returned by ``model.trace(...)``
        key: Activation key, e.g. ``"model.model.layers.3"``

    Returns:
        Array of shape (num_real_tokens, hidden_dim), sequences concatenated in order

    Example:
        >>> with model.trace(["short", "a longer prompt"]) as trace:
        ...     pass
        >>> acts = real_token_activations(trace, "model.model.layers.3")
    """
    acts = trace.activations[key]
    flat = acts.reshape(-1, acts.shape[-1])
    lengths = trace.sequence_lengths
    seq_len = acts.shape[1]
    if lengths is None or all(length == seq_len for length in lengths):
        return flat
    indices = [b * seq_len + t for b, length in enumerate(lengths) for t in range(length)]
    return flat[mx.array(indices)]


def get_activations(
    model,
    prompts: Union[str, List[str]],
    layers: Optional[List[int]] = None,
    positions: Union[int, List[int]] = -1,
) -> Dict[str, mx.array]:
    """
    Collect activations for specified layers and token positions.

    Prompts of different lengths are right-padded internally; positions are
    resolved per prompt, so ``-1`` always refers to each prompt's own last
    token and padding positions are never returned.

    Args:
        model: InterpretableModel instance
        prompts: Single prompt or list of prompts
        layers: List of layer indices (None = all layers)
        positions: Token position(s) to extract. -1 = last token

    Returns:
        Dict mapping "layer_{i}" to activation arrays
        Shape: (batch_size, hidden_dim) for single position
               (batch_size, num_positions, hidden_dim) for multiple positions

    Raises:
        ValueError: If a position falls outside a prompt (i.e. into padding)
            or no activation is found for a requested layer.

    Example:
        >>> acts = get_activations(
        ...     model,
        ...     ["Hello", "World"],
        ...     layers=[3, 8, 12],
        ...     positions=-1
        ... )
        >>> acts["layer_3"].shape  # (2, hidden_dim)
    """
    if isinstance(prompts, str):
        prompts = [prompts]

    if layers is None:
        layers = list(range(len(model.layers)))

    single_position = isinstance(positions, int)
    if single_position:
        positions = [positions]

    with model.trace(prompts) as trace:
        pass

    result = {}
    for layer_idx in layers:
        key = find_layer_key_pattern(trace.activations, layer_idx)
        if key is None:
            raise ValueError(f"No activation found for layer {layer_idx}")
        act = trace.activations[key]  # (batch, seq_len, hidden_dim)

        lengths = trace.sequence_lengths or [act.shape[1]] * act.shape[0]
        index = _resolve_positions(positions, lengths)  # (batch, num_positions)
        extracted = act[mx.arange(act.shape[0])[:, None], index]  # (batch, num_positions, hidden)
        result[f"layer_{layer_idx}"] = extracted[:, 0, :] if single_position else extracted

    return result


def batch_get_activations(
    model,
    prompts: List[str],
    layers: Optional[List[int]] = None,
    positions: Union[int, List[int]] = -1,
    batch_size: int = 8,
) -> Dict[str, mx.array]:
    """
    Collect activations in batches for memory efficiency.

    Args:
        model: InterpretableModel instance
        prompts: List of prompts
        layers: List of layer indices (None = all layers)
        positions: Token position(s) to extract
        batch_size: Number of prompts per batch

    Returns:
        Dict mapping "layer_{i}" to concatenated activation arrays

    Example:
        >>> acts = batch_get_activations(
        ...     model,
        ...     large_prompt_list,
        ...     layers=[3, 8],
        ...     batch_size=16
        ... )
    """
    if layers is None:
        layers = list(range(len(model.layers)))

    all_results = {f"layer_{i}": [] for i in layers}

    # Process in batches
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]
        batch_acts = get_activations(model, batch, layers, positions)

        for key, value in batch_acts.items():
            all_results[key].append(value)

    # Concatenate results
    final_results = {}
    for key, values in all_results.items():
        if values:
            final_results[key] = mx.concatenate(values, axis=0)

    return final_results
