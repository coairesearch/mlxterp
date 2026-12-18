"""
Intervention utilities for modifying activations during forward passes.

Provides helper functions for common intervention patterns.
"""

import mlx.core as mx
from typing import Callable, Optional, Union


def zero_out(x: mx.array) -> mx.array:
    """
    Zero out an activation.

    Example:
        with model.trace(input, interventions={"layers.4": zero_out}):
            ...
    """
    return mx.zeros_like(x)


def scale(factor: float) -> Callable[[mx.array], mx.array]:
    """
    Scale an activation by a constant factor.

    Args:
        factor: Scaling factor

    Returns:
        Intervention function

    Example:
        with model.trace(input, interventions={"layers.4": scale(0.5)}):
            ...
    """

    def _scale(x: mx.array) -> mx.array:
        return x * factor

    return _scale


def add_vector(vector: mx.array) -> Callable[[mx.array], mx.array]:
    """
    Add a vector to an activation (steering vector).

    Args:
        vector: Vector to add (must be broadcastable)

    Returns:
        Intervention function

    Example:
        steering_vec = mx.random.normal((hidden_dim,))
        with model.trace(input, interventions={"layers.4": add_vector(steering_vec)}):
            ...

    The vector is cast to the activation's dtype, so a float32 vector added
    to a float16/bfloat16 model does not change the model's precision.
    """

    def _add(x: mx.array) -> mx.array:
        if isinstance(vector, mx.array) and vector.dtype != x.dtype:
            return x + vector.astype(x.dtype)
        return x + vector

    return _add


def replace_with(
    value: Union[mx.array, float], align: str = "end"
) -> Callable[[mx.array], mx.array]:
    """
    Replace activation with a fixed value.

    The replacement is cast to the activation's dtype, so a float32 array
    patched into a float16/bfloat16 model does not silently change the
    precision of all downstream computation.

    Args:
        value: Replacement value (array or scalar)
        align: How to align when sequence lengths differ:
            - "end": Align at end (last tokens match) - default, best for activation patching
            - "start": Align at start (first tokens match)
            - "strict": Raise error if shapes don't match

    Returns:
        Intervention function

    Example:
        with model.trace(input, interventions={"layers.4": replace_with(0.0)}):
            ...

        # Activation patching with different sequence lengths:
        with model.trace(clean_text) as trace:
            clean_act = trace.activations["model.model.layers.10.mlp"]
        with model.trace(corrupted_text,
                        interventions={"layers.10.mlp": replace_with(clean_act)}):
            patched = model.output.save()
    """

    def _replace(x: mx.array) -> mx.array:
        if isinstance(value, (int, float)):
            return mx.full(x.shape, value, dtype=x.dtype)

        # return a new array (never the caller's object, which model code could
        # otherwise modify through in-place operators)
        if value.shape == x.shape:
            return value.astype(x.dtype) if value.dtype != x.dtype else mx.array(value)

        # Handle sequence length mismatch (common in activation patching)
        # Assuming shape is (batch, seq_len, hidden_dim) or (seq_len, hidden_dim)
        if value.ndim >= 2 and x.ndim >= 2:
            # Get sequence dimension (usually axis 1 for 3D, axis 0 for 2D)
            seq_axis = 1 if value.ndim == 3 else 0
            value_seq_len = value.shape[seq_axis]
            x_seq_len = x.shape[seq_axis]

            if value_seq_len != x_seq_len:
                if align == "strict":
                    raise ValueError(
                        f"Shape mismatch: replacement has shape {value.shape} but target has shape {x.shape}. "
                        f"Use align='end' or align='start' to handle different sequence lengths."
                    )

                # new handle to x; the slice assignments below update only this handle
                result = mx.array(x)

                if align == "end":
                    # Align at end: patch last min(value_seq_len, x_seq_len) tokens
                    min_len = min(value_seq_len, x_seq_len)
                    if value.ndim == 3:
                        result[:, -min_len:, :] = value[:, -min_len:, :]
                    else:
                        result[-min_len:, :] = value[-min_len:, :]
                else:  # align == "start"
                    # Align at start: patch first min(value_seq_len, x_seq_len) tokens
                    min_len = min(value_seq_len, x_seq_len)
                    if value.ndim == 3:
                        result[:, :min_len, :] = value[:, :min_len, :]
                    else:
                        result[:min_len, :] = value[:min_len, :]

                return result

        # Fallback: try to broadcast (will fail if truly incompatible)
        return mx.broadcast_to(value, x.shape).astype(x.dtype)

    return _replace


def replace_at_positions(
    value: mx.array,
    positions: Union[int, list, tuple, range],
) -> Callable[[mx.array], mx.array]:
    """
    Replace an activation only at specific token positions.

    The activation has shape (batch, seq_len, ...). This intervention
    leaves all positions intact except those listed in ``positions``,
    where it copies values from ``value``. ``value`` must have the
    same shape as the activation it's replacing on (the runtime
    intervention shape).

    Used for position-level activation patching: instead of replacing
    a whole layer's activation with a clean run's activation, replace
    only the activation at the position(s) you're testing.

    Args:
        value: Source array. Must have the same shape as the activation
            being intervened on. Typically the captured clean-run
            activation at the same layer.
        positions: One or more token positions to overwrite. Negative positions count from
            the end; positions out of range raise ``IndexError`` when the intervention runs.

    Returns:
        Intervention function suitable for ``interventions={...}``.

    Example:
        >>> # Capture clean activation at layer 5
        >>> with model.trace(clean_text) as t:
        ...     clean_l5 = t.activations['model.model.layers.5']
        >>>
        >>> # Patch only token position 3 from clean into corrupted
        >>> with model.trace(corrupted_text, interventions={
        ...     "layers.5": replace_at_positions(clean_l5, positions=3)
        ... }):
        ...     out = model.output.save()

    Notes:
        Operates in MLX without an in-place mutation. We construct a
        boolean mask and use mx.where so the result is a new array.
    """
    if isinstance(positions, int):
        positions_list = [positions]
    else:
        positions_list = [int(p) for p in positions]

    def _replace_at_positions(activation: mx.array) -> mx.array:
        if activation.ndim < 2:
            return activation
        seq_len = activation.shape[-2]
        # negative positions count from the end; anything else out of range is an error, not a
        # silent no-op (a patch that touches nothing looks like "no effect")
        resolved = []
        for p in positions_list:
            q = p + seq_len if p < 0 else p
            if not 0 <= q < seq_len:
                raise IndexError(f"position {p} is out of range for sequence length {seq_len}")
            resolved.append(q)
        # one boolean mask over the sequence axis: order and duplicates in ``positions`` do not
        # matter and the shape of the activation is kept
        mask = mx.zeros((seq_len,), dtype=mx.bool_)
        mask[mx.array(resolved)] = True
        mask = mask.reshape((seq_len, 1))
        return mx.where(mask, value.astype(activation.dtype), activation)

    return _replace_at_positions


def clamp(min_val: float = None, max_val: float = None) -> Callable[[mx.array], mx.array]:
    """
    Clamp activation values to a range.

    Args:
        min_val: Minimum value (None for no minimum)
        max_val: Maximum value (None for no maximum)

    Returns:
        Intervention function

    Example:
        with model.trace(input, interventions={"layers.4": clamp(min_val=-1, max_val=1)}):
            ...
    """

    def _clamp(x: mx.array) -> mx.array:
        result = x
        if min_val is not None:
            result = mx.maximum(result, min_val)
        if max_val is not None:
            result = mx.minimum(result, max_val)
        return result

    return _clamp


def noise(std: float = 0.1, key: Optional[mx.array] = None) -> Callable[[mx.array], mx.array]:
    """
    Add Gaussian noise to an activation.

    Without ``key`` the noise comes from MLX's global random state. Inside a
    trace the forward pass runs under a seed drawn from the caller's random
    state (``trace.forward_seed``), so ``mx.random.seed(s)`` before the trace
    makes the noise reproducible, and successive traces draw different noise.
    With ``key`` (``mx.random.key(s)``) every call draws the same noise
    for the same shape, independent of any other random state.

    The noise is drawn in float32 and cast to the activation's dtype.

    Args:
        std: Standard deviation of noise
        key: Optional PRNG key for exactly reproducible noise

    Returns:
        Intervention function

    Example:
        with model.trace(input, interventions={"layers.4": noise(std=0.1)}):
            ...
    """

    def _noise(x: mx.array) -> mx.array:
        sample = (
            mx.random.normal(x.shape, key=key) if key is not None else mx.random.normal(x.shape)
        )
        return x + (sample * std).astype(x.dtype)

    return _noise


class InterventionComposer:
    """
    Compose multiple interventions into a single function.

    Example:
        combined = InterventionComposer() \\
            .add(scale(0.5)) \\
            .add(add_vector(steering_vec)) \\
            .build()

        with model.trace(input, interventions={"layers.4": combined}):
            ...
    """

    def __init__(self):
        self.interventions = []

    def add(self, fn: Callable[[mx.array], mx.array]) -> "InterventionComposer":
        """Add an intervention to the composition"""
        self.interventions.append(fn)
        return self

    def build(self) -> Callable[[mx.array], mx.array]:
        """Build the composed intervention function"""

        def _composed(x: mx.array) -> mx.array:
            result = x
            for fn in self.interventions:
                result = fn(result)
            return result

        return _composed
