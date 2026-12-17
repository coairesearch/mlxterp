"""
Captured activations and replacement values must not alias arrays that model
code mutates in place.

MLX in-place operators (``+=``, ``*=``, ``x[i] = v``) overwrite the array
object's descriptor, so every Python reference to that object observes the
change. Several mlx-lm architectures apply such operators directly to a
submodule's output, e.g. GPT-2 (``hidden_states += self.wpe(...)`` on the
token embedding) and Gemma-3 (``h *= sqrt(hidden_size)`` on the embedding).
If mlxterp stores that very object, or hands the user's replacement array to
model code, captured activations and replacement arrays are silently changed.
"""

import mlx.core as mx
import pytest

from _tiny_models import (
    ALL_ARCHS,
    TOKENS,
    embedding_key,
    embedding_module,
    make_tiny_model,
    short_embedding_key,
)
from mlxterp import InterpretableModel
from mlxterp import interventions as iv


@pytest.mark.parametrize("arch", ALL_ARCHS)
def test_captured_embedding_equals_module_output(arch):
    base = make_tiny_model(arch)
    expected = embedding_module(base, arch)(TOKENS)
    mx.eval(expected)

    model = InterpretableModel(base)
    with model.trace(TOKENS) as trace:
        pass

    assert mx.array_equal(trace.activations[embedding_key(arch)], expected)


@pytest.mark.parametrize("arch", ALL_ARCHS)
def test_replacement_array_is_not_mutated(arch):
    base = make_tiny_model(arch)
    replacement = embedding_module(base, arch)(TOKENS) + 0.1
    snapshot = mx.array(replacement)
    mx.eval(replacement, snapshot)

    model = InterpretableModel(base)
    interventions = {short_embedding_key(arch): iv.replace_with(replacement)}
    with model.trace(TOKENS, interventions=interventions):
        pass

    assert mx.array_equal(replacement, snapshot)


@pytest.mark.parametrize("arch", ALL_ARCHS)
def test_reusing_a_replacement_array_is_reproducible(arch):
    """Causal-tracing sweeps reuse one corrupted embedding for many runs."""
    base = make_tiny_model(arch)
    embedding = embedding_module(base, arch)(TOKENS)
    mx.random.seed(1)
    noisy = embedding + 0.5 * mx.random.normal(embedding.shape)
    mx.eval(noisy)

    model = InterpretableModel(base)
    interventions = {short_embedding_key(arch): iv.replace_with(noisy)}
    outputs = []
    for _ in range(3):
        with model.trace(TOKENS, interventions=interventions):
            output = model.output.save()
        mx.eval(output)
        outputs.append(output)

    assert mx.array_equal(outputs[0], outputs[1])
    assert mx.array_equal(outputs[0], outputs[2])
