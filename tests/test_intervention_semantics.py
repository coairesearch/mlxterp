"""
Interventions must do exactly what they claim, and must never fail silently.

Semantics are checked against an independent, hand-written forward pass of the
mlx-lm Llama architecture (no mlxterp involved), both for interventions passed
up front and for in-trace assignment (nnsight semantics). Silent failure
modes - an intervention key that matches no module, or assigning a value the
forward pass has already passed - must raise instead of returning unmodified
results.
"""

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx_lm.models.base import create_attention_mask

from _tiny_models import TOKENS, make_tiny_model
from mlxterp import InterpretableModel
from mlxterp import interventions as iv


def reference_llama_forward(base, tokens, block_hook=None, mlp_hook=None):
    """Re-implementation of the mlx-lm Llama forward pass with optional hooks."""
    inner = base.model
    h = inner.embed_tokens(tokens)
    mask = create_attention_mask(h, None)
    for i, layer in enumerate(inner.layers):
        attn_out = layer.self_attn(layer.input_layernorm(h), mask, None)
        h = h + attn_out
        mlp_out = layer.mlp(layer.post_attention_layernorm(h))
        if mlp_hook is not None:
            mlp_out = mlp_hook(i, mlp_out)
        h = h + mlp_out
        if block_hook is not None:
            h = block_hook(i, h)
    return inner.embed_tokens.as_linear(inner.norm(h))


@pytest.fixture
def llama():
    base = make_tiny_model("llama")
    return base, InterpretableModel(base)


def test_reference_forward_matches_model(llama):
    base, _ = llama
    assert mx.allclose(reference_llama_forward(base, TOKENS), base(TOKENS), atol=1e-6, rtol=1e-6)


def test_zero_out_block_output_matches_reference(llama):
    base, model = llama
    expected = reference_llama_forward(
        base, TOKENS, block_hook=lambda i, h: mx.zeros_like(h) if i == 1 else h
    )
    with model.trace(TOKENS, interventions={"layers.1": iv.zero_out}):
        output = model.output.save()
    assert mx.allclose(output, expected, atol=1e-6, rtol=1e-6)


def test_scale_mlp_output_matches_reference(llama):
    base, model = llama
    expected = reference_llama_forward(base, TOKENS, mlp_hook=lambda i, r: r * 0.5 if i == 2 else r)
    with model.trace(TOKENS, interventions={"layers.2.mlp": iv.scale(0.5)}):
        output = model.output.save()
    assert mx.allclose(output, expected, atol=1e-6, rtol=1e-6)


def test_add_vector_to_block_output_matches_reference(llama):
    base, model = llama
    mx.random.seed(3)
    vector = mx.random.normal((64,))
    expected = reference_llama_forward(
        base, TOKENS, block_hook=lambda i, h: h + vector if i == 0 else h
    )
    with model.trace(TOKENS, interventions={"layers.0": iv.add_vector(vector)}):
        output = model.output.save()
    assert mx.allclose(output, expected, atol=1e-6, rtol=1e-6)


def test_intervention_key_forms_are_equivalent(llama):
    base, model = llama
    baseline = base(TOKENS)
    outputs = []
    for key in ("layers.1", "model.layers.1", "model.model.layers.1"):
        with model.trace(TOKENS, interventions={key: iv.scale(0.0)}):
            outputs.append(model.output.save())
    assert not mx.allclose(outputs[0], baseline)
    assert mx.array_equal(outputs[0], outputs[1])
    assert mx.array_equal(outputs[0], outputs[2])


def test_unknown_intervention_key_raises(llama):
    # mlx-lm llama names its attention ``self_attn``; ``attn`` matches nothing.
    _, model = llama
    with pytest.raises(ValueError, match="layers.1.attn"):
        with model.trace(TOKENS, interventions={"layers.1.attn": iv.zero_out}):
            pass


def test_intervention_on_uncalled_module_warns():
    class WithUnusedModule(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = [nn.Linear(8, 8) for _ in range(2)]
            self.unused = nn.Linear(8, 8)

        def __call__(self, x):
            for layer in self.layers:
                x = layer(x)
            return x

    model = InterpretableModel(WithUnusedModule())
    with pytest.warns(UserWarning, match="unused"):
        with model.trace(mx.ones((1, 8)), interventions={"unused": iv.zero_out}):
            pass


def test_output_assignment_inside_trace_matches_reference(llama):
    base, model = llama
    expected = reference_llama_forward(
        base, TOKENS, block_hook=lambda i, h: mx.zeros_like(h) if i == 1 else h
    )
    with model.trace(TOKENS):
        model.layers[1].output = mx.zeros((1, TOKENS.shape[1], 64))
        output = model.output.save()
    assert mx.allclose(output, expected, atol=1e-6, rtol=1e-6)


def test_nested_output_assignment_inside_trace_matches_reference(llama):
    base, model = llama
    expected = reference_llama_forward(base, TOKENS, mlp_hook=lambda i, r: r * 0.5 if i == 2 else r)
    with model.trace(TOKENS):
        model.layers[2].mlp.output = model.layers[2].mlp.output * 0.5
        output = model.output.save()
    assert mx.allclose(output, expected, atol=1e-6, rtol=1e-6)


def test_assignment_to_a_module_already_passed_raises(llama):
    # writes must follow execution order; a write that can no longer take
    # effect must not be silently ignored.
    _, model = llama
    with pytest.raises(RuntimeError, match="already passed"):
        with model.trace(TOKENS):
            _ = model.layers[2].output
            model.layers[1].output = mx.zeros((1, TOKENS.shape[1], 64))
