"""
Captured attention weights must be the weights the model actually used.

mlx-lm computes attention with fused kernels, so mlxterp reconstructs the
weights. The architecture-agnostic check: recombining the captured weights with
the captured value projections and the real output projection must reproduce
the attention module's captured output. Explicit checks cover causality and
sliding-window boundaries, and consistency under interventions on queries.
"""

import warnings

import mlx.core as mx
import mlx.nn as nn
import pytest

from _tiny_models import TOKENS, make_tiny_model
from mlxterp import InterpretableModel
from mlxterp import interventions as iv

ARCHS_WITH_QKV = ("llama", "llama_swa", "qwen3", "gemma2", "gemma3_text")
SLIDING_WINDOW = 4  # matches the tiny configs


def _attention_prefix(i):
    return f"model.model.layers.{i}.self_attn"


def _recombine(trace, attn, prefix):
    weights = trace.activations[f"{prefix}.attention_weights"]  # (B, H, L, L)
    values = trace.activations[f"{prefix}.v_proj"]  # (B, L, n_kv * head_dim)
    B, L, _ = values.shape
    values = values.reshape(B, L, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
    values = mx.repeat(values, attn.n_heads // attn.n_kv_heads, axis=1)
    out = (weights @ values).transpose(0, 2, 1, 3).reshape(B, L, -1)
    return attn.o_proj(out)


def _is_sliding(layer):
    return bool(
        getattr(layer, "use_sliding", False) or getattr(layer.self_attn, "is_sliding", False)
    )


@pytest.mark.parametrize("arch", ARCHS_WITH_QKV)
def test_weights_reproduce_attention_output(arch):
    base = make_tiny_model(arch)
    model = InterpretableModel(base)
    with model.trace(TOKENS) as trace:
        pass
    for i, layer in enumerate(base.model.layers):
        prefix = _attention_prefix(i)
        recombined = _recombine(trace, layer.self_attn, prefix)
        assert mx.allclose(
            recombined, trace.activations[prefix], atol=1e-5, rtol=1e-4
        ), f"{arch} layer {i}: captured attention weights do not reproduce the attention output"


@pytest.mark.parametrize("arch", ARCHS_WITH_QKV)
def test_weights_are_causal_and_respect_sliding_window(arch):
    base = make_tiny_model(arch)
    model = InterpretableModel(base)
    with model.trace(TOKENS) as trace:
        pass
    L = TOKENS.shape[1]
    q = mx.arange(L)[:, None]
    k = mx.arange(L)[None, :]
    for i, layer in enumerate(base.model.layers):
        weights = trace.activations[f"{_attention_prefix(i)}.attention_weights"]
        forbidden = k > q
        if _is_sliding(layer):
            forbidden = forbidden | (k <= q - SLIDING_WINDOW)
        leaked = mx.max(mx.where(forbidden, weights, 0.0)).item()
        assert leaked < 1e-6, f"{arch} layer {i}: {leaked:.3g} attention on masked positions"
        assert mx.allclose(weights.sum(axis=-1), mx.ones(weights.shape[:-1]), atol=1e-5)


def test_weights_consistent_with_intervened_queries():
    base = make_tiny_model("llama")
    model = InterpretableModel(base)
    mx.random.seed(7)
    interventions = {"layers.1.self_attn.q_proj": iv.noise(std=0.5)}
    with model.trace(TOKENS, interventions=interventions) as trace:
        pass
    layer = base.model.layers[1]
    prefix = _attention_prefix(1)
    recombined = _recombine(trace, layer.self_attn, prefix)
    assert mx.allclose(recombined, trace.activations[prefix], atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("arch", ARCHS_WITH_QKV)
def test_recorded_reconstruction_errors_are_small(arch):
    model = InterpretableModel(make_tiny_model(arch))
    with model.trace(TOKENS) as trace:
        pass
    assert len(trace.attention_weight_errors) == len(model.layers)
    for name, error in trace.attention_weight_errors.items():
        assert error.item() < 1e-5, f"{name}: {error.item():.2e}"


def test_get_attention_patterns_is_silent_for_supported_attention():
    from mlxterp.visualization import get_attention_patterns

    model = InterpretableModel(make_tiny_model("gemma3_text"))
    with model.trace(TOKENS) as trace:
        pass
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        patterns = get_attention_patterns(trace)
    assert sorted(patterns) == list(range(len(model.layers)))


def test_get_attention_patterns_warns_for_unsupported_attention():
    """An attention variant the reconstruction cannot see must be flagged."""
    from mlxterp.visualization import get_attention_patterns

    class TemperedAttention(nn.Module):
        def __init__(self, dim=16, n_heads=2):
            super().__init__()
            self.n_heads = n_heads
            self.scale = (dim // n_heads) ** -0.5
            self.q_proj = nn.Linear(dim, dim, bias=False)
            self.k_proj = nn.Linear(dim, dim, bias=False)
            self.v_proj = nn.Linear(dim, dim, bias=False)
            self.o_proj = nn.Linear(dim, dim, bias=False)

        def __call__(self, x, mask=None, cache=None):
            B, L, D = x.shape
            q, k, v = (
                p(x).reshape(B, L, self.n_heads, -1).transpose(0, 2, 1, 3)
                for p in (self.q_proj, self.k_proj, self.v_proj)
            )
            # a temperature factor hidden inside the module
            out = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=3.0 * self.scale, mask="causal"
            )
            return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, L, D))

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = TemperedAttention()

        def __call__(self, x):
            return x + self.self_attn(x, "causal")

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = [Block(), Block()]

        def __call__(self, x):
            for layer in self.layers:
                x = layer(x)
            return x

    mx.random.seed(0)
    model = InterpretableModel(Tiny())
    with model.trace(mx.random.normal((1, 6, 16))) as trace:
        pass
    with pytest.warns(UserWarning, match="do not reproduce"):
        get_attention_patterns(trace)


def test_no_unfaithful_weights_for_fused_qkv_attention():
    # GPT-2 uses a fused c_attn projection; weights must be absent rather than wrong.
    model = InterpretableModel(make_tiny_model("gpt2"))
    with model.trace(TOKENS) as trace:
        pass
    assert not [k for k in trace.activations if k.endswith(".attention_weights")]
