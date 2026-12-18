"""Tests for attribution_patching.

Attribution patching is a first-order approximation of activation patching, so the scores are
compared with central finite differences of the same metric, on tiny random models of five
architectures. The other tests check the input validation and the error for short prompts. One
test loads Llama-3.2-1B-Instruct-4bit (``--run-models``). The comparison with brute-force patching
on that model is in ``examples/attribution_patching.py``.
"""

import math
import pytest
import mlx.core as mx

from _tiny_models import FakeTokenizer, layer_key, make_tiny_model, short_layer_key
from mlxterp import InterpretableModel

ARCHS = ["llama", "llama_swa", "gpt2", "qwen3", "gemma2"]
CLEAN, CORRUPTED = "abcdef", "abcxef"
TARGET, FOIL = 40, 50


def _model(arch="llama"):
    return InterpretableModel(make_tiny_model(arch), tokenizer=FakeTokenizer())


def _attr(model, **kwargs):
    args = dict(clean_text=CLEAN, corrupted_text=CORRUPTED, target_token=TARGET, foil_token=FOIL)
    args.update(kwargs)
    return model.attribution_patching(**args)


def _metric(model, text, interventions=None):
    with model.trace(text, interventions=interventions or {}):
        logits = model.output.save()
    mx.eval(logits)
    return float(logits[0, -1, TARGET] - logits[0, -1, FOIL])


def _acts(model, arch, text, layer):
    with model.trace(text) as trace:
        pass
    return trace.activations[layer_key(arch, layer)]


@pytest.mark.parametrize("arch", ARCHS)
def test_matches_central_finite_difference(arch):
    """Attribution equals d metric / d eps for patching eps * (clean - corrupted)."""
    model = _model(arch)
    attr = _attr(model, position=None)
    eps = 1e-3
    for layer in range(3):
        delta = _acts(model, arch, CLEAN, layer) - _acts(model, arch, CORRUPTED, layer)
        key = short_layer_key(arch, layer)
        plus = _metric(model, CORRUPTED, {key: lambda x: x + eps * delta})
        minus = _metric(model, CORRUPTED, {key: lambda x: x - eps * delta})
        assert attr[layer] == pytest.approx((plus - minus) / (2 * eps), abs=5e-3)


@pytest.mark.parametrize("arch", ["llama", "gpt2"])
def test_last_position_matches_finite_difference(arch):
    model = _model(arch)
    attr = _attr(model, position=-1)
    eps = 1e-3
    for layer in range(3):
        delta = _acts(model, arch, CLEAN, layer) - _acts(model, arch, CORRUPTED, layer)
        delta = mx.concatenate([mx.zeros_like(delta[:, :-1]), delta[:, -1:]], axis=1)
        key = short_layer_key(arch, layer)
        plus = _metric(model, CORRUPTED, {key: lambda x: x + eps * delta})
        minus = _metric(model, CORRUPTED, {key: lambda x: x - eps * delta})
        assert attr[layer] == pytest.approx((plus - minus) / (2 * eps), abs=5e-3)


def test_negative_position_equals_absolute_position():
    model = _model()
    n = len(model.tokenizer.encode(CLEAN))
    assert _attr(model, position=-2) == pytest.approx(_attr(model, position=n - 2))


def test_negative_layer_is_counted_from_the_end():
    model = _model()
    assert _attr(model, layers=[-1]) == {2: pytest.approx(_attr(model)[2])}


@pytest.mark.parametrize("layers", [[], [3], [-4]])
def test_bad_layers_raise(layers):
    with pytest.raises((IndexError, ValueError)):
        _attr(_model(), layers=layers)


@pytest.mark.parametrize("position", [7, 20, -8])
def test_bad_position_raises(position):
    with pytest.raises(IndexError, match="position"):
        _attr(_model(), position=position)


@pytest.mark.parametrize("token", [-1, 128, 999])
def test_token_id_outside_vocabulary_raises(token):
    with pytest.raises(ValueError, match="vocabulary"):
        _attr(_model(), target_token=token)


def test_missing_attention_gradient_is_explained(monkeypatch):
    """MLX 0.32.4 on Metal cannot differentiate the fused attention for short prompts."""

    def no_gradient(fn):
        def run(*args):
            raise RuntimeError("[scaled_dot_product_attention] the vector kernels do not produce")

        return run

    model = _model()
    monkeypatch.setattr(mx, "grad", no_gradient)
    with pytest.raises(RuntimeError, match="longer prompt pair"):
        _attr(model)


def test_rejects_length_mismatch():
    with pytest.raises(ValueError, match="same length"):
        _attr(_model(), corrupted_text="abcdefg")


def test_rejects_unsupported_component():
    with pytest.raises(NotImplementedError):
        _attr(_model(), component="attn_head")


def test_zero_when_clean_equals_corrupted():
    attr = _attr(_model(), corrupted_text=CLEAN)
    assert all(v == 0.0 for v in attr.values())


@pytest.mark.requires_model
def test_real_model_returns_finite_scores():
    from mlx_lm import load

    base, tok = load("mlx-community/Llama-3.2-1B-Instruct-4bit")
    model = InterpretableModel(base, tokenizer=tok)
    attr = model.attribution_patching(
        "Here is a simple fact: Paris is the capital of France",
        "Here is a simple fact: London is the capital of France",
        " Paris",
        " London",
        layers=[0, 8, 15],
    )
    assert sorted(attr) == [0, 8, 15]
    assert all(math.isfinite(v) for v in attr.values())
