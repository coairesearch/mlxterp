"""
Test that the proxy API (model.layers[i].output.save()) works with real models.

This verifies the fix for the naming mismatch between wrappers and proxies.
"""

import mlx.core as mx
import pytest

from mlxterp import InterpretableModel

pytestmark = pytest.mark.requires_model


def _load_model():
    from mlx_lm import load

    base_model, tokenizer = load("mlx-community/Llama-3.2-1B-Instruct-4bit")
    return InterpretableModel(base_model, tokenizer=tokenizer)


def test_proxy_api_real_model():
    """model.layers[i].output.save() returns the recorded layer outputs."""
    model = _load_model()
    with model.trace("Hello, how are you?") as trace:
        layer_0 = model.layers[0].output.save()
        layer_5 = model.layers[5].output.save()
        layer_10 = model.layers[10].output.save()
        output = model.output.save()

    for idx, value in [(0, layer_0), (5, layer_5), (10, layer_10)]:
        assert value is not None, f"layer {idx} output was not captured"
        assert mx.array_equal(value, trace.activations[f"model.model.layers.{idx}"]).item()
    assert output is not None


def test_nested_proxy_access():
    """model.layers[i].self_attn.output.save() works for nested modules."""
    model = _load_model()
    with model.trace("Hello world") as trace:
        layer_5_attn = model.layers[5].self_attn.output.save()
        layer_3_mlp = model.layers[3].mlp.output.save()

    assert mx.array_equal(layer_5_attn, trace.activations["model.model.layers.5.self_attn"]).item()
    assert mx.array_equal(layer_3_mlp, trace.activations["model.model.layers.3.mlp"]).item()


if __name__ == "__main__":
    test_proxy_api_real_model()
    test_nested_proxy_access()
    print("ALL TESTS PASSED! The proxy API is fully functional!")
