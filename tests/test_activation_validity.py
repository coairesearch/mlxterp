"""
Test that captured activations are actually valid, not NaN or corrupted.
"""

import mlx.core as mx
from mlxterp import InterpretableModel


def test_activation_validity():
    """Captured activations must be finite floating-point arrays."""
    from mlx_lm import load

    base_model, tokenizer = load("mlx-community/Llama-3.2-1B-Instruct-4bit")
    model = InterpretableModel(base_model, tokenizer=tokenizer)

    with model.trace("Hello, how are you?"):
        layer_0 = model.layers[0].output.save()
        layer_5 = model.layers[5].output.save()
        output = model.output.save()

    for name, value in [("layer 0", layer_0), ("layer 5", layer_5), ("output", output)]:
        assert value is not None, f"{name} was not captured"
        assert value.dtype in (mx.float16, mx.bfloat16, mx.float32), f"{name}: {value.dtype}"
        assert not mx.any(mx.isnan(value)).item(), f"{name} contains NaN"
        assert not mx.any(mx.isinf(value)).item(), f"{name} contains Inf"


if __name__ == "__main__":
    test_activation_validity()
    print("SUCCESS! All activations are valid (no NaN/Inf)")
