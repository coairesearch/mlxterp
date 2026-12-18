"""
Verify layer activation capture with a simple custom model and a real mlx-lm model.
"""

import mlx.core as mx
import mlx.nn as nn
from mlxterp import InterpretableModel


def test_simple_model():
    """Simple custom models: layer outputs are captured and outputs unchanged."""

    class SimpleModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = [nn.Linear(64, 64) for _ in range(4)]

        def __call__(self, x):
            for layer in self.layers:
                x = layer(x)
            return x

    base = SimpleModel()
    model = InterpretableModel(base)
    input_data = mx.random.normal((1, 64))
    expected = base(input_data)

    with model.trace(input_data):
        layer_0 = model.layers[0].output.save()
        layer_2 = model.layers[2].output.save()
        output = model.output.save()

    assert mx.array_equal(layer_0, base.layers[0](input_data))
    assert layer_2.shape == (1, 64)
    assert mx.array_equal(output, expected)


def test_real_model():
    """Real mlx-lm model: layer outputs are captured for all requested layers."""
    from mlx_lm import load

    base_model, tokenizer = load("mlx-community/Llama-3.2-1B-Instruct-4bit")
    model = InterpretableModel(base_model, tokenizer=tokenizer)
    assert len(model.layers) == 16

    text = "Hello, how are you?"
    n_tokens = len(tokenizer.encode(text))
    with model.trace(text):
        layers = {i: model.layers[i].output.save() for i in (0, 5, 10)}
        output = model.output.save()

    for idx, value in layers.items():
        assert value is not None, f"layer {idx} output was not captured"
        assert value.shape == (1, n_tokens, 2048)
    assert output.shape[:2] == (1, n_tokens)


if __name__ == "__main__":
    test_simple_model()
    test_real_model()
    print("SUCCESS! Layer activations are captured!")
