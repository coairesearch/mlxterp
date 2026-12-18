"""
Test access to nested modules like model.layers[0].self_attn.q_proj.output
"""

import mlx.core as mx

from mlxterp import InterpretableModel

HIDDEN_SIZE = 2048  # Llama-3.2-1B


def test_nested_access():
    """Nested proxies return the activations recorded for those modules."""
    from mlx_lm import load

    base_model, tokenizer = load("mlx-community/Llama-3.2-1B-Instruct-4bit")
    model = InterpretableModel(base_model, tokenizer=tokenizer)
    text = "Hello world"
    n_tokens = len(tokenizer.encode(text))

    with model.trace(text) as trace:
        layer_0 = model.layers[0].output.save()
        attn_0 = model.layers[0].self_attn.output.save()
        q_proj_0 = model.layers[0].self_attn.q_proj.output.save()
        mlp_0 = model.layers[0].mlp.output.save()
        output = model.output.save()

    for name, value in [
        ("layer", layer_0),
        ("self_attn", attn_0),
        ("q_proj", q_proj_0),
        ("mlp", mlp_0),
        ("output", output),
    ]:
        assert value is not None, f"{name} output was not captured"
    for value in (layer_0, attn_0, q_proj_0, mlp_0):
        assert value.shape == (1, n_tokens, HIDDEN_SIZE)
    assert output.shape[:2] == (1, n_tokens)
    assert mx.array_equal(attn_0, trace.activations["model.model.layers.0.self_attn"]).item()


if __name__ == "__main__":
    test_nested_access()
    print("Nested module access works")
