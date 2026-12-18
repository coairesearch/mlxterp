"""
Comprehensive test of what is captured for a real model.
"""

import mlx.core as mx
from mlxterp import InterpretableModel, interventions as iv

HIDDEN_SIZE = 2048  # Llama-3.2-1B


def test_comprehensive():
    """Fine-grained activations are captured with the expected shapes."""
    from mlx_lm import load

    base_model, tokenizer = load("mlx-community/Llama-3.2-1B-Instruct-4bit")
    model = InterpretableModel(base_model, tokenizer=tokenizer)

    text = "Hello, how are you?"
    n_tokens = len(tokenizer.encode(text))
    with model.trace(text) as trace:
        pass
    activations = trace.activations

    # README: ~196 activations per forward pass for Llama-3.2-1B
    assert len(activations) > 100, f"only {len(activations)} activations captured"
    for key in (
        "model.model.layers.0",
        "model.model.layers.5.self_attn",
        "model.model.layers.3.self_attn.q_proj",
        "model.model.layers.7.mlp.gate_proj",
        "__model_output__",
    ):
        assert key in activations, f"missing activation {key}"
    assert activations["model.model.layers.5.self_attn"].shape == (1, n_tokens, HIDDEN_SIZE)
    assert activations["model.model.layers.3.self_attn.q_proj"].shape == (1, n_tokens, HIDDEN_SIZE)
    assert activations["__model_output__"].shape[:2] == (1, n_tokens)

    # an intervention on layer 5 changes its captured activation
    interventions = {"model.model.layers.5": iv.scale(0.5)}
    with model.trace(text, interventions=interventions) as modified:
        pass
    diff = mx.linalg.norm(
        activations["model.model.layers.5"] - modified.activations["model.model.layers.5"]
    ).item()
    assert diff > 0.1, f"intervention had no effect (difference norm {diff})"


if __name__ == "__main__":
    test_comprehensive()
    print("Comprehensive capture test passed")
