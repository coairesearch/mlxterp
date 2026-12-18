"""
Test that interventions work with real models, not just activation capture.
"""

import mlx.core as mx
from mlxterp import InterpretableModel, interventions as iv


def test_real_model_interventions():
    """Scaling layer 5 halves its output and changes the model output."""
    from mlx_lm import load

    base_model, tokenizer = load("mlx-community/Llama-3.2-1B-Instruct-4bit")
    model = InterpretableModel(base_model, tokenizer=tokenizer)
    text = "Hello, how are you?"

    with model.trace(text):
        baseline_layer_5 = model.layers[5].output.save()
        baseline_output = model.output.save()

    with model.trace(text, interventions={"layers.5": iv.scale(0.5)}):
        modified_layer_5 = model.layers[5].output.save()
        modified_output = model.output.save()

    # layers 0-5 are unchanged, so the recorded layer-5 output is exactly scaled
    assert mx.allclose(modified_layer_5, baseline_layer_5 * 0.5, atol=1e-6, rtol=1e-3)
    output_diff = mx.linalg.norm(baseline_output - modified_output).item()
    assert output_diff > 0.1, f"intervention did not affect the output (diff {output_diff})"


if __name__ == "__main__":
    test_real_model_interventions()
    print("SUCCESS! Interventions work on real models!")
