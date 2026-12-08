"""
Batched inputs of different lengths are right-padded.

Under causal attention, right padding leaves the activations at real token
positions exact, so they must equal the unbatched run. Position-based
utilities must resolve positions per sequence (``-1`` = that sequence's last
real token) and must never return activations computed at padding positions.
"""

import mlx.core as mx
import pytest

from _tiny_models import FakeTokenizer, layer_key, make_tiny_model
from mlxterp import InterpretableModel, batch_get_activations, get_activations

PROMPTS = ["hello world", "hi", "a somewhat longer prompt"]
ARCHS = ("llama", "gpt2", "qwen3", "gemma3_text")

# batched and unbatched kernels accumulate in a different order; float32
# differences reach ~5e-5 for activations of magnitude ~20 (gemma-3). the
# padding bugs these tests guard against produce errors of order 1.
TOL = dict(atol=1e-4, rtol=1e-4)


def _model(arch):
    return InterpretableModel(make_tiny_model(arch), tokenizer=FakeTokenizer())


def test_trace_reports_sequence_lengths():
    model = _model("llama")
    tokenizer = model.tokenizer
    with model.trace(PROMPTS) as trace:
        pass
    lengths = [len(tokenizer.encode(p)) for p in PROMPTS]
    assert trace.sequence_lengths == lengths
    assert trace.token_mask.shape == (len(PROMPTS), max(lengths))
    assert trace.token_mask.sum(axis=1).tolist() == lengths


def test_unpadded_inputs_report_full_lengths():
    model = _model("llama")
    tokens = mx.array([[1, 2, 3, 4], [5, 6, 7, 8]])
    with model.trace(tokens) as trace:
        pass
    assert trace.sequence_lengths == [4, 4]
    assert bool(mx.all(trace.token_mask))


@pytest.mark.parametrize("arch", ARCHS)
def test_batched_real_positions_match_unbatched(arch):
    model = _model(arch)
    n_layers = len(model.layers)
    with model.trace(PROMPTS) as batched:
        pass
    for i, prompt in enumerate(PROMPTS):
        n = len(model.tokenizer.encode(prompt))
        with model.trace(prompt) as single:
            pass
        for layer in range(n_layers):
            key = layer_key(arch, layer)
            assert mx.allclose(
                batched.activations[key][i, :n],
                single.activations[key][0],
                **TOL,
            ), f"{arch} layer {layer}, prompt {i}"


@pytest.mark.parametrize("arch", ARCHS)
def test_get_activations_last_position_is_last_real_token(arch):
    model = _model(arch)
    batched = get_activations(model, PROMPTS, layers=[0, 2], positions=-1)
    assert set(batched) == {"layer_0", "layer_2"}
    for i, prompt in enumerate(PROMPTS):
        single = get_activations(model, prompt, layers=[0, 2], positions=-1)
        for name in ("layer_0", "layer_2"):
            assert mx.allclose(batched[name][i], single[name][0], **TOL)


def test_get_activations_multiple_negative_positions():
    model = _model("llama")
    batched = get_activations(model, PROMPTS, layers=[1], positions=[-2, -1])
    for i, prompt in enumerate(PROMPTS):
        single = get_activations(model, prompt, layers=[1], positions=[-2, -1])
        assert mx.allclose(batched["layer_1"][i], single["layer_1"][0], **TOL)


def test_get_activations_rejects_padding_positions():
    model = _model("llama")
    # position 5 exists in the padded batch but is padding for "hi" (3 tokens).
    with pytest.raises(ValueError, match="padding"):
        get_activations(model, PROMPTS, layers=[0], positions=5)


def test_batch_get_activations_matches_single_prompts():
    model = _model("llama")
    batched = batch_get_activations(model, PROMPTS, layers=[2], positions=-1, batch_size=2)
    for i, prompt in enumerate(PROMPTS):
        single = get_activations(model, prompt, layers=[2], positions=-1)
        assert mx.allclose(batched["layer_2"][i], single["layer_2"][0], **TOL)


def test_real_token_activations_drop_padding():
    from mlxterp.utils import real_token_activations

    model = _model("llama")
    key = layer_key("llama", 1)
    with model.trace(PROMPTS) as batched:
        pass
    flat = real_token_activations(batched, key)

    expected = []
    for prompt in PROMPTS:
        with model.trace(prompt) as single:
            pass
        expected.append(single.activations[key][0])
    expected = mx.concatenate(expected, axis=0)

    assert flat.shape == expected.shape
    assert mx.allclose(flat, expected, **TOL)
