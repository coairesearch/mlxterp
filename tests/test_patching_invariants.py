"""
Exact identities every activation-patching implementation must satisfy.

1. Restoring the complete output of any block from the clean run reproduces
   the clean output: downstream computation only sees restored values.
2. Patching a run with its own activations changes nothing - also when that run
   is itself corrupted through a replaced embedding, as in causal tracing
   (Meng et al., 2022), where one corrupted embedding is reused for every
   patched run of a sweep.
"""

import mlx.core as mx
import pytest

from _tiny_models import (
    TOKENS,
    FakeTokenizer,
    embedding_module,
    layer_key,
    make_tiny_model,
    short_embedding_key,
    short_layer_key,
)
from mlxterp import InterpretableModel
from mlxterp import interventions as iv

ARCHS = ("llama", "gpt2", "qwen3", "gemma2", "gemma3_text")
CLEAN = TOKENS
CORRUPTED = mx.array([[11, 12, 13, 3, 7, 2, 8, 4, 6, 10]])


def replace_at_position(value, position):
    def _patch(x):
        mask = (mx.arange(x.shape[1]) == position)[None, :, None]
        return mx.where(mask, value, x)

    return _patch


@pytest.mark.parametrize("arch", ARCHS)
def test_full_block_restoration_recovers_clean_output(arch):
    model = InterpretableModel(make_tiny_model(arch))
    with model.trace(CLEAN) as clean:
        clean_out = model.output.save()
    mx.eval(clean_out)

    for layer in range(len(model.layers)):
        clean_act = clean.activations[layer_key(arch, layer)]
        interventions = {short_layer_key(arch, layer): iv.replace_with(clean_act)}
        with model.trace(CORRUPTED, interventions=interventions):
            patched_out = model.output.save()
        assert mx.allclose(patched_out, clean_out, atol=1e-5, rtol=1e-5), f"{arch} layer {layer}"


@pytest.mark.parametrize("arch", ARCHS)
def test_self_patch_in_embedding_corrupted_run_changes_nothing(arch):
    base = make_tiny_model(arch)
    model = InterpretableModel(base)
    embedding = embedding_module(base, arch)(CLEAN)
    mx.random.seed(1)
    noisy = embedding + 0.5 * mx.random.normal(embedding.shape)
    mx.eval(noisy)
    corrupt = {short_embedding_key(arch): iv.replace_with(noisy)}

    with model.trace(CLEAN, interventions=corrupt) as corrupted:
        corrupted_out = model.output.save()
    mx.eval(corrupted_out)
    corrupted_acts = {
        layer: corrupted.activations[layer_key(arch, layer)] for layer in range(len(model.layers))
    }

    for layer, act in corrupted_acts.items():
        interventions = {**corrupt, short_layer_key(arch, layer): replace_at_position(act, 2)}
        with model.trace(CLEAN, interventions=interventions):
            patched_out = model.output.save()
        assert mx.allclose(
            patched_out, corrupted_out, atol=1e-5, rtol=1e-5
        ), f"{arch} layer {layer}"


@pytest.mark.parametrize("arch", ("llama", "gpt2"))
def test_builtin_activation_patching_full_restoration_is_100_percent(arch):
    model = InterpretableModel(make_tiny_model(arch), tokenizer=FakeTokenizer())
    results = model.activation_patching(
        clean_text="abcdefgh", corrupted_text="xyzdefgh", component="output"
    )
    assert sorted(results) == list(range(len(model.layers)))
    for layer, recovery in results.items():
        assert recovery == pytest.approx(100.0, abs=1e-3), f"layer {layer}: {recovery:.3f}%"


# ---------------------------------------------------------------------------
# replace_with on values of another sequence length (aligned at the end by default)
# ---------------------------------------------------------------------------

TARGET = mx.arange(20, dtype=mx.float32).reshape(1, 5, 4)
LONGER = 100 + mx.arange(28, dtype=mx.float32).reshape(1, 7, 4)
SHORTER = -1 - mx.arange(12, dtype=mx.float32).reshape(1, 3, 4)


@pytest.mark.parametrize(
    "source, align, expected",
    [
        (LONGER, "end", LONGER[:, -5:]),
        (LONGER, "start", LONGER[:, :5]),
        (SHORTER, "end", mx.concatenate([TARGET[:, :2], SHORTER], axis=1)),
        (SHORTER, "start", mx.concatenate([SHORTER, TARGET[:, 3:]], axis=1)),
        (LONGER[0], "end", LONGER[0, -5:]),  # 2-D values align on axis 0
    ],
    ids=["longer-end", "longer-start", "shorter-end", "shorter-start", "2d-end"],
)
def test_replace_with_aligns_values_of_another_length(source, align, expected):
    target = TARGET if source.ndim == 3 else TARGET[0]
    assert mx.array_equal(iv.replace_with(source, align=align)(target), expected)


def test_replace_with_default_is_end_and_strict_raises():
    assert mx.array_equal(iv.replace_with(LONGER)(TARGET), LONGER[:, -5:])
    with pytest.raises(ValueError, match="Shape mismatch"):
        iv.replace_with(LONGER, align="strict")(TARGET)


def test_replace_with_same_shape_returns_a_cast_copy():
    source = LONGER[:, :5]
    out = iv.replace_with(source)(TARGET.astype(mx.float16))
    assert out is not source and out.dtype == mx.float16
    assert mx.array_equal(out, source.astype(mx.float16))


@pytest.mark.parametrize("arch", ARCHS)
def test_patching_a_shorter_run_equals_assigning_the_aligned_slice(arch):
    # the intervention path (replace_with, end-aligned) and in-trace assignment
    # of the last 8 positions must give the same run
    model = InterpretableModel(make_tiny_model(arch))
    short = CORRUPTED[:, 2:]
    with model.trace(CLEAN) as clean:
        pass
    source = clean.activations[layer_key(arch, 1)]

    with model.trace(short, interventions={short_layer_key(arch, 1): iv.replace_with(source)}):
        by_intervention = model.output.save()
    with model.trace(short):
        model.layers_output[1] = source[:, -short.shape[1] :]
        by_assignment = model.output.save()

    assert mx.array_equal(by_intervention, by_assignment)


# ---------------------------------------------------------------------------
# model.activation_patching against recovery computed by hand
# ---------------------------------------------------------------------------


def test_builtin_activation_patching_equals_hand_computed_recovery():
    """Recovery of the last-token logits (L2), per layer, from an independent forward pass."""
    from test_intervention_semantics import reference_llama_forward

    base = make_tiny_model("llama")
    tokenizer = FakeTokenizer()
    model = InterpretableModel(base, tokenizer=tokenizer)
    clean_text, corrupted_text = "abcdefgh", "xyzdefgh"
    results = model.activation_patching(
        clean_text=clean_text, corrupted_text=corrupted_text, component="mlp"
    )

    clean = mx.array([tokenizer.encode(clean_text)])
    corrupted = mx.array([tokenizer.encode(corrupted_text)])
    clean_mlp = {}

    def keep(i, out):
        clean_mlp[i] = out
        return out

    clean_last = reference_llama_forward(base, clean, mlp_hook=keep)[0, -1]
    corrupted_last = reference_llama_forward(base, corrupted)[0, -1]

    def l2(a, b):
        return mx.sqrt(mx.sum((a - b).astype(mx.float32) ** 2)).item()

    baseline = l2(corrupted_last, clean_last)
    assert baseline > 0.1, "precondition: the prompts must change the prediction"
    for layer in range(len(model.layers)):

        def restore(i, out, layer=layer):
            return clean_mlp[i] if i == layer else out

        patched_last = reference_llama_forward(base, corrupted, mlp_hook=restore)[0, -1]
        expected = (baseline - l2(patched_last, clean_last)) / baseline * 100
        assert results[layer] == pytest.approx(expected, abs=1e-2), f"layer {layer}"
    # at least one partial effect, so the test is not only about the 0 % / 100 % cases
    assert any(1 < r < 99 for r in results.values()), results
