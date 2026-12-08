"""
Interleaved execution of the trace body and the forward pass (nnsight semantics).

Inside ``with model.trace(x):`` module inputs and outputs can be read and
assigned while the model runs. These tests pin down the contract:

1. Observation is free: reading values mid-forward leaves every output and
   every recorded activation bit-identical to an untouched run.
2. Writing is an intervention: assigning a value is exactly equivalent to the
   corresponding ``interventions=`` entry, including in-place edits.
3. Order is enforced: reads and writes follow execution order; anything that
   could not take effect raises instead of being ignored. Already-passed
   outputs stay readable when they were recorded (``cache=True``).
4. Robustness: errors on either side propagate, the model is always restored
   and no forward thread outlives its trace.
"""

import threading

import mlx.core as mx
import mlx.nn as nn
import pytest

from _tiny_models import (
    ALL_ARCHS,
    TOKENS,
    FakeTokenizer,
    embedding_key,
    layer_key,
    make_tiny_model,
    short_layer_key,
)
from mlxterp import InterpretableModel
from mlxterp import interventions as iv
from mlxterp.core.interleave import MissedPointError
from mlxterp.core.proxy import TracedArray

CORRUPTED = mx.array([[11, 12, 13, 3, 7, 2, 8, 4, 6, 10]])


def _model(arch):
    return InterpretableModel(make_tiny_model(arch), tokenizer=FakeTokenizer())


def _mid(model):
    return len(model.layers) // 2


# ---------------------------------------------------------------------------
# 1. observation is free
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arch", ALL_ARCHS)
def test_reading_mid_forward_changes_nothing(arch):
    model = _model(arch)
    bare = model.model(TOKENS)
    with model.trace(TOKENS) as sync_trace:
        pass
    with model.trace(TOKENS) as interleaved:
        h = model.layers[_mid(model)].output.save()
        logits = model.output.save()

    assert mx.array_equal(logits, bare)
    assert mx.array_equal(interleaved.output, sync_trace.output)
    assert set(interleaved.activations) == set(sync_trace.activations)
    for key, value in sync_trace.activations.items():
        if isinstance(value, mx.array):
            assert mx.array_equal(interleaved.activations[key], value), key
    assert mx.array_equal(h, sync_trace.activations[layer_key(arch, _mid(model))])


@pytest.mark.parametrize("arch", ("llama", "gpt2", "gemma3_text"))
def test_read_values_are_traced_arrays_named_like_before(arch):
    model = _model(arch)
    with model.trace(TOKENS) as trace:
        value = model.layers[1].output
        saved = value.save()
    assert isinstance(value, TracedArray) and saved is value
    assert "layers.1.output" in trace.saved_values
    # TracedArray behaves like an mx.array
    assert mx.array_equal(value * 2, trace.activations[layer_key(arch, 1)] * 2)


# ---------------------------------------------------------------------------
# 2. writing is an intervention
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arch", ALL_ARCHS)
def test_assignment_equals_replace_with_intervention(arch):
    model = _model(arch)
    with model.trace(TOKENS) as clean:
        pass
    layer = _mid(model)
    clean_act = clean.activations[layer_key(arch, layer)]

    with model.trace(
        CORRUPTED, interventions={short_layer_key(arch, layer): iv.replace_with(clean_act)}
    ):
        expected = model.output.save()
    with model.trace(CORRUPTED):
        model.layers[layer].output = clean_act
        patched = model.output.save()
    assert mx.array_equal(patched, expected)


@pytest.mark.parametrize("arch", ("llama", "gpt2", "qwen3", "gemma2"))
def test_in_place_edit_reaches_the_forward_pass(arch):
    model = _model(arch)
    mx.random.seed(0)
    vector = mx.random.normal((64,))

    def add_at_last(x):
        mask = (mx.arange(x.shape[1]) == x.shape[1] - 1)[None, :, None]
        return x + mask * vector

    with model.trace(TOKENS, interventions={short_layer_key(arch, 1): add_at_last}):
        expected = model.output.save()
    with model.trace(TOKENS):
        h = model.layers[1].output
        h[:, -1] += vector
        edited = model.output.save()
    assert mx.allclose(edited, expected, atol=1e-6, rtol=1e-6)


def test_steering_several_layers_in_one_trace():
    model = _model("llama")
    vector = mx.ones((64,)) * 0.1
    with model.trace(TOKENS, interventions={f"layers.{i}": iv.add_vector(vector) for i in (0, 2)}):
        expected = model.output.save()
    with model.trace(TOKENS):
        for i in (0, 2):
            model.layers[i].output = model.layers[i].output + vector
        steered = model.output.save()
    assert mx.allclose(steered, expected, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("arch", ("llama", "qwen3", "gemma2"))
def test_block_input_equals_previous_block_output(arch):
    model = _model(arch)
    with model.trace(TOKENS):
        inputs = [model.layers[i].input for i in range(1, len(model.layers))]
    with model.trace(TOKENS) as trace:
        pass
    for i, value in enumerate(inputs, start=1):
        assert mx.array_equal(value, trace.activations[layer_key(arch, i - 1)]), i


@pytest.mark.parametrize("arch,scaled", [("llama", False), ("gemma2", True), ("gemma3_text", True)])
def test_first_block_input_is_not_always_the_embedding_output(arch, scaled):
    # gemma multiplies the embedding by sqrt(hidden_size) inside the model's
    # __call__, after embed_tokens: the residual stream entering block 0 is
    # then not the embedding module's output.
    model = _model(arch)
    with model.trace(TOKENS) as trace:
        block_input = model.layers[0].input.save()
    embedding = trace.activations[embedding_key(arch)]
    factor = mx.array(64**0.5, dtype=embedding.dtype) if scaled else 1.0
    assert mx.allclose(block_input, embedding * factor, atol=1e-5, rtol=1e-5)
    if scaled:
        assert not mx.allclose(block_input, embedding)


@pytest.mark.parametrize("arch", ("llama", "gemma2"))
def test_input_assignment_equals_patching_previous_output(arch):
    model = _model(arch)
    with model.trace(TOKENS) as clean:
        pass
    clean_act = clean.activations[layer_key(arch, 0)]
    with model.trace(
        CORRUPTED, interventions={short_layer_key(arch, 0): iv.replace_with(clean_act)}
    ):
        expected = model.output.save()
    with model.trace(CORRUPTED):
        model.layers[1].input = clean_act
        patched = model.output.save()
    assert mx.array_equal(patched, expected)


def test_assignment_composes_after_up_front_intervention():
    # the up-front intervention runs first; the in-trace assignment sees and
    # replaces its result.
    model = _model("llama")
    with model.trace(TOKENS, interventions={"layers.1": iv.scale(0.0)}):
        seen = model.layers[1].output.save()
        model.layers[1].output = seen + 1.0
        out = model.output.save()
    with model.trace(TOKENS, interventions={"layers.1": lambda x: x * 0.0 + 1.0}):
        expected = model.output.save()
    assert mx.array_equal(seen, mx.zeros_like(seen))
    assert mx.array_equal(out, expected)


def test_read_after_write_returns_the_written_value():
    model = _model("llama")
    replacement = mx.ones((1, TOKENS.shape[1], 64))
    with model.trace(TOKENS):
        model.layers[1].output = replacement
        again = model.layers[1].output
    assert mx.array_equal(again, replacement)


# ---------------------------------------------------------------------------
# 3. order is enforced
# ---------------------------------------------------------------------------


def test_reading_a_passed_output_uses_the_record():
    model = _model("llama")
    with model.trace(TOKENS) as trace:
        late = model.layers[2].output
        early = model.layers[0].output  # already passed, but recorded
    assert mx.array_equal(early, trace.activations["model.model.layers.0"])
    assert mx.array_equal(late, trace.activations["model.model.layers.2"])


def test_reading_a_passed_output_without_cache_raises():
    model = _model("llama")
    with pytest.raises(MissedPointError, match="already passed"):
        with model.trace(TOKENS, cache=False):
            _ = model.layers[2].output
            _ = model.layers[0].output


def test_reading_a_passed_input_raises():
    model = _model("llama")
    with pytest.raises(MissedPointError, match="already passed"):
        with model.trace(TOKENS):
            _ = model.layers[2].output
            _ = model.layers[1].input


def test_writing_after_the_forward_finished_raises():
    model = _model("llama")
    with pytest.raises(MissedPointError, match="already run"):
        with model.trace(TOKENS) as trace:
            _ = trace.activations  # runs the forward pass to the end
            model.layers[1].output = mx.zeros((1, TOKENS.shape[1], 64))


def test_module_that_is_never_called_raises():
    class WithUnusedModule(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = [nn.Linear(8, 8) for _ in range(2)]
            self.unused = nn.Linear(8, 8)

        def __call__(self, x):
            for layer in self.layers:
                x = layer(x)
            return x

    model = InterpretableModel(WithUnusedModule())
    with pytest.raises(MissedPointError, match="not called"):
        with model.trace(mx.ones((1, 8))):
            _ = model.layers[0].output
            _ = _read_point("model.unused")


def _read_point(full_name):
    """Read a module output by its full name (no proxy exists for non-layer modules yet)."""
    from mlxterp.core.proxy import TraceContext

    return TraceContext.current().trace.get_point(full_name, "output")


# ---------------------------------------------------------------------------
# 4. robustness
# ---------------------------------------------------------------------------


def _forward_threads():
    return [t for t in threading.enumerate() if t.name == "mlxterp-forward"]


def test_error_in_body_stops_forward_and_restores_model():
    model = _model("llama")
    original = model.model.model.layers
    with pytest.raises(KeyError, match="from the body"):
        with model.trace(TOKENS):
            _ = model.layers[1].output
            raise KeyError("from the body")
    assert model.model.model.layers is original
    assert "layers" not in vars(model.model.model)
    assert not _forward_threads()
    # the model still works and traces normally afterwards
    with model.trace(TOKENS):
        out = model.output.save()
    assert mx.array_equal(out, model.model(TOKENS))


def test_error_in_forward_reaches_the_body():
    model = _model("llama")

    def failing(_):
        raise ArithmeticError("intervention failed")

    with pytest.raises(ArithmeticError, match="intervention failed"):
        with model.trace(TOKENS, interventions={"layers.1.mlp": failing}):
            _ = model.layers[2].output
    assert not _forward_threads()
    assert "layers" not in vars(model.model.model)


def test_no_forward_thread_outlives_its_trace():
    model = _model("llama")
    for _ in range(20):
        with model.trace(TOKENS):
            model.layers[1].output = model.layers[1].output * 1.0
    assert not _forward_threads()


def test_calling_the_model_inside_the_body_is_not_traced():
    model = _model("llama")
    with model.trace(TOKENS, interventions={"layers.1": iv.zero_out}) as trace:
        h = model.layers[0].output
        direct = model.model(CORRUPTED)  # foreign call: no intervention, no record
    assert mx.array_equal(direct, make_tiny_model("llama")(CORRUPTED))
    with model.trace(TOKENS) as plain:
        pass
    assert mx.array_equal(
        trace.activations["model.model.layers.0"], plain.activations["model.model.layers.0"]
    )
    assert mx.array_equal(h, plain.activations["model.model.layers.0"])


def test_nested_trace_inside_the_body():
    model = _model("llama")
    with model.trace(TOKENS) as clean:
        pass
    with model.trace(CORRUPTED) as outer:
        _ = model.layers[0].output
        with model.trace(TOKENS) as inner:
            inner_h = model.layers[1].output.save()
        model.layers[1].output = inner_h  # patch the clean value into the outer run
        outer_out = model.output.save()
    assert mx.array_equal(inner_h, clean.activations["model.model.layers.1"])
    with model.trace(CORRUPTED, interventions={"layers.1": iv.replace_with(inner_h)}):
        expected = model.output.save()
    assert mx.array_equal(outer_out, expected)
    assert "layers" not in vars(model.model.model)


def test_cache_false_keeps_only_the_output():
    model = _model("llama")
    with model.trace(TOKENS) as cached:
        pass
    with model.trace(TOKENS, cache=False) as lean:
        h = model.layers[1].output.save()
    assert list(lean.activations) == ["__model_output__"]
    assert mx.array_equal(lean.output, cached.output)
    assert mx.array_equal(h, cached.activations["model.model.layers.1"])


def test_padded_batch_interleaved():
    model = _model("llama")
    prompts = ["ab", "abcdef"]
    with model.trace(prompts) as sync_trace:
        pass
    with model.trace(prompts) as interleaved:
        h = model.layers[1].output.save()
    assert interleaved.sequence_lengths == [3, 7]
    assert mx.array_equal(interleaved.output, sync_trace.output)
    assert mx.array_equal(h, sync_trace.activations["model.model.layers.1"])
