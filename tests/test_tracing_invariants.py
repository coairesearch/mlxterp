"""
Invariants of tracing, checked on tiny random models (no downloads).

Wrapping must be invisible: a trace without interventions has to reproduce the
bare model exactly, and the model must be structurally identical afterwards,
including after errors inside the trace.
"""

import mlx.core as mx
import pytest
from mlx.utils import tree_flatten

from _tiny_models import ALL_ARCHS, TOKENS, layer_key, make_tiny_model, short_layer_key
from mlxterp import InterpretableModel
from mlxterp import interventions as iv
from mlxterp.core import TraceContext


def _assert_no_wrappers_left(base):
    for name, module in base.named_modules():
        for attr, value in vars(module).items():
            assert not hasattr(value, "_wrapped_layer"), f"wrapper left at {name}.{attr}"
        for attr, value in module.items():
            if isinstance(value, list):
                for i, item in enumerate(value):
                    assert not hasattr(item, "_wrapped_layer"), f"wrapper left at {name}.{attr}.{i}"


@pytest.mark.parametrize("arch", ALL_ARCHS)
def test_trace_without_interventions_matches_bare_model(arch):
    base = make_tiny_model(arch)
    expected = base(TOKENS)
    mx.eval(expected)

    model = InterpretableModel(base)
    with model.trace(TOKENS):
        output = model.output.save()

    assert mx.array_equal(output, expected)


@pytest.mark.parametrize("arch", ALL_ARCHS)
def test_model_structure_restored_after_trace(arch):
    base = make_tiny_model(arch)
    modules_before = [(name, type(m)) for name, m in base.named_modules()]
    params_before = tree_flatten(base.parameters())

    model = InterpretableModel(base)
    with model.trace(TOKENS):
        pass

    assert [(name, type(m)) for name, m in base.named_modules()] == modules_before
    params_after = tree_flatten(base.parameters())
    assert [k for k, _ in params_after] == [k for k, _ in params_before]
    for (_, before), (_, after) in zip(params_before, params_after):
        assert mx.array_equal(before, after)
    _assert_no_wrappers_left(base)


def test_model_restored_after_exception_in_trace_body():
    base = make_tiny_model("llama")
    expected = base(TOKENS)
    model = InterpretableModel(base)

    with pytest.raises(ZeroDivisionError):
        with model.trace(TOKENS):
            1 / 0

    assert TraceContext.current() is None
    _assert_no_wrappers_left(base)
    assert mx.array_equal(base(TOKENS), expected)


def test_model_restored_after_exception_in_intervention():
    base = make_tiny_model("llama")
    expected = base(TOKENS)
    model = InterpretableModel(base)

    def failing_intervention(x):
        raise RuntimeError("intervention failed")

    with pytest.raises(RuntimeError, match="intervention failed"):
        with model.trace(TOKENS, interventions={"layers.0": failing_intervention}):
            pass

    assert TraceContext.current() is None
    _assert_no_wrappers_left(base)
    assert mx.array_equal(base(TOKENS), expected)


# ---------------------------------------------------------------------------
# the record of a hook point is the value the model continues with
# ---------------------------------------------------------------------------


def _plain(model):
    with model.trace(TOKENS) as plain:
        pass
    return plain


@pytest.mark.parametrize("arch", ALL_ARCHS)
def test_record_and_next_input_equal_the_intervened_value(arch):
    model = InterpretableModel(make_tiny_model(arch))
    plain = _plain(model)
    expected = plain.activations[layer_key(arch, 1)] * 0.5  # exact in floating point

    with model.trace(TOKENS, interventions={short_layer_key(arch, 1): iv.scale(0.5)}) as t:
        received = model.layers_input[2].save()

    assert mx.array_equal(t.activations[layer_key(arch, 1)], expected)
    assert mx.array_equal(received, expected)


@pytest.mark.parametrize("arch", ALL_ARCHS)
def test_inplace_edit_before_moving_on_is_recorded_and_delivered(arch):
    model = InterpretableModel(make_tiny_model(arch))
    plain = _plain(model)
    expected = mx.array(plain.activations[layer_key(arch, 1)])
    expected[:, 0] = 0.0

    with model.trace(TOKENS) as t:
        h = model.layers_output[1]
        h[:, 0] = 0.0
        received = model.layers_input[2].save()

    assert mx.array_equal(t.activations[layer_key(arch, 1)], expected)
    assert mx.array_equal(received, expected)


@pytest.mark.parametrize("arch", ALL_ARCHS)
def test_inplace_edit_after_moving_on_changes_neither_record_nor_output(arch):
    # once the forward pass has passed layer 1, editing the array handed out
    # for it must not rewrite history: the record keeps what the model used
    model = InterpretableModel(make_tiny_model(arch))
    plain = _plain(model)

    with model.trace(TOKENS) as t:
        h = model.layers_output[1]
        later = model.layers_output[2].save()
        h[:, 0] = 0.0
        output = model.output.save()

    assert mx.array_equal(t.activations[layer_key(arch, 1)], plain.activations[layer_key(arch, 1)])
    assert mx.array_equal(later, plain.activations[layer_key(arch, 2)])
    assert mx.array_equal(output, plain.output)
