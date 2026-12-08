"""
Core review of 2026-11-16: reproducers of the findings and the checks found sound.

An independent review of ``mlxterp/core`` reported 21 findings (F1-F21) and
three hypotheses (H1-H3); its reproducers asserted the correct behaviour and
failed on the reviewed tree. They are kept here, adapted to the decisions
taken for each finding, together with the review's "checked and found sound"
items (``test_S*``), which passed before the fixes and must keep passing.

Decisions that differ from the reviewer's first proposal are named in the
test's docstring. Everything runs on the tiny random models of
``_tiny_models.py``.
"""

import os
import subprocess
import sys
import textwrap
import threading
import warnings

import mlx.core as mx
import mlx.nn as nn
import pytest

from _tiny_models import ALL_ARCHS, TOKENS, FakeTokenizer, make_tiny_model
from mlxterp import InterpretableModel
from mlxterp import interventions as iv
from mlxterp.core.interleave import MissedPointError, WriteDtypeWarning
from mlxterp.core.proxy import TraceContext
from mlxterp.core.trace import discover_modules
from mlxterp.nnterp import RightPaddingWarning

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(TESTS_DIR)
N = 8
GEN = dict(max_new_tokens=N, eos_token_id=None)


@pytest.fixture(scope="module")
def llama():
    base = make_tiny_model("llama")
    return base, InterpretableModel(base, tokenizer=FakeTokenizer())


def _forward_threads():
    return [t.name for t in threading.enumerate() if t.name == "mlxterp-forward"]


def _state(base):
    shadowed = [n for n, (p, a, i, mod) in discover_modules(base, "model").items() if a in vars(p)]
    return (
        len(shadowed),
        len(TraceContext._stack),
        len(_forward_threads()),
        str(mx.default_stream(mx.default_device())),
    )


# ======================================================================
# findings
# ======================================================================


def _noise_run(model, seed, interleaved):
    mx.random.seed(seed)
    with model.trace(TOKENS, interventions={"layers.0": iv.noise(1.0)}) as t:
        if interleaved:
            model.layers_output[1].save()  # any in-body read moves the forward to a worker thread
    out = t.output
    mx.eval(out)
    return out


# ---------------------------------------------------------------- F1 (critical)
def test_F1_noise_differs_between_seeds_in_interleaved_trace(llama):
    _, model = llama
    a, b = _noise_run(model, 0, True), _noise_run(model, 1, True)
    assert not mx.array_equal(a, b).item(), "seed 0 and seed 1 gave the same noise"


def test_F1_repeated_noise_traces_are_independent(llama):
    _, model = llama
    outs = []
    for _ in range(3):  # no reseeding: three samples should be three different draws
        with model.trace(TOKENS, interventions={"layers.0": iv.noise(1.0)}) as t:
            model.layers_output[1].save()
        outs.append(t.activations["model.model.layers.0"])
    assert not mx.array_equal(
        outs[0], outs[1]
    ).item(), "every interleaved trace drew the same noise"


def test_F1_same_seed_same_result_with_and_without_a_read(llama):
    _, model = llama
    assert mx.array_equal(_noise_run(model, 0, False), _noise_run(model, 0, True)).item()


def test_F1_caller_random_sequence_after_a_trace_does_not_depend_on_reads(llama):
    """The caller's random state is reseeded on exit in both modes (decision: seed both sides)."""
    _, model = llama
    after = []
    for interleaved in (False, True):
        _noise_run(model, 7, interleaved)
        after.append(mx.random.normal((4,)))
    assert mx.array_equal(after[0], after[1]).item()


def test_F1_forward_seed_is_recorded_and_reproduces_the_noise(llama):
    _, model = llama
    mx.random.seed(3)
    with model.trace(TOKENS, interventions={"layers.0": iv.noise(1.0)}) as t1:
        model.layers_output[1].save()
    mx.random.seed(3)
    with model.trace(TOKENS, interventions={"layers.0": iv.noise(1.0)}) as t2:
        pass
    assert isinstance(t1.forward_seed, int) and t1.forward_seed == t2.forward_seed
    assert mx.array_equal(t1.output, t2.output).item()


def test_F1_noise_with_a_key_is_the_same_in_every_trace(llama):
    _, model = llama
    outs = []
    for seed in (0, 1):
        mx.random.seed(seed)
        with model.trace(
            TOKENS, interventions={"layers.0": iv.noise(1.0, key=mx.random.key(5))}
        ) as t:
            model.layers_output[1].save()
        outs.append(t.output)
    assert mx.array_equal(outs[0], outs[1]).item()


def test_F1_unkeyed_randomness_in_a_user_intervention_follows_the_seed(llama):
    _, model = llama

    def jitter(x):
        return x + mx.random.uniform(shape=x.shape)

    outs = []
    for seed in (0, 0, 1):
        mx.random.seed(seed)
        with model.trace(TOKENS, interventions={"layers.0": jitter}) as t:
            model.layers_output[1].save()
        outs.append(t.output)
    assert mx.array_equal(outs[0], outs[1]).item() and not mx.array_equal(outs[0], outs[2]).item()


# -------------------------------------------------------------------- F2 (high)
def test_F2_steer_negative_position_hits_last_real_token_of_padded_batch(llama):
    _, model = llama
    prompts = ["Hi", "Hello there"]  # 3 and 12 tokens, right-padded
    v = mx.ones((64,)) * 5
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with model.trace(prompts) as t0:
            before = mx.array(model.layers_output[1])
        with model.trace(prompts) as t:
            model.steer(layers=1, steering_vector=v, token_positions=-1)
            after = mx.array(model.layers_output[1])
    changed = (after - before).abs().max(axis=-1)
    lengths = t.sequence_lengths
    for row, n in enumerate(lengths):
        row_changed = changed[row].tolist()
        assert row_changed[n - 1] > 1, f"row {row}: last real token {n - 1} not steered"
        assert all(c == 0 for i, c in enumerate(row_changed) if i != n - 1)


def test_F2_steer_negative_position_warns_on_mixed_lengths(llama):
    _, model = llama
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        with model.trace(["Hi", "Hello there"]):
            model.steer(layers=1, steering_vector=mx.ones((64,)), token_positions=-1)
    assert any(issubclass(x.category, RightPaddingWarning) for x in w)


def test_F2_steer_equals_single_prompt_steering(llama):
    _, model = llama
    v = mx.ones((64,)) * 3
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with model.trace(["Hi", "Hello there"]) as t:
            model.steer(layers=1, steering_vector=v, token_positions=[-2, -1], batch_index=[0])
            batch = model.next_token_probs.save()
    with model.trace("Hi"):
        model.steer(layers=1, steering_vector=v, token_positions=[-2, -1])
        single = model.next_token_probs.save()
    assert mx.allclose(batch[0], single[0], atol=1e-6).item()


# -------------------------------------------------------------------- F3 (high)
def test_F3_inplace_edit_after_a_write_at_the_same_point_reaches_the_model(llama):
    _, model = llama
    with model.trace(TOKENS):
        model.layers_output[1] = model.layers_output[1] * 2
        model.layers_output[1][:, -1] += 100.0  # nnsight: edits the swapped-in value
        got = model.output.save()
    with model.trace(TOKENS):
        h = model.layers_output[1] * 2
        h[:, -1] += 100.0
        model.layers_output[1] = h
        want = model.output.save()
    assert mx.allclose(got, want).item(), "the in-place edit after the write was dropped silently"


def test_F3_read_after_write_is_the_same_object_and_not_the_callers(llama):
    _, model = llama
    with model.trace(TOKENS):
        h = model.layers_output[1] * 2
        model.layers_output[1] = h
        first = model.layers_output[1]
        assert model.layers_output[1] is first and first is not h
        h += 1000.0  # the caller's own array is not what the model uses
        out = model.output.save()
    with model.trace(TOKENS):
        model.layers_output[1] = model.layers_output[1] * 2
        ref = model.output.save()
    assert mx.array_equal(out, ref).item()


# -------------------------------------------------------------------- F4 (high)
def test_F4_unevaluated_outside_array_inplace_in_generate(llama):
    _, model = llama
    v = mx.random.normal((64,))  # not evaluated, built on the caller's default stream
    with model.generate(TOKENS, max_new_tokens=4, eos_token_id=None) as tracer:
        for _ in tracer.iter[1:3]:
            model.layers_output[1][:, -1] += v  # the pattern of docs/generation.md "Steps"
    assert tracer.result.shape == (1, 14)


def test_F4_unevaluated_outside_array_in_interventions_of_generate(llama):
    _, model = llama
    v = mx.random.normal((64,))
    with model.generate(
        TOKENS, max_new_tokens=4, eos_token_id=None, interventions={"layers.1": iv.add_vector(v)}
    ) as tracer:
        model.layers_output[0].save()
    assert tracer.result.shape == (1, 14)


def test_F4_unevaluated_array_in_a_user_lambda_of_generate(llama):
    _, model = llama
    v = mx.random.normal((64,))
    with model.generate(
        TOKENS, max_new_tokens=3, eos_token_id=None, interventions={"layers.1": lambda x: x + v}
    ) as tracer:
        model.layers_output[0].save()
    assert tracer.result.shape == (1, 13)


# -------------------------------------------------------------------- F5 (high)
_SIGINT_SCRIPT = """
import sys, time, threading, os, signal
sys.path.insert(0, {tests!r})
import mlx.core as mx
from _tiny_models import make_tiny_model, TOKENS, FakeTokenizer
from mlxterp import InterpretableModel
m = InterpretableModel(make_tiny_model("llama"), tokenizer=FakeTokenizer())
before = str(mx.default_stream(mx.default_device()))
slow = lambda x: (time.sleep(1.0), x)[1]
threading.Timer(0.4, lambda: os.kill(os.getpid(), signal.SIGINT)).start()
try:
    {opener}
        m.layers_output[0].save()          # body ends; __exit__ waits for the rest of the forward
except KeyboardInterrupt:
    pass
time.sleep(0.2)
alive = [t.name for t in threading.enumerate() if t.name == "mlxterp-forward"]
after = str(mx.default_stream(mx.default_device()))
with m.trace(TOKENS) as t:
    m.layers_output[1].save()
print("RESULT", len(alive), before == after, t.output.shape == (1, 10, 128))
"""


@pytest.mark.parametrize(
    "opener",
    [
        'with m.trace(TOKENS, interventions={"layers.1": slow, "layers.2": slow}):',
        'with m.generate(TOKENS, max_new_tokens=3, eos_token_id=None, interventions={"layers.1": slow}):',
    ],
)
def test_F5_ctrl_c_while_exit_waits_leaves_no_thread_and_restores_stream(opener):
    script = textwrap.dedent(_SIGINT_SCRIPT).format(tests=TESTS_DIR, opener=opener)
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1")
    out = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        cwd=REPO_DIR,
        timeout=120,
    )
    line = [l for l in out.stdout.splitlines() if l.startswith("RESULT")]
    assert line, out.stderr[-2000:]
    _, alive, stream_restored, next_trace_ok = line[0].split()
    assert alive == "0", "the forward thread is still running after the with block was left"
    assert stream_restored == "True", "the caller's default stream is still the shared trace stream"
    assert next_trace_ok == "True"


def test_F5_interrupt_right_after_the_forward_ended_restores_the_stream(llama):
    """Ctrl-C between the end of the forward pass and joining its thread (simulated)."""
    base, model = llama
    clean = _state(base)
    t = model.trace(TOKENS)
    with pytest.raises(KeyboardInterrupt):
        with t:
            model.layers_output[0].save()
            cv = t._interleaver._cv
            real_wait = cv.wait_for

            def wait_then_interrupt(predicate, *args):
                real_wait(predicate, *args)  # the forward pass has ended here
                raise KeyboardInterrupt

            cv.wait_for = wait_then_interrupt  # the only wait left is the one in finish()
    assert _state(base) == clean


# ------------------------------------------------------------------ F6 (medium)
def _half_model():
    base = make_tiny_model("llama")
    base.set_dtype(mx.float16)
    return base, InterpretableModel(base, tokenizer=FakeTokenizer())


def test_F6_write_keeps_the_model_dtype():
    base, model = _half_model()
    ref = base(TOKENS)
    with pytest.warns(WriteDtypeWarning, match="steer"):
        with model.trace(TOKENS):
            # default dtype float32, adds nothing
            model.steer(layers=0, steering_vector=mx.zeros((64,)))
            out = model.output.save()
    assert out.dtype == ref.dtype, f"logits became {out.dtype} after a no-op steer"
    assert mx.array_equal(out, ref).item()


def test_F6_assignment_and_inplace_edit_are_cast_with_a_warning():
    base, model = _half_model()
    ref = base(TOKENS)
    with pytest.warns(WriteDtypeWarning):
        with model.trace(TOKENS):
            model.layers_output[0] = model.layers_output[0].astype(mx.float32)
            out = model.output.save()
    assert out.dtype == mx.float16 and mx.array_equal(out, ref).item()
    with pytest.warns(WriteDtypeWarning):
        with model.trace(TOKENS):
            h = model.layers_output[0]
            h += mx.zeros((64,), dtype=mx.float32)  # promotes h to float32 in place
            out = model.output.save()
    assert out.dtype == mx.float16 and mx.array_equal(out, ref).item()


def test_F6_noise_and_add_vector_keep_the_dtype():
    base, model = _half_model()
    with model.trace(
        TOKENS,
        interventions={"layers.0": iv.add_vector(mx.zeros((64,))), "layers.1": iv.noise(0.0)},
    ) as t:
        pass
    assert t.output.dtype == mx.float16
    assert mx.array_equal(t.output, base(TOKENS)).item()


def test_F6_matching_dtype_gives_no_warning(llama):
    _, model = llama
    with warnings.catch_warnings():
        warnings.simplefilter("error", WriteDtypeWarning)
        with model.trace(TOKENS):
            model.steer(layers=0, steering_vector=mx.ones((64,)))
            model.layers_output[1] = model.layers_output[1] * 2


# ------------------------------------------------------------------ F7 (medium)
def test_F7_module_called_twice_read_is_the_recorded_value(llama):
    _, model = llama
    with model.trace(TOKENS) as t:
        # rope runs for queries, then keys
        in_order = mx.array(model.layers[0].self_attn.rope.output)
    recorded = t.activations["model.model.layers.0.self_attn.rope"]
    assert (
        in_order.shape == recorded.shape and mx.array_equal(in_order, recorded).item()
    ), f"in-order read {in_order.shape} (first call) != trace.activations {recorded.shape}"


def test_F7_write_changes_the_first_call_and_interventions_every_call(llama):
    """
    Decision: a point is the module's first call per forward pass (nnsight
    without tracer.iter); interventions= keeps applying to every call (old API).
    The two therefore differ for modules called twice; this pins both.
    """
    _, model = llama
    seen = []

    def record_calls(x):
        seen.append(x.shape)
        return x

    with model.trace(TOKENS, interventions={"layers.0.self_attn.rope": record_calls}):
        pass
    assert seen == [(1, 4, 10, 16), (1, 2, 10, 16)]  # queries, then keys
    with model.trace(TOKENS):
        assert model.layers[0].self_attn.rope.output.shape == (1, 4, 10, 16)


# ------------------------------------------------------------------ F8 (medium)
class _InplaceBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(8, 8)

    def __call__(self, x):
        x += 1.0  # mutates its input, as GPT-2 does with wte's output
        return self.lin(x)


class _InplaceNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [_InplaceBlock(), _InplaceBlock()]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


def test_F8_saved_input_is_not_changed_by_the_module():
    net = _InplaceNet()
    mx.eval(net.parameters())
    model = InterpretableModel(net, check_renaming=False)
    with model.trace(mx.ones((1, 3, 8))):
        saved = model.layers[1].input.save()
        snapshot = mx.array(saved) + 0
        mx.eval(snapshot)
    assert mx.array_equal(
        saved, snapshot
    ).item(), "the saved input changed after the forward continued"


def test_F8_written_input_is_not_changed_by_the_module():
    net = _InplaceNet()
    mx.eval(net.parameters())
    model = InterpretableModel(net, check_renaming=False)
    x = mx.ones((1, 3, 8))
    with model.trace(x):
        model.layers[1].input = model.layers[1].input * 1
        written = model.layers[1].input
        snapshot = mx.array(written) + 0
        mx.eval(snapshot)
        model.output.save()
    assert mx.array_equal(written, snapshot).item()


# ------------------------------------------------------------------ F9 (medium)
def test_F9_lm_head_output_is_the_logits_on_tied_models(llama):
    base, model = llama
    assert model._standard_names.lm_head is None  # tiny llama has tied embeddings
    with model.trace(TOKENS) as t:
        head_in = model.lm_head.input.save()
        head_out = model.lm_head.output.save()
        ln = model.ln_final.output.save()
    assert head_out.shape == (1, 10, 128)
    assert mx.array_equal(head_out, t.output).item()
    assert mx.array_equal(head_in, ln).item()
    assert mx.allclose(model.lm_head(ln), t.output).item()  # outside a trace: callable


def test_F9_lm_head_write_on_tied_models_changes_the_logits(llama):
    _, model = llama
    with model.trace(TOKENS) as t:
        model.lm_head.output = mx.zeros_like(model.lm_head.output)
    assert mx.abs(t.output).max().item() == 0
    with model.trace(TOKENS, interventions={"embed_tokens.as_linear": iv.zero_out}) as t2:
        pass
    assert mx.abs(t2.output).max().item() == 0


def test_F9_lm_head_on_untied_models_is_unchanged():
    model = InterpretableModel(make_tiny_model("llama_untied"), tokenizer=FakeTokenizer())
    with model.trace(TOKENS) as t:
        out = model.lm_head.output.save()
    assert model._standard_names.lm_head is not None
    assert mx.array_equal(out, t.output).item()
    assert not any(k.endswith(".as_linear") for k in t.activations)


# ----------------------------------------------------------------- F10 (medium)
@pytest.mark.parametrize("value", [mx.zeros((1, 1, 64)), mx.zeros((64,)), 0.0])
def test_F10_write_with_another_shape_is_rejected(llama, value):
    _, model = llama
    with pytest.raises((ValueError, TypeError)):
        with model.trace(TOKENS):  # 10 tokens
            model.layers_output[1] = value


def test_F10_inplace_broadcast_that_changes_the_shape_is_rejected(llama):
    _, model = llama
    with pytest.raises(ValueError):
        with model.trace(TOKENS):
            h = model.layers_output[1]
            h += mx.zeros((2, 10, 64))
            model.output.save()


# ----------------------------------------------------------------- F11 (medium)
class _SharedNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(8, 8)
        self.b = self.a  # same module under a second name
        self.layers = [nn.Linear(8, 8)]

    def __call__(self, x):
        return self.layers[0](self.a(x)) + self.b(x)


def test_F11_intervention_reaches_every_call_of_a_shared_module():
    net = _SharedNet()
    mx.eval(net.parameters())
    model = InterpretableModel(net, check_renaming=False)
    calls = []
    with model.trace(mx.ones((1, 3, 8)), interventions={"a": lambda v: (calls.append(1), v)[1]}):
        pass
    assert len(calls) == 2, f"the module ran twice, the intervention {len(calls)} time(s)"
    assert "a" not in vars(net) and "b" not in vars(net)  # restored


def test_F11_values_through_the_second_name_raise():
    net = _SharedNet()
    mx.eval(net.parameters())
    model = InterpretableModel(net, check_renaming=False)
    from mlxterp.core.proxy import ModuleProxy

    with model.trace(mx.ones((1, 3, 8))) as t:
        first = ModuleProxy(net.a, "a").output.save()  # net.a / net.b are the trace's wrappers here
        with pytest.raises(RuntimeError, match="same module object"):
            ModuleProxy(net.b, "b").output
    assert mx.array_equal(first, t.activations["model.a"]).item()
    assert mx.array_equal(t.output, net(mx.ones((1, 3, 8)))).item()


# -------------------------------------------------------------------- low ones
def test_F12_calling_a_proxy_in_the_body_does_not_touch_the_record(llama):
    _, model = llama
    with model.trace(TOKENS, interventions={"layers.2": iv.zero_out}) as t:
        h = model.layers_output[1].save()
        y = model.layers[2](mx.array(h))
    assert "layers.2" not in t.activations
    assert mx.abs(y).max().item() > 0, "the intervention was applied to the body's own call"


def test_F13_forward_error_swallowed_in_body_does_not_end_as_success(llama):
    _, model = llama
    with pytest.raises(ZeroDivisionError):
        with model.trace(TOKENS, interventions={"layers.1": lambda x: 1 / 0}):
            model.layers_output[0].save()
            try:
                model.layers_output[2].save()
            except ZeroDivisionError:
                pass


def test_F14_reentering_a_trace_object_raises(llama):
    _, model = llama
    t = model.trace(TOKENS)
    with t:
        pass
    with pytest.raises(RuntimeError):
        with t:
            pass


def test_F15_model_output_of_another_model_is_rejected(llama):
    _, model = llama
    other = InterpretableModel(make_tiny_model("gpt2"), tokenizer=FakeTokenizer())
    with pytest.raises(RuntimeError):
        with model.trace(TOKENS):
            other.output


class _TupleBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(8, 8)

    def __call__(self, x):
        return self.lin(x), "aux"


class _TupleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [_TupleBlock(), _TupleBlock()]

    def __call__(self, x):
        for layer in self.layers:
            x, _ = layer(x)
        return x


def test_F16_writing_a_tuple_block_before_any_read_keeps_the_tuple():
    net = _TupleNet()
    mx.eval(net.parameters())
    model = InterpretableModel(net, check_renaming=False)
    with model.trace(mx.ones((1, 3, 8))) as t:
        model.layers_output[0] = mx.zeros((1, 3, 8))
    assert mx.array_equal(t.output, net.layers[1](mx.zeros((1, 3, 8)))[0]).item()


def test_F17_iter_past_the_last_step_raises(llama):
    _, model = llama
    with pytest.raises(IndexError):
        with model.generate(TOKENS, max_new_tokens=4, eos_token_id=None) as tracer:
            for _ in tracer.iter[5]:
                pass
    with model.generate(TOKENS, max_new_tokens=4, eos_token_id=None) as tracer:
        # a slice stops at the last step, like python slicing
        steps = [s for s in tracer.iter[2:10]]
    assert steps == [2, 3]


def test_F19_save_names_are_normalised_and_the_callers_array_is_not_renamed(llama):
    _, model = llama
    with model.trace(TOKENS) as t:
        model.layers[-1].output.save()
        h = model.layers_output[0].save()
        model.layers_output[2] = h
        model.layers_output[2]
    assert sorted(t.saved_values) == ["layers.0.output", "layers.2.output"]


def test_F21_generate_joins_every_module_output():
    model = InterpretableModel(make_tiny_model("gpt2"), tokenizer=FakeTokenizer())
    with model.generate(TOKENS, max_new_tokens=4, eos_token_id=None) as tracer:
        pass
    with model.trace(tracer.result[:, :-1]) as full:
        pass
    missing = [
        k
        for k in full.activations
        if k not in tracer.activations and not k.endswith("attention_weights")
    ]
    assert not missing, f"missing from tracer.activations: {missing}"
    key = "model.model.wpe"
    assert mx.array_equal(tracer.activations[key], full.activations[key]).item()


# ----------------------------------------------------------------- hypotheses
def test_H1_forward_thread_identity_is_cleared_after_the_trace(llama):
    _, model = llama
    with model.trace(TOKENS) as t:
        model.layers_output[0].save()
    assert t._interleaver._forward_ident is None


def test_H2_a_trace_in_a_second_thread_while_one_is_open_raises(llama):
    _, model = llama
    errors = []

    def other_thread():
        try:
            with model.trace(TOKENS):
                pass
        except RuntimeError as e:
            errors.append(str(e))

    with model.trace(TOKENS):
        model.layers_output[0].save()
        worker = threading.Thread(target=other_thread)
        worker.start()
        worker.join()
    assert errors and "Another thread" in errors[0]
    # after the trace has closed, another thread may trace
    worker = threading.Thread(target=other_thread)
    worker.start()
    worker.join()
    assert len(errors) == 1


# ======================================================================
# checked and found sound by the review (must keep passing)
# ======================================================================


@pytest.mark.parametrize("arch", ALL_ARCHS)
def test_S1_tracing_without_writes_is_bitwise_transparent(arch):
    base = make_tiny_model(arch)
    model = InterpretableModel(base, tokenizer=FakeTokenizer())
    ref = base(TOKENS)
    mx.eval(ref)
    for cache in (True, False):
        with model.trace(TOKENS, cache=cache) as t:  # synchronous
            pass
        assert mx.array_equal(t.output, ref).item()
        with model.trace(TOKENS, cache=cache) as t:  # interleaved, every standard point read
            model.token_embeddings.save()
            for i in range(model.num_layers):
                model.layers_input[i].save()
                model.attentions_input[i].save()
                model.attentions_output[i].save()
                model.mlps_input[i].save()
                model.mlps_output[i].save()
                model.layers_output[i].save()
            model.lm_head.output.save()
            model.logits.save()
        assert mx.array_equal(t.output, ref).item()
        with model.trace(TOKENS, cache=cache) as t:  # identity writes
            for i in range(model.num_layers):
                model.layers_output[i] = model.layers_output[i]
        assert mx.array_equal(t.output, ref).item()
    assert mx.array_equal(base(TOKENS), ref).item()


def test_S2_state_is_restored_after_every_kind_of_exit(llama):
    base, model = llama
    clean = _state(base)

    def body_raises():
        with model.trace(TOKENS):
            model.layers_output[0].save()
            raise KeyError("boom")

    def forward_raises_sync():
        with model.trace(TOKENS, interventions={"layers.1": lambda x: 1 / 0}):
            pass

    def forward_raises_interleaved():
        with model.trace(TOKENS, interventions={"layers.1": lambda x: 1 / 0}):
            model.layers_output[0].save()
            model.layers_output[2].save()

    def missed():
        with model.trace(TOKENS, cache=False):
            model.layers_output[2].save()
            model.layers_output[1].save()

    def gen_body_raises():
        with model.generate(TOKENS, **GEN) as tracer:
            for step in tracer.iter[2:4]:
                model.layers_output[1].save()
                raise KeyError("boom")

    def bad_write():
        with model.trace(TOKENS):
            model.layers_output[1] = mx.zeros((1, 1, 64))

    for fn, exc in [
        (body_raises, KeyError),
        (forward_raises_sync, ZeroDivisionError),
        (forward_raises_interleaved, ZeroDivisionError),
        (missed, MissedPointError),
        (gen_body_raises, KeyError),
        (bad_write, ValueError),
    ]:
        with pytest.raises(exc):
            fn()
        assert _state(base) == clean, fn.__name__

    def returns():
        with model.trace(TOKENS):
            return model.layers_output[0].save()

    mx.eval(returns())
    for _ in range(3):
        with model.trace(TOKENS):
            model.layers_output[0].save()
            break
    assert _state(base) == clean


def test_S3_nested_and_repeated_traces(llama):
    base, model = llama
    ref = base(TOKENS)
    with model.trace(TOKENS) as outer:
        model.layers_output[0].save()
        with model.trace(TOKENS) as inner:
            inner_h = model.layers_output[1].save()
        with model.generate(TOKENS, **GEN) as gen:
            tokens = model.generator.output
        model.layers_output[2].save()
    assert mx.array_equal(outer.output, ref).item() and mx.array_equal(inner.output, ref).item()
    assert mx.array_equal(inner_h, outer.activations["model.model.layers.1"]).item()
    assert tokens.shape == (1, 10 + N)
    for _ in range(20):
        with model.trace(TOKENS) as t:
            model.layers_output[1].save()
        assert mx.array_equal(t.output, ref).item()
    # other libraries (e.g. of a real-model test run earlier) may own threads; ours must be gone
    assert not _forward_threads(), [t.name for t in threading.enumerate()]


def test_S4_order_rules(llama):
    _, model = llama
    with pytest.raises(MissedPointError):
        with model.trace(TOKENS, cache=False):
            model.layers_input[2].save()
            model.layers_output[1].save()
    with pytest.raises(MissedPointError):  # writing a passed point, also with cache=True
        with model.trace(TOKENS):
            model.layers_output[2].save()
            model.layers_output[1] = model.layers_output[1] * 0
    with pytest.raises(MissedPointError):  # skipping a module that already ran
        with model.trace(TOKENS):
            model.layers_output[1].save()
            model.skip_layer(1)
    with model.trace(TOKENS, cache=False):
        a = model.layers_output[1].save()
        assert model.layers_output[1] is a and model.layers[1].output is a
    # after a caught MissedPointError the trace still works
    with model.trace(TOKENS, cache=False) as t:
        model.layers_output[2].save()
        with pytest.raises(MissedPointError):
            model.layers_output[1].save()
        out = model.output.save()
    assert out.shape == (1, 10, 128)


def test_S5_writes_compose_with_interventions_and_do_not_alias(llama):
    _, model = llama
    with model.trace(TOKENS):
        plain = mx.array(model.layers_output[1])
    with model.trace(TOKENS, interventions={"layers.1": lambda x: x + 1.0}) as t:
        seen = mx.array(model.layers_output[1])  # the body sees the value after interventions=
        saved = model.layers_output[1].save()
        snapshot = mx.array(saved) + 0
        mx.eval(snapshot)
        model.layers_output[1] = model.layers_output[1] * 2
        nxt = model.layers_input[2].save()
    assert mx.allclose(seen, plain + 1).item()
    assert mx.allclose(nxt, (plain + 1) * 2).item()
    # a later replacement write leaves the saved value alone
    assert mx.array_equal(saved, snapshot).item()
    # record = what the model used
    assert mx.allclose(t.activations["model.model.layers.1"], (plain + 1) * 2).item()


def test_S6_right_padding_and_negative_indices(llama):
    _, model = llama
    from mlxterp.nnsight_utils import get_token_activations
    from mlxterp.utils import get_activations

    prompts = ["Hi", "Hello there"]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        batch = get_token_activations(model, prompts, idx=-1)
    assert any(issubclass(x.category, RightPaddingWarning) for x in w)
    single = get_token_activations(model, [prompts[0]], idx=-1)
    assert mx.array_equal(batch[:, 0], single[:, 0]).item()
    ga = get_activations(model, prompts, layers=[1], positions=-1)
    gs = get_activations(model, [prompts[0]], layers=[1], positions=-1)
    key = list(ga)[0]
    assert mx.array_equal(ga[key][0], gs[key][0]).item()
    with model.trace(prompts):
        probs = model.next_token_probs.save()
        hidden = model.layers_output[2].save()
    with model.trace(prompts[0]):
        probs1 = model.next_token_probs.save()
        hidden1 = model.layers_output[2].save()
    assert mx.array_equal(probs[0], probs1[0]).item()
    assert mx.array_equal(hidden[0, :3], hidden1[0]).item()


@pytest.mark.parametrize("arch", ALL_ARCHS)
def test_S7_generation_matches_mlx_lm_and_recomputation(arch):
    from mlx_lm.generate import generate_step

    base = make_tiny_model(arch)
    model = InterpretableModel(base, tokenizer=FakeTokenizer())
    steps = generate_step(TOKENS[0], base, max_tokens=N, sampler=lambda x: mx.argmax(x, axis=-1))
    reference = [int(t) for (t, _), _ in zip(steps, range(N))]
    with model.generate(TOKENS, **GEN) as plain:
        pass
    with model.generate(TOKENS, **GEN) as read_all:
        for _ in read_all.all():
            model.layers_output[1].save()
    with model.generate(TOKENS, cache=False, **GEN) as read_some:
        for _ in read_some.iter[2:5]:
            model.layers_output[0].save()
            model.logits.save()
    assert plain.result[0, 10:].tolist() == reference
    assert mx.array_equal(plain.output, read_all.output).item()
    assert mx.array_equal(plain.output, read_some.output).item()
    with model.trace(plain.result[:, :-1]) as full:
        pass
    assert (mx.abs(plain.output - full.output).max() / mx.abs(full.output).max()).item() < 1e-5
    for key, value in full.activations.items():
        if key.endswith("attention_weights"):
            continue  # not joined: weights are not rebuilt with a KV cache
        assert plain.activations[key].shape == value.shape, key


def test_S8_generation_steps(llama):
    _, model = llama
    with model.generate(TOKENS, **GEN) as plain:
        pass
    v = mx.ones((64,)) * 3
    with model.generate(TOKENS, **GEN) as t:
        for _ in t.iter[3]:
            model.layers_output[1] = model.layers_output[1] + v
    key = "model.model.layers.1"
    diffs = [
        mx.abs(a[key] - b[key]).max().item()
        for a, b in zip(plain.step_activations, t.step_activations)
    ]
    assert diffs[:3] == [0, 0, 0] and abs(diffs[3] - 3) < 1e-4
    logit_diffs = [
        mx.abs(a["__model_output__"] - b["__model_output__"]).max().item()
        for a, b in zip(plain.step_activations, t.step_activations)
    ]
    assert logit_diffs[:3] == [0, 0, 0] and logit_diffs[3] > 0

    seen = []
    with model.generate(TOKENS, **GEN) as t:
        for step in t.all():
            seen.append((step, model.layers_output[1].shape[1], t.positions.tolist()))
    assert seen[0] == (0, 10, list(range(10))) and seen[1] == (1, 1, [10]) and len(seen) == N

    with pytest.raises(MissedPointError):  # write to a step that has passed
        with model.generate(TOKENS, **GEN) as t:
            for _ in t.iter[3]:
                model.layers_output[1].save()
            for _ in t.iter[1]:
                model.layers_output[1] = model.layers_output[1] * 0
    with pytest.raises(MissedPointError):  # after a loop the body is at step 0 again
        with model.generate(TOKENS, **GEN) as t:
            for _ in t.iter[2]:
                pass
            model.layers_output[1] = model.layers_output[1] * 0
    with pytest.raises(NotImplementedError):
        with model.generate(TOKENS, **GEN):
            model.skip_layer(1)
    with pytest.raises(NotImplementedError):
        with model.generate(["Hi", "Hello there"], **GEN):
            pass


def test_S9_sampling(llama):
    """
    Changed by decision F1: every trace (also generate) now reseeds the
    caller's random state on exit, so "the caller's state is untouched" became
    "the caller's state after the trace is reproducible and does not depend on reads".
    """
    _, model = llama

    def sample(seed, read, **kw):
        with model.generate(TOKENS, do_sample=True, seed=seed, **GEN, **kw) as t:
            if read:
                for _ in t.all():
                    model.layers_output[1].save()
        return t.result

    with model.generate(TOKENS, **GEN) as greedy:
        pass
    assert mx.array_equal(sample(0, False), sample(0, True)).item()
    assert not mx.array_equal(sample(0, False), sample(1, False)).item()
    assert mx.array_equal(sample(0, False, top_k=1), greedy.result).item()
    with pytest.raises(ValueError):
        model.generate(TOKENS, do_sample=True)
    after = []
    for read in (False, True):
        mx.random.seed(123)
        sample(0, read)
        after.append(mx.random.normal((3,)))
    assert mx.array_equal(after[0], after[1]).item()


def test_S10_generator_output_negative_checks(llama):
    _, model = llama
    other = InterpretableModel(make_tiny_model("gpt2"), tokenizer=FakeTokenizer())
    with model.generate(TOKENS, **GEN) as plain:
        pass
    with model.generate(TOKENS, **GEN) as t:
        out = model.generator.output.save()
    assert mx.array_equal(out, t.result).item() and mx.array_equal(out, plain.result).item()
    with pytest.raises(RuntimeError):
        model.generator.output
    with pytest.raises(RuntimeError):
        with model.trace(TOKENS):
            model.generator.output
    with pytest.raises(RuntimeError):
        with model.generate(TOKENS, **GEN):
            other.generator.output
    with pytest.raises(MissedPointError):  # the generation has ended once the output was read
        with model.generate(TOKENS, **GEN) as t:
            model.generator.output
            for _ in t.iter[4]:
                model.layers_output[1] = model.layers_output[1] * 0
    with pytest.raises(NotImplementedError):
        model.generator.input
    with pytest.raises(NotImplementedError):
        model.generator.streamer


def test_S11_attention_probabilities(llama):
    base, model = llama
    ref = base(TOKENS)
    with model.trace(TOKENS):
        probs = model.attention_probabilities[1].save()
        out = model.output.save()
    assert mx.array_equal(out, ref).item()
    assert mx.allclose(probs.sum(-1), mx.ones(probs.shape[:-1]), atol=1e-5).item()
    with model.trace(TOKENS):
        p = model.attention_probabilities[1]
        model.attention_probabilities[1] = mx.array(p)
        same = model.output.save()
    assert mx.array_equal(same, ref).item()
    with model.trace(TOKENS):
        p = model.attention_probabilities[1]
        p[:, 0] = 0.0
        changed = model.output.save()
    assert not mx.array_equal(changed, ref).item()
