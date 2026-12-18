"""
Controls for activation patching (specificity), checked at the hook.

A patch must deliver exactly its source at the positions it targets and leave every
other position alone. The usual controls must be distinguishable from the matched
patch, otherwise a "specific" effect cannot be told from a generic one:

- matched: the clean value of position P written at P in the corrupted run
- wrong position: the clean value of position Q (Q != P) written at Q
- prefix: the clean value of a position before the change; clean and corrupted runs
  agree there, so this patch must change nothing
- unrelated source: the value at P from a third prompt
- zero: zeros at P
- graded: h_cf + alpha * (h_clean - h_cf) at P; alpha = 0 must give the corrupted run

These are properties of the library (the patch lands where and as asked), not findings
about any model. Tiny random models offline; Llama-3.2-1B 4-bit with --run-models.
"""

import mlx.core as mx
import pytest

from _tiny_models import ALL_ARCHS, TOKENS, make_tiny_model
from mlxterp import InterpretableModel

# clean, corrupted and unrelated prompts differ only at position P
P, Q, PREFIX = 3, 6, 1
CLEAN = TOKENS
CORRUPTED = mx.array([[1, 5, 9, 20, 7, 2, 8, 4, 6, 10]])
UNRELATED = mx.array([[1, 5, 9, 31, 7, 2, 8, 4, 6, 10]])
DIFFERENT = 1e-3  # outputs of different controls must differ by more than this


def _hidden(model, tokens, layer):
    with model.trace(tokens, cache=False):
        h = model.layers_output[layer].save()
        out = model.output.save()
    return mx.array(h), mx.array(out)


def _patched(model, tokens, layer, writes):
    """Run ``tokens`` with ``h[:, pos] = value`` for each item of ``writes`` at the
    output of ``layer``; returns what the next block received and the output."""
    with model.trace(tokens, cache=False):
        h = model.layers_output[layer]
        for pos, value in writes.items():
            h[:, pos] = value
        model.layers_output[layer] = h
        received = model.layers_input[layer + 1].save()
        out = model.output.save()
    return mx.array(received), mx.array(out)


def _max_abs(a, b):
    return mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))).item()


def _check_controls(model, clean_tokens, corrupted_tokens, unrelated_tokens, p, q, prefix, layer):
    h_clean, _ = _hidden(model, clean_tokens, layer)
    h_cf, out_cf = _hidden(model, corrupted_tokens, layer)
    h_unrel, _ = _hidden(model, unrelated_tokens, layer)
    positions = mx.arange(h_cf.shape[1])

    controls = {
        "matched": {p: h_clean[:, p]},
        "wrong_position": {q: h_clean[:, q]},
        "unrelated": {p: h_unrel[:, p]},
        "zero": {p: mx.zeros_like(h_cf[:, p])},
    }
    outputs = {}
    for name, writes in controls.items():
        received, outputs[name] = _patched(model, corrupted_tokens, layer, writes)
        # delivery: the source arrives exactly where it was written ...
        for pos, value in writes.items():
            assert mx.array_equal(received[:, pos], value.astype(received.dtype)), (name, pos)
        # ... and nowhere else
        untouched = mx.array([i for i in positions.tolist() if i not in writes])
        assert mx.array_equal(received[:, untouched], h_cf[:, untouched]), name

    # prefix control: before the changed token clean and corrupted runs agree
    # exactly (causal attention), so restoring a prefix position is a no-op
    assert mx.array_equal(
        h_clean[:, prefix], h_cf[:, prefix]
    ), "precondition: prefix positions agree"
    _, out_prefix = _patched(model, corrupted_tokens, layer, {prefix: h_clean[:, prefix]})
    assert mx.array_equal(out_prefix, out_cf)

    # the controls are distinguishable from the matched patch and from no patch
    for name, out in outputs.items():
        assert _max_abs(out, out_cf) > DIFFERENT, f"{name} has no effect"
        if name != "matched":
            assert _max_abs(out, outputs["matched"]) > DIFFERENT, f"{name} equals the matched patch"

    # graded: alpha = 0 is the corrupted run exactly, alpha = 1 is the matched patch
    # (up to the rounding of h_cf + (h_clean - h_cf)), and the delivered values are the formula
    graded = {}
    for alpha in (0.0, 0.5, 1.0):
        value = h_cf[:, p] + alpha * (h_clean[:, p] - h_cf[:, p])
        received, graded[alpha] = _patched(model, corrupted_tokens, layer, {p: value})
        assert mx.array_equal(received[:, p], value.astype(received.dtype))
    assert mx.array_equal(graded[0.0], out_cf)
    tol = 1e-5 if h_cf.dtype == mx.float32 else 1e-2
    scale = mx.max(mx.abs(outputs["matched"])).item()
    assert _max_abs(graded[1.0], outputs["matched"]) <= tol * scale
    assert _max_abs(graded[0.5], out_cf) > DIFFERENT
    assert _max_abs(graded[0.5], outputs["matched"]) > DIFFERENT


@pytest.mark.parametrize("arch", ALL_ARCHS)
def test_patch_controls_on_tiny_models(arch):
    model = InterpretableModel(make_tiny_model(arch))
    _check_controls(model, CLEAN, CORRUPTED, UNRELATED, P, Q, PREFIX, layer=1)


@pytest.mark.parametrize("arch", ("llama", "gpt2", "gemma2"))
def test_intervention_and_assignment_patches_agree(arch):
    """The same single-position patch through interventions= and through in-trace assignment."""
    model = InterpretableModel(make_tiny_model(arch))
    h_clean, _ = _hidden(model, CLEAN, 1)
    _, by_assignment = _patched(model, CORRUPTED, 1, {P: h_clean[:, P]})

    def patch(x):
        x = mx.array(x)
        x[:, P] = h_clean[:, P]
        return x

    name = model._standard_names.layers[1]
    with model.trace(CORRUPTED, interventions={(name, "output"): patch}, cache=False):
        by_intervention = model.output.save()
    assert mx.array_equal(by_intervention, by_assignment)


class TestRealModel:
    """The same controls on Llama-3.2-1B 4-bit, with a one-token subject swap."""

    REPO = "mlx-community/Llama-3.2-1B-Instruct-4bit"
    PROMPTS = (
        "The capital of France is the city of",
        "The capital of Italy is the city of",
        "The capital of Japan is the city of",
    )

    def test_patch_controls(self):
        model = InterpretableModel(self.REPO)
        clean, corrupted, unrelated = (model.tokenizer.encode(t) for t in self.PROMPTS)
        assert len(clean) == len(corrupted) == len(unrelated), "precondition: equal token counts"
        differing = [i for i, (a, b) in enumerate(zip(clean, corrupted)) if a != b]
        assert len(differing) == 1 and unrelated[differing[0]] not in (
            clean[differing[0]],
            corrupted[differing[0]],
        )
        p = differing[0]
        _check_controls(
            model,
            mx.array([clean]),
            mx.array([corrupted]),
            mx.array([unrelated]),
            p=p,
            q=len(clean) - 2,
            prefix=p - 1,
            layer=8,
        )
