"""Tests for per-position activation patching and the causal metrics.

Runs offline on tiny random models. Values are checked against an independent reference: the same
patch written as an in-trace assignment (``model.layers_output[i] = ...``).
"""

from __future__ import annotations

import io
from contextlib import redirect_stdout

import numpy as np
import pytest
import mlx.core as mx

from mlxterp import InterpretableModel
from mlxterp import interventions as iv

from _tiny_models import FakeTokenizer, make_tiny_model

CLEAN = "abcdef"
CORRUPTED = "abcxef"  # same token count, differs at one position

# (component argument, nnterp-style name used by the reference)
COMPONENTS = [
    ("output", "layers_output"),
    ("mlp", "mlps_output"),
    ("self_attn", "attentions_output"),
]


@pytest.fixture(scope="module", params=["llama", "gpt2"])
def model(request):
    return InterpretableModel(make_tiny_model(request.param), tokenizer=FakeTokenizer())


def patch(model, **kwargs):
    with redirect_stdout(io.StringIO()):
        return model.activation_patching(CLEAN, CORRUPTED, **kwargs)


def l2(a, b):
    return float(mx.sqrt(mx.sum((a - b) ** 2)))


def reference_recovery(model, name, layer, pos):
    """Recovery in percent for one cell, from an in-trace assignment."""
    with model.trace(CLEAN):
        clean = getattr(model, name)[layer].save()
        clean_out = model.output.save()
    with model.trace(CORRUPTED):
        corrupted_out = model.output.save()
    with model.trace(CORRUPTED):
        h = getattr(model, name)[layer]
        getattr(model, name)[layer] = mx.concatenate(
            [h[:, :pos], clean[:, pos : pos + 1], h[:, pos + 1 :]], axis=1
        )
        patched_out = model.output.save()
    base = l2(corrupted_out[0, -1], clean_out[0, -1])
    return (base - l2(patched_out[0, -1], clean_out[0, -1])) / base * 100


def test_positions_none_returns_dict(model):
    out = patch(model, component="output", layers=[0, 2], metric="l2")
    assert isinstance(out, dict) and set(out) == {0, 2}
    assert all(isinstance(v, float) for v in out.values())


def test_matrix_shape(model):
    seq_len = len(model.tokenizer.encode(CLEAN))
    out = patch(model, component="output", layers=[0, 1, 2], positions="all")
    assert isinstance(out, np.ndarray) and out.shape == (3, seq_len) and out.dtype == np.float32
    out = patch(model, component="output", layers=[0, 1], positions=[0, 2, 5])
    assert out.shape == (2, 3)


@pytest.mark.parametrize("component,name", COMPONENTS)
def test_matrix_matches_in_trace_reference(model, component, name):
    positions = [2, 4, 6]
    out = patch(model, component=component, layers=[0, 1], positions=positions, metric="l2")
    for li, layer in enumerate([0, 1]):
        for pi, pos in enumerate(positions):
            expected = reference_recovery(model, name, layer, pos)
            assert out[li, pi] == pytest.approx(expected, abs=1e-2)


def test_position_level_requires_same_length(model):
    with pytest.raises(ValueError, match="same length"):
        model.activation_patching("abc", "abcdef", component="output", positions="all")


def test_out_of_range_position_raises(model):
    for bad in (-1, 99):
        with pytest.raises(ValueError, match="out of bounds"):
            patch(model, component="output", layers=[0], positions=[bad])


def test_missing_component_or_layer_is_nan_not_zero(model):
    out = patch(model, component="mlp.nonexistent", layers=[0], positions=[4])
    assert np.isnan(out).all()
    out = patch(model, component="output", layers=[0, 17], positions=[4])
    assert np.isfinite(out[0]).all() and np.isnan(out[1]).all()


def test_heatmap_scale_ignores_missing_layers(model, monkeypatch):
    plt = pytest.importorskip("matplotlib.pyplot")
    monkeypatch.setattr(plt, "show", lambda *args, **kwargs: None)

    def clim(**kwargs):
        plt.close("all")
        out = patch(model, positions=[4, 5], plot=True, **kwargs)
        return out, plt.gcf().axes[0].images[0].get_clim()

    out, (lo, hi) = clim(component="output", layers=[0, 17])
    vmax = float(np.abs(out[0]).max())
    assert vmax > 0 and np.isnan(out[1]).all()
    assert (lo, hi) == pytest.approx((-vmax, vmax))
    # no layer found: a plain scale instead of NaN limits
    _, (lo, hi) = clim(component="mlp.nonexistent", layers=[0])
    assert (lo, hi) == (-1.0, 1.0)
    plt.close("all")


def test_logit_diff_requires_targets(model):
    with pytest.raises(ValueError, match="clean_target"):
        patch(model, component="output", metric="logit_diff")


def test_logit_diff_skips_bos_and_matches_reference(model):
    # the tokenizer prepends BOS; the target ids must be the character tokens, not BOS
    tok = model.tokenizer
    out = patch(
        model,
        component="output",
        layers=[0, 2],
        positions=[4, 5, 6],
        metric="logit_diff",
        clean_target="d",
        corrupted_target="x",
    )
    d, x = tok.encode("d")[1], tok.encode("x")[1]
    with model.trace(CLEAN):
        clean = model.output.save()
    with model.trace(CORRUPTED):
        corrupted = model.output.save()

    def gap(o):
        return float(o[0, -1, d] - o[0, -1, x])

    for li, layer in enumerate([0, 2]):
        for pi, pos in enumerate([4, 5, 6]):
            with model.trace(CLEAN):
                c = model.layers_output[layer].save()
            with model.trace(CORRUPTED):
                h = model.layers_output[layer]
                model.layers_output[layer] = mx.concatenate(
                    [h[:, :pos], c[:, pos : pos + 1], h[:, pos + 1 :]], axis=1
                )
                p = model.output.save()
            expected = (gap(p) - gap(corrupted)) / (gap(clean) - gap(corrupted)) * 100
            assert out[li, pi] == pytest.approx(expected, abs=1e-2)
    assert np.abs(out).max() > 0


def test_logit_diff_rejects_multi_token_target(model):
    with pytest.raises(ValueError, match="single token"):
        patch(
            model, component="output", metric="logit_diff", clean_target="de", corrupted_target="x"
        )


def test_kl_divergence_matches_reference(model):
    out = patch(model, component="output", layers=[1], positions=[5], metric="kl_divergence")
    with model.trace(CLEAN):
        c = model.layers_output[1].save()
        clean = model.output.save()
    with model.trace(CORRUPTED):
        corrupted = model.output.save()
    with model.trace(CORRUPTED):
        h = model.layers_output[1]
        model.layers_output[1] = mx.concatenate([h[:, :5], c[:, 5:6], h[:, 6:]], axis=1)
        patched = model.output.save()

    def kl(p_logits, q_logits):
        p = np.asarray(mx.softmax(clean[0, -1], axis=-1), dtype=np.float64)
        q = np.asarray(mx.softmax(q_logits, axis=-1), dtype=np.float64)
        return float(np.sum(p * (np.log(p) - np.log(q))))

    base, dist = kl(None, corrupted[0, -1]), kl(None, patched[0, -1])
    assert out[0, 0] == pytest.approx((base - dist) / base * 100, abs=1e-2)


def test_cross_entropy_diff_is_not_offered(model):
    # it is KL up to an epsilon, so it is not a separate metric
    with pytest.raises(ValueError, match="Unknown metric"):
        patch(model, component="output", metric="cross_entropy_diff")


def test_replace_at_positions_helper():
    activation = mx.zeros((1, 5, 2))
    value = mx.ones((1, 5, 2))

    def run(positions):
        return np.asarray(iv.replace_at_positions(value, positions)(activation))[0, :, 0].tolist()

    assert run(2) == [0, 0, 1, 0, 0]
    assert run([1, 3]) == [0, 1, 0, 1, 0]
    assert run([3, 1]) == [0, 1, 0, 1, 0]  # unsorted
    assert run([2, 2]) == [0, 0, 1, 0, 0]  # duplicate
    assert run([-1]) == [0, 0, 0, 0, 1]  # negative counts from the end
    assert iv.replace_at_positions(value, [1])(activation).shape == activation.shape
    with pytest.raises(IndexError):
        iv.replace_at_positions(value, [9])(activation)
