"""Smoke tests for the patching-visualisation helpers.

These don't try to verify pixels — they verify that each renderer
produces a non-trivial Figure with the right axes labels and bar /
image counts given a representative input shape. Heavy regression on
exact rendering is fragile and not the point.
"""

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")  # headless backend for CI

from mlxterp.visualization import (  # noqa: E402
    plot_attribution_bar,
    plot_patching_heatmap,
)


def test_plot_attribution_bar_renders():
    scores = {0: -0.1, 1: 0.3, 2: 0.5, 3: -0.2}
    fig = plot_attribution_bar(scores, title="t")
    ax = fig.axes[0]
    assert len(ax.patches) == 4  # one bar per layer
    assert ax.get_title() == "t"


def test_plot_attribution_bar_rejects_empty():
    with pytest.raises(ValueError):
        plot_attribution_bar({})


def test_plot_patching_heatmap_renders():
    matrix = np.random.randn(8, 5)
    fig = plot_patching_heatmap(
        matrix,
        x_labels=[f"t{j}" for j in range(5)],
        y_labels=[f"L{i}" for i in range(8)],
        title="hm",
    )
    ax = fig.axes[0]
    images = ax.get_images()
    assert len(images) == 1
    assert images[0].get_array().shape == (8, 5)


def test_plot_patching_heatmap_rejects_non_2d():
    with pytest.raises(ValueError):
        plot_patching_heatmap(np.zeros((3, 3, 3)))


def test_mlx_bfloat16_inputs():
    mx = pytest.importorskip("mlx.core")
    fig = plot_patching_heatmap(mx.array([[1, -2], [3, 4]], dtype=mx.bfloat16))
    assert fig.axes[0].get_images()[0].get_array().tolist() == [[1.0, -2.0], [3.0, 4.0]]
    ax = plot_attribution_bar({0: mx.array(1.5, dtype=mx.bfloat16)}).axes[0]
    assert [p.get_height() for p in ax.patches] == [1.5]


def test_heatmap_colour_scale_ignores_nonfinite_and_zeros():
    clim = (
        plot_patching_heatmap(np.array([[1.0, np.nan], [-3.0, np.inf]]))
        .axes[0]
        .images[0]
        .get_clim()
    )
    assert clim == (-3.0, 3.0)
    assert plot_patching_heatmap(np.zeros((2, 2))).axes[0].images[0].get_clim() == (-1.0, 1.0)
    with pytest.raises(ValueError):
        plot_patching_heatmap(np.full((2, 2), np.nan))


def test_bar_charts_reject_nonfinite():
    with pytest.raises(ValueError):
        plot_attribution_bar({0: float("nan"), 1: 1.0})
    with pytest.raises(ValueError):
        plot_attribution_bar({0: float("inf")})


def test_heatmap_default_ticks_are_integers():
    ax = plot_patching_heatmap(np.ones((2, 3))).axes[0]
    for t in list(ax.get_yticks()) + list(ax.get_xticks()):
        assert float(t) == int(t) or not (-0.5 <= t <= 3.0) or t in (-0.5, 3.0)
    visible = [t for t in ax.get_yticks() if -0.5 <= t <= 1.5]
    assert all(float(t).is_integer() for t in visible)
