"""Patching-result visualisation helpers.

Renderers for the dict / matrix shapes that mlxterp's patching APIs
return: a bar chart for layer-keyed effects and a heatmap for ``(layer × position)`` matrices.

The interfaces are deliberately structural — they take plain dicts /
arrays so they work with whatever the user has, including results
from external workflows that match the same shape.

Example:

    >>> # Attribution patching scores → bar chart
    >>> attr = model.attribution_patching(...)
    >>> from mlxterp.visualization import plot_attribution_bar
    >>> fig = plot_attribution_bar(attr, title="My run")
    >>> fig.savefig("attr.png")

    >>> # (layer × position) patching matrix → heatmap
    >>> from mlxterp.visualization import plot_patching_heatmap
    >>> fig = plot_patching_heatmap(
    ...     matrix=patching_results,
    ...     x_labels=token_strings,
    ...     y_labels=[f"L{i}" for i in range(n_layers)],
    ... )
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np


def _maybe_get_ax(ax, figsize):
    import matplotlib.pyplot as plt

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()
    return fig, ax


def _to_float(v) -> float:
    """Convert a python / numpy / MLX scalar (incl. bfloat16) to a finite float."""
    if hasattr(v, "astype") and type(v).__module__.startswith("mlx"):
        import mlx.core as mx

        v = v.astype(mx.float32)
    out = float(np.asarray(v))
    if not np.isfinite(out):
        raise ValueError(f"patching plot: non-finite value {out!r} cannot be drawn")
    return out


def _signed_colors(values, cmap_name: str = "RdBu_r"):
    """Return per-bar colours: blue for positive, red for negative,
    matching the convention used by activation_patching's existing
    bar plot."""
    return ["#2166ac" if v >= 0 else "#b2182b" for v in values]


def plot_attribution_bar(
    scores: Mapping[int, float],
    *,
    ax=None,
    figsize: Tuple[float, float] = (10, 4),
    title: str = "Attribution patching by layer",
    xlabel: str = "Layer",
    ylabel: str = "Attribution score",
):
    """Bar chart of layer-keyed scalar scores.

    Designed for ``InterpretableModel.attribution_patching`` output
    but works for any ``dict[int, float]`` keyed by layer index.

    Args:
        scores: Mapping ``layer_idx -> attribution score``.
        ax: Optional pre-created Axes; if None, a new figure is made.
        figsize: Figure size when creating new.
        title / xlabel / ylabel: Self-explanatory.

    Returns:
        The matplotlib Figure.
    """
    if not scores:
        raise ValueError("plot_attribution_bar: empty scores dict.")

    fig, ax = _maybe_get_ax(ax, figsize)
    layers = sorted(scores)
    values = [_to_float(scores[i]) for i in layers]
    colors = _signed_colors(values)

    ax.bar(layers, values, color=colors, edgecolor="black", alpha=0.8)
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xticks(layers)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def plot_patching_heatmap(
    matrix,
    *,
    x_labels: Optional[Sequence[str]] = None,
    y_labels: Optional[Sequence[str]] = None,
    ax=None,
    figsize: Tuple[float, float] = (10, 6),
    title: str = "Patching effect (layer × position)",
    xlabel: str = "Position",
    ylabel: str = "Layer",
    cmap: str = "RdBu_r",
    center_zero: bool = True,
    cbar_label: str = "effect",
):
    """Heatmap of a 2-D matrix (typically layer × position).

    Args:
        matrix: 2-D ndarray-like of shape (n_layers, n_positions). MLX
            arrays are converted to numpy via ``np.asarray``.
        x_labels / y_labels: Optional axis tick labels.
        ax / figsize / title / xlabel / ylabel / cmap / cbar_label:
            Standard.
        center_zero: If True, the colour scale is symmetric around 0
            (matches the patching convention where positive / negative
            both matter).

    Returns:
        The matplotlib Figure.
    """
    import matplotlib.pyplot as plt

    if hasattr(matrix, "astype") and type(matrix).__module__.startswith("mlx"):
        import mlx.core as mx

        matrix = matrix.astype(mx.float32)  # numpy cannot read bfloat16
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"plot_patching_heatmap: expected 2-D matrix, got shape {arr.shape}")

    finite = arr[np.isfinite(arr)]  # nan / inf must not set the colour scale
    if finite.size == 0:
        raise ValueError("plot_patching_heatmap: matrix has no finite value")
    if center_zero:
        m = float(np.max(np.abs(finite))) or 1.0
        vmin, vmax = -m, m
    else:
        vmin, vmax = float(finite.min()), float(finite.max())

    fig, ax = _maybe_get_ax(ax, figsize)
    im = ax.imshow(arr, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    from matplotlib.ticker import MaxNLocator

    # row / column indices are integers; without labels matplotlib would show 0.25 ticks
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    if x_labels is not None:
        ax.set_xticks(range(len(x_labels)))
        ax.set_xticklabels(x_labels, rotation=45, ha="right")
    if y_labels is not None:
        ax.set_yticks(range(len(y_labels)))
        ax.set_yticklabels(y_labels)

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(cbar_label)
    fig.tight_layout()
    return fig
