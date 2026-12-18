"""Render a bar chart and a heatmap for synthetic patching
results.

This script doesn't load a model — it shows the visualisation API on
inputs that match the shapes returned by `attribution_patching` and by
`activation_patching(positions=...)`. The point is to demonstrate the
shapes; plug your real results in and the figures land the same way.

Outputs two PNGs in the working directory:
  - attribution_bar.png
  - patching_heatmap.png
"""

from __future__ import annotations

import numpy as np
from mlxterp.visualization import (
    plot_attribution_bar,
    plot_patching_heatmap,
)


def main():
    rng = np.random.default_rng(0)

    # 1) attribution_patching: dict[layer_idx -> float], 16 layers
    attr_scores = {i: float(rng.normal(loc=(i - 8) / 8, scale=0.3)) for i in range(16)}
    fig = plot_attribution_bar(attr_scores, title="Attribution patching (synthetic)")
    fig.savefig("attribution_bar.png", dpi=120, bbox_inches="tight")
    print("wrote attribution_bar.png")

    # 2) (layer × position) patching matrix: simulate the
    #    activation_patching positions=… result.
    matrix = rng.normal(size=(16, 8)) * 0.2
    matrix[12:, 5:] += 0.8  # late-layer late-position structure
    matrix[2:5, 0] -= 0.6  # early-layer first-position dependence
    fig = plot_patching_heatmap(
        matrix,
        x_labels=[f"tok{j}" for j in range(8)],
        y_labels=[f"L{i}" for i in range(16)],
        title="Layer × position patching (synthetic)",
    )
    fig.savefig("patching_heatmap.png", dpi=120, bbox_inches="tight")
    print("wrote patching_heatmap.png")


if __name__ == "__main__":
    main()
