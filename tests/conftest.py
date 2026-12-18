"""
Shared pytest configuration for mlxterp.

- Script-style debugging files are excluded from collection. They contain no
  test functions and load models at import time; run them directly with
  ``python tests/<file>.py``.
- Tests that load real pretrained models (any test whose function or class
  source references ``mlx-community/``, or that is explicitly marked) get the
  ``requires_model`` marker and are skipped unless ``--run-models`` is given
  or ``MLXTERP_RUN_MODEL_TESTS=1`` is set.
- Tests using the tiny random models in ``_tiny_models.py`` always run; they
  need no network access and work on any MLX backend (Metal, CUDA, CPU).
"""

import inspect
import os

import pytest

collect_ignore = [
    "test_activation_patching_helper.py",
    "test_activation_patching_kl.py",
    "test_activation_patching_mlp.py",
    "test_activation_patching_simple.py",
    "test_check_wrappers.py",
    "test_children_vs_property.py",
    "test_debug_names.py",
    "test_debug_token_positions.py",
    "test_logit_lens.py",
    "test_logit_lens_plot.py",
    "test_patching.py",
    "test_patching_details.py",
    "test_property_identity.py",
    "test_qwen_debug.py",
    "test_qwen_patching.py",
    "test_what_we_capture.py",
]


def pytest_addoption(parser):
    parser.addoption(
        "--run-models",
        action="store_true",
        default=False,
        help="Run tests that download and load real pretrained models.",
    )


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "requires_model: loads a real pretrained model (network + memory); "
        "skipped unless --run-models or MLXTERP_RUN_MODEL_TESTS=1",
    )


def _source(obj) -> str:
    try:
        return inspect.getsource(obj)
    except (OSError, TypeError):
        return ""


def _loads_real_model(item) -> bool:
    if item.get_closest_marker("requires_model"):
        return True
    if "mlx-community/" in _source(getattr(item, "function", None)):
        return True
    cls = getattr(item, "cls", None)
    return cls is not None and "mlx-community/" in _source(cls)


def pytest_collection_modifyitems(config, items):
    run_models = (
        config.getoption("--run-models") or os.environ.get("MLXTERP_RUN_MODEL_TESTS") == "1"
    )
    skip = pytest.mark.skip(reason="loads a real pretrained model; use --run-models")
    for item in items:
        if _loads_real_model(item):
            item.add_marker(pytest.mark.requires_model)
            if not run_models:
                item.add_marker(skip)
