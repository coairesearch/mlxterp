"""Core components for mlxterp."""

from .proxy import ModuleProxy, OutputProxy, LayerListProxy, TraceContext, TracedArray
from .trace import Trace
from .interleave import MissedPointError, WriteDtypeWarning
from .intervention import (
    zero_out,
    scale,
    add_vector,
    replace_with,
    replace_at_positions,
    clamp,
    noise,
    InterventionComposer,
)
from .cache import ActivationCache, collect_activations
from .module_resolver import (
    ModuleResolver,
    normalize_layer_key,
    find_layer_key_pattern,
)

__all__ = [
    # Proxy
    "ModuleProxy",
    "OutputProxy",
    "LayerListProxy",
    "TraceContext",
    "TracedArray",
    # Trace
    "Trace",
    "MissedPointError",
    "WriteDtypeWarning",
    # Intervention
    "zero_out",
    "scale",
    "add_vector",
    "replace_with",
    "replace_at_positions",
    "clamp",
    "noise",
    "InterventionComposer",
    # Cache
    "ActivationCache",
    "collect_activations",
    # Module Resolution
    "ModuleResolver",
    "normalize_layer_key",
    "find_layer_key_pattern",
]
