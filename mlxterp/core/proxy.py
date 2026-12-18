"""
Proxy objects for transparent module wrapping and attribute access.

This module provides the proxy system that enables the clean API:
    model.layers[3].self_attn.output.save()

Key classes:
    - ModuleProxy: Wraps nn.Module to intercept __call__ and provide attribute access
    - OutputProxy: Wraps outputs to provide .save() method
    - LayerListProxy: Provides indexed access to layers
"""

import mlx.core as mx
import mlx.nn as nn
from typing import Any, Dict, List, Optional, Callable, Set
from weakref import ref

from .module_resolver import STANDARD_ALIASES


class TraceContext:
    """
    Global context for tracking the current trace operation.

    Uses a stack to support nested traces (though typically only one active).
    """

    _stack = []

    @classmethod
    def current(cls) -> Optional["TraceContext"]:
        """Get the currently active trace context"""
        return cls._stack[-1] if cls._stack else None

    @classmethod
    def push(cls, ctx: "TraceContext"):
        """Push a new context onto the stack"""
        cls._stack.append(ctx)

    @classmethod
    def pop(cls):
        """Pop the current context"""
        if cls._stack:
            cls._stack.pop()

    def __init__(self, trace: Any = None):
        self.trace = trace  # the Trace that owns this context
        self.activations: Dict[str, mx.array] = {}
        self.interventions: Dict[str, Callable] = {}
        self.input_interventions: Dict[str, Callable] = {}  # applied to a module's first input
        self.saved_values: Dict[str, mx.array] = {}
        self.applied_interventions: Set[Any] = set()  # names, or (name, "input") points
        self.attention_weight_errors: Dict[str, mx.array] = {}

    def save(self, name: str, value: mx.array):
        """Save a value for later retrieval"""
        self.saved_values[name] = value

    @staticmethod
    def candidate_names(name: str) -> List[str]:
        """
        Names under which an intervention can target a module.

        E.g. the module "model.model.layers.5" can be targeted as
        "model.model.layers.5", "model.layers.5" or "layers.5".
        """
        names = [name]
        if name.startswith("model."):
            names.append(name[6:])
        if name.startswith("model.model."):
            names.append(name[12:])
        return names

    def _matching_key(
        self, name: str, table: Optional[Dict[str, Callable]] = None
    ) -> Optional[str]:
        table = self.interventions if table is None else table
        for candidate in self.candidate_names(name):
            if candidate in table:
                return candidate
        return None

    def apply_input_intervention(self, name: str, value: mx.array) -> mx.array:
        """Apply the input intervention registered for this module, if any."""
        if not self.input_interventions:
            return value
        key = self._matching_key(name, self.input_interventions)
        if key is None:
            return value
        self.applied_interventions.add((key, "input"))
        return self.input_interventions[key](value)

    def should_intervene(self, name: str) -> bool:
        """Check if an intervention is registered for this module"""
        return self._matching_key(name) is not None

    def apply_intervention(self, name: str, value: mx.array) -> mx.array:
        """Apply the intervention function to the value"""
        key = self._matching_key(name)
        if key is None:
            return value
        self.applied_interventions.add(key)
        return self.interventions[key](value)


class TracedArray(mx.array):
    """
    An ``mx.array`` handed to a trace body.

    It behaves like any other array (arithmetic, indexing, MLX functions) and
    adds nnsight's ``.save()``. Values are real arrays, so keeping a Python
    reference is enough to use them after the trace; ``.save()`` also records
    the value in ``trace.saved_values``.

    In-place edits (``h[:, -1] += v``) of an array obtained while the forward
    pass waits at its point are seen by the rest of the forward pass, as with
    nnsight. Results of operations on it are plain ``mx.array`` objects.
    In-place edits are noted (``_mlxterp_edited``), so the trace checks and
    evaluates only values the body has changed.
    """

    _mlxterp_edited = False

    @classmethod
    def wrap(cls, value: Any, name: str) -> Any:
        """
        A new handle to ``value`` (no data copy); the arrays of a tuple get one
        each; other values are returned unchanged.
        """
        if isinstance(value, tuple):
            return tuple(cls.wrap(v, name) for v in value)
        if not isinstance(value, mx.array):
            return value
        traced = value if type(value) is cls else cls(value)
        traced._mlxterp_name = name
        return traced

    def __setitem__(self, key, value):
        self._mlxterp_edited = True
        return super().__setitem__(key, value)

    def save(self) -> "TracedArray":
        """Record this value in the active trace's ``saved_values`` and return it."""
        ctx = TraceContext.current()
        name = getattr(self, "_mlxterp_name", None)
        if ctx is not None and name is not None:
            ctx.save(name, self)
        return self


def _noting_edit(name: str):
    op = getattr(mx.array, name)

    def inplace(self, other):
        self._mlxterp_edited = True
        return op(self, other)

    inplace.__name__ = name
    return inplace


for _name in (
    "__iadd__",
    "__isub__",
    "__imul__",
    "__itruediv__",
    "__ifloordiv__",
    "__imod__",
    "__ipow__",
    "__imatmul__",
    "__iand__",
    "__ior__",
    "__ixor__",
    "__ilshift__",
    "__irshift__",
):
    if hasattr(mx.array, _name):
        setattr(TracedArray, _name, _noting_edit(_name))


class OutputProxy:
    """
    Placeholder returned for ``.output`` outside of a trace.

    Inside a trace, ``.output`` returns a :class:`TracedArray`.

    Example:
        output = model.layers[3].attn.output.save()
    """

    def __init__(self, value: Any, name: str):
        self._value = value
        self._name = name

    def save(self) -> Any:
        """
        Save this value to the current trace context.

        Returns:
            The unwrapped value
        """
        ctx = TraceContext.current()
        if ctx:
            ctx.save(self._name, self._value)
        return self._value

    def __getattr__(self, name: str):
        """Forward attribute access to the wrapped value"""
        return getattr(self._value, name)

    def __repr__(self):
        return f"OutputProxy({self._name})"


class ModuleProxy:
    """
    Wraps an nn.Module to intercept forward passes and provide attribute access.

    This is the core of the proxy system. It:
    1. Wraps the module's __call__ to capture outputs
    2. Provides attribute access to submodules
    3. Returns OutputProxy for .save() functionality

    Example:
        proxy = ModuleProxy(model.layers[0], "layers.0")
        output = proxy(x)  # Captured in trace context
    """

    def __init__(self, module: nn.Module, name: str):
        # Use object.__setattr__ to avoid recursion
        object.__setattr__(self, "_module", module)
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_subproxies", {})

    def _traced_module(self):
        """(trace, full module name) if this module is wrapped by the active trace."""
        ctx = TraceContext.current()
        module = object.__getattribute__(self, "_module")
        trace = getattr(module, "_trace", None) if hasattr(module, "_wrapped_layer") else None
        if ctx is None or trace is None or ctx.trace is not trace:
            return None, None
        alias = getattr(module, "_alias_name", None)
        if alias is not None:
            raise RuntimeError(
                f"'{self._name}' is the same module object as '{module._layer_name}'. Its calls "
                f"are hook points of '{module._layer_name}' (in call order); read and write "
                "them under that name."
            )
        return trace, module._layer_name

    def _get(self, io: str):
        trace, full_name = self._traced_module()
        if trace is None:
            if TraceContext.current() is not None:
                raise RuntimeError(
                    f"'{self._name}' is not traced by the active trace (it belongs to another "
                    f"model or trace), so its {io} cannot be read here."
                )
            return OutputProxy(None, f"{self._name}.{io}")
        value = trace.get_point(full_name, io)
        return TracedArray.wrap(value, f"{self._name}.{io}")

    def _set(self, io: str, value: Any) -> None:
        trace, full_name = self._traced_module()
        if trace is None:
            raise RuntimeError(
                f"'{self._name}.{io}' can only be set inside `with model.trace(...)`."
            )
        trace.set_point(full_name, io, value)

    @property
    def output(self) -> Any:
        """
        Output of this module in the active trace.

        Inside a trace this waits until the forward pass has computed the
        output and returns it as a :class:`TracedArray`; assigning to it
        replaces the output for the rest of the forward pass. Outside a trace
        it returns an empty :class:`OutputProxy`.
        """
        return self._get("output")

    @property
    def input(self) -> Any:
        """
        First positional input of this module in the active trace.

        Assigning to it replaces the input before the module runs.
        """
        return self._get("input")

    def __call__(self, *args, **kwargs):
        """
        Call the module.

        A call from the trace body is a plain call of the module: it is not a
        hook point of the trace, so ``interventions=`` do not apply to it and
        nothing is recorded.
        """
        return self._module(*args, **kwargs)

    def __getattr__(self, name: str):
        """
        Provide attribute access to submodules.

        This enables: model.layers[0].attn
        """
        if name.startswith("_"):
            # Avoid infinite recursion for private attributes
            return object.__getattribute__(self, name)

        # Get the actual module
        module = object.__getattribute__(self, "_module")
        module_name = object.__getattribute__(self, "_name")
        subproxies = object.__getattribute__(self, "_subproxies")

        # standardized names: layers[i].self_attn / .mlp also reach modules
        # named e.g. "attn" (GPT-2) or "feed_forward"
        if not hasattr(module, name) and name in STANDARD_ALIASES:
            for alias in STANDARD_ALIASES[name]:
                attr = getattr(module, alias, None)
                if isinstance(attr, nn.Module) or hasattr(attr, "_wrapped_layer"):
                    if name not in subproxies:
                        subproxies[name] = ModuleProxy(attr, f"{module_name}.{name}")
                    return subproxies[name]

        # Check if it's a submodule
        if hasattr(module, name):
            attr = getattr(module, name)

            # check if it's a tracing wrapper (installed during a trace)
            if hasattr(attr, "_wrapped_layer") and hasattr(attr, "_layer_name"):
                if name not in subproxies:
                    subproxies[name] = ModuleProxy(attr, f"{module_name}.{name}")
                return subproxies[name]

            if isinstance(attr, nn.Module):
                # Create or retrieve cached proxy
                if name not in subproxies:
                    subproxies[name] = ModuleProxy(attr, f"{module_name}.{name}")
                return subproxies[name]

            # Not a module, return as-is
            return attr

        raise AttributeError(f"'{type(module).__name__}' has no attribute '{name}'")

    def __setattr__(self, name: str, value: Any):
        """
        Set attributes on the underlying module.

        ``.output`` and ``.input`` are trace values: inside a trace, assigning
        them replaces the value for the rest of the forward pass (nnsight
        semantics), e.g. ``model.layers[3].output = h``.
        """
        if name.startswith("_"):
            object.__setattr__(self, name, value)
        elif name in ("output", "input"):
            self._set(name, value)
        else:
            setattr(self._module, name, value)

    def __repr__(self):
        return f"ModuleProxy({self._name})"


class LayerListProxy:
    """
    Provides indexed access to model layers.

    Example:
        model.layers[3]  # Returns ModuleProxy for layer 3
    """

    def __init__(
        self, layers: list, base_name: str = "layers", model_ref=None, attr_path: str = None
    ):
        self._layers = layers
        self._base_name = base_name
        self._model_ref = model_ref  # Reference to the actual model
        self._attr_path = attr_path  # Path to access layers (e.g., "model.layers")
        self._proxies = {}

    def __getitem__(self, idx: int) -> ModuleProxy:
        """
        Get a layer by index.

        Returns a ModuleProxy for the layer.
        If we're inside a trace context, this will return a proxy to the wrapped layer.
        """
        # Get the CURRENT layer (might be wrapped during tracing)
        if self._model_ref is not None and self._attr_path:
            # Navigate to get the current layer
            current_obj = self._model_ref
            for attr in self._attr_path.split("."):
                current_obj = getattr(current_obj, attr)
            current_layer = current_obj[idx]
        else:
            # Fallback to cached layers
            current_layer = self._layers[idx]

        if isinstance(idx, int) and idx < 0:
            idx += len(self._layers)  # one name per layer (layers.-1 is layers.N-1)
        layer_name = f"{self._base_name}.{idx}"
        # Always create a new proxy with the current layer
        # (during tracing, this will be the tracing wrapper)
        return ModuleProxy(current_layer, layer_name)

    def __len__(self):
        return len(self._layers)

    def __iter__(self):
        for i in range(len(self._layers)):
            yield self[i]

    def __repr__(self):
        return f"LayerListProxy(length={len(self._layers)})"
