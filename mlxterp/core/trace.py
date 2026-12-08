"""
Tracing context manager for capturing model execution.

Provides the clean context manager API:
    with model.trace("input text"):
        output = model.layers[3].self_attn.output.save()

The forward pass runs when the ``with`` block is entered, so interventions must
be passed up front via ``interventions=``; activations are available inside and
after the block.

Attention weights are reconstructed for attention modules with separate
q/k/v/o projections and stored at:
    trace.activations['{attention_module_name}.attention_weights']

Shape: (batch, num_heads, seq_len, seq_len)
"""

import difflib
import functools
import logging
import threading
import warnings
from typing import Any, Callable, Dict, List, Optional

import mlx.core as mx

from .interleave import Interleaver, MissedPointError
from .proxy import TraceContext, TracedArray

logger = logging.getLogger("mlxterp")

_MISSING = object()

# name suffix of the hook point for an embedding's ``as_linear`` (the output
# projection of models with tied embeddings, which have no lm_head module)
TIED_HEAD_SUFFIX = ".as_linear"


def _captured_arrays(obj: Any, found: list, seen: set, depth: int = 0) -> None:
    """Arrays held by an intervention function (closure cells, partial arguments, containers)."""
    import mlx.nn as nn

    if depth > 4 or id(obj) in seen:
        return
    seen.add(id(obj))
    if isinstance(obj, mx.array):
        found.append(obj)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _captured_arrays(item, found, seen, depth + 1)
    elif isinstance(obj, dict) and not isinstance(obj, nn.Module):
        for item in obj.values():
            _captured_arrays(item, found, seen, depth + 1)
    elif isinstance(obj, functools.partial):
        _captured_arrays(obj.func, found, seen, depth + 1)
        _captured_arrays(obj.args, found, seen, depth + 1)
        _captured_arrays(obj.keywords, found, seen, depth + 1)
    elif callable(obj) and getattr(obj, "__closure__", None):
        for cell in obj.__closure__:
            try:
                _captured_arrays(cell.cell_contents, found, seen, depth + 1)
            except ValueError:  # empty cell
                pass
    elif (
        type(obj).__module__.startswith("mlxterp")
        and hasattr(obj, "__dict__")
        and not isinstance(obj, nn.Module)
    ):
        # mlxterp helper objects such as InterventionComposer
        for item in vars(obj).values():
            _captured_arrays(item, found, seen, depth + 1)


def _fresh_handle(value: Any) -> Any:
    """
    Return a new array handle for ``value`` without copying its data.

    MLX in-place operators (``+=``, ``*=``, ``x[i] = v``) overwrite the
    descriptor of the array object they are applied to, and every Python
    reference to that object observes the change. Model code does this to
    submodule outputs (e.g. GPT-2's ``hidden_states += self.wpe(...)``), so the
    model must never receive the object that was recorded as an activation or
    supplied by the user as a replacement value.
    """
    if isinstance(value, mx.array):
        return mx.array(value)
    if isinstance(value, tuple):
        return tuple(_fresh_handle(v) for v in value)
    return value


def _record_handle(value: Any) -> Any:
    """Own handles for values the trace body holds (TracedArrays, also inside tuples)."""
    if isinstance(value, TracedArray):
        return mx.array(value)
    if isinstance(value, tuple):
        return tuple(_record_handle(v) for v in value)
    return value


def discover_modules(
    module,
    prefix: str = "model",
    discovered: Optional[Dict] = None,
    visited: Optional[set] = None,
) -> Dict:
    """
    Recursively discover all nn.Module instances in a module tree.

    Reads the parent's parameter dict (not attribute access), so it always
    sees the original modules, also while a trace is active. The names are
    the keys of ``trace.activations`` (e.g. ``model.model.layers.3.mlp`` for
    ``prefix="model"``).

    Args:
        module: The module to explore
        prefix: The name prefix for this module
        discovered: Dict of discovered modules (accumulated)
        visited: Set of visited module IDs (for cycle detection)

    Returns:
        Dict mapping module names to (parent, attr_name, list_index, module);
        list_index is None for modules that are direct attributes.
    """
    import mlx.nn as nn

    if discovered is None:
        discovered = {}
    if visited is None:
        visited = set()

    if id(module) in visited or not isinstance(module, nn.Module):
        return discovered
    visited.add(id(module))

    for attr_name, child in module.items():
        if isinstance(child, nn.Module):
            full_name = f"{prefix}.{attr_name}"
            if full_name not in discovered and id(child) not in visited:
                discovered[full_name] = (module, attr_name, None, child)
                discover_modules(child, full_name, discovered, visited)
        elif isinstance(child, (list, tuple)):
            for i, item in enumerate(child):
                if isinstance(item, nn.Module):
                    full_name = f"{prefix}.{attr_name}.{i}"
                    if full_name not in discovered and id(item) not in visited:
                        discovered[full_name] = (module, attr_name, i, item)
                        discover_modules(item, full_name, discovered, visited)

    return discovered


def discover_aliases(module, discovered: Dict, prefix: str = "model") -> Dict:
    """
    Further places that hold an already discovered module (the same object
    stored under a second attribute name or list entry).

    Returns a dict mapping each such name to (parent, attr_name, list_index,
    primary name), where the primary name is the module's key in
    ``discovered``.
    """
    import mlx.nn as nn

    primary = {id(m): name for name, (_, _, _, m) in discovered.items()}
    aliases: Dict[str, tuple] = {}
    visited = {id(module)}

    def visit(parent, name):
        for attr, child in parent.items():
            slots = (
                [(f"{name}.{attr}", None, child)]
                if isinstance(child, nn.Module)
                else (
                    [
                        (f"{name}.{attr}.{i}", i, c)
                        for i, c in enumerate(child)
                        if isinstance(c, nn.Module)
                    ]
                    if isinstance(child, (list, tuple))
                    else []
                )
            )
            for full, index, item in slots:
                first = primary.get(id(item))
                if first is None:
                    continue
                if first != full:
                    aliases[full] = (parent, attr, index, first)
                elif id(item) not in visited:
                    visited.add(id(item))
                    visit(item, full)

    visit(module, prefix)
    return aliases


def _unwrap(module: Any) -> Any:
    """Return the original module behind a tracing wrapper."""
    return getattr(module, "_wrapped_layer", module)


def _num_heads(attn) -> Optional[int]:
    for attr in ("n_heads", "num_heads", "num_attention_heads"):
        value = getattr(attn, attr, None)
        if isinstance(value, int):
            return value
    return None


def _num_kv_heads(attn, n_heads: int) -> int:
    for attr in ("n_kv_heads", "num_key_value_heads", "num_kv_heads"):
        value = getattr(attn, attr, None)
        if isinstance(value, int):
            return value
    return n_heads


def _is_attention_module(module) -> bool:
    """
    Check whether attention weights can be reconstructed for a module.

    Requires separate q/k/v/o projections and a head count. Modules with fused
    projections (e.g. GPT-2's ``c_attn``) or latent attention are skipped, so no
    attention weights are reported for them rather than incorrect ones.
    """
    has_projections = all(hasattr(module, p) for p in ("q_proj", "k_proj", "v_proj", "o_proj"))
    return has_projections and _num_heads(module) is not None


def _apply_mask(scores: mx.array, mask: Any) -> mx.array:
    """Apply the mask exactly as the attention module received it."""
    if mask is None:
        return scores
    if isinstance(mask, str):
        if mask != "causal":
            raise ValueError(f"Unsupported attention mask mode: {mask!r}")
        q_len, k_len = scores.shape[-2:]
        mask = mx.arange(k_len - q_len, k_len)[:, None] >= mx.arange(k_len)[None]
    if mask.dtype == mx.bool_:
        return mx.where(mask, scores, mx.array(mx.finfo(scores.dtype).min, scores.dtype))
    return scores + mask.astype(scores.dtype)


def _attention_weights(attn, name: str, lookup: Callable[[str], Any], args: tuple, kwargs: dict):
    """
    Reconstruct the softmax attention weights of one attention call.

    Uses the query/key projections recorded during the same forward pass (so
    interventions on them are reflected) and mirrors mlx-lm attention: per-head
    q/k norms, RoPE, scaling, optional logit softcapping, and the causal,
    sliding-window or custom mask the module received (additive or boolean).

    Returns ``(weights, head_dim)`` or ``None`` when the computation cannot be
    reproduced (KV cache in use, attention sinks, projections not recorded).
    """
    mask = args[1] if len(args) > 1 else kwargs.get("mask")
    cache = args[2] if len(args) > 2 else kwargs.get("cache")
    if cache is not None or getattr(attn, "sinks", None) is not None:
        return None

    queries = lookup(f"{name}.q_proj")
    keys = lookup(f"{name}.k_proj")
    if not isinstance(queries, mx.array) or not isinstance(keys, mx.array):
        return None

    n_heads = _num_heads(attn)
    n_kv_heads = _num_kv_heads(attn, n_heads)
    B, L, _ = queries.shape
    head_dim = queries.shape[-1] // n_heads

    queries = queries.reshape(B, L, n_heads, head_dim)
    keys = keys.reshape(B, L, n_kv_heads, head_dim)
    if getattr(attn, "q_norm", None) is not None:
        queries = _unwrap(attn.q_norm)(queries)
    if getattr(attn, "k_norm", None) is not None:
        keys = _unwrap(attn.k_norm)(keys)
    queries = queries.transpose(0, 2, 1, 3)
    keys = keys.transpose(0, 2, 1, 3)

    rope = getattr(attn, "rope", None)
    if rope is not None:
        rope = _unwrap(rope)
        queries = rope(queries)
        keys = rope(keys)

    if n_kv_heads != n_heads:
        keys = mx.repeat(keys, n_heads // n_kv_heads, axis=1)

    # weights are computed in float32 for analysis, also for half-precision models
    queries, keys = queries.astype(mx.float32), keys.astype(mx.float32)
    scale = getattr(attn, "scale", head_dim**-0.5)
    scores = (queries * scale) @ keys.transpose(0, 1, 3, 2)
    softcap = getattr(attn, "attn_logit_softcapping", None)
    if softcap:
        scores = mx.tanh(scores / softcap) * softcap
    scores = _apply_mask(scores, mask)
    return mx.softmax(scores, axis=-1, precise=True), head_dim


def _recombine_attention(attn, name, lookup, weights):
    """``o_proj(weights @ values)`` with the values recorded in this forward pass, or None."""
    values = lookup(f"{name}.v_proj")
    if not isinstance(values, mx.array):
        return None
    n_heads = weights.shape[1]
    n_kv_heads = _num_kv_heads(attn, n_heads)
    B, L, _ = values.shape
    values = values.reshape(B, L, n_kv_heads, -1).transpose(0, 2, 1, 3)
    if n_kv_heads != n_heads:
        values = mx.repeat(values, n_heads // n_kv_heads, axis=1)
    mixed = (weights @ values).transpose(0, 2, 1, 3).reshape(B, L, -1)
    return _unwrap(attn.o_proj)(mixed)


def _attention_reconstruction_error(attn, name, lookup, weights, raw_output):
    """
    Relative error of recombining the weights with the recorded values.

    ``o_proj(weights @ values)`` must reproduce the attention module's own
    output if the weights are the ones the model used. The result is a lazy
    scalar; it costs nothing unless evaluated.
    """
    if not isinstance(raw_output, mx.array):
        return None
    recombined = _recombine_attention(attn, name, lookup, weights)
    if recombined is None:
        return None
    return mx.max(mx.abs(recombined - raw_output)) / (mx.max(mx.abs(raw_output)) + 1e-12)


# attention weights may only be replaced where the reconstruction is faithful
_MAX_RECONSTRUCTION_ERROR = 1e-3


class _ModuleWrapper:
    """
    Transparent stand-in for a module while a trace is active.

    During the trace's own forward pass it offers the module's first input to
    the trace body (hook point "input"), calls the original module, applies a
    registered intervention, offers the output to the trace body (hook point
    "output"), records it and returns a fresh handle to it. Calls from any
    other code (e.g. the trace body calling the model) pass straight through.
    All other attribute access is delegated to the original module.
    """

    def __init__(self, wrapped_layer, layer_name, trace):
        object.__setattr__(self, "_wrapped_layer", wrapped_layer)
        object.__setattr__(self, "_layer_name", layer_name)
        object.__setattr__(self, "_trace", trace)

    def __call__(self, *args, **kwargs):
        trace = self._trace
        if not trace._interleaver.in_forward():
            return self._wrapped_layer(*args, **kwargs)
        args = trace._at_input(self._layer_name, args)
        skipped = trace._skipped_output(self._layer_name)
        if skipped is not _MISSING:
            return self._record(skipped)
        result = self._wrapped_layer(*args, **kwargs)
        return self._record(result)

    def _record(self, result):
        trace = self._trace
        ctx = trace.context
        if ctx.should_intervene(self._layer_name):
            result = ctx.apply_intervention(self._layer_name, result)
        result = trace._interleaver.at_point((self._layer_name, "output"), result)
        trace._store(self._layer_name, result)
        return _fresh_handle(result)

    def __getattr__(self, name):
        return getattr(self._wrapped_layer, name)

    def __setattr__(self, name, value):
        if name in ("_wrapped_layer", "_layer_name", "_trace"):
            object.__setattr__(self, name, value)
        else:
            setattr(self._wrapped_layer, name, value)

    def __getitem__(self, key):
        return self._wrapped_layer[key]

    def __setitem__(self, key, value):
        self._wrapped_layer[key] = value


class _AliasWrapper:
    """
    A second place holding a wrapped module (e.g. ``self.b = self.a``).

    Calls go through the primary wrapper, so interventions and recording
    apply to every call, under the primary name. Reading or writing values
    through this name raises (see ``ModuleProxy``): use the primary name.
    """

    def __init__(self, primary: _ModuleWrapper, alias_name: str):
        object.__setattr__(self, "_alias_target", primary)
        object.__setattr__(self, "_alias_name", alias_name)

    def __call__(self, *args, **kwargs):
        return self._alias_target(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._alias_target, name)

    def __setattr__(self, name, value):
        setattr(self._alias_target, name, value)

    def __getitem__(self, key):
        return self._alias_target[key]

    def __setitem__(self, key, value):
        self._alias_target[key] = value


class _AttentionWrapper(_ModuleWrapper):
    """
    Wrapper for attention modules that also records attention weights.

    Weights are stored at ``{layer_name}.attention_weights`` with shape
    (batch, num_heads, seq_len, seq_len), and a lazy consistency check at
    ``ctx.attention_weight_errors[layer_name]``. Weights are not reported for
    cached (incremental) calls, where they would cover only the new tokens.

    The weights are also a hook point ("attention_weights"): a trace body can
    read them, and replace them, in which case the module's output becomes
    ``o_proj(new_weights @ values)``. Replacing is only allowed where the
    reconstruction reproduces the module's output.
    """

    def __call__(self, *args, **kwargs):
        trace = self._trace
        if not trace._interleaver.in_forward():
            return self._wrapped_layer(*args, **kwargs)
        name = self._layer_name
        args = trace._at_input(name, args)
        skipped = trace._skipped_output(name)
        if skipped is not _MISSING:
            trace._drop_projections(name)
            return self._record(skipped)
        result = self._wrapped_layer(*args, **kwargs)
        point = (name, "attention_weights")
        wanted = trace._interleaver.is_pending(point)
        if trace.cache or wanted:
            try:
                result = self._attention_point(trace, point, result, args, kwargs)
            except MissedPointError:
                raise
            except Exception as e:
                if wanted:
                    raise
                warnings.warn(f"Could not compute attention weights for {name}: {e}")
        trace._drop_projections(name)
        return self._record(result)

    def _attention_point(self, trace, point, result, args, kwargs):
        name, ctx, attn = self._layer_name, trace.context, self._wrapped_layer
        reconstructed = _attention_weights(attn, name, trace._lookup, args, kwargs)
        if reconstructed is None:
            if trace._interleaver.is_pending(point):
                raise MissedPointError(
                    f"Attention weights of '{name}' cannot be reconstructed for this call "
                    "(KV cache, attention sinks or fused projections)."
                )
            return result
        weights, _ = reconstructed
        error = _attention_reconstruction_error(attn, name, trace._lookup, weights, result)
        if trace.cache:
            ctx.activations[f"{name}.attention_weights"] = weights
            if error is not None:
                ctx.attention_weight_errors[name] = error

        handed = trace._interleaver.at_point(point, weights)
        if handed is weights:
            return result
        if isinstance(handed, TracedArray) and mx.array_equal(handed, weights).item():
            return result  # read, not modified
        if error is None or error.item() > _MAX_RECONSTRUCTION_ERROR:
            raise RuntimeError(
                f"Cannot replace the attention weights of '{name}': the reconstructed weights "
                f"do not reproduce the module's output (relative error {error}), so the "
                "replacement would not have the intended effect."
            )
        recombined = _recombine_attention(attn, name, trace._lookup, handed)
        if trace.cache:
            ctx.activations[f"{name}.attention_weights"] = mx.array(handed)
        return recombined.astype(result.dtype)


class Trace:
    """
    Context manager for tracing model execution.

    Usage:
        with model.trace(input_data) as trace:
            # Read values while the forward pass runs (nnsight semantics)
            attn = model.layers[3].self_attn.output.save()
            # Write values: the rest of the forward pass uses them
            model.layers[5].output = model.layers[5].output * 0.5

        # After context, saved values and activations are available
        result = trace.output
        saved = trace.saved_values
        activations = trace.activations

    The forward pass runs interleaved with the ``with`` block (see
    :mod:`mlxterp.core.interleave`): reads and writes inside the block must
    follow the order in which the model computes the values. Values of
    modules the forward pass has already passed can still be read when
    ``cache=True``. Accessing ``trace.activations`` or ``trace.output`` inside
    the block runs the forward pass to the end.

    Interventions can also be passed up front via ``interventions=``.

    Batches of token sequences with different lengths are right-padded;
    ``trace.sequence_lengths`` and ``trace.token_mask`` identify the real
    (non-padding) positions.
    """

    def __init__(
        self,
        model_forward: Callable,
        inputs: Any,
        tokenizer: Optional[Any] = None,
        interventions: Optional[Dict[str, Callable]] = None,
        interpretable_model: Optional[Any] = None,
        cache: bool = True,
    ):
        """
        Initialize a trace.

        Args:
            model_forward: The forward function to call
            inputs: Input to the model (tokens, text, or arrays)
            tokenizer: Optional tokenizer for text inputs
            interventions: Dict mapping module names to intervention functions
            interpretable_model: The InterpretableModel instance (for layer patching)
            cache: Record every module output in ``trace.activations``
                (default). With ``cache=False`` only values the trace body
                accesses are kept, which needs much less memory.
        """
        self.model_forward = model_forward
        self.inputs = inputs
        self.tokenizer = tokenizer
        self.interventions = interventions or {}
        self.interpretable_model = interpretable_model
        self.cache = cache

        self.context: Optional[TraceContext] = None
        self.saved_values: Dict[str, mx.array] = {}
        self.sequence_lengths: Optional[List[int]] = None
        self._output: Optional[mx.array] = None
        self._activations: Dict[str, mx.array] = {}
        self._attention_weight_errors: Dict[str, mx.array] = {}
        self._seq_len: Optional[int] = None
        self._processed_inputs: Any = None
        self._completed = False
        self._interleaver = Interleaver(self._run_forward)
        self._skips: Dict[str, Any] = {}  # module name -> value returned instead of running it
        self._projection_names: set = set()  # q/k/v projections of attention modules
        self._transient: Dict[str, Any] = {}  # projections kept with cache=False until used
        self._shadowed: List[tuple] = []  # (parent, attr, previous instance attribute)
        self._module_map: Dict[str, Any] = {}  # name -> wrapper (for lookups)
        self.forward_seed: Optional[int] = None  # seed of the forward pass's random state
        self._resume_seed: Optional[int] = None
        self._owner_thread: Optional[int] = None

    def __enter__(self) -> "Trace":
        """
        Enter the trace context.

        Sets up the trace context and installs the module wrappers. The
        forward pass runs when the body first needs a value, or on exit.
        """
        if self.context is not None:
            raise RuntimeError(
                "This trace has already been used; open a new one with model.trace(...)."
            )
        self._check_no_trace_in_other_thread()
        # MLX's random state is per thread and the forward pass may run in a
        # worker thread: it runs under its own seed drawn from the caller's
        # random state, and the caller's state is reseeded on exit. results are
        # thus reproducible from mx.random.seed and do not depend on whether
        # the body reads values
        self.forward_seed, self._resume_seed = (
            int(v) for v in mx.random.randint(0, 2**31 - 1, (2,)).tolist()
        )
        self._interleaver.forward_seed = self.forward_seed
        logger.debug("trace forward_seed=%d", self.forward_seed)
        # arrays the interventions hold are computed now, in the caller's
        # thread (the forward thread cannot compute lazy arrays built here)
        captured: list = []
        _captured_arrays(list(self.interventions.values()), captured, set())
        if captured:
            mx.eval(*captured)
        self.context = TraceContext(self)
        for key, fn in self.interventions.items():
            if isinstance(key, tuple):
                # a hook point: (module name, "output" | "input")
                name, io = key
                if io == "output":
                    self.context.interventions[name] = fn
                elif io == "input":
                    self.context.input_interventions[name] = fn
                else:
                    raise ValueError(f"Intervention point {key!r}: expected 'input' or 'output'.")
            else:
                self.context.interventions[key] = fn

        TraceContext.push(self.context)

        try:
            if self.interpretable_model is not None:
                self._patch_model_layers()
            self._processed_inputs = self._process_inputs(self.inputs)
        except Exception:
            self._restore_model_layers()
            TraceContext.pop()
            raise

        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """
        Exit the trace context.

        Runs the forward pass to the end (or stops it if the body raised),
        copies saved values and activations from the context, restores the
        original modules and pops the context.
        """
        try:
            if exc_type is None:
                try:
                    self._complete()
                except BaseException:
                    # also for an interrupt while waiting for the forward pass
                    # (Ctrl-C): stop the forward thread and leave the stream
                    self._interleaver.abort()
                    raise
            else:
                self._interleaver.abort()
        finally:
            if self.context:
                self.saved_values = self.context.saved_values.copy()
                self._activations = self.context.activations.copy()
            self._restore_model_layers()
            TraceContext.pop()
            mx.random.seed(self._resume_seed)

        # Don't suppress exceptions
        return False

    # ------------------------------------------------------------------
    # forward pass and hook points
    # ------------------------------------------------------------------

    def _check_no_trace_in_other_thread(self) -> None:
        for ctx in TraceContext._stack:
            trace = ctx.trace
            if trace is None or getattr(trace, "_owner_thread", None) in (
                None,
                threading.get_ident(),
            ):
                continue
            if trace._interleaver.in_forward():
                continue  # opened from inside that trace's own forward pass
            raise RuntimeError(
                "Another thread has a trace open. mlxterp traces share one MLX stream "
                "and must not run concurrently; trace from one thread at a time."
            )
        self._owner_thread = threading.get_ident()

    def _run_forward(self) -> Any:
        """Run the model; called once, by the interleaver."""
        return self.model_forward(self._processed_inputs)

    def _complete(self) -> None:
        """Run the forward pass to the end (once) and publish its results."""
        if self._completed:
            return
        output = self._interleaver.finish()
        self._completed = True
        self._output = output
        self._check_interventions_applied()
        self.context.activations["__model_output__"] = output
        self._activations = self.context.activations.copy()
        self._attention_weight_errors = self.context.attention_weight_errors.copy()

    def _at_input(self, name: str, args: tuple) -> tuple:
        """Apply an input intervention and offer a module's first positional input to the trace body."""
        if not args or not isinstance(args[0], mx.array):
            return args
        first = self.context.apply_input_intervention(name, args[0])
        first = self._interleaver.at_point((name, "input"), first)
        if first is args[0]:
            return args
        # the module must not receive an object the body or an intervention holds:
        # model code may edit its input in place
        return (_fresh_handle(first),) + tuple(args[1:])

    def _store(self, name: str, value: Any) -> None:
        """
        Record a module output.

        With cache=False only the q/k/v projections of attention modules are
        kept, and only until their attention module has used them.
        """
        # values handed to the trace body get their own handle, so later
        # in-place edits in the body do not change the record
        value = _record_handle(value)
        if self.cache:
            # a module called more than once per forward pass (e.g. RoPE for
            # queries, then keys) is recorded at its first call, the call that
            # in-trace reads and writes refer to
            self.context.activations.setdefault(name, value)
        elif name in self._projection_names:
            self._transient[name] = value

    def _lookup(self, name: str) -> Any:
        """A value recorded in this forward pass (cached or transient)."""
        value = self.context.activations.get(name)
        return self._transient.get(name) if value is None else value

    def _drop_projections(self, attention_name: str) -> None:
        for proj in ("q_proj", "k_proj", "v_proj"):
            self._transient.pop(f"{attention_name}.{proj}", None)

    def _skipped_output(self, name: str) -> Any:
        """The value a skipped module returns instead of running, or _MISSING."""
        value = self._skips.get(name, _MISSING)
        return _fresh_handle(value) if value is not _MISSING else value

    def skip_point(self, name: str, value: Any) -> None:
        """
        Skip a module: it returns ``value`` instead of running (nnsight ``.skip``).

        The module must not have started yet; while the forward pass waits at
        the module's input, it can still be skipped.
        """
        if not self._interleaver.not_started(name):
            raise MissedPointError(
                f"Cannot skip '{name}': the forward pass has already run it. "
                "Skip modules before reading values computed after them."
            )
        if isinstance(value, mx.array):
            mx.eval(value)
        self._skips[name] = value

    def get_point(self, name: str, io: str) -> Any:
        """Value of a module's input or output, waiting for the forward pass if needed."""
        record_key = {"output": name, "attention_weights": f"{name}.attention_weights"}.get(io)
        recorded = lambda: self.context.activations.get(record_key) if record_key else None
        value = self._interleaver.get((name, io), recorded)
        if self._interleaver.finished:
            self._complete()
        return value

    def set_point(self, name: str, io: str, value: Any) -> None:
        """Replace a module's input or output for the rest of the forward pass."""
        self._interleaver.set((name, io), value)

    def get_model_output(self) -> Any:
        """The model output; runs the forward pass to the end."""
        self._complete()
        return TracedArray.wrap(self._output, "__model_output__")

    @property
    def output(self) -> Optional[mx.array]:
        """Model output. Inside the ``with`` block, runs the forward pass to the end."""
        if self._is_running():
            self._complete()
        return self._output

    @property
    def activations(self) -> Dict[str, mx.array]:
        """Recorded module outputs. Inside the ``with`` block, runs the forward pass to the end."""
        if self._is_running():
            self._complete()
        return self._activations

    @activations.setter
    def activations(self, value: Dict[str, mx.array]) -> None:
        self._activations = value

    @property
    def attention_weight_errors(self) -> Dict[str, mx.array]:
        if self._is_running():
            self._complete()
        return self._attention_weight_errors

    def _is_running(self) -> bool:
        """True inside the ``with`` block before the forward pass has finished."""
        return (
            self.context is not None
            and not self._completed
            and any(ctx is self.context for ctx in TraceContext._stack)
        )

    @property
    def token_mask(self) -> Optional[mx.array]:
        """Boolean (batch, seq_len) mask of real tokens, or None for non-token inputs."""
        if self.sequence_lengths is None:
            return None
        lengths = mx.array(self.sequence_lengths)
        return mx.arange(self._seq_len)[None, :] < lengths[:, None]

    def _check_interventions_applied(self):
        """
        Make sure no intervention was silently ignored.

        Raises if a key matches no wrapped module (typically a typo such as
        ``layers.3.attn`` for a model whose attention is ``self_attn``); warns if
        the module exists but was never called during the forward pass.
        """

        def applied_id(key):
            if isinstance(key, tuple):
                return key[0] if key[1] == "output" else key
            return key

        def module_of(key):
            return key[0] if isinstance(key, tuple) else key

        applied = self.context.applied_interventions
        unapplied = [k for k in self.interventions if applied_id(k) not in applied]
        if not unapplied:
            return

        names = set()
        for name in self._module_map:
            names.update(TraceContext.candidate_names(name))

        unknown = [k for k in unapplied if module_of(k) not in names]
        if unknown:
            hints = []
            for key in unknown:
                close = difflib.get_close_matches(module_of(key), sorted(names), n=3)
                hints.append(f"'{key}'" + (f" (did you mean {', '.join(close)}?)" if close else ""))
            raise ValueError(
                "Intervention key(s) " + "; ".join(hints) + " do not match any module of the "
                "model, so they would have had no effect. Use the names listed in "
                "trace.activations, e.g. 'layers.3.self_attn'."
            )
        for key in unapplied:
            warnings.warn(
                f"Intervention on '{key}' was never applied: the module exists but was not "
                "called during the forward pass."
            )

    def _patch_model_layers(self):
        """
        Install tracing wrappers on every submodule of the model.

        Wrappers are set as instance attributes, which take precedence over the
        modules stored in the parent's parameter dict during attribute lookup.
        The dicts themselves are never modified, so parameters stay visible and
        the model is restored exactly by deleting the instance attributes.
        Modules held in lists (e.g. ``layers``) are covered by shadowing the
        list attribute with a copy that contains the wrappers.
        """
        if self.interpretable_model is None:
            return

        model = self.interpretable_model.model
        discovered = self._discover_modules(model, "model")

        list_members: Dict[tuple, list] = {}
        for name, (parent, attr, index, module) in discovered.items():
            if _is_attention_module(module):
                self._projection_names.update(f"{name}.{p}" for p in ("q_proj", "k_proj", "v_proj"))
            if index is None:
                # properties take precedence over instance attributes; their
                # child modules are still wrapped individually.
                if isinstance(getattr(type(parent), attr, None), property):
                    continue
                wrapper = self._create_layer_wrapper(module, name)
                self._shadow(parent, attr, wrapper)
            else:
                wrapper = self._create_layer_wrapper(module, name)
                key = (id(parent), attr)
                if key not in list_members:
                    list_members[key] = [parent, attr, list(parent[attr])]
                list_members[key][2][index] = wrapper
            self._module_map[name] = wrapper
            if callable(getattr(type(module), "as_linear", None)):
                # tied embeddings: the output projection is embed.as_linear(h)
                head = _ModuleWrapper(module.as_linear, name + TIED_HEAD_SUFFIX, self)
                object.__setattr__(wrapper, "as_linear", head)
                self._module_map[name + TIED_HEAD_SUFFIX] = head

        # the same module object held under further names: calls through
        # them go through the primary wrapper too
        for alias, (parent, attr, index, first) in discover_aliases(model, discovered).items():
            primary = self._module_map.get(first)
            if primary is None:
                continue
            wrapper = _AliasWrapper(primary, alias)
            if index is None:
                if isinstance(getattr(type(parent), attr, None), property):
                    continue
                self._shadow(parent, attr, wrapper)
            else:
                key = (id(parent), attr)
                if key not in list_members:
                    list_members[key] = [parent, attr, list(parent[attr])]
                list_members[key][2][index] = wrapper

        for parent, attr, items in list_members.values():
            self._shadow(parent, attr, type(parent[attr])(items))

    def _shadow(self, parent, attr, value):
        previous = vars(parent).get(attr, _MISSING)
        object.__setattr__(parent, attr, value)
        self._shadowed.append((parent, attr, previous))

    def _discover_modules(self, module, prefix: str) -> Dict:
        """See :func:`discover_modules`."""
        return discover_modules(module, prefix)

    def _create_layer_wrapper(self, layer, name):
        """Create the tracing wrapper for one module (attention-aware if possible)."""
        if _is_attention_module(layer):
            return _AttentionWrapper(layer, name, self)
        return _ModuleWrapper(layer, name, self)

    def _restore_model_layers(self):
        """Remove all tracing wrappers, restoring the model exactly."""
        for parent, attr, previous in reversed(self._shadowed):
            try:
                if previous is _MISSING:
                    object.__delattr__(parent, attr)
                else:
                    object.__setattr__(parent, attr, previous)
            except AttributeError:
                pass
        self._shadowed = []
        self._module_map = {}

    def _pad(self, token_lists: List[List[int]]) -> mx.array:
        """Right-pad token sequences and record their lengths."""
        pad_id = None
        if self.tokenizer is not None:
            pad_id = getattr(self.tokenizer, "pad_token_id", None)
            if pad_id is None:
                pad_id = getattr(self.tokenizer, "eos_token_id", None)
        pad_id = 0 if pad_id is None else pad_id

        self.sequence_lengths = [len(t) for t in token_lists]
        self._seq_len = max(self.sequence_lengths)
        return mx.array([list(t) + [pad_id] * (self._seq_len - len(t)) for t in token_lists])

    def _process_inputs(self, inputs: Any) -> mx.array:
        """
        Process inputs into the format expected by the model.

        Handles:
        - String inputs (tokenize if tokenizer available)
        - Lists of strings / token lists (batch; right-padded if lengths differ)
        - mx.array inputs (pass through)

        For token inputs, ``self.sequence_lengths`` records the number of real
        tokens per sequence. Under causal attention, right padding leaves the
        activations at real positions unchanged.
        """
        if isinstance(inputs, str):
            if self.tokenizer is None:
                raise ValueError(
                    "String input provided but no tokenizer available. "
                    "Pass tokenizer to InterpretableModel or use token arrays."
                )
            return self._pad([self.tokenizer.encode(inputs)])

        elif (
            isinstance(inputs, (list, tuple)) and inputs and all(isinstance(x, str) for x in inputs)
        ):
            if self.tokenizer is None:
                raise ValueError("String inputs require a tokenizer")
            return self._pad([self.tokenizer.encode(text) for text in inputs])

        elif isinstance(inputs, mx.array):
            if inputs.ndim == 1:
                inputs = inputs.reshape(1, -1)
            if mx.issubdtype(inputs.dtype, mx.integer):
                self._seq_len = inputs.shape[1]
                self.sequence_lengths = [inputs.shape[1]] * inputs.shape[0]
            return inputs

        elif isinstance(inputs, (list, tuple)):
            if inputs and all(isinstance(x, int) for x in inputs):
                # single sequence of token IDs
                return self._pad([list(inputs)])
            # batch of token sequences
            return self._pad(
                [seq.tolist() if isinstance(seq, mx.array) else list(seq) for seq in inputs]
            )

        else:
            raise ValueError(f"Unsupported input type: {type(inputs)}")

    def get(self, name: str) -> Optional[mx.array]:
        """
        Get a saved value by name.

        Args:
            name: The name of the saved value (e.g., "layers.3.attn.output")

        Returns:
            The saved array, or None if not found
        """
        return self.saved_values.get(name)

    def get_activation(self, name: str) -> Optional[mx.array]:
        """
        Get an activation by module name.

        Args:
            name: The module name (e.g., "layers.3.attn")

        Returns:
            The activation, or None if not found
        """
        return self.activations.get(name)

    def __repr__(self):
        n_saved = len(self.saved_values)
        n_activations = len(self.activations)
        return f"Trace(saved_values={n_saved}, activations={n_activations})"
