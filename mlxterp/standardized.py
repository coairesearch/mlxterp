"""
nnterp-compatible standardized names for any MLX language model.

nnterp's ``StandardizedTransformer`` gives every architecture the same
vocabulary (``layers_output[i]``, ``attentions_output[i]``, ``mlps_input[i]``,
``token_embeddings``, ``logits``, ...). This module provides the same
vocabulary on :class:`~mlxterp.InterpretableModel`, with the same semantics
inside ``with model.trace(...)``: reading returns the value while the forward
pass runs, assigning replaces it for the rest of the forward pass::

    with model.trace("The Eiffel Tower is in the city of"):
        h = model.layers_output[5].save()
        model.layers_output[6] = model.layers_output[6] * 0.5
        model.steer(layers=[8], steering_vector=v, factor=2.0)
        probs = model.next_token_probs.save()

Names are resolved generically, from the module tree of the loaded model
(no per-architecture classes): the blocks are ``model.layers``, the attention
and MLP modules of each block are found under the names in
``ATTENTION_NAMES`` / ``MLP_NAMES``, and the embedding, final norm and output
projection come from the module resolver. :class:`RenameConfig` overrides
any of them, as in nnterp.

Differences from nnterp, all forced by MLX / mlx-lm:

- Batches are right-padded (mlx-lm models take no padding mask, so left
  padding would let real tokens attend to padding). ``[:, -1]`` is therefore
  the last *position*, not the last real token, for shorter prompts in a
  mixed-length batch; ``next_token_probs`` and ``steer(token_positions=-1)``
  use the last real token of each prompt (with a ``RightPaddingWarning``).
- Models with tied embeddings have no output projection module in mlx-lm
  (they call ``embed_tokens.as_linear``); ``lm_head`` is then that call.
- ``attention_probabilities`` are reconstructed from the recorded queries and
  keys (mlx-lm uses fused attention kernels) and are available only where the
  reconstruction reproduces the module output.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Union

import mlx.core as mx
import mlx.nn as nn

from .core.interleave import WriteDtypeWarning, warn_user
from .core.module_resolver import ATTENTION_NAMES, MLP_NAMES
from .core.proxy import ModuleProxy, OutputProxy, TraceContext, TracedArray
from .core.trace import TIED_HEAD_SUFFIX, _is_attention_module, _num_heads, discover_modules


class RenamingError(Exception):
    """A standardized name could not be mapped to a module of the model."""


@dataclass
class RenameConfig:
    """
    Overrides for the standardized names (fields as in nnterp's RenameConfig).

    Attributes:
        attn_name: Name(s) of the attention module inside each block.
        mlp_name: Name(s) of the MLP module inside each block.
        ln_final_name: Dotted path of the final norm (relative to the model).
        lm_head_name: Dotted path of the output projection.
        layers_name: Attribute holding the list of blocks.
        ignore_mlp / ignore_attn: The model has no such module per block.
        attn_head_config_key / hidden_size_config_key / vocab_size_config_key:
            Config key(s) to read, or the value itself as an int.
    """

    attn_name: Union[str, List[str], None] = None
    mlp_name: Union[str, List[str], None] = None
    ln_final_name: Optional[str] = None
    lm_head_name: Optional[str] = None
    layers_name: Optional[str] = None
    ignore_mlp: Optional[bool] = None
    ignore_attn: Optional[bool] = None
    attn_head_config_key: Union[str, List[str], int, None] = None
    hidden_size_config_key: Union[str, List[str], int, None] = None
    vocab_size_config_key: Union[str, List[str], int, None] = None


@dataclass
class StandardNames:
    """Full trace names (keys of ``trace.activations``) of the standard modules."""

    layers: List[str]
    attentions: List[Optional[str]]
    mlps: List[Optional[str]]
    embed_tokens: Optional[str]
    ln_final: Optional[str]
    lm_head: Optional[str]  # None for tied embeddings
    modules: Dict[str, nn.Module]  # full name -> original module


def _as_list(value: Union[str, List[str], None]) -> List[str]:
    if value is None:
        return []
    return [value] if isinstance(value, str) else list(value)


def _child_name(block: nn.Module, candidates: Sequence[str]) -> Optional[str]:
    """First candidate that is a direct child module of ``block``."""
    for name in candidates:
        if isinstance(block.get(name), nn.Module):
            return name
    return None


def resolve_standard_names(model: Any, rename: Optional[RenameConfig] = None) -> StandardNames:
    """
    Map the standardized names onto the modules of ``model`` (an InterpretableModel).

    Modules are matched by identity against the same module discovery the
    trace uses, so every name is a valid key of ``trace.activations``.
    """
    rename = rename or RenameConfig()
    discovered = discover_modules(model.model, "model")
    names_by_id = {id(module): name for name, (_, _, _, module) in discovered.items()}

    def name_of(module) -> Optional[str]:
        module = getattr(module, "_wrapped_layer", module)
        return names_by_id.get(id(module)) if module is not None else None

    layers, attentions, mlps = [], [], []
    attn_candidates = _as_list(rename.attn_name) + list(ATTENTION_NAMES)
    mlp_candidates = _as_list(rename.mlp_name) + list(MLP_NAMES)
    for i, block in enumerate(model.layers._layers):
        block_name = name_of(block)
        if block_name is None:
            raise RenamingError(f"Block {i} of the model is not part of its module tree.")
        layers.append(block_name)
        attn = None if rename.ignore_attn else _child_name(block, attn_candidates)
        mlp = None if rename.ignore_mlp else _child_name(block, mlp_candidates)
        attentions.append(f"{block_name}.{attn}" if attn else None)
        mlps.append(f"{block_name}.{mlp}" if mlp else None)

    resolver = model._module_resolver
    head, _, tied = resolver.get_output_projection()
    return StandardNames(
        layers=layers,
        attentions=attentions,
        mlps=mlps,
        embed_tokens=name_of(resolver.get_embedding_layer()),
        ln_final=name_of(resolver.get_final_norm()),
        lm_head=None if tied else name_of(head),
        modules={name: module for name, (_, _, _, module) in discovered.items()},
    )


def _config_value(
    model: Any, keys: List[str], override: Union[str, List[str], int, None]
) -> Optional[int]:
    if isinstance(override, int):
        return override
    keys = _as_list(override) + keys
    holders = []
    for holder in (getattr(model.model, "args", None), getattr(model.model, "config", None)):
        if holder is None:
            continue
        # multimodal configs keep the language model's values in text_config
        text = (
            holder.get("text_config")
            if isinstance(holder, dict)
            else getattr(holder, "text_config", None)
        )
        holders += [text, holder] if text is not None else [holder]
    for holder in holders:
        for key in keys:
            value = holder.get(key) if isinstance(holder, dict) else getattr(holder, key, None)
            if isinstance(value, int):
                return value
    return None


def _embedding_shape(embed: Any) -> tuple:
    """(rows, width) of an embedding; quantized embeddings store them as attributes."""
    if embed is None:
        return None, None
    if hasattr(embed, "num_embeddings") and hasattr(embed, "dims"):
        return embed.num_embeddings, embed.dims
    weight = getattr(embed, "weight", None)
    return tuple(weight.shape) if weight is not None and weight.ndim == 2 else (None, None)


# component names used by analysis methods -> (standard module, io)
COMPONENTS = {
    "resid_pre": ("layers", "input"),
    "resid_post": ("layers", "output"),
    "attn": ("attentions", "output"),
    "self_attn": ("attentions", "output"),
    "attn_in": ("attentions", "input"),
    "mlp": ("mlps", "output"),
    "mlp_in": ("mlps", "input"),
    "attn_z": ("attentions", "z"),  # input of the attention output projection (per-head values)
}
# nnterp accessor names -> component names (for model.run)
ACCESSOR_COMPONENTS = {
    "layers_input": "resid_pre",
    "layers_output": "resid_post",
    "attentions_input": "attn_in",
    "attentions_output": "attn",
    "mlps_input": "mlp_in",
    "mlps_output": "mlp",
}
O_PROJ_NAMES = ("o_proj", "c_proj", "out_proj", "dense", "wo")


def component_point(model: Any, component: str, layer: Optional[int] = None) -> tuple:
    """
    The hook point ``(full module name, "input" | "output")`` of a component.

    ``component`` is one of :data:`COMPONENTS` (``resid_pre`` is the input of
    block ``layer``, ``resid_post`` its output, ``attn`` / ``mlp`` the
    sublayer outputs, ``attn_z`` the per-head values entering the attention
    output projection), ``"embed"`` / ``"logits"``, or a module path inside
    the block such as ``"mlp.gate_proj"`` (output). Raises ValueError if the
    component does not exist in this model.
    """
    names = model._standard_names
    if component == "embed":
        if names.embed_tokens is None:
            raise ValueError("This model has no resolvable token embedding.")
        return names.embed_tokens, "output"
    if layer is None:
        raise ValueError(f"Component {component!r} needs a layer index.")
    i = model._layer_index(layer)
    if component in COMPONENTS:
        kind, io = COMPONENTS[component]
        module = getattr(names, kind)[i]
        if module is None:
            raise ValueError(
                f"Component {component!r} does not exist in layer {i} of this model; "
                "pass its module name in a RenameConfig."
            )
        if io != "z":
            return module, io
        for proj in O_PROJ_NAMES:
            if f"{module}.{proj}" in names.modules:
                return f"{module}.{proj}", "input"
        raise ValueError(f"No attention output projection found in '{module}' for 'attn_z'.")
    # module path relative to the block, standard aliases allowed ("self_attn.q_proj")
    head, _, rest = component.partition(".")
    if head == "self_attn" and names.attentions[i] is not None:
        base = names.attentions[i]
    elif head == "mlp" and names.mlps[i] is not None:
        base = names.mlps[i]
    else:
        base, rest = f"{names.layers[i]}.{head}", rest
    full = f"{base}.{rest}" if rest else base
    if full not in names.modules:
        raise ValueError(
            f"Unknown component {component!r} for layer {i}: no module '{full}'. Use one of "
            f"{sorted(COMPONENTS)} or a module path inside the block."
        )
    return full, "output"


def parse_point(model: Any, name: str) -> tuple:
    """``"layers_output.5"``, ``"mlps_input.2"``, ``"token_embeddings"`` or ``"<component>.<layer>"``."""
    if name == "token_embeddings":
        return component_point(model, "embed")
    base, _, index = name.rpartition(".")
    if not index.lstrip("-").isdigit():
        raise ValueError(f"Cannot parse point {name!r}; expected e.g. 'layers_output.5'.")
    return component_point(model, ACCESSOR_COMPONENTS.get(base, base), int(index))


def _local_positions(
    token_positions: Union[int, List[int], mx.array], step_positions: mx.array
) -> Any:
    """
    Absolute positions in the whole text -> indices into the current
    generation step's tensor (None if none of them is in this step).
    A negative position counts from the step's newest token.
    """
    offset, n = int(step_positions[0].item()), step_positions.shape[0]
    single = isinstance(token_positions, int)
    wanted = (
        [token_positions]
        if single
        else (
            token_positions.tolist()
            if isinstance(token_positions, mx.array)
            else list(token_positions)
        )
    )
    local = [n + p if p < 0 else p - offset for p in wanted]
    local = [p for p in local if 0 <= p < n]
    if not local:
        return None
    return local[0] if single else local


class _TiedHead:
    """``lm_head`` of a model with tied embeddings outside a trace: calls ``embed.as_linear``."""

    def __init__(self, embed: Any):
        self._embed = embed

    def __call__(self, hidden_state: mx.array) -> mx.array:
        return self._embed.as_linear(hidden_state)


def _rows(batch_index: Any, batch: int) -> List[int]:
    if batch_index is None:
        return list(range(batch))
    if isinstance(batch_index, int):
        return [batch_index % batch]
    values = batch_index.tolist() if isinstance(batch_index, mx.array) else list(batch_index)
    return [int(b) % batch for b in values]


class LayerAccessor:
    """
    ``model.layers_output[i]`` and friends (nnterp's LayerAccessor).

    ``io=None`` returns the module proxy; ``"input"`` / ``"output"`` return the
    value inside a trace and accept assignment. Tuple outputs are reduced to
    their first element, and assignment keeps the other elements.
    """

    def __init__(self, model: Any, kind: Optional[str], io: Optional[str]):
        self.model = model
        self.kind = kind  # None (block), "attention", "mlp"
        self.io = io
        self._detected_is_tuple: Optional[bool] = None

    def get_module(self, layer: int) -> ModuleProxy:
        return self.model._layer_component(layer, self.kind)

    def __getitem__(self, layer: int) -> Any:
        module = self.get_module(layer)
        if self.io is None:
            return module
        target = module._get(self.io)
        if isinstance(target, OutputProxy):
            return target
        is_tuple = isinstance(target, tuple)
        if self._detected_is_tuple is None:
            self._detected_is_tuple = is_tuple
        elif is_tuple != self._detected_is_tuple:
            raise RenamingError(
                f"Inconsistent tuple types: layer {layer} returns "
                f"{'a tuple' if is_tuple else 'an array'}, earlier layers did not."
            )
        return target[0] if is_tuple else target

    def __setitem__(self, layer: int, value: Any) -> None:
        if self.io is None:
            name = {"attention": "attentions", "mlp": "mlps"}.get(self.kind, "layers")
            raise ValueError(
                f"Cannot set the value of a module accessor. Did you mean {name}_input/output?"
            )
        module = self.get_module(layer)
        # read the current value first (also before any read of this accessor),
        # so a tuple keeps its other elements
        current = module._get(self.io)
        if isinstance(current, tuple):
            self._detected_is_tuple = True
            value = (value, *current[1:])
        module._set(self.io, value)

    def __call__(self, layer: int) -> Any:
        return self[layer]

    @property
    def returns_tuple(self) -> Optional[bool]:
        return self._detected_is_tuple


class AttentionProbabilitiesAccessor:
    """
    ``model.attention_probabilities[i]``: softmax attention weights of layer i,
    shape (batch, num_heads, seq_len, seq_len), readable and assignable inside
    a trace. Assigning replaces the attention output by
    ``o_proj(new_probabilities @ values)``.
    """

    def __init__(self, model: Any):
        self.model = model

    def _module(self, layer: int) -> ModuleProxy:
        if not self.model.attn_probs_available:
            raise RenamingError(
                "Attention probabilities are not available for this model: its attention "
                "modules have no separate q/k/v/o projections, or the reconstruction did not "
                "reproduce the attention output."
            )
        return self.model._layer_component(layer, "attention")

    def __getitem__(self, layer: int) -> Any:
        return self._module(layer)._get("attention_weights")

    def __setitem__(self, layer: int, value: Any) -> None:
        self._module(layer)._set("attention_weights", value)


class StandardizedMixin:
    """
    nnterp's StandardizedTransformer interface on InterpretableModel.

    Assumes ``self.model``, ``self.layers``, ``self._module_resolver`` and the
    trace machinery of InterpretableModel.
    """

    def _init_standardized(self, rename_config: Optional[RenameConfig] = None) -> None:
        self.rename_config = rename_config or RenameConfig()
        self._standard_names = resolve_standard_names(self, self.rename_config)
        self._attn_probs_available = self._attention_reconstructable()

        self.layers_input = LayerAccessor(self, None, "input")
        self.layers_output = LayerAccessor(self, None, "output")
        self.attentions = LayerAccessor(self, "attention", None)
        self.attentions_input = LayerAccessor(self, "attention", "input")
        self.attentions_output = LayerAccessor(self, "attention", "output")
        self.mlps = LayerAccessor(self, "mlp", None)
        self.mlps_input = LayerAccessor(self, "mlp", "input")
        self.mlps_output = LayerAccessor(self, "mlp", "output")
        self.attention_probabilities = AttentionProbabilitiesAccessor(self)

    # ------------------------------------------------------------------
    # module access
    # ------------------------------------------------------------------

    def _active_trace(self):
        """The trace of this model that is currently open, or None."""
        ctx = TraceContext.current()
        trace = ctx.trace if ctx is not None else None
        if trace is not None and trace.interpretable_model is self:
            return trace
        return None

    def _module_by_name(self, full_name: str):
        """The module behind a full trace name (the tracing wrapper while a trace is open)."""
        trace = self._active_trace()
        if trace is not None and full_name in trace._module_map:
            return trace._module_map[full_name]
        return self._standard_names.modules[full_name]

    def _proxy(self, full_name: Optional[str], display_name: str, what: str) -> ModuleProxy:
        if full_name is None:
            raise RenamingError(
                f"Could not find the {what} module of this model. Pass its name in a "
                "RenameConfig (InterpretableModel(..., rename_config=RenameConfig(...)))."
            )
        return ModuleProxy(self._module_by_name(full_name), display_name)

    def _layer_index(self, layer: int) -> int:
        n = len(self._standard_names.layers)
        if not -n <= layer < n:
            raise IndexError(f"Layer {layer} out of range for a model with {n} layers")
        return layer % n

    def _layer_component(self, layer: int, kind: Optional[str]) -> ModuleProxy:
        i = self._layer_index(layer)
        names = self._standard_names
        if kind is None:
            return self._proxy(names.layers[i], f"layers.{i}", "block")
        if kind == "attention":
            return self._proxy(
                names.attentions[i], f"layers.{i}.self_attn", f"attention (layer {i})"
            )
        return self._proxy(names.mlps[i], f"layers.{i}.mlp", f"MLP (layer {i})")

    @property
    def embed_tokens(self) -> ModuleProxy:
        return self._proxy(self._standard_names.embed_tokens, "embed_tokens", "token embedding")

    @property
    def ln_final(self) -> ModuleProxy:
        return self._proxy(self._standard_names.ln_final, "ln_final", "final norm")

    @property
    def lm_head(self) -> ModuleProxy:
        """
        Output projection. For tied embeddings (no separate module in mlx-lm)
        this is the call ``embed_tokens.as_linear(h)``: ``lm_head.output`` is
        then the logits it returns and ``lm_head.input`` the hidden state.
        """
        names = self._standard_names
        if names.lm_head is not None or names.embed_tokens is None:
            return self._proxy(names.lm_head, "lm_head", "output projection")
        full = names.embed_tokens + TIED_HEAD_SUFFIX
        trace = self._active_trace()
        if trace is not None and full in trace._module_map:
            return ModuleProxy(trace._module_map[full], "lm_head")
        embed = self._module_by_name(names.embed_tokens)
        return ModuleProxy(_TiedHead(getattr(embed, "_wrapped_layer", embed)), "lm_head")

    # ------------------------------------------------------------------
    # values inside a trace
    # ------------------------------------------------------------------

    @property
    def token_embeddings(self) -> Any:
        """Output of the token embedding (assignable inside a trace)."""
        return self.embed_tokens.output

    @token_embeddings.setter
    def token_embeddings(self, value: Any) -> None:
        self.embed_tokens.output = value

    @property
    def logits(self) -> Any:
        """Model output logits (runs the forward pass to the end)."""
        return self.output

    @property
    def next_token_probs(self) -> Any:
        """
        Next-token probabilities at the last real token of each prompt.

        Shape (batch, vocab). Right padding is taken into account.
        """
        trace = self._active_trace()
        if trace is None:
            raise RuntimeError("next_token_probs is only available inside `with model.trace(...)`.")
        logits = self.logits
        lengths = trace.sequence_lengths
        if lengths is None:
            last = logits[:, -1, :]
        else:
            last = logits[mx.arange(logits.shape[0]), mx.array(lengths) - 1]
        probs = mx.softmax(last.astype(mx.float32), axis=-1, precise=True)
        return TracedArray.wrap(probs, "next_token_probs")

    @property
    def input_ids(self) -> Any:
        trace = self._active_trace()
        return None if trace is None else trace._processed_inputs

    @property
    def input_size(self) -> Any:
        ids = self.input_ids
        return None if ids is None else tuple(ids.shape)

    @property
    def attention_mask(self) -> Any:
        """1 for real tokens, 0 for right padding."""
        trace = self._active_trace()
        mask = None if trace is None else trace.token_mask
        return None if mask is None else mask.astype(mx.int32)

    # ------------------------------------------------------------------
    # configuration
    # ------------------------------------------------------------------

    @property
    def num_layers(self) -> int:
        return len(self._standard_names.layers)

    @property
    def num_heads(self) -> Optional[int]:
        value = _config_value(
            self,
            ["n_heads", "num_attention_heads", "n_head", "num_heads"],
            self.rename_config.attn_head_config_key,
        )
        if value is None and self._standard_names.attentions and self._standard_names.attentions[0]:
            value = _num_heads(self._module_by_name(self._standard_names.attentions[0]))
        return value

    @property
    def hidden_size(self) -> Optional[int]:
        value = _config_value(
            self, ["hidden_size", "d_model", "n_embd"], self.rename_config.hidden_size_config_key
        )
        if value is None:
            value = _embedding_shape(self._module_resolver.get_embedding_layer())[1]
        return value

    @property
    def vocab_size(self) -> Optional[int]:
        """
        Vocabulary size of the model (rows of the output projection).

        This is the model's size as in nnterp, which can exceed the
        tokenizer's ``vocab_size`` (HuggingFace tokenizers exclude added
        special tokens). Falls back to the tokenizer if the model has none.
        """
        value = _config_value(
            self, ["vocab_size", "n_vocab"], self.rename_config.vocab_size_config_key
        )
        if value is None:
            value = _embedding_shape(self._module_resolver.get_embedding_layer())[0]
        if value is None and getattr(self, "tokenizer", None) is not None:
            tokenizer = self.tokenizer
            value = getattr(tokenizer, "vocab_size", None) or getattr(tokenizer, "n_words", None)
            if value is None and hasattr(tokenizer, "__len__"):
                value = len(tokenizer)
        return value

    @property
    def attn_probs_available(self) -> bool:
        return self._attn_probs_available

    @property
    def add_prefix_false_tokenizer(self) -> Any:
        """The model's HuggingFace tokenizer loaded with ``add_prefix_space=False`` (as in nnterp)."""
        if getattr(self, "_add_prefix_false_tokenizer", None) is None:
            if getattr(self, "name_or_path", None) is None:
                raise ValueError(
                    "The model was not loaded by name, so its tokenizer cannot be reloaded."
                )
            from transformers import AutoTokenizer

            self._add_prefix_false_tokenizer = AutoTokenizer.from_pretrained(
                self.name_or_path, add_prefix_space=False
            )
        return self._add_prefix_false_tokenizer

    def _attention_reconstructable(self) -> bool:
        attentions = self._standard_names.attentions
        return bool(attentions) and all(
            name is not None and _is_attention_module(self._module_by_name(name))
            for name in attentions
        )

    # ------------------------------------------------------------------
    # one forward pass with named reads and writes (backend protocol)
    # ------------------------------------------------------------------

    def run(
        self,
        inputs: Any,
        read: Sequence[str] = (),
        write: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, mx.array]:
        """
        Run one forward pass, writing and reading named values.

        Names are nnterp accessor names with a layer index (``"layers_output.5"``,
        ``"mlps_input.2"``, ``"attentions_output.0"``), component names
        (``"resid_pre.3"``, ``"attn_z.1"``, ``"mlp.gate_proj.0"``),
        ``"token_embeddings"`` or ``"logits"``. A written value is an array (it
        replaces the value; sequence lengths are aligned at the end as in
        ``replace_with``) or a function of the current value. Reads return the
        value the model continues with, i.e. after any write.

        Runs synchronously in the caller's thread without recording anything
        else, so it can be differentiated with ``mx.grad``.

        Returns:
            Dict from each read name to its value; always contains "logits".
        """
        from .core.intervention import replace_with

        write = write or {}
        values: Dict[str, mx.array] = {}
        hooks: Dict[tuple, Any] = {}

        def hook_for(point):
            writes = [
                (n, v) for n, v in write.items() if n != "logits" and parse_point(self, n) == point
            ]
            reads = [n for n in read if n != "logits" and parse_point(self, n) == point]

            def hook(x):
                for _, value in writes:
                    x = value(x) if callable(value) else replace_with(value)(x)
                for n in reads:
                    values[n] = x
                return x

            return hook

        for name in list(write) + list(read):
            if name == "logits":
                continue
            point = parse_point(self, name)
            if point not in hooks:
                hooks[point] = hook_for(point)

        with self.trace(inputs, interventions=hooks, cache=False) as trace:
            pass
        logits = trace.output[0] if isinstance(trace.output, tuple) else trace.output
        if "logits" in write:
            value = write["logits"]
            logits = value(logits) if callable(value) else value
        values["logits"] = logits
        return values

    # ------------------------------------------------------------------
    # helpers (nnterp StandardizedTransformer methods)
    # ------------------------------------------------------------------

    def project_on_vocab(self, hidden_state: mx.array) -> mx.array:
        """
        ``lm_head(ln_final(hidden_state))``, as in nnterp.

        Like nnterp, this does not apply model-specific post-processing of the
        logits (e.g. Gemma-2's final logit softcapping), which preserves the
        ranking of tokens but not their probabilities.
        """
        return self._apply_lm_head(self._apply_ln_final(hidden_state))

    def _apply_ln_final(self, hidden_state: mx.array) -> mx.array:
        """The final norm (identity if the model has none), outside any tracing."""
        if not self._standard_names.ln_final:
            return hidden_state
        norm = self._module_by_name(self._standard_names.ln_final)
        return getattr(norm, "_wrapped_layer", norm)(hidden_state)

    def _apply_lm_head(self, hidden_state: mx.array) -> mx.array:
        """The output projection (tied embeddings included), outside any tracing."""
        if self._standard_names.lm_head is not None:
            head = self._module_by_name(self._standard_names.lm_head)
            return getattr(head, "_wrapped_layer", head)(hidden_state)
        embed = self._module_by_name(self._standard_names.embed_tokens)
        return self._compute_weight_tied_logits(
            hidden_state, getattr(embed, "_wrapped_layer", embed)
        )

    def steer(
        self,
        layers: Union[int, List[int]],
        steering_vector: mx.array,
        factor: float = 1,
        positions: Union[int, List[int], mx.array, None] = None,
        token_positions: Union[int, List[int], mx.array, None] = None,
        batch_index: Union[int, List[int], mx.array, None] = None,
    ) -> None:
        """
        Add ``factor * steering_vector`` to the output of the given layers
        (inside a trace), optionally only at some token positions / batch rows.

        Inside ``model.generate``, ``token_positions`` are absolute positions in
        the whole text; at each step only the positions of that step's tokens
        are steered (a negative position counts from the step's newest token).
        """
        if positions is not None:
            if token_positions is not None:
                raise ValueError(
                    "Cannot specify both `positions` (deprecated) and `token_positions`."
                )
            token_positions = positions
        if isinstance(layers, int):
            layers = [layers]
        trace = self._active_trace()
        step_positions = getattr(trace, "positions", None)
        if token_positions is not None and step_positions is not None:
            token_positions = _local_positions(token_positions, step_positions)
            if token_positions is None:
                return  # no steered position in this generation step
        per_row = None  # {row: positions} when negative positions differ per prompt
        if token_positions is not None and step_positions is None:
            per_row = self._steer_positions_per_row(token_positions, batch_index, trace)
        steering = factor * steering_vector
        warned = False
        for layer in sorted(self._layer_index(l) for l in layers):  # execution order
            h = self.layers_output[layer]
            if (
                isinstance(steering, mx.array)
                and isinstance(h, mx.array)
                and steering.dtype != h.dtype
            ):
                if not warned:
                    warn_user(
                        f"steer: the steering vector ({steering.dtype}) was cast to the dtype of the "
                        f"layer output ({h.dtype}), so the model keeps its precision.",
                        WriteDtypeWarning,
                    )
                    warned = True
                steering = steering.astype(h.dtype)
            if batch_index is None and token_positions is None:
                self.layers_output[layer] = h + steering
                continue
            if per_row is not None:
                for row, pos in per_row.items():
                    h[row, pos] += steering
            elif batch_index is not None and token_positions is not None:
                h[batch_index, token_positions] += steering
            elif token_positions is not None:
                h[:, token_positions] += steering
            else:
                h[batch_index] += steering
            self.layers_output[layer] = h

    def _steer_positions_per_row(self, token_positions: Any, batch_index: Any, trace: Any) -> Any:
        """
        Positions per prompt row when negative positions must count from each
        prompt's last real token (right-padded batch of different lengths);
        None if plain indexing gives the same result.
        """
        lengths = getattr(trace, "sequence_lengths", None)
        single = isinstance(token_positions, int)
        wanted = (
            [token_positions]
            if single
            else (
                token_positions.tolist()
                if isinstance(token_positions, mx.array)
                else list(token_positions)
            )
        )
        wanted = [int(p) for p in wanted]
        if lengths is None or len(set(lengths)) <= 1 or all(p >= 0 for p in wanted):
            return None
        from .nnterp import RightPaddingWarning

        warn_user(
            f"Prompts of different lengths are right-padded in mlxterp; negative token positions "
            f"{sorted({p for p in wanted if p < 0})} are counted from each prompt's last real token "
            f"(as nnterp does with left padding), not from the last position.",
            RightPaddingWarning,
        )
        per_row = {}
        for row in _rows(batch_index, len(lengths)):
            n = lengths[row]
            pos = [n + p if p < 0 else p for p in wanted]
            if any(p < 0 for p in pos):
                raise IndexError(
                    f"Token position out of range for prompt {row} with {n} tokens: {wanted}"
                )
            per_row[row] = pos[0] if single else pos
        return per_row

    def skip_layer(self, layer: int, skip_with: Optional[mx.array] = None) -> None:
        """Skip one layer: its output becomes ``skip_with`` (default: its input)."""
        self.skip_layers(layer, layer, skip_with)

    def skip_layers(
        self, start_layer: int, end_layer: int, skip_with: Optional[mx.array] = None
    ) -> None:
        """
        Skip layers ``start_layer`` to ``end_layer`` (inclusive). Their outputs
        become ``skip_with`` (default: the input of ``start_layer``).
        """
        trace = self._active_trace()
        if trace is None:
            raise RuntimeError("skip_layers is only available inside `with model.trace(...)`.")
        start, end = self._layer_index(start_layer), self._layer_index(end_layer)
        if skip_with is None:
            skip_with = self.layers_input[start]
        for layer in range(start, end + 1):
            trace.skip_point(self._standard_names.layers[layer], skip_with)

    def get_topk_closest_tokens(
        self, hidden_state: mx.array, k: int = 5
    ) -> Union[Dict[str, float], List[Dict[str, float]]]:
        """Top-k tokens (with probabilities) of ``project_on_vocab(hidden_state)``."""
        if self.hidden_size is not None and hidden_state.shape[-1] != self.hidden_size:
            raise ValueError(
                f"Hidden state shape {hidden_state.shape} does not match model hidden size {self.hidden_size}."
            )
        probs = mx.softmax(
            self.project_on_vocab(hidden_state).astype(mx.float32), axis=-1, precise=True
        )

        def to_dict(row):
            top = mx.argsort(-row)[:k].tolist()
            return {self.token_to_str(t): row[t].item() for t in top}

        if hidden_state.ndim == 1:
            return to_dict(probs)
        if hidden_state.ndim == 2:
            return [to_dict(probs[i]) for i in range(probs.shape[0])]
        raise ValueError(f"Unsupported hidden state shape {hidden_state.shape}. Expected 1D or 2D.")
