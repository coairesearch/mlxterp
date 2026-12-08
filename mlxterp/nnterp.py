"""
nnterp's high-level functions for MLX models.

Same names, arguments and return shapes as nnterp 1.3, so a script ports by
changing the import: the functions are also importable from nnterp's module
paths ``mlxterp.interventions``, ``mlxterp.nnsight_utils``,
``mlxterp.prompt_utils`` and ``mlxterp.display``. ``nn_model`` is an
:class:`~mlxterp.InterpretableModel`.

Differences from nnterp:

- Arrays are ``mx.array`` (unified memory, so nnterp's ``.cpu()`` is a no-op)
  and probabilities are computed in float32.
- mlx-lm models take no padding mask, so batches are right-padded. nnterp
  only accepts a negative token index with left padding, where -1 is each
  prompt's last real token. Here a negative index is counted from each
  prompt's last real token as well, so the results equal nnterp's; when this
  differs from plain position indexing (prompts of different lengths), a
  warning says so. A non-negative index is an absolute position, as in
  nnterp with right padding.
- ``remote=True`` (execution on NDIF) is not available; it raises.
- Fixed nnterp bugs (same results wherever nnterp works): ``get_first_tokens``
  returns the "word" token when the tokenizer adds a prefix space (nnterp
  warns it does, but drops it); ``run_prompts(tqdm=None)`` disables the
  progress bar (nnterp documents this but fails).
- ``patchscope_generate`` indexes the collected hidden states by the
  position of the layer in ``layers``; nnterp reads ``hiddens[layer]``, which
  is only right when ``layers`` is None or starts at 0 (otherwise it patches
  the wrong layer's state or raises). Its docstring says it returns
  probabilities; both return token ids. Decoding is greedy, whereas nnterp
  follows the model's ``generation_config`` (which samples for some models,
  e.g. ``unsloth/Llama-3.2-1B``).
"""

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

import mlx.core as mx
from tqdm.auto import tqdm as _tqdm

GetModuleOutput = Callable[[Any, int], mx.array]


class RightPaddingWarning(UserWarning):
    """A negative token index was counted from each prompt's last real token."""


# ----------------------------------------------------------------------
# accessors (nnterp.nnsight_utils)
# ----------------------------------------------------------------------


def get_embed_tokens(nn_model: Any):
    return nn_model.embed_tokens


def get_layers(nn_model: Any):
    return nn_model.layers


def get_num_layers(nn_model: Any) -> int:
    return nn_model.num_layers


def get_layer(nn_model: Any, layer: int):
    return nn_model.layers[layer]


def get_layer_input(nn_model: Any, layer: int) -> mx.array:
    return nn_model.layers_input[layer]


def get_layer_output(nn_model: Any, layer: int) -> mx.array:
    return nn_model.layers_output[layer]


def get_attention(nn_model: Any, layer: int):
    return nn_model.attentions[layer]


def get_attention_output(nn_model: Any, layer: int) -> mx.array:
    return nn_model.attentions_output[layer]


def get_mlp(nn_model: Any, layer: int):
    return nn_model.mlps[layer]


def get_mlp_output(nn_model: Any, layer: int) -> mx.array:
    return nn_model.mlps_output[layer]


def get_logits(nn_model: Any) -> mx.array:
    return nn_model.logits


def get_unembed_norm(nn_model: Any):
    return nn_model.ln_final


def get_unembed(nn_model: Any):
    return nn_model.lm_head


def project_on_vocab(nn_model: Any, h: mx.array) -> mx.array:
    """``lm_head(ln_final(h))``."""
    return nn_model.project_on_vocab(h)


def get_next_token_probs(nn_model: Any) -> mx.array:
    """Next-token probabilities at each prompt's last real token (inside a trace)."""
    return nn_model.next_token_probs


def set_layer_output(nn_model: Any, layer: int, tensor: mx.array) -> None:
    nn_model.layers_output[layer] = tensor


# ----------------------------------------------------------------------
# activation collection
# ----------------------------------------------------------------------


def _check_local(remote: bool) -> None:
    if remote:
        raise NotImplementedError(
            "remote=True runs on NDIF, which mlxterp does not support; use nnterp for remote execution."
        )


def _token_positions(
    idx: Union[int, Sequence[int], mx.array], lengths: Optional[List[int]], batch: int
) -> Optional[mx.array]:
    """
    Absolute position of token ``idx`` in each prompt, or None if plain
    position indexing ``[:, idx]`` gives the same result.

    A negative index counts from the prompt's last real token (nnterp with
    left padding); a non-negative index is an absolute position.
    """
    per_prompt = isinstance(idx, mx.array) or not isinstance(idx, int)
    indices = (
        [int(i) for i in (idx.tolist() if isinstance(idx, mx.array) else idx)]
        if per_prompt
        else [idx] * batch
    )
    if len(indices) != batch:
        raise ValueError(f"Got {len(indices)} token indices for {batch} prompts")
    padded = lengths is not None and len(set(lengths)) > 1
    if not per_prompt and (idx >= 0 or not padded):
        return None
    if padded and any(i < 0 for i in indices):
        warnings.warn(
            f"Prompts of different lengths are right-padded in mlxterp; negative token indices "
            f"{sorted({i for i in indices if i < 0})} are counted from each prompt's last real token "
            f"(the result nnterp gives with left padding), not from the last position.",
            RightPaddingWarning,
            stacklevel=4,
        )
    seq = [n for n in lengths] if lengths is not None else [None] * batch
    positions = []
    for i, n in zip(indices, seq):
        if i < 0:
            if n is None:
                raise ValueError("Negative token indices need the prompt lengths of the trace")
            if n + i < 0:
                raise IndexError(f"Token index {i} is out of range for a prompt of {n} tokens")
            i = n + i
        positions.append(i)
    return mx.array(positions)


def _select_token(
    h: mx.array, idx: Union[int, Sequence[int]], lengths: Optional[List[int]]
) -> mx.array:
    """``h[:, idx]`` with negative idx counted from each prompt's last real token."""
    positions = _token_positions(idx, lengths, h.shape[0])
    return h[:, idx] if positions is None else h[mx.arange(h.shape[0]), positions]


def _patch_tokens(
    h: mx.array,
    idx: Union[int, Sequence[int], mx.array],
    lengths: Optional[List[int]],
    value: mx.array,
) -> mx.array:
    """Copy of ``h`` with token ``idx`` of each prompt replaced by ``value`` (broadcast over prompts)."""
    batch = h.shape[0]
    positions = _token_positions(idx, lengths, batch)
    if positions is None:
        positions = mx.array([idx % h.shape[1]] * batch)
    h = mx.array(h)
    h[mx.arange(batch), positions] = mx.broadcast_to(value, (batch, h.shape[-1])).astype(h.dtype)
    return h


def get_token_activations(
    nn_model: Any,
    prompts: Union[str, List[str], None] = None,
    layers: Optional[Sequence[int]] = None,
    get_activations: Optional[GetModuleOutput] = None,
    remote: bool = False,
    idx: Optional[int] = None,
    tracer: Any = None,
) -> mx.array:
    """
    Hidden states of one token of each prompt at each layer.

    Args:
        nn_model: The model
        prompts: Prompts to run; may be None when called inside an open trace
            (``tracer``)
        layers: Layers to collect (default: all)
        get_activations: ``f(nn_model, layer)`` returning the value to collect
            (default: ``get_layer_output``)
        remote: Not supported (raises if True)
        idx: Token index (default -1, the last real token of each prompt)
        tracer: An open ``nn_model.trace(...)`` to read from instead of running
            a new forward pass

    Returns:
        Array of shape (num_layers, num_prompts, hidden_size)
    """
    _check_local(remote)
    if tracer is None and prompts is None:
        raise ValueError("prompts must be provided if tracer is None")
    get_activations = get_activations or get_layer_output
    idx = -1 if idx is None else idx
    layers = list(range(nn_model.num_layers)) if layers is None else list(layers)
    # values must be read in execution order; return them in the requested order
    order = sorted(range(len(layers)), key=lambda j: nn_model._layer_index(layers[j]))

    def collect(trace) -> mx.array:
        acts = [None] * len(layers)
        for j in order:
            acts[j] = _select_token(
                get_activations(nn_model, layers[j]), idx, trace.sequence_lengths
            )
        return mx.stack(acts)

    if tracer is not None:
        return collect(tracer)
    with nn_model.trace(prompts, cache=False) as trace:
        acts = collect(trace)
    return acts


def collect_token_activations_batched(
    nn_model: Any,
    prompts: List[str],
    batch_size: int,
    layers: Optional[Sequence[int]] = None,
    get_activations: Optional[GetModuleOutput] = None,
    remote: bool = False,
    idx: Optional[int] = None,
    tqdm: Any = None,
    use_session: bool = True,
) -> mx.array:
    """
    ``get_token_activations`` in batches of ``batch_size`` prompts.

    ``use_session`` only matters for remote execution in nnterp and is ignored.

    Returns:
        Array of shape (num_layers, num_prompts, hidden_size)
    """
    _check_local(remote)
    starts = range(0, len(prompts), batch_size)
    if tqdm is not None:
        starts = tqdm(starts)
    acts = [
        get_token_activations(
            nn_model, prompts[i : i + batch_size], layers, get_activations, idx=idx
        )
        for i in starts
    ]
    return mx.concatenate(acts, axis=1)


def collect_last_token_activations_session(
    nn_model: Any,
    prompts: List[str],
    batch_size: int,
    layers: Optional[Sequence[int]] = None,
    get_activations: Optional[GetModuleOutput] = None,
    remote: bool = False,
    idx: Optional[int] = None,
) -> mx.array:
    """Same result as ``collect_token_activations_batched`` (nnterp runs it in an NDIF session)."""
    return collect_token_activations_batched(
        nn_model, prompts, batch_size, layers, get_activations, remote, idx
    )


def compute_next_token_probs(
    nn_model: Any, prompt: Union[str, List[str]], remote: bool = False
) -> mx.array:
    """
    Next-token probabilities at the last real token of each prompt.

    Returns:
        Array of shape (num_prompts, vocab_size)
    """
    _check_local(remote)
    with nn_model.trace(prompt, cache=False) as trace:
        logits = nn_model.logits
        probs = _probs(_select_token(logits, -1, trace.sequence_lengths))
    return probs


# ----------------------------------------------------------------------
# lenses (nnterp.interventions)
# ----------------------------------------------------------------------


def _probs(logits: mx.array) -> mx.array:
    return mx.softmax(logits.astype(mx.float32), axis=-1, precise=True)


def logit_lens(
    nn_model: Any,
    prompts: Union[str, List[str]],
    remote: bool = False,
    return_inv_logits: bool = False,
) -> Union[mx.array, tuple]:
    """
    Next-token probabilities from every layer's output at the last token of
    each prompt: ``softmax(lm_head(ln_final(h_l)))`` (nostalgebraist, 2020).

    Args:
        nn_model: The model
        prompts: A prompt or a list of prompts
        remote: Not supported (raises if True)
        return_inv_logits: Also return ``softmax(lm_head(-ln_final(h_l)))``

    Returns:
        Array of shape (num_prompts, num_layers, vocab_size), and the inverse
        probabilities of the same shape if ``return_inv_logits``
    """
    _check_local(remote)
    hiddens = get_token_activations(nn_model, prompts)  # (layers, prompts, hidden)
    probs = mx.stack([_probs(nn_model.project_on_vocab(h)) for h in hiddens]).transpose(1, 0, 2)
    if not return_inv_logits:
        return probs
    inv = mx.stack(
        [_probs(nn_model._apply_lm_head(-nn_model._apply_ln_final(h))) for h in hiddens]
    ).transpose(1, 0, 2)
    return probs, inv


# ----------------------------------------------------------------------
# patchscopes (ghandeharioun et al., 2024; nnterp.interventions)
# ----------------------------------------------------------------------


@dataclass
class TargetPrompt:
    """A prompt and the index of the token whose hidden state is replaced."""

    prompt: str
    index_to_patch: int


def repeat_prompt(
    words: Optional[List[str]] = None,
    rel: str = " ",
    sep: str = "\n",
    placeholder: str = "?",
    index_to_patch: int = -1,
) -> TargetPrompt:
    """
    The token-identity prompt of the Patchscopes paper ("king king\\n1135 1135\\nhello hello\\n?").

    https://github.com/PAIR-code/interpretability/blob/master/patchscopes/code/next_token_prediction.ipynb
    """
    if words is None:
        words = ["king", "1135", "hello"]
    prompt = sep.join([w + rel + w for w in words]) + sep + placeholder
    return TargetPrompt(prompt, index_to_patch)


def it_repeat_prompt(
    tokenizer: Any,
    words: Optional[List[str]] = None,
    rel: str = " ",
    sep: str = "\n",
    placeholder: str = "?",
    complete_prompt: bool = True,
    add_user_instr: bool = True,
    use_system_prompt: bool = True,
) -> TargetPrompt:
    """``repeat_prompt`` wrapped in the tokenizer's chat template, for instruction-tuned models."""
    prompt = repeat_prompt(words, rel, sep, placeholder).prompt
    chat = []
    if add_user_instr:
        if use_system_prompt:
            chat.append({"role": "system", "content": "You are a helpful assistant."})
        chat.extend(
            [
                {
                    "role": "user",
                    "content": "I will provide you with a series of sentences. Your task is to guess "
                    "the next word in the sentence. You must answer with the next word only.",
                },
                {"role": "assistant", "content": "Ok."},
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": prompt if complete_prompt else ""},
            ]
        )
    else:
        if use_system_prompt:
            chat.extend(
                [
                    {
                        "role": "system",
                        "content": "The user will provide you with a sentence. Your task is to guess "
                        "the next word in the sentence. You must answer with the next word only.",
                    },
                    {"role": "user", "content": prompt},
                ]
            )
        else:
            chat.append(
                {
                    "role": "user",
                    "content": "Guess the next word in the following sentence "
                    f"(answer only the next word): {prompt}",
                }
            )
        chat.append({"role": "assistant", "content": prompt if complete_prompt else ""})
    prompt = tokenizer.apply_chat_template(
        chat, tokenize=False, continue_final_message=True, add_special_tokens=False
    )
    return TargetPrompt(prompt, -1)


@dataclass
class TargetPromptBatch:
    """Several target prompts, each with its own index to patch."""

    prompts: List[str]
    index_to_patch: mx.array

    @classmethod
    def from_target_prompts(cls, prompts_: List[TargetPrompt]) -> "TargetPromptBatch":
        return cls([p.prompt for p in prompts_], mx.array([p.index_to_patch for p in prompts_]))

    @classmethod
    def from_target_prompt(cls, prompt: TargetPrompt, batch_size: int) -> "TargetPromptBatch":
        return cls([prompt.prompt] * batch_size, mx.array([prompt.index_to_patch] * batch_size))

    @classmethod
    def from_prompts(
        cls, prompts: Union[str, List[str]], index_to_patch: Union[int, List[int], mx.array]
    ) -> "TargetPromptBatch":
        if isinstance(prompts, str):
            prompts = [prompts]
        if isinstance(index_to_patch, int):
            index_to_patch = mx.array([index_to_patch] * len(prompts))
        elif isinstance(index_to_patch, list):
            index_to_patch = mx.array(index_to_patch)
        elif not isinstance(index_to_patch, mx.array):
            raise ValueError(
                f"index_to_patch must be an int, a list of ints or an array, got {type(index_to_patch)}"
            )
        return cls(prompts, index_to_patch)

    def __len__(self) -> int:
        return len(self.prompts)

    def __getitem__(self, idx: int) -> TargetPrompt:
        return TargetPrompt(self.prompts[idx], int(self.index_to_patch[idx].item()))

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    @staticmethod
    def auto(
        target_prompt: Union[TargetPrompt, List[TargetPrompt], "TargetPromptBatch"], batch_size: int
    ) -> "TargetPromptBatch":
        if isinstance(target_prompt, TargetPrompt):
            return TargetPromptBatch.from_target_prompt(target_prompt, batch_size)
        if isinstance(target_prompt, list):
            return TargetPromptBatch.from_target_prompts(target_prompt)
        if not isinstance(target_prompt, TargetPromptBatch):
            raise ValueError(
                "target prompts must be a TargetPrompt, a list of TargetPrompt or a TargetPromptBatch, "
                f"got {type(target_prompt)}"
            )
        return target_prompt


def patchscope_lens(
    nn_model: Any,
    source_prompts: Union[str, List[str], None] = None,
    target_patch_prompts: Union[TargetPromptBatch, List[TargetPrompt], TargetPrompt, None] = None,
    layers: Union[int, List[int], None] = None,
    latents: Optional[mx.array] = None,
    remote: bool = False,
) -> mx.array:
    """
    Patchscope: the last-token hidden state of each source prompt at a layer
    replaces the hidden state at ``index_to_patch`` of its target prompt at
    the same layer; returns the target's next-token probabilities.

    Args:
        nn_model: The model
        source_prompts: Prompt(s) whose last-token hidden states are patched in
        target_patch_prompts: Target prompt(s) and indices (default: ``repeat_prompt()``)
        layers: Layer(s) to patch, one forward pass each (default: all)
        latents: Hidden states of shape (num_layers, num_sources, hidden_size)
            to patch instead of collecting them from ``source_prompts``
        remote: Not supported (raises if True)

    Returns:
        Array of shape (num_sources, num_layers, vocab_size)
    """
    _check_local(remote)
    if target_patch_prompts is None:
        target_patch_prompts = repeat_prompt()
    if latents is not None:
        if len({len(h) for h in latents}) > 1:
            raise ValueError("Inconsistent number of hiddens")
        num_sources = len(latents[0])
    else:
        if source_prompts is None:
            raise ValueError("Either source_prompts or latents must be provided")
        if isinstance(source_prompts, str):
            source_prompts = [source_prompts]
        num_sources = len(source_prompts)
    target_patch_prompts = TargetPromptBatch.auto(target_patch_prompts, num_sources)
    if layers is None:
        layers = list(range(nn_model.num_layers))
    elif isinstance(layers, int):
        layers = [layers]
    if len(target_patch_prompts) != num_sources:
        raise ValueError(
            f"Number of sources ({num_sources}) does not match number of patch prompts ({len(target_patch_prompts)})"
        )
    if latents is None:
        latents = get_token_activations(nn_model, source_prompts, layers=layers)
    elif source_prompts is not None:
        raise ValueError("You cannot provide both source_prompts and latents")

    probs = []
    for i, layer in enumerate(layers):
        with nn_model.trace(target_patch_prompts.prompts, cache=False) as trace:
            nn_model.layers_output[layer] = _patch_tokens(
                nn_model.layers_output[layer],
                target_patch_prompts.index_to_patch,
                trace.sequence_lengths,
                latents[i],
            )
            probs.append(mx.array(nn_model.next_token_probs))
    return mx.stack(probs).transpose(1, 0, 2)


def patchscope_generate(
    nn_model: Any,
    prompts: Union[str, List[str]],
    target_patch_prompt: TargetPrompt,
    max_length: int = 50,
    layers: Optional[List[int]] = None,
    remote: bool = False,
    max_batch_size: int = 32,
) -> Dict[int, mx.array]:
    """
    Patchscope with generation: the last-token hidden state of each prompt at
    a layer replaces the hidden state at ``target_patch_prompt.index_to_patch``
    of the target prompt at the same layer (in the prompt pass only), and the
    target prompt is continued greedily for ``max_length`` tokens. Later
    tokens attend to the patched keys and values.

    Args:
        nn_model: The model
        prompts: Prompt(s) whose last-token hidden states are patched in
        target_patch_prompt: Target prompt and the token index to patch
            (a negative index counts from the target prompt's last token)
        max_length: Number of new tokens
        layers: Layers to patch (default: all)
        remote: Not supported (raises if True)
        max_batch_size: Rows per generation; several layers share one
            generation when they fit (as in nnterp)

    Returns:
        Dict from layer to token ids of shape (num_prompts, target length + new
        tokens), prompt included (nnterp's docstring says probabilities, but
        its code returns these ids too)
    """
    _check_local(remote)
    if isinstance(prompts, str):
        prompts = [prompts]
    n = len(prompts)
    if n > max_batch_size:
        warnings.warn(f"Number of prompts ({n}) exceeds max_batch_size ({max_batch_size}).")
    hiddens = get_token_activations(nn_model, prompts, layers=layers)
    layers = list(range(nn_model.num_layers)) if layers is None else list(layers)
    layer_batch_size = max(max_batch_size // n, 1)
    generations = {}
    for start in range(0, len(layers), layer_batch_size):
        batch = list(range(start, min(start + layer_batch_size, len(layers))))
        target = [target_patch_prompt.prompt] * (n * len(batch))
        with nn_model.generate(target, max_new_tokens=max_length) as tracer:
            # rows k*n .. (k+1)*n - 1 patch layer layers[batch[k]]; read in execution order
            for k in sorted(
                range(len(batch)), key=lambda k: nn_model._layer_index(layers[batch[k]])
            ):
                j = batch[k]
                rows = slice(k * n, (k + 1) * n)
                h = nn_model.layers_output[layers[j]]
                h[rows] = _patch_tokens(
                    h[rows],
                    target_patch_prompt.index_to_patch,
                    tracer.sequence_lengths[rows],
                    hiddens[j],
                )
                nn_model.layers_output[layers[j]] = h
        for k, j in enumerate(batch):
            generations[layers[j]] = tracer.result[k * n : (k + 1) * n]
    return generations


def patch_object_attn_lens(
    nn_model: Any,
    source_prompts: Union[str, List[str]],
    target_prompts: Union[str, List[str]],
    attn_idx_patch: int,
    num_patches: int = 5,
) -> mx.array:
    """
    For each layer l, replace the attention input at token ``attn_idx_patch``
    of the target prompts with the source prompts' last-token attention input,
    in layers l .. l + num_patches - 1, and return the target prompts'
    next-token probabilities.

    Returns:
        Array of shape (num_target_prompts, num_layers, vocab_size)
    """
    if isinstance(source_prompts, str):
        source_prompts = [source_prompts]
    if isinstance(target_prompts, str):
        target_prompts = [target_prompts]
    num_layers = nn_model.num_layers
    source_hiddens = get_token_activations(
        nn_model, source_prompts, get_activations=lambda model, layer: model.attentions_input[layer]
    )
    probs = []
    for layer in range(num_layers):
        with nn_model.trace(target_prompts, cache=False) as trace:
            for next_layer in range(layer, min(num_layers, layer + num_patches)):
                nn_model.attentions_input[next_layer] = _patch_tokens(
                    nn_model.attentions_input[next_layer],
                    attn_idx_patch,
                    trace.sequence_lengths,
                    source_hiddens[next_layer],
                )
            probs.append(mx.array(nn_model.next_token_probs))
    return mx.stack(probs).transpose(1, 0, 2)


# ----------------------------------------------------------------------
# prompts with target tokens (nnterp.prompt_utils)
# ----------------------------------------------------------------------


class TokenizationError(Exception):
    pass


def _encode(tokenizer: Any, text: str) -> List[int]:
    """Token ids of ``text`` without special tokens (HuggingFace call; mlx-lm wrappers unwrapped)."""
    tokenizer = getattr(tokenizer, "_tokenizer", tokenizer)
    return list(tokenizer(text, add_special_tokens=False)["input_ids"])


def _first_token_without_prefix(tokenizer: Any, word: str) -> Optional[int]:
    """First token of ``word`` read off the tokenization of "🍐" + word."""
    pear = _encode(tokenizer, "🍐")
    tokens = _encode(tokenizer, "🍐" + word)
    if tokens[: len(pear)] != pear:
        raise TokenizationError("Tokenizing '🍐' + word did not start with the tokens of '🍐'")
    return tokens[len(pear)] if len(tokens) > len(pear) else None


def get_first_tokens(
    words: Union[str, List[str]], llm_or_tokenizer: Any, use_hacky_implementation: bool = False
) -> List[int]:
    """
    First token of "word" and of " word", for every word (duplicates removed).

    Args:
        words: A word or a list of words
        llm_or_tokenizer: An InterpretableModel (its ``add_prefix_false_tokenizer``
            is used) or a HuggingFace tokenizer, ideally with ``add_prefix_space=False``
        use_hacky_implementation: Read the first token of each word off the
            tokenization of "🍐" + word (only the "word" token is returned)

    If the tokenizer adds a prefix space ("word" and " word" start with the
    same token), the "word" token is read off "🍐" + word instead. nnterp warns
    that it does so but returns the " word" token only; here the warning holds.
    """
    from .model import InterpretableModel

    if isinstance(words, str):
        words = [words]
    if isinstance(llm_or_tokenizer, InterpretableModel):
        try:
            tokenizer = llm_or_tokenizer.add_prefix_false_tokenizer
        except Exception as e:
            warnings.warn(
                f"Error getting model.add_prefix_false_tokenizer, using model.tokenizer instead:\n{e}"
            )
            tokenizer = llm_or_tokenizer.tokenizer
    else:
        tokenizer = llm_or_tokenizer

    final_tokens = []
    for word in words:
        if use_hacky_implementation:
            token = _first_token_without_prefix(tokenizer, word)
            if token is not None:
                final_tokens.append(token)
            continue
        token = _encode(tokenizer, word)[0]
        token_with_start_of_word = _encode(tokenizer, " " + word)[0]
        if token == token_with_start_of_word:
            try:
                token = _first_token_without_prefix(tokenizer, word)
            except TokenizationError:
                raise TokenizationError(
                    "Seems like you use a tokenizer that wasn't initialized with add_prefix_space=False. "
                    "add_prefix_space=False is needed to ensure proper tokenization of words without the space."
                )
            warnings.warn(
                "Seems like you use a tokenizer that wasn't initialized with add_prefix_space=False. "
                "add_prefix_space=False is needed to ensure proper tokenization of words without the space. "
                "Used hacky implementation instead."
            )
        if token is not None:
            final_tokens.append(token)
        space_token = _encode(tokenizer, " ")
        space_token = space_token[0] if space_token else None
        if token_with_start_of_word != space_token:
            final_tokens.append(token_with_start_of_word)
    return list(dict.fromkeys(final_tokens))


@dataclass
class Prompt:
    """
    A prompt with target tokens to track during next-token prediction.

    Args:
        prompt: The prompt
        target_tokens: Token ids of each target
        target_strings: The strings the target tokens come from
    """

    prompt: str
    target_tokens: Dict[str, List[int]]
    target_strings: Optional[Dict[str, Union[str, List[str]]]] = None

    @classmethod
    def from_strings(
        cls,
        prompt: str,
        target_strings: Union[Dict[str, Union[str, List[str]]], List[str], str],
        tokenizer: Any,
    ) -> "Prompt":
        if isinstance(target_strings, (str, list)):
            target_strings = {"target": target_strings}
        target_tokens = {
            target: get_first_tokens(words, tokenizer) for target, words in target_strings.items()
        }
        return cls(target_tokens=target_tokens, target_strings=target_strings, prompt=prompt)

    def has_no_collisions(self, ignore_targets: Union[str, List[str], None] = None) -> bool:
        """True if no token belongs to two of the (non-ignored) targets."""
        if isinstance(ignore_targets, str):
            ignore_targets = [ignore_targets]
        ignore_targets = ignore_targets or []
        all_tokens = [
            t
            for target, tokens in self.target_tokens.items()
            if target not in ignore_targets
            for t in tokens
        ]
        return len(all_tokens) == len(set(all_tokens))

    def get_target_probs(self, probs: mx.array, layer: Optional[int] = None) -> Dict[str, mx.array]:
        """Summed probability of each target's tokens; ``probs`` has shape (batch, layers, vocab)."""
        target_probs = {
            target: probs[:, :, mx.array(tokens)].sum(axis=2)
            for target, tokens in self.target_tokens.items()
        }
        if layer is not None:
            target_probs = {target: p[:, layer] for target, p in target_probs.items()}
        return target_probs

    def run(self, nn_model: Any, get_probs: Callable) -> Dict[str, mx.array]:
        """Probabilities of the target tokens for this prompt, from ``get_probs(nn_model, prompt)``."""
        return self.get_target_probs(get_probs(nn_model, self.prompt))


def next_token_probs_unsqueeze(
    nn_model: Any, prompt: Union[str, List[str]], remote: bool = False, **_kwargs
) -> mx.array:
    """``compute_next_token_probs`` with a layer axis of size 1: (batch, 1, vocab)."""
    return compute_next_token_probs(nn_model, prompt, remote=remote)[:, None]


def run_prompts(
    nn_model: Any,
    prompts: List[Prompt],
    batch_size: int = 32,
    get_probs_func: Optional[Callable] = None,
    func_kwargs: Optional[dict] = None,
    remote: bool = False,
    tqdm: Any = _tqdm,
) -> Dict[str, mx.array]:
    """
    Probabilities of each prompt's target tokens.

    Args:
        nn_model: The model
        prompts: Prompts, all with the same target names
        batch_size: Prompts per forward pass
        get_probs_func: ``f(nn_model, prompts, remote=..., **func_kwargs)`` returning
            (batch, layers, vocab) probabilities (default: next-token probabilities,
            one "layer"); e.g. ``logit_lens``
        func_kwargs: Extra arguments for ``get_probs_func``
        remote: Not supported (raises if True)
        tqdm: Progress bar function (default: tqdm.auto.tqdm); None disables it
            (nnterp documents this but fails on None)

    Returns:
        Dict from target name to an array of shape (num_prompts, num_layers)
    """
    _check_local(remote)
    if len(prompts) == 0:
        return {}
    keys = set(prompts[0].target_tokens)
    for prompt in prompts:
        if set(prompt.target_tokens) != keys:
            raise ValueError(
                f"All prompts must have the same target keys. Got {keys} and {set(prompt.target_tokens)}"
            )
    get_probs_func = get_probs_func or next_token_probs_unsqueeze
    func_kwargs = func_kwargs or {}

    starts = range(0, len(prompts), batch_size)
    if tqdm is not None:
        starts = tqdm(starts, desc="Running prompts")
    str_prompts = [prompt.prompt for prompt in prompts]
    probs = mx.concatenate(
        [
            get_probs_func(nn_model, str_prompts[i : i + batch_size], remote=remote, **func_kwargs)
            for i in starts
        ]
    )
    target_probs = {target: [] for target in prompts[0].target_tokens}
    for i, prompt in enumerate(prompts):
        for target, tokens in prompt.target_tokens.items():
            # probs[i][:, tokens], not probs[i, :, tokens]: with NumPy indexing rules (MLX) the
            # latter puts the token axis first, unlike PyTorch (nnterp)
            target_probs[target].append(probs[i][:, mx.array(tokens)].sum(axis=1))
    return {target: mx.stack(p) for target, p in target_probs.items()}


# ----------------------------------------------------------------------
# display (nnterp.display; needs plotly and pandas)
# ----------------------------------------------------------------------


def plot_topk_tokens(
    next_token_probs: mx.array,
    tokenizer: Any,
    k: int = 4,
    title: Optional[str] = None,
    use_token_ids: bool = False,
    file: Union[str, Path, None] = None,
    save_html: bool = True,
    height: int = 300,
    width: int = 400,
):
    """
    Heatmap of the top-k tokens per layer (plotly), one panel per prompt.

    Args:
        next_token_probs: Probabilities of shape (batch, layers, vocab),
            (layers, vocab) or (vocab,)
        tokenizer: Tokenizer with ``convert_ids_to_tokens``
        k: Number of tokens per layer
        title: Plot title
        use_token_ids: Label cells with token ids instead of token strings
        file: Save the figure here (an image, plus HTML if ``save_html``)

    Returns:
        The plotly figure
    """
    import math

    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    if next_token_probs.ndim == 1:
        next_token_probs = next_token_probs[None, None]
    elif next_token_probs.ndim == 2:
        next_token_probs = next_token_probs[None]
    batch_size, num_layers, _ = next_token_probs.shape

    def top_tokens(probs: mx.array) -> tuple:
        ids = mx.argsort(-probs, axis=-1)[:, :k]
        top_probs = mx.take_along_axis(probs, ids, axis=-1).tolist()
        top_ids = [[str(t) for t in layer] for layer in ids.tolist()]
        top_strings = [
            ["'" + tokenizer.convert_ids_to_tokens(t) + "'" for t in layer]
            for layer in ids.tolist()
        ]
        hover = [
            [f"ID: {i}<br>Token: {s}" for i, s in zip(layer_ids, layer_strings)]
            for layer_ids, layer_strings in zip(top_ids, top_strings)
        ]
        return top_probs, top_strings, top_ids, hover

    n_cols = min(3, batch_size)
    n_rows = math.ceil(batch_size / n_cols)
    fig = make_subplots(rows=n_rows, cols=n_cols, vertical_spacing=0.1, horizontal_spacing=0.05)
    for batch_idx in range(batch_size):
        top_probs, top_strings, top_ids, hover = top_tokens(next_token_probs[batch_idx])
        row, col = batch_idx // n_cols + 1, batch_idx % n_cols + 1
        fig.add_trace(
            go.Heatmap(
                z=top_probs,
                x=list(range(k)),
                y=list(range(num_layers)),
                text=top_ids if use_token_ids else top_strings,
                texttemplate="%{text}",
                colorscale="RdBu_r",
                colorbar=dict(title="Probability", thickness=15, len=0.9),
                hovertext=hover,
                hovertemplate="Layer: %{y}<br>%{hovertext}<br>Probability: %{z}<extra></extra>",
            ),
            row=row,
            col=col,
        )
        fig.update_traces(zmin=0, zmax=1)
        fig.update_xaxes(title_text="Tokens", row=row, col=col)
        fig.update_yaxes(title_text="Layers", row=row, col=col)
    fig.update_layout(
        title=title or f"Top {k} Tokens Heatmap",
        height=height * n_rows,
        width=width * n_cols,
        showlegend=False,
    )

    if file:
        file = Path(file)
        if file.suffix != ".html":
            fig.write_image(file, scale=3)
        if save_html or file.suffix == ".html":
            fig.write_html(file if file.suffix == ".html" else file.with_suffix(".html"))
    fig.show()
    return fig


def prompts_to_df(prompts: List[Prompt], tokenizer: Any = None):
    """A pandas DataFrame with each prompt's text, target strings and (with a tokenizer) target tokens."""
    import pandas as pd

    table = {}
    for i, prompt in enumerate(prompts):
        table[i] = {"prompt": prompt.prompt}
        for target, string in prompt.target_strings.items():
            table[i][target + "_string"] = string
        if tokenizer is not None:
            for target, tokens in prompt.target_tokens.items():
                table[i][target + "_tokens"] = tokenizer.convert_ids_to_tokens(tokens)
    return pd.DataFrame.from_dict(table)
