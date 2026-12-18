"""
Load-time validation of the standardized names (nnterp's check_model_renaming).

Runs a few short forward passes on dummy tokens and checks:

1. Tracing is invisible: the traced logits equal the bare model's logits.
   A violation is a defect in mlxterp itself, so it raises.
2. Shapes (as nnterp's ``check_io``): token embeddings, block / attention /
   MLP inputs and outputs and the final norm output are (batch, seq, hidden);
   logits and ``lm_head.output`` are (batch, seq, vocab).
3. The residual stream is a chain: ``layers_input[i + 1] == layers_output[i]``.
   Recorded per layer; architectures may legitimately differ (it is the
   condition under which ``resid_pre[i]`` and ``resid_post[i - 1]`` are the
   same thing).
4. The logit lens is consistent: ``project_on_vocab(layers_output[-1])``
   equals the logits (after the model's final logit softcapping, if any).
   This catches a wrong ``ln_final`` / ``lm_head`` mapping, which nnterp does
   not check.
5. Attention probabilities (layer 0) sum to one and reproduce the attention
   output; otherwise they are disabled for the model.

Checks 2-5 warn instead of raising, so that any MLX model still loads; the
results are returned (and stored as ``model.renaming_report``).
"""

import warnings
from typing import Any, Dict, Optional

import mlx.core as mx

from .core.interleave import MissedPointError
from .core.trace import TIED_HEAD_SUFFIX
from .standardized import RenamingError

N_DUMMY_TOKENS = 8


def _max_abs(a: mx.array, b: mx.array) -> float:
    return mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))).item()


def _close(a: mx.array, b: mx.array, rtol: float = 1e-4) -> bool:
    """Equal up to float32 round-off, relative to the magnitude of ``b``."""
    scale = max(mx.max(mx.abs(b.astype(mx.float32))).item(), 1e-6)
    return _max_abs(a, b) <= rtol * scale


def _dummy_tokens(model: Any) -> Optional[mx.array]:
    vocab = model.vocab_size
    if model._standard_names.embed_tokens is None or not vocab:
        return None
    return (mx.arange(1, N_DUMMY_TOKENS + 1) % vocab)[None]


def _final_softcap(model: Any) -> Optional[float]:
    args = getattr(model.model, "args", None)
    value = getattr(args, "final_logit_softcapping", None) if args is not None else None
    return float(value) if value else None


def check_model_renaming(model: Any) -> Dict[str, Any]:
    """Validate the standardized names of ``model``; returns a report (see module docstring)."""
    report: Dict[str, Any] = {"validated": False}
    tokens = _dummy_tokens(model)
    if tokens is None:
        report["skipped"] = "no token embedding found; model inputs unknown"
        return report

    try:
        bare = model.model(tokens)
    except Exception as e:  # the model needs other inputs than token ids
        report["skipped"] = f"model does not run on dummy token ids: {e}"
        return report
    if isinstance(bare, tuple):
        bare = bare[0]

    problems = []

    # 1. tracing is invisible; also collects all recorded outputs
    with model.trace(tokens) as trace:
        pass
    logits = trace.output[0] if isinstance(trace.output, tuple) else trace.output
    report["trace_vs_model_max_abs"] = _max_abs(logits, bare)
    if not mx.array_equal(logits, bare):
        raise RuntimeError(
            "Tracing changed the model output (max abs difference "
            f"{report['trace_vs_model_max_abs']:.3g}). This is a defect in mlxterp's "
            "module wrapping for this model; please report it."
        )

    names = model._standard_names
    acts = trace.activations
    hidden, vocab = model.hidden_size, model.vocab_size
    batch, seq = tokens.shape

    # 2. shapes of everything nnterp checks
    def values_of_inputs():
        """Inputs are not recorded; read them with interleaved traces (in execution order)."""
        found = {}
        with model.trace(tokens, cache=False):
            for i in range(model.num_layers):
                found[f"layers_input[{i}]"] = model.layers_input[i]
        for kind, accessor, name in (
            ("attention", model.attentions_input, names.attentions[0]),
            ("mlp", model.mlps_input, names.mlps[0]),
        ):
            if name is not None:
                with model.trace(tokens, cache=False):
                    found[f"{kind}_input[0]"] = accessor[0]
        return found

    inputs = values_of_inputs()
    shaped = {
        "token_embeddings": acts.get(names.embed_tokens),
        "layers_input[0]": inputs.get("layers_input[0]"),
        "layers_output[0]": acts.get(names.layers[0]),
        "ln_final.output": acts.get(names.ln_final) if names.ln_final else None,
    }
    if names.attentions[0] is not None:
        shaped["attentions_input[0]"] = inputs.get("attention_input[0]")
        shaped["attentions_output[0]"] = acts.get(names.attentions[0])
    if names.mlps[0] is not None:
        shaped["mlps_input[0]"] = inputs.get("mlp_input[0]")
        shaped["mlps_output[0]"] = acts.get(names.mlps[0])
    shapes = {}
    for label, value in shaped.items():
        value = value[0] if isinstance(value, tuple) else value
        shapes[label] = None if value is None else tuple(value.shape)
        if value is None:
            problems.append(
                f"{label} was not produced: its module was not called in the forward pass"
            )
        elif hidden is not None and shapes[label] != (batch, seq, hidden):
            problems.append(f"{label} has shape {shapes[label]}, expected {(batch, seq, hidden)}")
    shapes["logits"] = tuple(logits.shape)
    if vocab is not None and shapes["logits"] != (batch, seq, vocab):
        problems.append(f"logits have shape {shapes['logits']}, expected {(batch, seq, vocab)}")
    head_key = names.lm_head or (
        names.embed_tokens + TIED_HEAD_SUFFIX if names.embed_tokens else None
    )
    head = acts.get(head_key) if head_key else None
    head = head[0] if isinstance(head, tuple) else head
    shapes["lm_head.output"] = None if head is None else tuple(head.shape)
    if head is None:
        problems.append(
            "lm_head.output was not produced: the output projection is neither a module nor "
            "embed_tokens.as_linear; pass lm_head_name in a RenameConfig"
        )
    elif vocab is not None and shapes["lm_head.output"] != (batch, seq, vocab):
        problems.append(
            f"lm_head.output has shape {shapes['lm_head.output']}, expected {(batch, seq, vocab)}"
        )
    report["shapes"] = shapes

    # 3. residual-stream chain
    chain = []
    for i in range(model.num_layers - 1):
        nxt = inputs.get(f"layers_input[{i + 1}]")
        prev = acts.get(names.layers[i])
        chain.append(bool(nxt is not None and prev is not None and mx.array_equal(nxt, prev)))
    report["residual_chain"] = chain

    # 4. logit lens consistency
    last = acts.get(names.layers[-1])
    last = last[0] if isinstance(last, tuple) else last
    lens = model.project_on_vocab(last)
    softcap = _final_softcap(model)
    if softcap:
        lens = mx.tanh(lens / softcap) * softcap
    report["lens_vs_logits_max_abs"] = _max_abs(lens, logits)
    report["final_logit_softcapping"] = softcap
    if not _close(lens, logits):
        problems.append(
            "project_on_vocab(layers_output[-1]) differs from the logits by "
            f"{report['lens_vs_logits_max_abs']:.3g}: ln_final / lm_head may be mapped to the "
            "wrong modules, or the model post-processes its logits (logit lens results would "
            "not match the model's own predictions)"
        )

    # 5. attention probabilities
    if model.attn_probs_available:
        try:
            with model.trace(tokens, cache=False):
                probs = model.attention_probabilities[0].save()
            sums_to_one = _close(probs.sum(axis=-1), mx.ones(probs.shape[:-1]), rtol=1e-4)
            error = trace.attention_weight_errors.get(names.attentions[0])
            faithful = error is not None and error.item() < 1e-3
            report["attention_probabilities"] = {
                "shape": tuple(probs.shape),
                "sums_to_one": sums_to_one,
                "reconstruction_error": None if error is None else error.item(),
            }
            if not (sums_to_one and faithful) or probs.shape[:2] != (batch, model.num_heads):
                raise RenamingError(
                    f"attention probabilities failed checks: {report['attention_probabilities']}"
                )
        except (RenamingError, MissedPointError) as e:
            model._attn_probs_available = False
            problems.append(f"attention probabilities disabled: {e}")

    report["problems"] = problems
    report["validated"] = True
    if problems:
        warnings.warn(
            "Standardized names of this model may be wrong:\n  - "
            + "\n  - ".join(problems)
            + "\nSee model.renaming_report; pass a RenameConfig to fix the mapping, or "
            "check_renaming=False to skip this check.",
            stacklevel=3,
        )
    return report
