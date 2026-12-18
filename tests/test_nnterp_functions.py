"""
nnterp's high-level functions (logit_lens, get_token_activations,
collect_token_activations_batched, compute_next_token_probs).

Every result is checked against an independent source: the activations the
trace records under the model's own module names, single-prompt runs (for
right-padded batches), or the definition of the function. Signatures and
shapes follow nnterp 1.3.
"""

import warnings

import mlx.core as mx
import pytest

from _tiny_models import ALL_ARCHS, FakeTokenizer, layer_key, make_tiny_model
from mlxterp import InterpretableModel
from mlxterp import interventions as iv
from mlxterp.interventions import (
    TargetPrompt,
    TargetPromptBatch,
    it_repeat_prompt,
    logit_lens,
    patch_object_attn_lens,
    patchscope_lens,
    repeat_prompt,
)
from mlxterp.nnsight_utils import (
    collect_last_token_activations_session,
    collect_token_activations_batched,
    compute_next_token_probs,
    get_mlp_output,
    get_token_activations,
)
from mlxterp.nnterp import RightPaddingWarning

PROMPTS = ["the eiffel tower", "rome", "a b c d e f"]  # different lengths -> right padding
ATOL = 1e-5


def _model(arch="llama"):
    return InterpretableModel(make_tiny_model(arch), tokenizer=FakeTokenizer())


def _probs(logits):
    return mx.softmax(logits.astype(mx.float32), axis=-1, precise=True)


def _recorded_last_token(model, prompt, layer, arch):
    """Block output at the last token, from the activations recorded under the model's own names."""
    with model.trace(prompt) as trace:
        pass
    return trace.activations[layer_key(arch, layer)][0, -1]


def _model_logits_last(model, prompt):
    with model.trace(prompt) as trace:
        pass
    out = trace.output[0] if isinstance(trace.output, tuple) else trace.output
    return out[0, -1]


# ---------------------------------------------------------------------------
# logit_lens
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arch", ALL_ARCHS)
def test_logit_lens_projects_every_layer_output(arch):
    model = _model(arch)
    probs = logit_lens(model, "hello world")
    assert probs.shape == (1, model.num_layers, model.vocab_size)
    for layer in range(model.num_layers):
        h = _recorded_last_token(model, "hello world", layer, arch)
        assert mx.allclose(probs[0, layer], _probs(model.project_on_vocab(h)), atol=ATOL)


@pytest.mark.parametrize("arch", ALL_ARCHS)
def test_logit_lens_at_the_last_layer_is_the_model_prediction(arch):
    model = _model(arch)
    lens = logit_lens(model, "hello world")[0, -1]
    expected = _probs(_model_logits_last(model, "hello world"))
    if arch == "gemma2":
        # final logit softcapping (tanh) is not part of project_on_vocab, as in
        # nnterp: the ranking is preserved, the probabilities are not
        assert mx.array_equal(mx.argsort(-lens), mx.argsort(-expected))
    else:
        assert mx.allclose(lens, expected, atol=ATOL)


def test_inverse_logit_lens_projects_the_negated_normalized_state():
    model = _model("llama_untied")
    probs, inv = logit_lens(model, "hello world", return_inv_logits=True)
    assert inv.shape == probs.shape
    for layer in range(model.num_layers):
        h = _recorded_last_token(model, "hello world", layer, "llama_untied")
        normed = model.model.model.norm(h)
        assert mx.allclose(inv[0, layer], _probs(model.model.lm_head(-normed)), atol=ATOL)


@pytest.mark.parametrize("arch", ("llama", "gpt2", "gemma3_text"))
def test_logit_lens_on_a_padded_batch_equals_single_prompt_runs(arch):
    model = _model(arch)
    with pytest.warns(RightPaddingWarning):
        batch = logit_lens(model, PROMPTS)
    for i, prompt in enumerate(PROMPTS):
        assert mx.allclose(batch[i], logit_lens(model, prompt)[0], atol=ATOL)


# ---------------------------------------------------------------------------
# get_token_activations
# ---------------------------------------------------------------------------


def test_token_activations_follow_the_requested_layer_order():
    model = _model()
    acts = get_token_activations(model, "hello world", layers=[2, 0, -2])
    assert acts.shape == (3, 1, model.hidden_size)
    for row, layer in zip(acts, (2, 0, 1)):
        assert mx.allclose(
            row[0], _recorded_last_token(model, "hello world", layer, "llama"), atol=ATOL
        )


def test_non_negative_index_is_an_absolute_position():
    model = _model()
    acts = get_token_activations(model, PROMPTS, layers=[1], idx=2)
    with model.trace(PROMPTS) as trace:
        pass
    assert mx.allclose(acts[0], trace.activations[layer_key("llama", 1)][:, 2], atol=ATOL)


@pytest.mark.parametrize("idx", (-1, -2))
def test_negative_index_counts_from_each_prompts_last_real_token(idx):
    model = _model()
    with pytest.warns(RightPaddingWarning):
        acts = get_token_activations(model, PROMPTS, layers=[0, 2], idx=idx)
    for i, prompt in enumerate(PROMPTS):
        single = get_token_activations(model, prompt, layers=[0, 2], idx=idx)
        assert mx.allclose(acts[:, i], single[:, 0], atol=ATOL)


def test_no_padding_warning_when_all_prompts_have_the_same_length():
    model = _model()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RightPaddingWarning)
        get_token_activations(model, ["abcd", "efgh"])
        get_token_activations(model, "hello")


def test_negative_index_beyond_a_short_prompt_raises():
    model = _model()
    with pytest.raises(IndexError), pytest.warns(RightPaddingWarning):
        get_token_activations(model, ["a", "a much longer prompt"], idx=-5)


def test_custom_get_activations():
    model = _model()
    acts = get_token_activations(model, "hello world", layers=[1], get_activations=get_mlp_output)
    with model.trace("hello world") as trace:
        pass
    assert mx.allclose(acts[0, 0], trace.activations["model.model.layers.1.mlp"][0, -1], atol=ATOL)


def test_reading_inside_an_open_trace_equals_a_separate_run():
    model = _model()
    with model.trace(PROMPTS) as tracer:
        with pytest.warns(RightPaddingWarning):
            inside = get_token_activations(model, layers=[0, 1, 2], tracer=tracer)
    with pytest.warns(RightPaddingWarning):
        separate = get_token_activations(model, PROMPTS, layers=[0, 1, 2])
    assert mx.allclose(inside, separate, atol=ATOL)


def test_prompts_or_tracer_required():
    with pytest.raises(ValueError):
        get_token_activations(_model())


# ---------------------------------------------------------------------------
# batched collection and next-token probabilities
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("batch_size", (1, 2, 3))
def test_batched_collection_equals_one_batch(batch_size):
    model = _model()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RightPaddingWarning)
        full = get_token_activations(model, PROMPTS)
        batched = collect_token_activations_batched(model, PROMPTS, batch_size)
        session = collect_last_token_activations_session(model, PROMPTS, batch_size)
    assert batched.shape == (model.num_layers, len(PROMPTS), model.hidden_size)
    assert mx.allclose(batched, full, atol=ATOL) and mx.allclose(session, full, atol=ATOL)


def test_next_token_probs_at_each_prompts_last_real_token():
    model = _model()
    with pytest.warns(RightPaddingWarning):
        probs = compute_next_token_probs(model, PROMPTS)
    assert probs.shape == (len(PROMPTS), model.vocab_size)
    for i, prompt in enumerate(PROMPTS):
        assert mx.allclose(probs[i], _probs(_model_logits_last(model, prompt)), atol=ATOL)
    with model.trace(PROMPTS):
        in_trace = model.next_token_probs
    assert mx.allclose(probs, in_trace, atol=ATOL)


# ---------------------------------------------------------------------------
# patchscopes
# ---------------------------------------------------------------------------


def _patched_next_token_probs(model, prompt, key, position, value):
    """Reference: the same patch through the thread-free ``interventions=`` mechanism."""

    def patch(x):
        x = mx.array(x)
        x[:, position] = value
        return x

    with model.trace(prompt, interventions={key: patch}) as trace:
        pass
    logits = trace.output[0] if isinstance(trace.output, tuple) else trace.output
    return _probs(logits[0, -1])


def test_repeat_prompt_is_the_patchscopes_identity_prompt():
    target = repeat_prompt()
    assert target == TargetPrompt("king king\n1135 1135\nhello hello\n?", -1)
    assert repeat_prompt(
        ["a", "b"], rel="=", sep=";", placeholder="_", index_to_patch=3
    ) == TargetPrompt("a=a;b=b;_", 3)


def test_it_repeat_prompt_continues_the_assistant_message():
    class ChatTokenizer:
        def apply_chat_template(self, chat, **kwargs):
            self.chat, self.kwargs = chat, kwargs
            return "|".join(f"{m['role']}:{m['content']}" for m in chat)

    tokenizer = ChatTokenizer()
    target = it_repeat_prompt(tokenizer)
    assert target.index_to_patch == -1
    assert [m["role"] for m in tokenizer.chat] == [
        "system",
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert tokenizer.chat[-1]["content"] == repeat_prompt().prompt
    assert tokenizer.kwargs == dict(
        tokenize=False, continue_final_message=True, add_special_tokens=False
    )


def test_target_prompt_batch_constructors():
    batch = TargetPromptBatch.from_prompts(["a", "b"], [1, -1])
    assert len(batch) == 2 and list(batch) == [TargetPrompt("a", 1), TargetPrompt("b", -1)]
    assert TargetPromptBatch.auto(TargetPrompt("x", 2), 3).prompts == ["x"] * 3
    assert TargetPromptBatch.auto([TargetPrompt("x", 2)], 1).index_to_patch.tolist() == [2]
    with pytest.raises(ValueError):
        TargetPromptBatch.auto("a string", 1)  # rejected, as in nnterp's code


@pytest.mark.parametrize("arch", ("llama", "gpt2", "gemma3_text"))
def test_patchscope_lens_equals_the_same_patch_by_intervention(arch):
    model = _model(arch)
    target = TargetPrompt("x y z w", 2)
    probs = patchscope_lens(model, "hello world", target, layers=[0, 2])
    assert probs.shape == (1, 2, model.vocab_size)
    for i, layer in enumerate((0, 2)):
        h = _recorded_last_token(model, "hello world", layer, arch)
        expected = _patched_next_token_probs(model, target.prompt, layer_key(arch, layer), 2, h)
        assert mx.allclose(probs[0, i], expected, atol=ATOL)
    # the patch changes the prediction (otherwise the comparison above would be vacuous)
    assert not mx.allclose(
        probs[0, 0], compute_next_token_probs(model, target.prompt)[0], atol=1e-3
    )


def test_patching_a_prompt_with_its_own_state_changes_nothing():
    model = _model()
    probs = patchscope_lens(model, "hello world", TargetPrompt("hello world", -1))
    unpatched = compute_next_token_probs(model, "hello world")[0]
    for layer in range(model.num_layers):
        assert mx.allclose(probs[0, layer], unpatched, atol=ATOL)


def test_patchscope_on_padded_targets_equals_single_runs():
    model = _model()
    targets = [
        TargetPrompt("a long target prompt", -2),
        TargetPrompt("short", -1),
        TargetPrompt("mid one", 1),
    ]
    sources = ["one", "two two two", "three"]
    with pytest.warns(RightPaddingWarning):
        batch = patchscope_lens(model, sources, targets)
    for i, (source, target) in enumerate(zip(sources, targets)):
        assert mx.allclose(batch[i], patchscope_lens(model, source, target)[0], atol=ATOL)


def test_patchscope_latents_equal_source_prompts():
    model = _model()
    latents = get_token_activations(model, ["hello", "world"], layers=[1, 2])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RightPaddingWarning)
        from_prompts = patchscope_lens(model, ["hello", "world"], layers=[1, 2])
    assert mx.allclose(
        patchscope_lens(model, latents=latents, layers=[1, 2]), from_prompts, atol=ATOL
    )
    with pytest.raises(ValueError):
        patchscope_lens(model, ["hello", "world"], latents=latents, layers=[1, 2])
    with pytest.raises(ValueError):
        patchscope_lens(model, ["hello"], [TargetPrompt("a", -1)] * 2)


def test_patch_object_attn_lens_equals_the_same_patch_by_intervention():
    model = _model()
    source, target = "hello world", "x y z w"
    probs = patch_object_attn_lens(model, source, target, attn_idx_patch=3, num_patches=2)
    assert probs.shape == (1, model.num_layers, model.vocab_size)
    # attention input of block l = input_layernorm(output of block l - 1), from recorded activations
    with model.trace(source) as trace:
        pass
    blocks = model.model.model.layers

    def source_attn_input(l):
        return blocks[l].input_layernorm(trace.activations[layer_key("llama", l - 1)])[0, -1]

    def patch(value):
        def fn(x):
            x = mx.array(x)
            x[:, 3] = value
            return x

        return fn

    # the lens at layer 1 patches the attention inputs of layers 1 and 2
    keys = {
        (f"{layer_key('llama', l)}.self_attn", "input"): patch(source_attn_input(l)) for l in (1, 2)
    }
    with model.trace(target, interventions=keys) as ref:
        pass
    logits = ref.output[0] if isinstance(ref.output, tuple) else ref.output
    assert mx.allclose(probs[0, 1], _probs(logits[0, -1]), atol=ATOL)
    assert not mx.allclose(probs[0, 1], compute_next_token_probs(model, target)[0], atol=1e-3)


def test_patch_object_attn_lens_with_its_own_state_changes_nothing():
    model = _model()
    probs = patch_object_attn_lens(model, "hello world", "hello world", attn_idx_patch=-1)
    unpatched = compute_next_token_probs(model, "hello world")[0]
    assert all(mx.allclose(probs[0, l], unpatched, atol=ATOL) for l in range(model.num_layers))


# ---------------------------------------------------------------------------
# API compatibility
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "call",
    (
        lambda m: logit_lens(m, "a", remote=True),
        lambda m: get_token_activations(m, "a", remote=True),
        lambda m: collect_token_activations_batched(m, ["a"], 1, remote=True),
        lambda m: compute_next_token_probs(m, "a", remote=True),
    ),
)
def test_remote_execution_is_not_supported(call):
    with pytest.raises(NotImplementedError, match="NDIF"):
        call(_model())


def test_intervention_functions_remain_available_on_the_interventions_module():
    for name in ("zero_out", "scale", "add_vector", "replace_with", "clamp", "noise", "compose"):
        assert callable(getattr(iv, name))
    model = _model()
    with model.trace("hello", interventions={"layers.0": iv.scale(0.0)}) as trace:
        pass
    assert mx.all(trace.activations[layer_key("llama", 0)] == 0).item()
