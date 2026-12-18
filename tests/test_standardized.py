"""
nnterp-compatible standardized names (layers_output[i], mlps_input[i], ...).

Every accessor is checked against an independent source: the activations the
trace records under the model's own module names, or the equivalent
``interventions=`` entry for writes. Helpers (steer, skip_layer,
next_token_probs, attention_probabilities) are checked against their
definitions. Load-time validation must flag wrong mappings.
"""

import mlx.core as mx
import mlx.nn as nn
import pytest

from _tiny_models import (
    ALL_ARCHS,
    TOKENS,
    FakeTokenizer,
    embedding_key,
    layer_key,
    make_tiny_model,
    short_layer_key,
)
from mlxterp import InterpretableModel
from mlxterp import interventions as iv
from mlxterp.standardized import RenameConfig, RenamingError

CORRUPTED = mx.array([[11, 12, 13, 3, 7, 2, 8, 4, 6, 10]])
ATTN = {"gpt2": "attn"}


def _model(arch, **kwargs):
    return InterpretableModel(make_tiny_model(arch), tokenizer=FakeTokenizer(), **kwargs)


def _attn_key(arch, i):
    return f"{layer_key(arch, i)}.{ATTN.get(arch, 'self_attn')}"


def _mlp_key(arch, i):
    return f"{layer_key(arch, i)}.mlp"


# ---------------------------------------------------------------------------
# name resolution and configuration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arch", ALL_ARCHS)
def test_names_resolve_to_the_models_modules(arch):
    model = _model(arch)
    names = model._standard_names
    n = len(model.layers)
    assert model.num_layers == n
    assert names.layers == [layer_key(arch, i) for i in range(n)]
    assert names.attentions == [_attn_key(arch, i) for i in range(n)]
    assert names.mlps == [_mlp_key(arch, i) for i in range(n)]
    assert names.embed_tokens == embedding_key(arch)
    assert model.hidden_size == 64 and model.num_heads == 4
    assert model.renaming_report["validated"] and not model.renaming_report["problems"]


def test_vocab_size_is_the_models_not_the_tokenizers():
    # HuggingFace tokenizers report vocab_size without added special tokens
    model = InterpretableModel(make_tiny_model("llama"), tokenizer=FakeTokenizer(vocab_size=120))
    assert model.vocab_size == 128


def test_self_attn_alias_reaches_gpt2_attn():
    model = _model("gpt2")
    with model.trace(TOKENS) as trace:
        out = model.layers[0].self_attn.output.save()
    assert mx.array_equal(out, trace.activations["model.model.h.0.attn"])


# ---------------------------------------------------------------------------
# reading
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arch", ALL_ARCHS)
def test_outputs_equal_recorded_activations(arch):
    model = _model(arch)
    with model.trace(TOKENS) as trace:
        emb = model.token_embeddings.save()
        values = [
            (
                model.attentions_output[i].save(),
                model.mlps_output[i].save(),
                model.layers_output[i].save(),
            )
            for i in range(model.num_layers)
        ]
        logits = model.logits.save()
    acts = trace.activations
    assert mx.array_equal(emb, acts[embedding_key(arch)])
    for i, (attn, mlp, block) in enumerate(values):
        assert mx.array_equal(attn, acts[_attn_key(arch, i)])
        assert mx.array_equal(mlp, acts[_mlp_key(arch, i)])
        assert mx.array_equal(block, acts[layer_key(arch, i)])
    assert mx.array_equal(logits, trace.output)


def test_negative_layer_index():
    model = _model("llama")
    with model.trace(TOKENS) as trace:
        last = model.layers_output[-1].save()
    assert mx.array_equal(last, trace.activations[layer_key("llama", 2)])
    with pytest.raises(IndexError):
        with model.trace(TOKENS):
            _ = model.layers_output[3]


@pytest.mark.parametrize("arch", ("llama", "qwen3"))
def test_sublayer_inputs_are_the_pre_norm_outputs(arch):
    # pre-norm blocks: attention reads input_layernorm(h), the MLP reads
    # post_attention_layernorm(h + attn)
    model = _model(arch)
    with model.trace(TOKENS) as trace:
        attn_in = model.attentions_input[1].save()
        mlp_in = model.mlps_input[1].save()
    assert mx.array_equal(attn_in, trace.activations[f"{layer_key(arch, 1)}.input_layernorm"])
    assert mx.array_equal(
        mlp_in, trace.activations[f"{layer_key(arch, 1)}.post_attention_layernorm"]
    )


@pytest.mark.parametrize("arch", ("llama", "llama_untied", "qwen3", "gemma3_text", "gpt2"))
def test_project_on_vocab_of_last_layer_is_the_logits(arch):
    model = _model(arch)
    with model.trace(TOKENS):
        h = model.layers_output[-1].save()
        logits = model.logits.save()
    assert mx.allclose(model.project_on_vocab(h), logits, atol=1e-5, rtol=1e-5)


def test_next_token_probs_use_the_last_real_token_of_each_prompt():
    model = _model("llama")
    prompts = ["ab", "abcdef"]
    with model.trace(prompts):
        batched = model.next_token_probs.save()
    for b, prompt in enumerate(prompts):
        with model.trace(prompt):
            single = model.next_token_probs.save()
        assert mx.allclose(batched[b], single[0], atol=1e-6, rtol=1e-5), prompt
    assert mx.allclose(batched.sum(axis=-1), mx.ones((2,)), atol=1e-5)


def test_input_ids_and_attention_mask():
    model = _model("llama")
    with model.trace(["ab", "abcd"]):
        ids = model.input_ids
        mask = model.attention_mask
        size = model.input_size
    assert size == (2, 5)
    assert mask.tolist() == [[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]]
    assert ids[0, :3].tolist() == FakeTokenizer().encode("ab")


# ---------------------------------------------------------------------------
# writing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arch", ("llama", "gpt2", "gemma2", "gemma3_text"))
@pytest.mark.parametrize("kind", ("layers", "attentions", "mlps"))
def test_output_assignment_equals_intervention(arch, kind):
    model = _model(arch)
    key = {"layers": layer_key, "attentions": _attn_key, "mlps": _mlp_key}[kind](arch, 1)
    with model.trace(TOKENS) as clean:
        pass
    clean_act = clean.activations[key]
    with model.trace(CORRUPTED, interventions={key: iv.replace_with(clean_act)}):
        expected = model.logits.save()
    with model.trace(CORRUPTED):
        getattr(model, f"{kind}_output")[1] = clean_act
        patched = model.logits.save()
    assert mx.array_equal(patched, expected)


@pytest.mark.parametrize("arch", ("llama", "gpt2", "gemma2"))
def test_token_embeddings_assignment_equals_intervention(arch):
    model = _model(arch)
    mx.random.seed(2)
    noise = mx.random.normal((1, TOKENS.shape[1], 64)) * 0.1
    with model.trace(TOKENS) as clean:
        pass
    noisy = clean.activations[embedding_key(arch)] + noise
    with model.trace(TOKENS, interventions={embedding_key(arch): iv.replace_with(noisy)}):
        expected = model.logits.save()
    with model.trace(TOKENS):
        model.token_embeddings = model.token_embeddings + noise
        corrupted = model.logits.save()
    assert mx.array_equal(corrupted, expected)


@pytest.mark.parametrize("accessor", ("attentions", "mlps"))
def test_writing_a_module_accessor_raises(accessor):
    model = _model("llama")
    with pytest.raises(ValueError, match=f"{accessor}_input/output"):
        with model.trace(TOKENS):
            getattr(model, accessor)[0] = mx.zeros((1,))


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def test_steer_equals_add_vector_and_sorts_layers():
    model = _model("llama")
    vector = mx.linspace(-1, 1, 64)
    with model.trace(
        TOKENS,
        interventions={
            "layers.0": iv.add_vector(0.5 * vector),
            "layers.2": iv.add_vector(0.5 * vector),
        },
    ):
        expected = model.logits.save()
    with model.trace(TOKENS):
        model.steer(layers=[2, 0], steering_vector=vector, factor=0.5)
        steered = model.logits.save()
    assert mx.allclose(steered, expected, atol=1e-6, rtol=1e-6)


def test_steer_at_token_positions():
    model = _model("llama")
    vector = mx.linspace(-1, 1, 64)
    positions = [2, 5]

    def add_at_positions(x):
        mask = mx.zeros((x.shape[1],)).at[mx.array(positions)].add(1.0)[None, :, None]
        return x + mask * vector

    with model.trace(TOKENS, interventions={"layers.1": add_at_positions}):
        expected = model.logits.save()
    with model.trace(TOKENS):
        model.steer(layers=1, steering_vector=vector, token_positions=positions)
        steered = model.logits.save()
    assert mx.allclose(steered, expected, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("arch", ("llama", "gemma2"))
def test_skip_layer_makes_it_the_identity(arch):
    model = _model(arch)
    with model.trace(TOKENS) as clean:
        pass
    resid_pre_1 = clean.activations[layer_key(arch, 0)]
    with model.trace(
        TOKENS, interventions={short_layer_key(arch, 1): iv.replace_with(resid_pre_1)}
    ):
        expected = model.logits.save()
    with model.trace(TOKENS):
        model.skip_layer(1)
        skipped = model.logits.save()
    assert mx.array_equal(skipped, expected)


def test_skip_layers_with_a_value():
    model = _model("llama")
    value = mx.ones((1, TOKENS.shape[1], 64))
    with model.trace(
        TOKENS,
        interventions={"layers.1": iv.replace_with(value), "layers.2": iv.replace_with(value)},
    ):
        expected = model.logits.save()
    with model.trace(TOKENS):
        model.skip_layers(1, 2, skip_with=value)
        skipped = model.logits.save()
    assert mx.array_equal(skipped, expected)


def test_skipping_a_layer_that_already_ran_raises():
    model = _model("llama")
    # skip_layer first reads the layer's input, which the forward pass has passed
    with pytest.raises(RuntimeError, match="already passed"):
        with model.trace(TOKENS):
            _ = model.layers_output[2]
            model.skip_layer(1)
    # with an explicit value, skipping itself is refused
    with pytest.raises(RuntimeError, match="already run"):
        with model.trace(TOKENS):
            _ = model.layers_output[2]
            model.skip_layer(1, skip_with=mx.zeros((1, TOKENS.shape[1], 64)))


@pytest.mark.parametrize("arch", ("llama", "qwen3", "gemma2", "gemma3_text"))
def test_attention_probabilities_read(arch):
    model = _model(arch)
    with model.trace(TOKENS) as trace:
        probs = model.attention_probabilities[1].save()
    assert probs.shape == (1, 4, TOKENS.shape[1], TOKENS.shape[1])
    assert mx.array_equal(probs, trace.activations[f"{_attn_key(arch, 1)}.attention_weights"])
    assert mx.allclose(probs.sum(axis=-1), mx.ones(probs.shape[:-1]), atol=1e-5)


@pytest.mark.parametrize("arch", ("llama", "gemma2"))
def test_attention_probabilities_write_matches_manual_recombination(arch):
    model = _model(arch)
    L = TOKENS.shape[1]
    causal = mx.tril(mx.ones((L, L)))
    uniform = mx.broadcast_to(
        (causal / causal.sum(axis=-1, keepdims=True))[None, None], (1, 4, L, L)
    )

    with model.trace(TOKENS) as clean:
        pass
    attn = make_tiny_model(arch).model.layers[1].self_attn  # same seed, same weights
    values = (
        clean.activations[f"{_attn_key(arch, 1)}.v_proj"].reshape(1, L, 2, 16).transpose(0, 2, 1, 3)
    )
    values = mx.repeat(values, 2, axis=1)
    manual = attn.o_proj((uniform @ values).transpose(0, 2, 1, 3).reshape(1, L, -1))

    with model.trace(TOKENS, interventions={_attn_key(arch, 1): iv.replace_with(manual)}):
        expected = model.logits.save()
    with model.trace(TOKENS):
        model.attention_probabilities[1] = uniform
        edited = model.logits.save()
    assert mx.allclose(edited, expected, atol=1e-5, rtol=1e-5)
    assert not mx.allclose(edited, clean.output)  # the edit has an effect (nnterp's check)


def test_attention_probabilities_read_without_edit_changes_nothing():
    model = _model("llama")
    with model.trace(TOKENS) as plain:
        pass
    with model.trace(TOKENS, cache=False):
        probs = model.attention_probabilities[1]
        model.attention_probabilities[1] = probs * 1.0
        out = model.logits.save()
    assert mx.allclose(out, plain.output, atol=1e-6, rtol=1e-6)


def test_attention_probabilities_unavailable_for_fused_attention():
    model = _model("gpt2")
    assert not model.attn_probs_available
    with pytest.raises(RenamingError):
        with model.trace(TOKENS):
            _ = model.attention_probabilities[0]


# ---------------------------------------------------------------------------
# point interventions and model.run (synchronous, differentiable)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arch", ("llama", "gpt2", "gemma2"))
def test_input_point_intervention_equals_input_assignment(arch):
    model = _model(arch)
    value = mx.ones((1, TOKENS.shape[1], 64)) * 0.3
    with model.trace(TOKENS):
        model.layers_input[1] = value
        expected = model.logits.save()
    with model.trace(TOKENS, interventions={(layer_key(arch, 1), "input"): iv.replace_with(value)}):
        actual = model.logits.save()
    assert mx.array_equal(actual, expected)


def test_unknown_input_point_raises():
    model = _model("llama")
    with pytest.raises(ValueError, match="layers.1.atn"):
        with model.trace(TOKENS, interventions={("layers.1.atn", "input"): iv.zero_out}):
            pass


@pytest.mark.parametrize("arch", ("llama", "gpt2", "gemma2"))
def test_run_reads_equal_accessor_reads(arch):
    model = _model(arch)
    with model.trace(TOKENS):
        pre0 = model.layers_input[0].save()
        mlp_in = model.mlps_input[1].save()
        post = model.layers_output[1].save()
        logits = model.logits.save()
    out = model.run(TOKENS, read=["resid_pre.0", "mlps_input.1", "layers_output.1"])
    assert mx.array_equal(out["resid_pre.0"], pre0)
    assert mx.array_equal(out["mlps_input.1"], mlp_in)
    assert mx.array_equal(out["layers_output.1"], post)
    assert mx.array_equal(out["logits"], logits)


def test_run_writes_equal_accessor_writes():
    model = _model("llama")
    value = mx.ones((1, TOKENS.shape[1], 64)) * 0.3
    with model.trace(TOKENS):
        model.layers_input[1] = value
        model.mlps_output[2] = model.mlps_output[2] * 2.0
        expected = model.logits.save()
    out = model.run(
        TOKENS,
        write={"layers_input.1": value, "mlps_output.2": lambda x: x * 2.0},
        read=["layers_input.1"],
    )
    assert mx.array_equal(out["logits"], expected)
    assert mx.array_equal(out["layers_input.1"], value)  # reads see the written value


def test_run_is_differentiable():
    model = _model("llama")
    direction = mx.random.normal((1, TOKENS.shape[1], 64))

    def metric(scale):
        out = model.run(TOKENS, write={"layers_input.1": lambda x: x + scale * direction})
        return out["logits"][0, -1, 5]

    grad = mx.grad(metric)(mx.array(0.0)).item()
    h = 1e-2
    central = (metric(mx.array(h)).item() - metric(mx.array(-h)).item()) / (2 * h)
    assert grad == pytest.approx(central, rel=1e-2, abs=1e-4)


def test_run_rejects_unknown_names():
    model = _model("llama")
    with pytest.raises(ValueError, match="Unknown component"):
        model.run(TOKENS, read=["mlp.no_such_proj.0"])
    with pytest.raises(ValueError, match="Cannot parse"):
        model.run(TOKENS, read=["layers_output"])


# ---------------------------------------------------------------------------
# RenameConfig and load-time validation
# ---------------------------------------------------------------------------


class _Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.mixer = nn.Linear(d, d)
        self.dense = nn.Linear(d, d)

    def __call__(self, x):
        x = x + self.mixer(x)
        return x + self.dense(x)


class _CustomLM(nn.Module):
    def __init__(self, vocab=32, d=16, n=2):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, d)
        self.layers = [_Block(d) for _ in range(n)]
        self.norm = nn.RMSNorm(d)
        self.out_norm = nn.LayerNorm(d)  # a different function than `norm`

    def __call__(self, tokens):
        h = self.embed_tokens(tokens)
        for layer in self.layers:
            h = layer(h)
        return self.embed_tokens.as_linear(self.norm(h))


def test_rename_config_maps_custom_names():
    plain = InterpretableModel(_CustomLM())
    assert plain._standard_names.attentions == [None, None]
    with pytest.raises(RenamingError, match="RenameConfig"):
        with plain.trace(mx.array([[1, 2, 3]])):
            _ = plain.attentions_output[0]

    model = InterpretableModel(
        _CustomLM(), rename_config=RenameConfig(attn_name="mixer", mlp_name="dense")
    )
    with model.trace(mx.array([[1, 2, 3]])) as trace:
        attn = model.attentions_output[0].save()
        mlp = model.mlps_output[1].save()
    assert mx.array_equal(attn, trace.activations["model.layers.0.mixer"])
    assert mx.array_equal(mlp, trace.activations["model.layers.1.dense"])


def test_validation_flags_a_wrong_final_norm():
    with pytest.warns(UserWarning, match="ln_final / lm_head may be mapped"):
        model = InterpretableModel(
            _CustomLM(), rename_config=RenameConfig(ln_final_name="out_norm")
        )
    problems = model.renaming_report["problems"]
    assert any("ln_final.output was not produced" in p for p in problems)
    assert any("project_on_vocab" in p for p in problems)
    # the correct mapping validates cleanly
    assert not InterpretableModel(_CustomLM()).renaming_report["problems"]


def test_validation_raises_if_tracing_changes_the_output(monkeypatch):
    import mlxterp.core.trace as trace_module

    original = trace_module._fresh_handle
    monkeypatch.setattr(
        trace_module,
        "_fresh_handle",
        lambda v: original(v) * 1.001 if isinstance(v, mx.array) else v,
    )
    with pytest.raises(RuntimeError, match="Tracing changed the model output"):
        _model("llama")


def test_validation_can_be_skipped():
    model = _model("llama", check_renaming=False)
    assert model.renaming_report is None
