"""
model.generate (KV cache, interventions per step) and patchscope_generate.

Every result is checked against an independent reference: the plain model
run on the whole text (no cache, no mlxterp), greedy decoding by full
recomputation, mlx-lm's own generate_step, and patches applied through the
thread-free ``interventions=`` path of ``model.trace`` at the same absolute
position. Because attention is causal, a patch in the prompt pass of a cached
generation must equal recomputing the whole text with the patch at every step.
"""

import mlx.core as mx
import pytest

from _tiny_models import ALL_ARCHS, TOKENS, FakeTokenizer, layer_key, make_tiny_model
from mlxterp import InterpretableModel
from mlxterp.core.interleave import MissedPointError
from mlxterp.core.proxy import TraceContext
from mlxterp.interventions import TargetPrompt, patchscope_generate

PROMPT = TOKENS[0].tolist()
P = len(PROMPT)
OTHER = [1, 4, 4, 11, 12, 6, 3, 9, 20, 5]  # same length as PROMPT
N = 12
RTOL = 1e-5  # relative to the largest logit; float32 tiny models


def _model(arch="llama"):
    return InterpretableModel(
        make_tiny_model(arch), tokenizer=FakeTokenizer(), check_renaming=False
    )


def _rel(a, b):
    return (mx.max(mx.abs(a - b)) / (mx.max(mx.abs(b)) + 1e-12)).item()


def _width(model):
    return model.hidden_size


def _vector(model, seed=1, scale=3.0):
    return mx.random.normal((_width(model),), key=mx.random.key(seed)) * scale


def _reference_logits(model, tokens, steps, interventions=None):
    """Teacher-forced: last-position logits of every prefix tokens[:P + i], full recompute."""
    out = []
    for i in range(steps):
        with model.trace(
            mx.array([tokens[: P + i]]), interventions=interventions, cache=False
        ) as t:
            pass
        out.append(t.output[0, -1])
    return mx.stack(out)


def _reference_tokens(model, prompt, steps, interventions=None, eos=None):
    """Greedy decoding by recomputing the whole text at every step (no cache)."""
    tokens = list(prompt)
    for _ in range(steps):
        with model.trace(mx.array([tokens]), interventions=interventions, cache=False) as t:
            pass
        tokens.append(int(mx.argmax(t.output[0, -1]).item()))
        if tokens[-1] == eos:
            break
    return tokens


def _step_logits(tracer, steps):
    """Logits that produced new token i, i < steps (positions P - 1 + i of the joined output)."""
    return tracer.output[0, P - 1 : P - 1 + steps]


def _patch_at(name, position, value, add=False):
    """Intervention writing ``value`` at an absolute position (if the text is that long yet)."""

    def fn(x):
        if x.shape[1] <= position:
            return x
        x = mx.array(x)
        x[:, position] = x[:, position] + value if add else value
        return x

    return {(name, "output"): fn}


def _no_wrappers_left(model):
    base = model.model
    return (
        all(not hasattr(layer, "_wrapped_layer") for layer in base.layers)
        and not TraceContext._stack
    )


# ---------------------------------------------------------------------------
# 1. cached generation equals full recomputation and mlx-lm
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arch", ALL_ARCHS)
def test_cached_generation_equals_recompute(arch):
    model = _model(arch)
    base = model.model
    with model.generate(TOKENS, max_new_tokens=N, eos_token_id=None) as tracer:
        pass
    generated = tracer.result[0].tolist()
    assert tracer.result.shape == (1, P + N)

    # teacher-forced on the generated text, plain model without mlxterp
    reference = mx.stack([base(mx.array([generated[: P + i]]))[0, -1] for i in range(N)])
    assert _rel(_step_logits(tracer, N), reference) < RTOL
    assert generated == _reference_tokens(model, PROMPT, N)

    from mlx_lm.generate import generate_step

    mlx_lm_tokens = [t for t, _ in generate_step(mx.array(PROMPT), base, max_tokens=N)]
    assert generated[P:] == mlx_lm_tokens


# ---------------------------------------------------------------------------
# 2. whole-text activations equal a trace on the final text
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arch", ALL_ARCHS)
def test_whole_text_activations_equal_trace_on_final_text(arch):
    model = _model(arch)
    reads = []
    with model.generate(TOKENS, max_new_tokens=N, eos_token_id=None) as tracer:
        for step in tracer.all():
            reads.append(mx.array(model.layers_output[1]))
    with model.trace(tracer.result[:, :-1]) as trace:
        pass

    assert [r.shape[1] for r in reads] == [P] + [1] * (N - 1)  # step-local, as in nnsight
    assert _rel(mx.concatenate(reads, axis=1), trace.activations[layer_key(arch, 1)]) < RTOL
    assert len(tracer.step_activations) == N
    compared = 0
    for name, value in trace.activations.items():
        if name.endswith("attention_weights") or name not in tracer.activations:
            continue
        assert tracer.activations[name].shape == value.shape, name
        assert _rel(tracer.activations[name], value) < RTOL, name
        compared += 1
    assert compared > 10 and layer_key(arch, 2) in tracer.activations
    assert tracer.output.shape == (1, P + N - 1, model.vocab_size)


# ---------------------------------------------------------------------------
# 3. a prompt-pass patch reaches later tokens through the cache
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arch", ALL_ARCHS)
def test_prompt_pass_patch_equals_recompute_with_patch(arch):
    model = _model(arch)
    layer, pos, vec = 1, P - 2, _vector(model)
    with model.generate(TOKENS, max_new_tokens=N, eos_token_id=None) as tracer:
        h = model.layers_output[layer]
        h[:, pos] = vec
        model.layers_output[layer] = h
    patched = tracer.result[0].tolist()
    patch = _patch_at(layer_key(arch, layer), pos, vec)

    assert _rel(_step_logits(tracer, N), _reference_logits(model, patched, N, patch)) < RTOL
    assert patched == _reference_tokens(model, PROMPT, N, patch)
    # the patch has a real effect on the steps after the prompt pass (cached keys/values)
    unpatched = _reference_logits(model, patched, N)
    assert _rel(_step_logits(tracer, N)[1:], unpatched[1:]) > 1e-2


# ---------------------------------------------------------------------------
# 4. tracer.iter / all / next select the steps
# ---------------------------------------------------------------------------

K = 3  # the steered step; its token sits at absolute position P - 1 + K


def _steer_iter_int(model, tracer, vec):
    for _ in tracer.iter[K]:
        h = model.layers_output[1]
        h[:, -1] += vec
        model.layers_output[1] = h


def _steer_iter_list(model, tracer, vec):
    for _ in tracer.iter[[K]]:
        model.steer(layers=1, steering_vector=vec, token_positions=-1)


def _steer_iter_slice(model, tracer, vec):
    for _ in tracer.iter[K : K + 1]:
        model.steer(layers=1, steering_vector=vec)


def _steer_next(model, tracer, vec):
    tracer.next(K)
    model.layers_output[1] = model.layers_output[1] + vec


def _steer_all_absolute(model, tracer, vec):
    for _ in tracer.all():
        model.steer(layers=1, steering_vector=vec, token_positions=[P - 1 + K])


@pytest.mark.parametrize(
    "body", [_steer_iter_int, _steer_iter_list, _steer_iter_slice, _steer_next, _steer_all_absolute]
)
@pytest.mark.parametrize("arch", ["llama", "gpt2", "gemma3_text"])
def test_steering_at_one_step(arch, body):
    model = _model(arch)
    vec = _vector(model)
    with model.generate(TOKENS, max_new_tokens=N, eos_token_id=None) as plain:
        pass
    with model.generate(TOKENS, max_new_tokens=N, eos_token_id=None) as tracer:
        body(model, tracer, vec)
    steered = tracer.result[0].tolist()
    patch = _patch_at(layer_key(arch, 1), P - 1 + K, vec, add=True)

    assert _rel(_step_logits(tracer, N), _reference_logits(model, steered, N, patch)) < RTOL
    assert steered == _reference_tokens(model, PROMPT, N, patch)
    # earlier steps untouched, step K changed
    assert mx.array_equal(_step_logits(tracer, K), _step_logits(plain, K))
    assert steered[: P + K] == plain.result[0].tolist()[: P + K]
    assert _rel(tracer.output[0, P - 1 + K], plain.output[0, P - 1 + K]) > 1e-2


def test_steering_every_step():
    arch = "llama"
    model = _model(arch)
    vec = _vector(model)
    with model.generate(TOKENS, max_new_tokens=N, eos_token_id=None) as tracer:
        for _ in tracer.all():
            h = model.layers_output[1]
            h[:, -1] += vec
            model.layers_output[1] = h

    def add_from_last_prompt_token(x):
        x = mx.array(x)
        x[:, P - 1 :] = x[:, P - 1 :] + vec
        return x

    patch = {(layer_key(arch, 1), "output"): add_from_last_prompt_token}
    steered = tracer.result[0].tolist()
    assert _rel(_step_logits(tracer, N), _reference_logits(model, steered, N, patch)) < RTOL
    assert steered == _reference_tokens(model, PROMPT, N, patch)


def test_skip_layer_is_not_supported():
    # a skipped block would not write its KV cache entry, unlike a recomputation
    model = _model()
    with pytest.raises(NotImplementedError):
        with model.generate(TOKENS, max_new_tokens=4) as tracer:
            for _ in tracer.iter[1]:
                model.skip_layer(1)
    assert _no_wrappers_left(model)


# ---------------------------------------------------------------------------
# 5. positions are absolute; negative ones count from the prompt's last token
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arch", ["llama", "llama_swa", "gemma2"])
def test_negative_position_in_prompt_pass(arch):
    model = _model(arch)
    vec = _vector(model)
    with model.generate(TOKENS, max_new_tokens=N, eos_token_id=None) as tracer:
        model.steer(layers=1, steering_vector=vec, token_positions=-3)
    steered = tracer.result[0].tolist()
    patch = _patch_at(layer_key(arch, 1), P - 3, vec, add=True)
    assert _rel(_step_logits(tracer, N), _reference_logits(model, steered, N, patch)) < RTOL


def test_positions_and_step_local_values():
    model = _model()
    positions, lengths, probs = [], [], []
    with model.generate(TOKENS, max_new_tokens=4, eos_token_id=None) as tracer:
        for _ in tracer.all():
            positions.append(tracer.positions.tolist())
            lengths.append(tracer.sequence_lengths)
            probs.append(mx.array(model.next_token_probs))
    assert positions == [list(range(P)), [P], [P + 1], [P + 2]]
    assert lengths == [[P], [1], [1], [1]]
    generated = tracer.result[0].tolist()
    reference = _reference_logits(model, generated, 4)
    assert _rel(mx.concatenate(probs), mx.softmax(reference, axis=-1)) < RTOL


# ---------------------------------------------------------------------------
# 6. execution order and the end of generation
# ---------------------------------------------------------------------------


def test_out_of_order_access_raises():
    model = _model()
    with pytest.raises(MissedPointError):
        with model.generate(TOKENS, max_new_tokens=4, cache=False):
            model.layers_output[2]
            model.layers_output[1]
    with pytest.raises(MissedPointError):
        with model.generate(TOKENS, max_new_tokens=4) as tracer:
            for _ in tracer.iter[2]:
                model.layers_output[1]
            for _ in tracer.iter[1]:
                model.layers_output[1] = mx.zeros((1, 1, _width(model)))
    with pytest.raises(ValueError):
        with model.generate(TOKENS, max_new_tokens=4) as tracer:
            for _ in tracer.iter[-1]:
                pass
    with pytest.raises(MissedPointError):  # not reconstructed during cached steps (D7)
        with model.generate(TOKENS, max_new_tokens=4):
            model.attention_probabilities[0]
    assert _no_wrappers_left(model)


def _first_new_token_at(tokens, start):
    """(index i >= start of a new token that did not occur among new tokens before i, token)."""
    new = tokens[P:]
    for i in range(start, len(new)):
        if new[i] not in new[:i]:
            return i, new[i]
    raise AssertionError("no suitable EOS token in the generated text")


def test_iteration_stops_at_eos():
    model = _model("gemma3_text")  # the tiny models of other architectures repeat one token
    with model.generate(TOKENS, max_new_tokens=N, eos_token_id=None) as free:
        pass
    i, eos = _first_new_token_at(free.result[0].tolist(), 2)
    steps = []
    with model.generate(TOKENS, max_new_tokens=N, eos_token_id=eos) as tracer:
        for step in tracer.all():
            steps.append(step)
            model.layers_output[0]
        saved = tracer.result.save()
    assert steps == list(range(i + 1))
    assert tracer.result[0].tolist() == free.result[0].tolist()[: P + i + 1]
    assert mx.array_equal(saved, tracer.result)


# ---------------------------------------------------------------------------
# 7. seeded sampling
# ---------------------------------------------------------------------------


def _sample(model, seed, interleaved=False, **kwargs):
    kwargs = {"do_sample": True, "temperature": 1.5, "top_p": 0.9, "eos_token_id": None, **kwargs}
    with model.generate(TOKENS, max_new_tokens=N, seed=seed, **kwargs) as tracer:
        if interleaved:
            for _ in tracer.all():
                model.layers_output[1]
    return tracer.result[0].tolist()


def test_seeded_sampling_is_reproducible_and_thread_independent():
    model = _model()
    first = _sample(model, 0)
    assert _sample(model, 0) == first
    assert _sample(model, 0, interleaved=True) == first
    assert _sample(model, 1) != first
    greedy = _reference_tokens(model, PROMPT, N)
    assert _sample(model, 0, temperature=0.0) == greedy
    assert _sample(model, 0, top_k=1) == greedy
    with pytest.raises(ValueError):
        model.generate(TOKENS, do_sample=True)


def test_sampling_uses_a_new_key_every_step():
    # uniform logits: with one key reused, every step would draw the same token
    model = _model("llama_untied")
    uniform = {"lm_head": lambda x: mx.zeros_like(x)}
    with model.generate(
        TOKENS, max_new_tokens=40, do_sample=True, seed=0, eos_token_id=None, interventions=uniform
    ) as tracer:
        pass
    new = tracer.result[0, P:].tolist()
    assert len(set(new)) >= 20  # expected about 35 distinct of 128


def test_sampling_filters_restrict_the_tokens():
    model = _model()
    tokens = _sample(model, 3, temperature=2.0, top_p=1.0, top_k=5)
    logits = _reference_logits(model, tokens, N)
    for i in range(N):
        top5 = mx.argsort(-logits[i])[:5].tolist()
        assert tokens[P + i] in top5


# ---------------------------------------------------------------------------
# 8. EOS fills finished sequences with padding
# ---------------------------------------------------------------------------


def test_eos_padding_and_result_shape():
    model = _model("gemma3_text")
    rows = [PROMPT, OTHER]
    free = [_reference_tokens(model, r, N) for r in rows]
    i, eos = _first_new_token_at(free[0], 1)
    expected = [_reference_tokens(model, r, N, eos=eos) for r in rows]
    length = max(len(e) for e in expected)
    with model.generate(mx.array(rows), max_new_tokens=N, eos_token_id=eos) as tracer:
        pass
    assert tracer.result.shape == (2, length)
    pad = FakeTokenizer.pad_token_id
    for row, e in zip(tracer.result.tolist(), expected):
        assert row == e + [pad] * (length - len(e))


# ---------------------------------------------------------------------------
# 9. batches
# ---------------------------------------------------------------------------


def test_equal_length_batch_equals_single_prompts():
    model = _model("qwen3")
    vec = _vector(model)

    def run(tokens):
        with model.generate(mx.array(tokens), max_new_tokens=N, eos_token_id=None) as tracer:
            model.steer(layers=1, steering_vector=vec, token_positions=4)
        return tracer

    batch = run([PROMPT, OTHER])
    for b, row in enumerate([PROMPT, OTHER]):
        single = run([row])
        assert batch.result[b].tolist() == single.result[0].tolist()
        assert _rel(batch.output[b], single.output[0]) < RTOL


def test_different_lengths_raise():
    model = _model()
    with pytest.raises(NotImplementedError):
        with model.generate(["ab", "abc"], max_new_tokens=3):
            pass
    assert _no_wrappers_left(model)


# ---------------------------------------------------------------------------
# 10. patchscope_generate
# ---------------------------------------------------------------------------

SOURCES = ["paris tower", "rome forum!"]  # same length
TARGET = TargetPrompt("cat -> cat\nhi -> hi\n?", -1)


def _hand_patchscope(model, arch, layer, steps):
    """Per source prompt: uncached greedy loop with the patch at the target's absolute position."""
    target = model.tokenizer.encode(TARGET.prompt)
    position = len(target) + TARGET.index_to_patch
    eos = model.tokenizer.eos_token_id
    out = []
    for source in SOURCES:
        with model.trace(source) as t:
            pass
        hidden = t.activations[layer_key(arch, layer)][0, -1]
        patch = _patch_at(layer_key(arch, layer), position, hidden)
        out.append(_reference_tokens(model, target, steps, patch, eos=eos))
    return out


def _check_generation(rows, expected, pad):
    length = max(len(e) for e in expected)
    assert len(rows[0]) == length
    for row, e in zip(rows, expected):
        assert row == e + [pad] * (length - len(e))


@pytest.mark.parametrize("arch", ["llama", "gpt2", "gemma3_text"])
def test_patchscope_generate_equals_hand_built_loop(arch):
    model = _model(arch)
    steps = 8
    result = patchscope_generate(model, SOURCES, TARGET, max_length=steps)
    assert sorted(result) == list(range(model.num_layers))
    for layer in range(model.num_layers):
        _check_generation(
            result[layer].tolist(),
            _hand_patchscope(model, arch, layer, steps),
            FakeTokenizer.pad_token_id,
        )


def test_patchscope_generate_layer_subset_and_batching():
    # nnterp reads hiddens[layer], which is wrong for layers=[1, 2]; mlxterp indexes by position
    model = _model("gemma3_text")  # every layer's patch gives a different text here
    everything = patchscope_generate(model, SOURCES, TARGET, max_length=8)
    assert len({tuple(v.reshape(-1).tolist()) for v in everything.values()}) == model.num_layers
    subset = patchscope_generate(model, SOURCES, TARGET, max_length=8, layers=[1, 2])
    one_layer_per_run = patchscope_generate(
        model, SOURCES, TARGET, max_length=8, layers=[2, 1], max_batch_size=2
    )
    for layer in (1, 2):
        assert mx.array_equal(subset[layer], everything[layer])
        assert mx.array_equal(one_layer_per_run[layer], everything[layer])
    with pytest.raises(NotImplementedError):
        patchscope_generate(model, SOURCES, TARGET, remote=True)


# ---------------------------------------------------------------------------
# 11. the model is restored
# ---------------------------------------------------------------------------


def test_model_restored_after_exit_and_exception():
    model = _model()
    before = model.model(TOKENS)
    with model.generate(TOKENS, max_new_tokens=4, eos_token_id=None) as first:
        pass
    assert _no_wrappers_left(model)
    with pytest.raises(RuntimeError, match="stop here"):
        with model.generate(TOKENS, max_new_tokens=N) as tracer:
            for step in tracer.all():
                model.layers_output[1]
                if step == 2:
                    raise RuntimeError("stop here")
    assert _no_wrappers_left(model)
    assert mx.array_equal(model.model(TOKENS), before)
    with model.generate(TOKENS, max_new_tokens=4, eos_token_id=None) as again:
        pass
    assert mx.array_equal(again.result, first.result)


def test_old_api_inside_generate():
    """interventions= applies at every step; the result equals recomputation with it."""
    model = _model()
    scale = {"layers.1": lambda x: x * 0.5}
    with model.generate(
        TOKENS, max_new_tokens=N, eos_token_id=None, interventions=scale, cache=False
    ) as tracer:
        pass
    generated = tracer.result[0].tolist()
    assert generated == _reference_tokens(model, PROMPT, N, scale)
    assert list(tracer.activations) == ["__model_output__"]


def test_generator_output_is_the_generated_text():
    """nnsight: model.generator.output is the final token ids (prompt included), as tracer.result."""
    model = _model("gemma3_text")
    with model.generate(TOKENS, max_new_tokens=N, eos_token_id=None) as tracer:
        out = model.generator.output.save()
    assert out.tolist() == [_reference_tokens(model, PROMPT, N)]
    assert mx.array_equal(out, tracer.result)
    with pytest.raises(MissedPointError):  # reading it ran the generation to the end
        with model.generate(TOKENS, max_new_tokens=4):
            model.generator.output
            model.layers_output[1] = mx.zeros((1, P, _width(model)))
    with pytest.raises(RuntimeError):
        model.generator.output
    with pytest.raises(RuntimeError):
        with model.trace(TOKENS):
            model.generator.output
    with pytest.raises(NotImplementedError):
        with model.generate(TOKENS, max_new_tokens=2):
            model.generator.streamer
    assert _no_wrappers_left(model)


# ---------------------------------------------------------------------------
# real model (--run-models)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def real_model():
    return InterpretableModel(TestRealModel.REPO)


class TestRealModel:
    """Llama-3.2-1B 4-bit: logits within the 4-bit tolerance; tokens are compared only where
    ties cannot flip them (the generated token must be a near-argmax of the reference)."""

    REPO = "mlx-community/Llama-3.2-1B-Instruct-4bit"
    TOL = 5e-3

    def _teacher_forced(self, model, tokens, prompt_len, steps, interventions=None):
        out = []
        for i in range(steps):
            with model.trace(
                mx.array([tokens[: prompt_len + i]]), interventions=interventions, cache=False
            ) as t:
                pass
            out.append(t.output[0, -1].astype(mx.float32))
        return mx.stack(out)

    def _check(self, tracer, reference, tokens, prompt_len, steps):
        cached = tracer.output[0, prompt_len - 1 : prompt_len - 1 + steps].astype(mx.float32)
        assert _rel(cached, reference) < self.TOL
        for i in range(steps):  # each token is the argmax of the reference up to the tolerance
            chosen = reference[i, tokens[prompt_len + i]]
            assert (mx.max(reference[i]) - chosen).item() <= self.TOL * mx.max(
                mx.abs(reference[i])
            ).item()

    def test_generate_matches_recompute_and_mlx_lm(self, real_model):
        model = real_model
        from mlx_lm.generate import generate_step

        prompt = model.tokenizer.encode("The Eiffel Tower is located in the city of")
        steps = 20
        with model.generate(prompt, max_new_tokens=steps, eos_token_id=None) as tracer:
            pass
        tokens = tracer.result[0].tolist()
        self._check(
            tracer,
            self._teacher_forced(model, tokens, len(prompt), steps),
            tokens,
            len(prompt),
            steps,
        )
        mlx_lm_tokens = [
            t for t, _ in generate_step(mx.array(prompt), model.model, max_tokens=steps)
        ]
        assert tokens[len(prompt) :] == mlx_lm_tokens

    def test_prompt_pass_patch(self, real_model):
        model = real_model
        prompt = model.tokenizer.encode("The Eiffel Tower is located in the city of")
        n, steps = len(prompt), 20
        with model.trace(prompt, cache=False):
            source = mx.array(model.layers_output[4][0, -1])
        with model.generate(prompt, max_new_tokens=steps, eos_token_id=None) as plain:
            pass
        with model.generate(prompt, max_new_tokens=steps, eos_token_id=None) as tracer:
            h = model.layers_output[4]
            h[:, 3] = source
            model.layers_output[4] = h
        tokens = tracer.result[0].tolist()
        patch = _patch_at("model.model.layers.4", 3, source)
        self._check(tracer, self._teacher_forced(model, tokens, n, steps, patch), tokens, n, steps)
        assert _rel(tracer.output[0, n:], plain.output[0, n:]) > 1e-2

    def test_patchscope_generate(self, real_model):
        model = real_model
        target = TargetPrompt("cat -> cat\n1135 -> 1135\nhello -> hello\n?", -1)
        sources = ["The Eiffel Tower is in Paris", "Albert Einstein was a physicist"]
        steps = 10
        result = patchscope_generate(model, sources, target, max_length=steps, layers=[3, 8])
        tokens_target = model.tokenizer.encode(target.prompt)
        n = len(tokens_target)
        for layer in (3, 8):
            for row, source in enumerate(sources):
                with model.trace(source, cache=False):
                    hidden = mx.array(model.layers_output[layer][0, -1])
                tokens = result[layer][row].tolist()
                eos = set(model.tokenizer.eos_token_ids)
                new = tokens[n:]
                if any(t in eos for t in new):
                    new = new[: min(i for i, t in enumerate(new) if t in eos) + 1]
                patch = _patch_at(f"model.model.layers.{layer}", n - 1, hidden)
                reference = self._teacher_forced(model, tokens, n, len(new), patch)
                for i, t in enumerate(new):
                    gap = (mx.max(reference[i]) - reference[i, t]).item()
                    assert gap <= self.TOL * mx.max(mx.abs(reference[i])).item()
