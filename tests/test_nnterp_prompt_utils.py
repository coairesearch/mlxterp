"""
nnterp's prompt utilities and display (get_first_tokens, Prompt, run_prompts,
plot_topk_tokens, prompts_to_df).

get_first_tokens is checked with a HuggingFace-style tokenizer that either
keeps or adds a prefix space; run_prompts against compute_next_token_probs
and logit_lens; the display functions against the probabilities they show.
"""

import re
import warnings

import mlx.core as mx
import pytest

from _tiny_models import FakeTokenizer, make_tiny_model
from mlxterp import InterpretableModel
from mlxterp.interventions import logit_lens
from mlxterp.nnsight_utils import compute_next_token_probs
from mlxterp.prompt_utils import Prompt, TokenizationError, get_first_tokens, run_prompts

ATOL = 1e-5


class WordTokenizer:
    """
    HuggingFace-style tokenizer: words with and without a leading space are
    different tokens; "🍐" is a token of its own. With ``add_prefix_space``
    a space is prepended to the text, as some HF tokenizers do.
    """

    def __init__(self, add_prefix_space: bool = False):
        self.add_prefix_space = add_prefix_space
        self.vocab = {}

    def __call__(self, text, add_special_tokens=False):
        if self.add_prefix_space and not text.startswith(" "):
            text = " " + text
        pieces = re.findall(r"🍐|\s?[A-Za-z0-9]+|\s|.", text)
        return {"input_ids": [self.vocab.setdefault(p, len(self.vocab)) for p in pieces]}

    def convert_ids_to_tokens(self, ids):
        inverse = {i: p for p, i in self.vocab.items()}
        return [inverse[i] for i in ids] if isinstance(ids, list) else inverse.get(ids, f"<{ids}>")


def _ids(tokenizer, *pieces):
    return [tokenizer.vocab[p] for p in pieces]


# ---------------------------------------------------------------------------
# get_first_tokens
# ---------------------------------------------------------------------------


def test_first_tokens_of_word_and_spaced_word():
    tokenizer = WordTokenizer()
    tokens = get_first_tokens(["Paris", "Rome", "Paris"], tokenizer)
    assert tokens == _ids(tokenizer, "Paris", " Paris", "Rome", " Rome")


def test_prefix_space_tokenizer_falls_back_and_keeps_both_tokens():
    tokenizer = WordTokenizer(add_prefix_space=True)
    with pytest.warns(UserWarning, match="hacky implementation"):
        tokens = get_first_tokens("Paris", tokenizer)
    # nnterp warns the same but returns only " Paris" (it drops the fallback result)
    assert tokens == _ids(tokenizer, "Paris", " Paris")


def test_hacky_implementation_returns_the_word_token_only():
    tokenizer = WordTokenizer()
    assert get_first_tokens(["Paris", "Rome"], tokenizer, use_hacky_implementation=True) == _ids(
        tokenizer, "Paris", "Rome"
    )


def test_hacky_implementation_raises_if_the_pear_merges_with_the_word():
    class Merging(WordTokenizer):
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [self.vocab.setdefault(text, len(self.vocab))]}

    with pytest.raises(TokenizationError):
        get_first_tokens("Paris", Merging(), use_hacky_implementation=True)


def test_mlx_lm_tokenizer_wrapper_is_unwrapped():
    class Wrapper:  # like mlx_lm's TokenizerWrapper, which is not callable itself
        def __init__(self, tokenizer):
            self._tokenizer = tokenizer

    inner = WordTokenizer()
    assert get_first_tokens("Rome", Wrapper(inner)) == _ids(inner, "Rome", " Rome")


def test_model_without_name_falls_back_to_its_tokenizer():
    tokenizer = WordTokenizer()
    model = InterpretableModel(make_tiny_model("llama"), tokenizer=tokenizer)
    with pytest.warns(UserWarning, match="add_prefix_false_tokenizer"):
        tokens = get_first_tokens("Rome", model)
    assert tokens == _ids(tokenizer, "Rome", " Rome")


# ---------------------------------------------------------------------------
# Prompt and run_prompts
# ---------------------------------------------------------------------------


def test_prompt_from_strings_and_collisions():
    tokenizer = WordTokenizer()
    prompt = Prompt.from_strings(
        "The capital of France is", {"fr": "Paris", "it": ["Rome", "Milan"]}, tokenizer
    )
    assert prompt.target_tokens["fr"] == _ids(tokenizer, "Paris", " Paris")
    assert prompt.target_tokens["it"] == _ids(tokenizer, "Rome", " Rome", "Milan", " Milan")
    assert prompt.has_no_collisions()
    assert Prompt.from_strings("x", "Paris", tokenizer).target_strings == {"target": "Paris"}
    clash = Prompt("x", {"a": [1, 2], "b": [2, 3]})
    assert not clash.has_no_collisions() and clash.has_no_collisions(ignore_targets="b")


def test_target_probs_sum_the_target_tokens():
    probs = mx.random.uniform(shape=(2, 3, 10))
    prompt = Prompt("x", {"a": [1, 4], "b": [7]})
    target = prompt.get_target_probs(probs)
    assert mx.allclose(target["a"], probs[:, :, 1] + probs[:, :, 4])
    assert mx.allclose(prompt.get_target_probs(probs, layer=2)["b"], probs[:, 2, 7])


@pytest.fixture
def model():
    return InterpretableModel(make_tiny_model("llama"), tokenizer=FakeTokenizer())


PROMPTS = [
    Prompt("the capital of", {"a": [5, 9], "b": [3]}),
    Prompt("rome is", {"a": [7], "b": [3, 4]}),
    Prompt("a b c d e", {"a": [1], "b": [2]}),
]


@pytest.mark.parametrize("batch_size", (1, 2, 32))
def test_run_prompts_sums_next_token_probs(model, batch_size):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_prompts(model, PROMPTS, batch_size=batch_size, tqdm=None)
    assert set(result) == {"a", "b"} and result["a"].shape == (3, 1)
    for i, prompt in enumerate(PROMPTS):
        probs = compute_next_token_probs(model, prompt.prompt)[0]
        for target, tokens in prompt.target_tokens.items():
            assert result[target][i, 0].item() == pytest.approx(
                sum(probs[t].item() for t in tokens), abs=ATOL
            )


def test_run_prompts_with_logit_lens(model):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lens = run_prompts(model, PROMPTS, get_probs_func=logit_lens, tqdm=None)
        last = run_prompts(model, PROMPTS, tqdm=None)
    assert lens["a"].shape == (3, model.num_layers)
    # the logit lens at the last layer is the model's own prediction (llama: no softcapping)
    assert mx.allclose(lens["a"][:, -1], last["a"][:, 0], atol=ATOL)


def test_run_prompts_input_checks(model):
    assert run_prompts(model, []) == {}
    with pytest.raises(ValueError, match="same target keys"):
        run_prompts(model, [Prompt("a", {"x": [1]}), Prompt("b", {"y": [1]})], tqdm=None)
    with pytest.raises(NotImplementedError):
        run_prompts(model, PROMPTS, remote=True)


# ---------------------------------------------------------------------------
# display
# ---------------------------------------------------------------------------


def test_plot_topk_tokens_shows_the_top_tokens(monkeypatch, tmp_path):
    go = pytest.importorskip("plotly.graph_objects")
    from mlxterp.display import plot_topk_tokens

    monkeypatch.setattr(go.Figure, "show", lambda self, *a, **k: None)
    tokenizer = WordTokenizer()
    tokenizer("a b c d e f")  # ids 0..5
    probs = mx.softmax(mx.random.normal((2, 3, 6)), axis=-1)
    fig = plot_topk_tokens(probs, tokenizer, k=2, use_token_ids=True, file=tmp_path / "plot.html")
    assert len(fig.data) == 2 and (tmp_path / "plot.html").exists()
    top = mx.argsort(-probs, axis=-1)[..., :2]
    for b, heatmap in enumerate(fig.data):
        assert [[int(t) for t in row] for row in heatmap.text] == top[b].tolist()
        assert mx.allclose(mx.array(heatmap.z), mx.take_along_axis(probs[b], top[b], axis=-1))
    single = plot_topk_tokens(probs[0, 0], tokenizer, k=3)
    assert len(single.data) == 1 and len(single.data[0].text[0]) == 3


def test_prompts_to_df():
    pytest.importorskip("pandas")
    from mlxterp.display import prompts_to_df

    tokenizer = WordTokenizer()
    prompts = [Prompt.from_strings("x", {"fr": "Paris"}, tokenizer)]
    df = prompts_to_df(prompts, tokenizer)
    assert list(df.index) == ["prompt", "fr_string", "fr_tokens"]
    assert df[0]["fr_tokens"] == ["Paris", " Paris"]
