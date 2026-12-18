"""
The logit lens applied to the final layer is the model's own readout, so it
must reproduce the model's predictions exactly - for tied and untied
unembeddings, quantized embeddings, and regardless of what the tokenizer
reports as ``vocab_size``.
"""

import mlx.core as mx
import mlx.nn as nn
import pytest

from _tiny_models import FakeTokenizer, make_tiny_model
from mlxterp import InterpretableModel

ARCHS = ("llama", "llama_untied", "gpt2", "qwen3", "gemma2", "gemma3_text")
TEXT = "the cat sat"


def _assert_final_lens_matches_model(model, base, tokenizer, check_scores=True):
    logits = base(mx.array([tokenizer.encode(TEXT)]))[0]
    last = len(model.layers) - 1
    lens = model.logit_lens(TEXT, top_k=1, layers=[last])[last]
    assert [pos[0][0] for pos in lens] == mx.argmax(logits, axis=-1).tolist()
    if check_scores:
        scores = mx.array([pos[0][1] for pos in lens])
        assert mx.allclose(scores, mx.max(logits, axis=-1), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("arch", ARCHS)
def test_final_layer_logit_lens_reproduces_model_predictions(arch):
    base = make_tiny_model(arch)
    tokenizer = FakeTokenizer()
    model = InterpretableModel(base, tokenizer=tokenizer)
    # gemma-2 applies final logit softcapping (monotonic) after the unembedding,
    # so only the argmax - not the raw score - is comparable.
    _assert_final_lens_matches_model(model, base, tokenizer, check_scores=arch != "gemma2")


def test_final_layer_logit_lens_with_quantized_embeddings():
    base = make_tiny_model("llama")
    nn.quantize(base, group_size=32, bits=4)
    assert isinstance(base.model.embed_tokens, nn.QuantizedEmbedding)
    tokenizer = FakeTokenizer()
    model = InterpretableModel(base, tokenizer=tokenizer)
    _assert_final_lens_matches_model(model, base, tokenizer)


def _scaled_embedding_row(base, token_id):
    embedding = base.model.embed_tokens
    hidden = embedding.weight[token_id] * 20.0
    expected = int(mx.argmax(embedding.as_linear(hidden)))
    return hidden, expected


def test_predictions_cover_tokens_beyond_tokenizer_vocab_size():
    # HF tokenizers report vocab_size without added special tokens (llama-3:
    # 128000 vs. 128256 embedding rows); those tokens must still be predictable.
    base = make_tiny_model("llama")
    model = InterpretableModel(base, tokenizer=FakeTokenizer(vocab_size=120))
    hidden, expected = _scaled_embedding_row(base, 125)
    assert expected >= 120, "precondition: true top token lies beyond tokenizer.vocab_size"
    assert model.get_token_predictions(hidden, top_k=1)[0] == expected


def test_predictions_without_tokenizer():
    base = make_tiny_model("llama")
    model = InterpretableModel(base)
    hidden, expected = _scaled_embedding_row(base, 125)
    assert model.get_token_predictions(hidden, top_k=1)[0] == expected
