"""
Tiny, randomly initialised mlx-lm models for fast, download-free tests.

The configurations exercise the architectural features that mlxterp's generic wrapping has to cope with:

- llama:        GQA attention, RoPE, tied embeddings
- llama_untied: separate lm_head
- llama_swa:    sliding-window layers (boolean attention masks)
- gpt2:         learned position embeddings added in place (``+=``)
- qwen3:        q_norm / k_norm inside attention
- gemma2:       attention logit softcapping, always-boolean masks,
                final logit softcapping
- gemma3_text:  q_norm / k_norm, sliding windows, embedding scaled in place

All models run in float32 so tests can use tight tolerances.
"""

import importlib
from typing import List, Optional, Union

import mlx.core as mx

VOCAB_SIZE = 128

TINY_CONFIGS = {
    "llama": dict(
        model_type="llama",
        hidden_size=64,
        num_hidden_layers=3,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-5,
        vocab_size=VOCAB_SIZE,
    ),
    "llama_untied": dict(
        model_type="llama",
        hidden_size=64,
        num_hidden_layers=3,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-5,
        vocab_size=VOCAB_SIZE,
        tie_word_embeddings=False,
    ),
    "llama_swa": dict(
        model_type="llama",
        hidden_size=64,
        num_hidden_layers=3,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-5,
        vocab_size=VOCAB_SIZE,
        sliding_window=4,
        layer_types=["sliding_attention", "full_attention", "sliding_attention"],
    ),
    "gpt2": dict(
        model_type="gpt2",
        n_ctx=64,
        n_embd=64,
        n_head=4,
        n_layer=3,
        n_positions=64,
        layer_norm_epsilon=1e-5,
        vocab_size=VOCAB_SIZE,
    ),
    "qwen3": dict(
        model_type="qwen3",
        hidden_size=64,
        num_hidden_layers=3,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-6,
        vocab_size=VOCAB_SIZE,
        max_position_embeddings=128,
        head_dim=16,
        tie_word_embeddings=True,
        rope_theta=10000.0,
    ),
    "gemma2": dict(
        model_type="gemma2",
        hidden_size=64,
        num_hidden_layers=3,
        intermediate_size=128,
        num_attention_heads=4,
        head_dim=16,
        rms_norm_eps=1e-6,
        vocab_size=VOCAB_SIZE,
        num_key_value_heads=2,
        query_pre_attn_scalar=16.0,
    ),
    "gemma3_text": dict(
        model_type="gemma3_text",
        hidden_size=64,
        num_hidden_layers=4,
        intermediate_size=128,
        num_attention_heads=4,
        head_dim=16,
        rms_norm_eps=1e-6,
        vocab_size=VOCAB_SIZE,
        num_key_value_heads=2,
        sliding_window=4,
        sliding_window_pattern=2,
        query_pre_attn_scalar=16,
        max_position_embeddings=128,
    ),
}

_MODULE_FOR_ARCH = {"llama_untied": "llama", "llama_swa": "llama"}

ALL_ARCHS = tuple(TINY_CONFIGS)

# a fixed 10-token input: longer than the sliding window (4) so that sliding-window layers receive
# an explicit (boolean) mask.
TOKENS = mx.array([[1, 5, 9, 3, 7, 2, 8, 4, 6, 10]])


def make_tiny_model(arch: str, seed: int = 0):
    """Build a tiny, deterministic mlx-lm model of the given architecture."""
    module = importlib.import_module(f"mlx_lm.models.{_MODULE_FOR_ARCH.get(arch, arch)}")
    mx.random.seed(seed)
    model = module.Model(module.ModelArgs.from_dict(TINY_CONFIGS[arch]))
    mx.eval(model.parameters())
    return model


def short_layer_key(arch: str, idx: int) -> str:
    """Intervention-style key of a transformer block, e.g. ``layers.3``."""
    return f"{'h' if arch == 'gpt2' else 'layers'}.{idx}"


def layer_key(arch: str, idx: int) -> str:
    """Full activation key of a transformer block, e.g. ``model.model.layers.3``."""
    return f"model.model.{short_layer_key(arch, idx)}"


def short_embedding_key(arch: str) -> str:
    return "wte" if arch == "gpt2" else "embed_tokens"


def embedding_key(arch: str) -> str:
    return f"model.model.{short_embedding_key(arch)}"


def embedding_module(base, arch: str):
    return base.model.wte if arch == "gpt2" else base.model.embed_tokens


class FakeTokenizer:
    """
    Deterministic character-level tokenizer for tests.

    ``id = 3 + ord(c) % (n_ids - 3)``; 0 = PAD, 1 = BOS, 2 = EOS.

    ``vocab_size`` can be set smaller than the embedding matrix to mimic
    HuggingFace tokenizers, whose ``vocab_size`` excludes added special tokens.
    """

    pad_token_id = 0
    bos_token_id = 1
    eos_token_id = 2

    def __init__(
        self, n_ids: int = VOCAB_SIZE, vocab_size: Optional[int] = None, add_bos: bool = True
    ):
        self.n_ids = n_ids
        self.vocab_size = n_ids if vocab_size is None else vocab_size
        self.add_bos = add_bos

    def encode(self, text: str) -> List[int]:
        ids = [3 + ord(c) % (self.n_ids - 3) for c in text]
        return [self.bos_token_id] + ids if self.add_bos else ids

    def decode(self, ids: Union[List[int], int]) -> str:
        if isinstance(ids, int):
            ids = [ids]
        return "".join(f"<{int(i)}>" for i in ids)
