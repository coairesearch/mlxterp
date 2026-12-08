"""
Text generation with a KV cache, traced like ``model.trace`` (nnsight's ``model.generate``).

The whole generation loop is the trace's forward pass: one forward over the
prompt (step 0), then one forward per new token on the mlx-lm KV cache. The
``with`` body talks to step 0 unless it selects other steps::

    with model.generate("The Eiffel Tower is in", max_new_tokens=10) as tracer:
        model.layers_output[4][:, 3] = h             # step 0, the prompt pass
        for step in tracer.iter[1:5]:                # also tracer.all(), tracer.next()
            model.steer(layers=6, steering_vector=v, token_positions=-1)
    tracer.result                                    # (batch, prompt + new tokens)

In-trace values are step-local as in nnsight: at step k >= 1 a layer output
has sequence length 1. Position arguments of mlxterp (``steer``'s
``token_positions``, ``tracer.positions``) are absolute positions in the
whole text. A write in the prompt pass also changes the cached keys and
values, so later tokens attend to the patched prompt.
"""

from typing import Any, Callable, Dict, List, Optional, Sequence, Union

import mlx.core as mx

from .interleave import warn_user
from .proxy import TracedArray
from .trace import Trace, _record_handle

STEP_START = ("__step__", "start")
STEP_LOGITS = ("__logits__", "output")


def _join_axis(values: List[Any], lengths: List[int]) -> Optional[int]:
    """
    The axis along which the per-step values have the step's token count, or None.

    Axes after the batch axis are tried first; axis 0 last, for outputs
    without a batch axis (e.g. GPT-2's position embedding, shape (tokens, d)).
    """
    if not all(isinstance(v, mx.array) for v in values):
        return None
    ndim = values[0].ndim
    if ndim == 0 or any(v.ndim != ndim for v in values):
        return None
    for axis in list(range(1, ndim)) + [0]:
        if all(v.shape[axis] == n for v, n in zip(values, lengths)):
            return axis
    return None


class _StepIterator:
    """``tracer.iter[...]``: steps by int, slice or list."""

    def __init__(self, trace: "GenerateTrace"):
        self.trace = trace

    def __getitem__(self, steps: Union[int, slice, Sequence[int]]):
        return self.trace._iterate(steps)


class GenerateTrace(Trace):
    """
    Context manager returned by ``model.generate``.

    Attributes after the ``with`` block:
        result: token ids, prompt plus new tokens, shape (batch, P + N)
        output: model output joined over the whole text, (batch, P + N - 1, vocab)
        activations: with ``cache=True``, every module output joined over the
            whole text (the last generated token is never run through the model)
        step_activations: list with one dict of module outputs per step
    """

    def __init__(
        self,
        interpretable_model: Any,
        inputs: Any,
        max_new_tokens: int = 20,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = 0,
        seed: Optional[int] = None,
        eos_token_id: Union[int, List[int], None] = None,
        pad_token_id: int = 0,
        interventions: Optional[Dict] = None,
        cache: bool = True,
    ):
        if do_sample and temperature > 0 and seed is None:
            raise ValueError(
                "Sampling needs a seed (model.generate(..., do_sample=True, seed=0)): MLX's global "
                "random state is per thread, so unseeded sampling would not be reproducible."
            )
        super().__init__(
            model_forward=None,
            inputs=inputs,
            tokenizer=interpretable_model.tokenizer,
            interventions=interventions,
            interpretable_model=interpretable_model,
            cache=cache,
        )
        self.max_new_tokens = max_new_tokens
        self.do_sample = do_sample and temperature > 0
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.seed = seed
        if eos_token_id is None:
            eos_token_id = []
        self.eos_token_ids = [eos_token_id] if isinstance(eos_token_id, int) else list(eos_token_id)
        self.pad_token_id = pad_token_id
        self.step_activations: List[Dict[str, Any]] = []
        self._result: Optional[mx.array] = None
        self._prompt_lengths: Optional[List[int]] = None

    # ------------------------------------------------------------------
    # forward side: the generation loop
    # ------------------------------------------------------------------

    def _process_inputs(self, inputs: Any) -> mx.array:
        tokens = super()._process_inputs(inputs)
        if not mx.issubdtype(tokens.dtype, mx.integer):
            raise ValueError("model.generate needs token ids or text as input.")
        if len(set(self.sequence_lengths)) > 1:
            raise NotImplementedError(
                "model.generate takes prompts of equal length only (got lengths "
                f"{self._prompt_lengths}); generate prompts of different lengths in a loop."
            )
        return tokens

    def _sample(self, logits: mx.array, key: Optional[mx.array]) -> mx.array:
        """Next tokens from last-position logits: greedy, or HF-order temperature, top-k, top-p."""
        if not self.do_sample:
            return mx.argmax(logits, axis=-1)
        from mlx_lm.sample_utils import apply_top_k, apply_top_p

        logits = logits.astype(mx.float32) / self.temperature
        logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        if 0 < self.top_k < logprobs.shape[-1]:
            logprobs = apply_top_k(logprobs, self.top_k)
        if self.top_p < 1.0:
            logprobs = apply_top_p(logprobs, self.top_p)
        return mx.random.categorical(logprobs, key=key)

    def _run_forward(self) -> mx.array:
        from mlx_lm.models.cache import make_prompt_cache

        il = self._interleaver
        model = self.interpretable_model.model
        kv = make_prompt_cache(model)
        tokens = self._processed_inputs
        x = tokens
        batch = tokens.shape[0]
        done = mx.zeros((batch,), dtype=mx.bool_)
        eos = mx.array(self.eos_token_ids) if self.eos_token_ids else None
        key = mx.random.key(self.seed) if self.do_sample else None

        for step in range(self.max_new_tokens):
            il.step = step
            self.step_activations.append({})
            il.at_point(STEP_START, None)
            logits = model(x, cache=kv)
            logits = il.at_point(STEP_LOGITS, logits)
            if isinstance(logits, TracedArray):
                logits = mx.array(logits)
            self._store("__model_output__", logits)

            step_key = None
            if key is not None:
                key, step_key = mx.random.split(key)
            nxt = self._sample(logits[:, -1, :], step_key)
            if eos is not None:
                nxt = mx.where(done, self.pad_token_id, nxt)
                done = done | (nxt[:, None] == eos[None, :]).any(axis=1)
            mx.eval(nxt, done)
            tokens = mx.concatenate([tokens, nxt[:, None].astype(tokens.dtype)], axis=1)
            x = nxt[:, None].astype(tokens.dtype)
            if eos is not None and done.all().item():
                break
        self._result = tokens
        return tokens

    def _store(self, name: str, value: Any) -> None:
        value = _record_handle(value)
        if self.cache or name == "__model_output__":
            # first call of a module per step, as in Trace._store
            self.step_activations[self._interleaver.step].setdefault(name, value)

    def skip_point(self, name: str, value: Any) -> None:
        # a skipped block would not write its KV cache, so later tokens would see a
        # shorter cache (and shifted positions) in that layer than in a recomputation
        raise NotImplementedError("Skipping modules is not supported during generation.")

    # ------------------------------------------------------------------
    # body side
    # ------------------------------------------------------------------

    def _recorded(self, step: int, name: str) -> Any:
        if step >= len(self.step_activations):
            return None
        return self.step_activations[step].get(name)

    def get_point(self, name: str, io: str) -> Any:
        step = self._interleaver.body_step
        if (name, io) == STEP_LOGITS:
            recorded = lambda: self._recorded(step, "__model_output__")
        else:
            recorded = lambda: self._recorded(step, name) if io == "output" else None
        value = self._interleaver.get((name, io), recorded)
        if self._interleaver.finished:
            self._complete()
        return value

    def get_model_output(self) -> Any:
        """The model output (logits) of the body's current step."""
        return self.get_point(*STEP_LOGITS)

    def _iterate(self, steps: Union[int, slice, Sequence[int]]):
        il = self._interleaver
        original = il.body_step
        if isinstance(steps, slice):
            start = original if steps.start is None else steps.start
            stop = self.max_new_tokens if steps.stop is None else steps.stop
            order = range(start, stop, steps.step or 1)
        elif isinstance(steps, int):
            order = [steps]
        else:
            order = sorted(steps)
        if any(i < 0 for i in order):
            raise ValueError("Iteration cannot be negative.")
        if not isinstance(steps, slice):
            beyond = [i for i in order if i >= self.max_new_tokens]
            if beyond:
                raise IndexError(
                    f"Generation step(s) {beyond} do not exist: max_new_tokens={self.max_new_tokens} "
                    f"gives steps 0 to {self.max_new_tokens - 1}."
                )
        return self._steps(order, original)

    def _steps(self, order, original):
        il = self._interleaver
        try:
            for i in order:
                if i >= self.max_new_tokens:
                    break  # a slice beyond the last step stops there, like python slicing
                il.body_step = i
                if not self._reach_step(i):
                    warn_user(
                        f"The generation ended (end-of-sequence token) before step {i}; the loop "
                        "body did not run for this and later steps."
                    )
                    break
                yield i
        finally:
            il.body_step = original

    def _reach_step(self, step: int) -> bool:
        il = self._interleaver
        if il.mode == "thread" and il.step >= step:
            return True
        if il.mode in ("idle", "thread"):
            return il._reach(STEP_START)
        return step < len(self.step_activations)

    @property
    def iter(self) -> _StepIterator:
        """``for step in tracer.iter[1:5]`` (also an int or a list): the body talks to these steps."""
        return _StepIterator(self)

    def all(self):
        """``for step in tracer.all()``: every step from the current one on."""
        return self._iterate(slice(None))

    def next(self, step: int = 1) -> "GenerateTrace":
        """Code after ``tracer.next()`` talks to the next step."""
        self._interleaver.body_step += step
        return self

    def _step_span(self, step: int) -> tuple:
        """(absolute position of the step's first token, number of tokens) of a step."""
        prompt = self._seq_len
        return (0, prompt) if step == 0 else (prompt + step - 1, 1)

    @property
    def positions(self) -> mx.array:
        """Absolute positions (in the whole text) of the tokens of the body's current step."""
        offset, n = self._step_span(self._interleaver.body_step)
        return mx.arange(offset, offset + n)

    @property
    def sequence_lengths(self) -> Optional[List[int]]:
        """Token count of the body's current step per prompt (the prompt length at step 0)."""
        if self._prompt_lengths is None or getattr(self, "_interleaver", None) is None:
            return self._prompt_lengths
        if self._interleaver.body_step == 0:
            return self._prompt_lengths
        return [1] * len(self._prompt_lengths)

    @sequence_lengths.setter
    def sequence_lengths(self, value: Optional[List[int]]) -> None:
        self._prompt_lengths = value

    @property
    def result(self) -> Optional[mx.array]:
        """Token ids, prompt plus new tokens. Inside the body, runs the generation to the end."""
        if self._is_running():
            self._complete()
            return TracedArray.wrap(self._result, "result")
        return self._result

    # ------------------------------------------------------------------
    # results
    # ------------------------------------------------------------------

    def _complete(self) -> None:
        if self._completed:
            return
        self._interleaver.finish()
        self._completed = True
        self._check_interventions_applied()
        lengths = [self._step_span(s)[1] for s in range(len(self.step_activations))]
        joined = {}
        for name in self.step_activations[0] if self.step_activations else []:
            values = [step.get(name) for step in self.step_activations]
            axis = _join_axis(values, lengths)
            if axis is not None:
                joined[name] = mx.concatenate(values, axis=axis)
        self._output = joined.get("__model_output__")
        self.context.activations = joined
        self._activations = joined.copy()

    def __repr__(self):
        steps = len(self.step_activations)
        return f"GenerateTrace(steps={steps}, activations={len(self._activations)})"


class Generator:
    """
    ``model.generator`` (nnsight's ``LanguageModel.generator``).

    ``model.generator.output`` inside ``with model.generate(...)`` is the
    final token ids, prompt included: the same as ``tracer.result``. Reading
    it runs the generation to the end.
    """

    def __init__(self, interpretable_model: Any):
        self._model = interpretable_model

    @property
    def output(self) -> mx.array:
        trace = self._model._active_trace()
        if not isinstance(trace, GenerateTrace):
            raise RuntimeError(
                "model.generator.output is only available inside `with model.generate(...)`."
            )
        return trace.result

    @property
    def input(self) -> Any:
        raise NotImplementedError("model.generator.input is not supported; use tracer.result.")

    @property
    def streamer(self) -> Any:
        raise NotImplementedError(
            "model.generator.streamer is not supported; read each step's tokens with "
            "`for step in tracer.all(): model.output` or use tracer.result."
        )
