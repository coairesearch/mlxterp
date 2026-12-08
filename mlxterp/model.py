"""
Main InterpretableModel class - entry point for mlxterp.

Provides a clean, intuitive API for mechanistic interpretability on MLX models.
"""

import mlx.core as mx
import mlx.nn as nn
from typing import Optional, Dict, Callable, Any, Union, List

from .core import Trace, ModuleProxy, LayerListProxy, ModuleResolver
from .tokenization import TokenizerMixin
from .analysis import AnalysisMixin
from .sae_mixin import SAEMixin
from .standardized import RenameConfig, StandardizedMixin


class InterpretableModel(StandardizedMixin, TokenizerMixin, AnalysisMixin, SAEMixin):
    """
    Wraps any MLX model to provide interpretability features.

    This is the main entry point for mlxterp. It provides:
    - Context manager-based tracing: `with model.trace(input):`
    - Direct attribute access to layers: `model.layers[3].attn.output`
    - Activation capture with `.save()`
    - Intervention support
    - Tokenization utilities (via TokenizerMixin)
    - Analysis methods: logit_lens, activation_patching (via AnalysisMixin)
    - SAE training and analysis: train_sae, load_sae (via SAEMixin)

    Example:
        >>> from mlxterp import InterpretableModel
        >>> model = InterpretableModel(base_model, tokenizer)
        >>>
        >>> with model.trace("Hello world"):
        >>>     attn_out = model.layers[3].attn.output.save()
        >>>     logits = model.output.save()

    Attributes:
        model: The wrapped MLX model
        tokenizer: Optional tokenizer for text inputs
        layers: LayerListProxy for indexed access to model layers
    """

    def __init__(
        self,
        model: Union[nn.Module, str],
        tokenizer: Optional[Any] = None,
        layer_attr: str = "layers",
        embedding_path: Optional[str] = None,
        norm_path: Optional[str] = None,
        lm_head_path: Optional[str] = None,
        rename_config: Optional[RenameConfig] = None,
        check_renaming: bool = True,
    ):
        """
        Initialize an InterpretableModel.

        Args:
            model: Either an nn.Module instance or a model name/path string.
                   If string, attempts to load via mlx_lm or other loaders.
            tokenizer: Optional tokenizer for processing text inputs
            layer_attr: Name of the attribute containing model layers (default: "layers")
            embedding_path: Override path for token embedding layer (e.g., "my_embed").
                           Used for weight-tied output projection in get_token_predictions.
            norm_path: Override path for final layer normalization (e.g., "my_norm").
                       Used in logit_lens for projecting intermediate activations.
            lm_head_path: Override path for output projection layer (e.g., "my_lm_head").
                          If not found, falls back to weight-tied embedding.
            rename_config: Overrides for the standardized (nnterp) names, e.g.
                RenameConfig(attn_name="my_attention"). Its layers_name,
                ln_final_name and lm_head_name take precedence over
                layer_attr, norm_path and lm_head_path.
            check_renaming: Validate the standardized names with one short
                forward pass at load time (as nnterp does). Raises if tracing
                changes the model output; warns on other inconsistencies.

        Raises:
            ValueError: If model is a string but cannot be loaded
            AttributeError: If layer_attr doesn't exist on the model
        """
        if rename_config is not None:
            layer_attr = rename_config.layers_name or layer_attr
            norm_path = rename_config.ln_final_name or norm_path
            lm_head_path = rename_config.lm_head_name or lm_head_path
        # Initialize tokenizer before model loading (needed by _load_model)
        self.tokenizer = tokenizer

        # Handle model loading
        self.name_or_path = model if isinstance(model, str) else None
        if isinstance(model, str):
            self.model = self._load_model(model)
            # If tokenizer not provided, try to load it with the model
            if self.tokenizer is None:
                self.tokenizer = self._try_load_tokenizer(model)
        else:
            self.model = model

        self._layer_attr = layer_attr

        # Discover and wrap layers
        self._setup_layer_access()

        # Cache for module proxies
        self._module_proxies: Dict[str, ModuleProxy] = {}

        # Initialize module resolver for model-agnostic component access
        self._module_resolver = ModuleResolver(
            self.model,
            embedding_path=embedding_path,
            norm_path=norm_path,
            lm_head_path=lm_head_path,
        )

        # standardized (nnterp) names and their load-time validation
        self._init_standardized(rename_config)
        self.renaming_report = None
        if check_renaming:
            from .validation import check_model_renaming

            self.renaming_report = check_model_renaming(self)

    def _load_model(self, model_name: str) -> nn.Module:
        """
        Load a model from a name or path.

        Tries multiple loading strategies:
        1. mlx_lm.load() for language models
        2. Add more loaders as needed

        Args:
            model_name: Model name or path

        Returns:
            Loaded nn.Module

        Raises:
            ValueError: If model cannot be loaded
        """
        errors = []

        # Try mlx_lm
        try:
            from mlx_lm import load

            model, tokenizer_obj = load(model_name)
            # Store tokenizer if we loaded one
            if self.tokenizer is None:
                self.tokenizer = tokenizer_obj
            return model
        except ImportError as e:
            errors.append(
                "mlx-lm not installed. Install with: uv add mlx-lm (or pip install mlx-lm)"
            )
        except Exception as e:
            errors.append(f"mlx-lm failed to load model: {str(e)}")

        # Add other loading strategies here
        # - HuggingFace transformers
        # - Direct checkpoint loading
        # etc.

        error_msg = f"Could not load model '{model_name}'.\n"
        error_msg += "Tried the following strategies:\n"
        for i, err in enumerate(errors, 1):
            error_msg += f"  {i}. {err}\n"
        error_msg += (
            "\nAlternatively, load the model manually and pass it to InterpretableModel(model)."
        )

        raise ValueError(error_msg)

    def _try_load_tokenizer(self, model_name: str) -> Optional[Any]:
        """Try to load a tokenizer for the model"""
        try:
            from transformers import AutoTokenizer

            return AutoTokenizer.from_pretrained(model_name)
        except:
            return None

    def _setup_layer_access(self):
        """
        Set up proxied access to model layers.

        Detects the layer structure and creates a LayerListProxy.
        """
        # Try to find layers, checking multiple possible paths
        layer_paths = [
            self._layer_attr,  # Direct attribute (e.g., "layers")
            f"model.{self._layer_attr}",  # Nested (e.g., "model.layers" for mlx-lm models)
        ]

        layers = None
        actual_path = None

        for path in layer_paths:
            try:
                obj = self.model
                parts = path.split(".")
                for part in parts:
                    obj = getattr(obj, part)
                layers = obj
                actual_path = path
                break
            except AttributeError:
                continue

        if layers is None:
            raise AttributeError(
                f"Could not find layers attribute. Tried: {layer_paths}. "
                f"Specify the correct path with layer_attr parameter."
            )

        # Check if it's a list/tuple or a single module with indexed access
        if isinstance(layers, (list, tuple)):
            self.layers = LayerListProxy(
                list(layers),
                base_name=self._layer_attr,
                model_ref=self.model,
                attr_path=actual_path,
            )
        elif hasattr(layers, "__getitem__"):
            # It's something with __getitem__ (like nn.Sequential)
            # Convert to list
            layer_list = []
            i = 0
            while True:
                try:
                    layer_list.append(layers[i])
                    i += 1
                except (IndexError, KeyError):
                    break

            self.layers = LayerListProxy(
                layer_list, base_name=self._layer_attr, model_ref=self.model, attr_path=actual_path
            )
        else:
            raise AttributeError(f"Model's '{self._layer_attr}' attribute is not iterable")

    def trace(
        self,
        inputs: Union[str, List[str], mx.array, List[int]],
        interventions: Optional[Dict[str, Callable]] = None,
        cache: bool = True,
    ) -> Trace:
        """
        Create a tracing context for the model.

        The forward pass runs interleaved with the ``with`` block (nnsight
        semantics): module values can be read and assigned while the model
        runs, in the order the model computes them.

        Usage:
            with model.trace("Hello world") as t:
                output = model.layers[3].self_attn.output.save()
                model.layers[5].output = model.layers[5].output * 0.0

            # After context exits, access saved values
            print(t.saved_values)

        Args:
            inputs: Input data - can be:
                - String: "Hello world" (requires tokenizer)
                - List of strings: ["Hello", "World"] (batch, requires tokenizer)
                - mx.array: Token array
                - List[int]: Token list
            interventions: Optional dict mapping module names to intervention functions
                Example: {"layers.3.self_attn": lambda x: x * 0.5}
            cache: Record every module output in ``trace.activations``
                (default). ``cache=False`` keeps only the values the body
                accesses, which needs much less memory.

        Returns:
            Trace context manager
        """
        return Trace(
            model_forward=self._forward,
            inputs=inputs,
            tokenizer=self.tokenizer,
            interventions=interventions,
            interpretable_model=self,
            cache=cache,
        )

    def generate(
        self,
        inputs: Union[str, List[str], mx.array, List[int]],
        max_new_tokens: int = 20,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = 0,
        seed: Optional[int] = None,
        eos_token_id: Union[int, List[int], None, str] = "default",
        interventions: Optional[Dict] = None,
        cache: bool = True,
    ) -> "GenerateTrace":
        """
        Generate text with a KV cache, traced like ``model.trace`` (nnsight's ``generate``).

        Usage:
            with model.generate("The Eiffel Tower is in", max_new_tokens=10) as tracer:
                model.layers_output[4][:, 3] = h        # step 0: the prompt pass
                for step in tracer.iter[1:3]:           # steps 1 and 2
                    model.steer(layers=6, steering_vector=v, token_positions=-1)
            tracer.result                               # prompt plus new tokens

        Body code outside a loop talks to step 0 (the prompt pass);
        ``tracer.iter[...]``, ``tracer.all()`` and ``tracer.next()`` select
        later steps, which have one token each. Position arguments
        (``steer(token_positions=)``, ``tracer.positions``) are absolute
        positions in the whole text. See docs/generation.md.

        Args:
            inputs: Prompt(s) as text or token ids; prompts of a batch must
                have the same number of tokens.
            max_new_tokens: Number of tokens to generate.
            do_sample: Sample instead of greedy decoding (needs ``seed``).
            temperature, top_p, top_k: Sampling parameters (HuggingFace order:
                temperature, then top-k, then top-p). ``top_k=0`` and
                ``top_p=1.0`` turn the filters off; ``temperature=0`` is greedy.
            seed: Seed for sampling; every step uses its own key split from it.
            eos_token_id: Token id(s) that end a sequence; "default" takes them
                from the tokenizer, None never stops early. Finished sequences
                are filled with the pad token until all are finished.
            interventions: As in ``model.trace``; applied at every step.
            cache: Record every module output (default), joined over the
                whole text in ``tracer.activations``.

        Returns:
            GenerateTrace context manager
        """
        from .core.generate import GenerateTrace

        if eos_token_id == "default":
            eos_token_id = None
            if self.tokenizer is not None:
                ids = getattr(self.tokenizer, "eos_token_ids", None)
                if ids:
                    eos_token_id = sorted(ids)
                else:
                    eos_token_id = getattr(self.tokenizer, "eos_token_id", None)
        pad_token_id = None
        if self.tokenizer is not None:
            pad_token_id = getattr(self.tokenizer, "pad_token_id", None)
        if pad_token_id is None:
            pad_token_id = (
                eos_token_id if isinstance(eos_token_id, int) else (eos_token_id or [0])[0]
            )
        return GenerateTrace(
            self,
            inputs,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            seed=seed,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            interventions=interventions,
            cache=cache,
        )

    @property
    def generator(self) -> Any:
        """``model.generator.output``: the generated token ids inside ``model.generate`` (nnsight)."""
        from .core.generate import Generator

        return Generator(self)

    def _forward(self, inputs: mx.array) -> mx.array:
        """
        Execute the model forward pass.

        This is called by the Trace context manager.
        """
        return self.model(inputs)

    def __call__(self, *args, **kwargs):
        """
        Direct forward pass without tracing.

        For normal model usage without interpretability features.
        """
        return self.model(*args, **kwargs)

    def named_modules(self):
        """
        Iterator over all modules in the model.

        Yields:
            (name, module) tuples

        Example:
            for name, module in model.named_modules():
                print(name, type(module))
        """
        if hasattr(self.model, "named_modules"):
            return self.model.named_modules()
        else:
            # Fallback: just yield the model itself
            return [("", self.model)]

    def parameters(self):
        """Get model parameters (delegates to wrapped model)"""
        return self.model.parameters()

    def trainable_parameters(self):
        """Get trainable parameters (delegates to wrapped model)"""
        if hasattr(self.model, "trainable_parameters"):
            return self.model.trainable_parameters()
        return self.parameters()

    @property
    def output(self):
        """
        Access to model output (for use within trace context).

        Inside a trace this runs the forward pass to the end and returns the
        output as a TracedArray that can be saved.

        Example:
            with model.trace(input):
                output = model.output.save()
        """
        from .core import OutputProxy, TraceContext

        ctx = TraceContext.current()
        if ctx is not None and ctx.trace is not None:
            owner = getattr(ctx.trace, "interpretable_model", None)
            if owner is not None and owner is not self:
                raise RuntimeError(
                    "model.output was read inside a trace of another model; read the output "
                    "of the model whose trace is open."
                )
            return ctx.trace.get_model_output()
        # Not in trace context - return placeholder
        return OutputProxy(value=None, name="__model_output__")

    def train_tuned_lens(
        self,
        dataset: List[str],
        num_steps: int = 250,
        learning_rate: float = 1.0,
        momentum: float = 0.9,
        max_seq_len: int = 2048,
        gradient_clip: float = 1.0,
        save_path: Optional[str] = None,
        verbose: bool = True,
        callback: Optional[Callable[[int, float], None]] = None,
    ) -> Any:
        """
        Train a tuned lens for this model.

        The tuned lens technique (Belrose et al., 2023) trains small affine
        transformations for each layer to correct for coordinate system
        mismatches, producing more accurate intermediate predictions than
        the standard logit lens.

        Note:
            Training processes one sequence chunk at a time (no batching).
            This follows the paper's approach where each training step uses
            a single sequence of up to max_seq_len tokens.

        Args:
            dataset: List of text strings for training
            num_steps: Number of training steps (default: 250)
            learning_rate: Initial learning rate (default: 1.0)
            momentum: Nesterov momentum coefficient (default: 0.9)
            max_seq_len: Maximum sequence length for training chunks (default: 2048)
            gradient_clip: Gradient clipping norm (default: 1.0)
            save_path: Optional path to save trained weights (creates .npz and .json files)
            verbose: If True, print training progress
            callback: Optional callback function called with (step, loss) after each step

        Returns:
            Trained TunedLens instance

        Example:
            >>> model = InterpretableModel("mlx-community/Llama-3.2-1B-Instruct")
            >>> texts = ["Sample text 1", "Sample text 2", ...]
            >>> tuned_lens = model.train_tuned_lens(
            ...     texts,
            ...     num_steps=250,
            ...     save_path="tuned_lens_llama"  # Creates .npz and .json files
            ... )
            >>> # Use with tuned_lens
            >>> results = model.tuned_lens("Hello world", tuned_lens)

        Reference:
            Belrose et al., "Eliciting Latent Predictions from Transformers with the Tuned Lens"
            https://arxiv.org/abs/2303.08112
        """
        from .tuned_lens import train_tuned_lens

        return train_tuned_lens(
            self,
            dataset=dataset,
            num_steps=num_steps,
            learning_rate=learning_rate,
            momentum=momentum,
            max_seq_len=max_seq_len,
            gradient_clip=gradient_clip,
            save_path=save_path,
            verbose=verbose,
            callback=callback,
        )

    def load_tuned_lens(self, path: str) -> Any:
        """
        Load a pre-trained tuned lens from a file.

        Args:
            path: Path to the saved tuned lens weights (expects .npz and .json files)

        Returns:
            Loaded TunedLens instance

        Example:
            >>> model = InterpretableModel("mlx-community/Llama-3.2-1B-Instruct")
            >>> tuned_lens = model.load_tuned_lens("tuned_lens_llama")  # Loads .npz and .json
            >>> results = model.tuned_lens("Hello world", tuned_lens)
        """
        from .tuned_lens import TunedLens

        return TunedLens.load(path)

    def __repr__(self):
        """String representation of the model"""
        model_type = type(self.model).__name__
        num_layers = len(self.layers) if hasattr(self, "layers") else "unknown"
        has_tokenizer = self.tokenizer is not None
        return (
            f"InterpretableModel(\n"
            f"  model={model_type},\n"
            f"  layers={num_layers},\n"
            f"  tokenizer={'yes' if has_tokenizer else 'no'}\n"
            f")"
        )
