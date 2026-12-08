"""
Interleaved execution of a trace body and the model's forward pass.

Inside ``with model.trace(x):`` the body may read and write module inputs and
outputs *while* the forward pass runs, with the semantics of nnsight/nnterp::

    with model.trace("The Eiffel Tower is in"):
        h = model.layers_output[3].save()        # value when layer 3 returns
        model.layers_output[5] = h               # layer 6 onwards sees h
        logits = model.logits.save()

The forward pass runs in a worker thread and pauses only at the points the
body asks for (a module's input or output). The body runs in the caller's
thread. Exactly one of the two runs at any time: the forward hands a value to
the body and waits; the body hands control back by asking for a later point
or by leaving the ``with`` block.

If the body never asks for a value before the forward pass ends (e.g. it only
reads ``trace.activations`` or ``model.output``), no thread is used: the
forward pass runs synchronously in the caller's thread, exactly as before
interleaving existed.

During generation (:mod:`mlxterp.core.generate`) the forward pass runs once
per generated token. Points are then keyed by the generation step,
``(step, name, io)``: the forward pass sets :attr:`Interleaver.step`, the
body sets :attr:`Interleaver.body_step` (``tracer.iter[...]``). A plain
trace is always at step 0.

MLX streams are bound to the thread that created them, and arrays built on one
thread's default stream cannot be evaluated on another. While interleaving,
both threads therefore run on one stream created with
``mx.new_thread_unsafe_stream``; the strict hand-off guarantees that it is
never used concurrently. Whatever the body hands back to the forward pass is
evaluated in the body's thread first, so the forward thread never has to
evaluate a graph that refers to the caller's own stream.

MLX's global random state is also per thread. The forward pass therefore
runs under its own seed (``forward_seed``), in whichever thread it runs, so
unkeyed ``mx.random`` calls inside it depend on the caller's seed and give
the same numbers with and without interleaving (see ``Trace.__enter__``).

Writes keep the value's structure: a written array must have the shape of
the value it replaces and is cast to its dtype (with a
:class:`WriteDtypeWarning`); the same holds for in-place edits.
"""

import os
import sys
import threading
import warnings
from typing import Any, Callable, Dict, Optional, Set, Tuple

import mlx.core as mx

from .proxy import TracedArray

# a hook point: (full module name, "input" | "output" | "attention_weights")
Point = Tuple[str, str]
MODEL_OUTPUT: Point = ("__model_output__", "output")
# a point at one generation step: (step, full module name, io)
StepPoint = Tuple[int, str, str]

_NOTHING = object()
_SHARED_STREAMS: Dict[Any, Any] = {}
_SHARED_STREAMS_LOCK = threading.Lock()


def _shared_stream(device) -> Any:
    """One thread-unsafe stream per device, reused by all interleaved traces."""
    with _SHARED_STREAMS_LOCK:
        key = str(device)
        if key not in _SHARED_STREAMS:
            _SHARED_STREAMS[key] = mx.new_thread_unsafe_stream(device)
        return _SHARED_STREAMS[key]


class _Aborted(BaseException):
    """Unwinds the forward thread when the trace body raised."""


class MissedPointError(RuntimeError):
    """A trace body asked for a value the forward pass cannot provide (any more)."""


class WriteDtypeWarning(UserWarning):
    """A value written into the forward pass was cast to the dtype of the value it replaces."""


_PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def warn_user(message: str, category: type = UserWarning) -> None:
    """``warnings.warn`` pointing at the first frame outside the mlxterp package."""
    level, frame = 2, sys._getframe(1)  # stacklevel 2 is warn_user's caller
    while frame is not None and os.path.abspath(frame.f_code.co_filename).startswith(_PACKAGE_DIR):
        level, frame = level + 1, frame.f_back
    warnings.warn(message, category, stacklevel=level)


def _eval_arrays(value: Any) -> None:
    """Evaluate the arrays in a value (an array or a tuple of them)."""
    if isinstance(value, mx.array):
        mx.eval(value)
    elif isinstance(value, tuple):
        arrays = [v for v in value if isinstance(v, mx.array)]
        if arrays:
            mx.eval(*arrays)


def _was_edited(value: Any) -> bool:
    """True if the body edited the handle(s) in place (see TracedArray)."""
    if isinstance(value, tuple):
        return any(_was_edited(v) for v in value)
    return bool(getattr(value, "_mlxterp_edited", False))


def _new_handles(value: Any, name: str) -> Any:
    """New :class:`TracedArray` handle(s) for a written value (never the caller's object)."""
    if isinstance(value, mx.array):
        traced = TracedArray(value)
        traced._mlxterp_name = name
        return traced
    if isinstance(value, tuple):
        return tuple(_new_handles(v, name) for v in value)
    return value


def conform(value: Any, original: Any, where: str, edited: bool = False) -> Any:
    """
    ``value`` with the structure of ``original``, the value it replaces.

    Arrays must keep their shape (ValueError otherwise) and are cast to the
    original dtype with a :class:`WriteDtypeWarning`. Tuples must keep their
    length; their non-array elements are not checked. Values of other points
    (e.g. ``None`` at a generation step start) are returned unchanged.
    """
    how = "edited in place to" if edited else "written with"
    if isinstance(original, mx.array):
        if not isinstance(value, mx.array):
            raise TypeError(
                f"{where} is an array of shape {tuple(original.shape)}; it cannot be {how} a "
                f"{type(value).__name__}. Write an array of the same shape (e.g. mx.full_like(h, 0.0))."
            )
        if tuple(value.shape) != tuple(original.shape):
            raise ValueError(
                f"{where} has shape {tuple(original.shape)}; it cannot be {how} an array of shape "
                f"{tuple(value.shape)}. Writes must keep the shape (to add a vector, write `h + v`)."
            )
        if value.dtype != original.dtype:
            warn_user(
                f"{where} has dtype {original.dtype}; the value {how} {value.dtype} was cast to "
                f"{original.dtype} so the rest of the forward pass keeps the model's precision.",
                WriteDtypeWarning,
            )
            value = value.astype(original.dtype)
        return value
    if isinstance(original, tuple):
        if not isinstance(value, tuple) or len(value) != len(original):
            raise ValueError(
                f"{where} is a tuple of {len(original)} elements; it cannot be {how} "
                f"{'a tuple of %d' % len(value) if isinstance(value, tuple) else 'a ' + type(value).__name__}."
            )
        return tuple(
            conform(v, o, f"element {i} of {where}", edited) if isinstance(o, mx.array) else v
            for i, (v, o) in enumerate(zip(value, original))
        )
    return value


_STREAM_ERROR_HINT = (
    "An array used inside the forward pass was created outside the trace and has not been "
    "evaluated yet, so the forward pass (which runs in another thread) cannot compute it. "
    "Call mx.eval(...) on such arrays (e.g. steering vectors used in interventions=) "
    "before entering the trace."
)


def _point_name(point: Point) -> str:
    return point[0] if point == MODEL_OUTPUT else f"{point[0]}.{point[1]}"


def _describe(point: Point) -> str:
    name, io = point
    if point == MODEL_OUTPUT:
        return "the model output"
    return f"the {io} of '{name}'"


class Interleaver:
    """
    Strict hand-off between a trace body and the forward pass.

    ``run_forward`` runs the model and returns its output. Wrappers call
    :meth:`at_point` at every hook point; the body calls :meth:`get`,
    :meth:`set`, :meth:`finish` and :meth:`abort`.
    """

    def __init__(self, run_forward: Callable[[], Any]):
        self._run_forward = run_forward
        self.mode = "idle"  # idle -> sync | thread -> done
        self.output: Any = None

        self._cv = threading.Condition()
        self._turn = "body"
        self._pending: Optional[StepPoint] = None
        self._parked: Optional[StepPoint] = None
        self._value: Any = None
        self._replacement: Any = _NOTHING
        self._passed: Set[StepPoint] = set()
        self.step = 0  # generation step of the forward pass
        self.body_step = 0  # generation step the trace body talks about
        self._abort = False
        self._error: Optional[BaseException] = None
        self._error_reported = False
        self._thread: Optional[threading.Thread] = None
        self._forward_ident: Optional[int] = None
        self._body_stream = None
        self._ran_sync = False
        self._original: Any = None  # value the model produced at the parked point
        self.forward_seed: Optional[int] = None  # seed of MLX's random state in the forward pass

    # ------------------------------------------------------------------
    # forward side
    # ------------------------------------------------------------------

    def in_forward(self) -> bool:
        """True if called from the forward pass of this trace (not from foreign code)."""
        return self._forward_ident is not None and self._forward_ident == threading.get_ident()

    def is_pending(self, point: Point) -> bool:
        """True if the trace body is waiting for ``point``."""
        return self.mode == "thread" and self._pending == (self.step,) + point

    def not_started(self, name: str) -> bool:
        """True if module ``name`` has not started running (or waits at its input)."""
        if self.mode == "idle":
            return True
        step = self.body_step
        if self.mode != "thread" or (step, name, "output") in self._passed:
            return False
        if (step, name, "input") in self._passed:
            return self._parked == (step, name, "input")
        return True

    def at_point(self, point: Point, value: Any) -> Any:
        """
        Hook point reached by the forward pass.

        Returns the value the forward pass continues with: the original, the
        object handed to the body (which reflects in-place edits), or the
        body's replacement.
        """
        if self.mode != "thread":
            return value
        point = (self.step,) + point
        with self._cv:
            self._passed.add(point)
            if self._abort:
                raise _Aborted()
            if self._pending != point:
                return value
            handed = TracedArray.wrap(value, _point_name(point[1:]))
            self._parked, self._value, self._pending = point, handed, None
            self._original = value
            self._turn = "body"
            self._cv.notify_all()
            self._cv.wait_for(lambda: self._turn == "forward")
            if self._abort:
                raise _Aborted()
            result = handed if self._replacement is _NOTHING else self._replacement
            self._parked, self._value, self._replacement = None, None, _NOTHING
            self._original = None
            return result

    def _thread_main(self, stream) -> None:
        self._forward_ident = threading.get_ident()
        try:
            with mx.stream(stream):
                with self._cv:
                    self._cv.wait_for(lambda: self._turn == "forward")
                if self._abort:
                    return
                if self.forward_seed is not None:
                    mx.random.seed(self.forward_seed)  # this thread's own random state
                output = self._run_forward()
                self.output = self.at_point(MODEL_OUTPUT, output)
        except _Aborted:
            pass
        except BaseException as e:  # handed to the body thread
            if isinstance(e, RuntimeError) and "no Stream" in str(e):
                wrapped = RuntimeError(f"{e} {_STREAM_ERROR_HINT}")
                wrapped.__cause__ = e
                e = wrapped
            self._error = e
        finally:
            self._forward_ident = None
            with self._cv:
                self.mode = "done"
                self._turn = "body"
                self._cv.notify_all()

    # ------------------------------------------------------------------
    # body side
    # ------------------------------------------------------------------

    def _start_thread(self) -> None:
        stream = _shared_stream(mx.default_device())
        self._body_stream = mx.stream(stream)
        self._body_stream.__enter__()
        self.mode = "thread"
        self._thread = threading.Thread(
            target=self._thread_main, args=(stream,), name="mlxterp-forward", daemon=True
        )
        self._thread.start()

    def _end_thread(self) -> None:
        """Wait for the forward thread and give the caller its own stream back (idempotent)."""
        try:
            if self._thread is not None:
                self._thread.join()
                self._thread = None
        finally:
            if self._body_stream is not None:
                stream, self._body_stream = self._body_stream, None
                stream.__exit__(None, None, None)

    def _raise_forward_error(self, again: bool = False) -> None:
        """Raise the forward pass's error (once, or ``again`` when the trace ends)."""
        if self._error is not None and (again or not self._error_reported):
            self._error_reported = True
            raise self._error

    def _settle(self) -> None:
        """
        Prepare the parked value for the forward pass before handing control back.

        The value the forward pass continues with (the handed array, or a
        written replacement) keeps the original's shape and dtype, and is
        evaluated here in the body's thread. Only values edited in place need
        this: a written replacement was checked and evaluated by ``set``, and
        an unedited handed value is the model's own.
        """
        if self.mode != "thread" or self._parked is None:
            return
        current = self._value if self._replacement is _NOTHING else self._replacement
        if not _was_edited(current):
            return
        settled = conform(current, self._original, _describe(self._parked[1:]).capitalize(), True)
        if settled is not current:
            self._replacement = _new_handles(settled, _point_name(self._parked[1:]))
            settled = self._replacement
        _eval_arrays(settled)

    def _advance_to(self, point: StepPoint) -> None:
        """Let the forward pass run until it reaches ``point`` (or ends)."""
        self._settle()
        with self._cv:
            self._pending = point
            self._turn = "forward"
            self._cv.notify_all()
            self._cv.wait_for(lambda: self._turn == "body")
        if self.mode == "done":
            self._end_thread()
            self._raise_forward_error()

    def _reach(self, point: Point) -> bool:
        """Make the forward pass park at ``point`` of the body's step. False if that is impossible."""
        point = (self.body_step,) + point
        if self.mode == "thread" and self._parked == point:
            return True
        if self.mode == "idle":
            self._start_thread()
        if self.mode != "thread" or point in self._passed:
            return False
        self._advance_to(point)
        return self.mode == "thread" and self._parked == point

    def get(self, point: Point, recorded: Callable[[], Any] = lambda: None) -> Any:
        """
        Value at ``point``, waiting for the forward pass to reach it.

        Points the forward pass has already passed can still be read if their
        value was recorded (``recorded()`` returns it); writing them is
        impossible.
        """
        if point == MODEL_OUTPUT and self.mode in ("idle", "done"):
            self.finish()
            return TracedArray.wrap(self.output, _point_name(point))
        if self._reach(point):
            return self._value if self._replacement is _NOTHING else self._replacement
        if point == MODEL_OUTPUT:
            self.finish()
            return TracedArray.wrap(self.output, _point_name(point))
        value = recorded()
        if value is not None:
            return TracedArray.wrap(value, _point_name(point))
        raise MissedPointError(
            f"Cannot read {_describe(point)}: {self._why_missed(point)}. Inside a trace, "
            "access module values in the order the model computes them; values of points "
            "already passed can only be read if they were recorded (cache=True)."
        )

    def _why_missed(self, point: Point) -> str:
        if self._ran_sync:
            return "the forward pass has already run"
        if (self.body_step,) + point in self._passed:
            return "the forward pass already passed it"
        return "the forward pass ended without reaching it (the module was not called)"

    def set(self, point: Point, value: Any) -> None:
        """Replace the value at ``point``; the rest of the forward pass uses ``value``."""
        if not self._reach(point):
            raise MissedPointError(
                f"Cannot set {_describe(point)}: {self._why_missed(point)}. Inside a trace, "
                "set values in the order the model computes them."
            )
        name = _point_name(point)
        value = conform(value, self._original, _describe(point).capitalize())
        # materialize in the body thread, so the forward thread never has to
        # evaluate a graph built on another thread's stream
        _eval_arrays(value)
        # a new handle: reading the point again returns this very object, so
        # in-place edits after the write reach the model (nnsight), while the
        # caller's own array is neither renamed nor handed to the model
        self._replacement = _new_handles(value, name)

    def finish(self) -> Any:
        """Run the forward pass to the end and return the model output."""
        if self.mode == "idle":
            self.mode = "sync"
            self._ran_sync = True
            self._forward_ident = threading.get_ident()
            resume = None
            if self.forward_seed is not None:
                # the forward pass runs in the caller's thread: give it its own
                # seed and continue the caller's random sequence afterwards
                resume = int(mx.random.randint(0, 2**31 - 1, ()).item())
                mx.random.seed(self.forward_seed)
            try:
                self.output = self._run_forward()
            except BaseException as e:
                self._error, self._error_reported = e, True
                raise
            finally:
                self._forward_ident = None
                self.mode = "done"
                if resume is not None:
                    mx.random.seed(resume)
        elif self.mode == "thread":
            self._settle()
            with self._cv:
                self._pending = None
                self._turn = "forward"
                self._cv.notify_all()
                self._cv.wait_for(lambda: self.mode == "done")
            self._end_thread()
        # also if the body caught the error earlier: the trace did not succeed
        self._raise_forward_error(again=True)
        return self.output

    def abort(self) -> None:
        """
        Stop the forward pass (the trace body raised, or the wait for the end
        of the forward pass was interrupted, e.g. by Ctrl-C).
        """
        if self.mode == "thread":
            with self._cv:
                self._abort = True
                self._turn = "forward"
                self._cv.notify_all()
        self._end_thread()
        self.mode = "done"

    @property
    def finished(self) -> bool:
        return self.mode == "done"
