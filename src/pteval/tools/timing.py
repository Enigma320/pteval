from __future__ import annotations

import threading
import warnings
from collections.abc import Mapping
from contextlib import nullcontext
from functools import wraps
from time import perf_counter
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn

from ..utils import (
    classify_pt_error,
    fancy_printer,
    get_model_device,
    input_handler,
    mean_confidence_interval,
    model_handler,
    mps_available,
    push_to_device,
    remove_outliers,
    sync_device,
)
from ..utils.device import _make_amp_ctx
from .config import auto_update_defaults, tools_cfg


def _percentile(sorted_values: List[float], percentile: float) -> float:
    """Return a percentile (0-100) from a non-empty sorted list (linear interpolation)."""
    if not sorted_values:
        raise ValueError("Cannot compute a percentile of an empty list.")
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (len(sorted_values) - 1) * (percentile / 100.0)
    low = int(rank)
    high = min(low + 1, len(sorted_values) - 1)
    weight = rank - low
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * weight


def _mean_std(values: List[float]) -> Tuple[float, float]:
    """Return the mean and sample standard deviation of a non-empty list."""
    mean = sum(values) / len(values)
    n = len(values)
    var = sum((x - mean) ** 2 for x in values) / (n - 1) if n > 1 else 0.0
    return mean, var ** 0.5


def _infer_batch_size(inputs: Any) -> Optional[int]:
    """Return the leading dimension of the first tensor found in ``inputs``."""
    if isinstance(inputs, torch.Tensor):
        return int(inputs.shape[0]) if inputs.ndim >= 1 else None
    if isinstance(inputs, Mapping):
        values = inputs.values()
    elif isinstance(inputs, (list, tuple)):
        values = inputs
    else:
        return None
    for item in values:
        size = _infer_batch_size(item)
        if size is not None:
            return size
    return None


@auto_update_defaults
def get_inference_time(models :Union [Dict[str, nn.Module], List[nn.Module], nn.Module],
                       inputs: Union [Dict[str, torch.Tensor], List [torch.Tensor], torch.Tensor],
                       device: Union[str, torch.device] ="cpu", fancy_print: bool=tools_cfg.fancy_print,
                       frequency:int=25, skip_first:int=3, skip_last:int=2, precision:int = tools_cfg.precision,
                       z_scores_t: float = 2.5, return_raw_nums:bool =False,
                       use_amp: bool = False, amp_dtype: Optional[torch.dtype] = None,
                       include_percentiles: bool = False, offload_per_iter: Optional[bool] = None,
                       **kwargs) -> Union[Dict[str, Tuple[float, float]], Dict[str, List[float]], Dict[str, Dict[str, float]]]:

    r"""Measure inference latency in milliseconds for one or more models.

    Each model runs ``frequency`` times. The first ``skip_first`` and last
    ``skip_last`` runs are dropped. Mean and standard deviation use the
    z-score filtered samples and the sample standard deviation (``n - 1``).
    Percentiles are computed on all post-warmup samples before outlier
    filtering, so tail latencies are not removed. The original model training
    mode and device are restored before return.

    Args:
        models (Union[Dict[str, nn.Module], List[nn.Module], nn.Module]):
            One model, a list of models, or a dictionary of named models.
        inputs (Union[Dict[str, torch.Tensor], List[torch.Tensor], torch.Tensor]):
            Inputs for the model(s). Supports tensors, tuples or lists for
            multi-input models, and mappings for Hugging Face style models.
        device (Union[str, torch.device], optional): Device for inference, for
            example ``'cpu'``, ``'cuda:0'``, ``'mps'``, or ``torch.device('cpu')``.
            Defaults to ``'cpu'``.
        fancy_print (bool, optional): If ``True``, print a formatted table.
            Defaults to ``tools_cfg.fancy_print``.
        frequency (int, optional): Number of inference runs per model.
            Defaults to ``25``.
        skip_first (int, optional): Number of initial runs to skip.
            Defaults to ``3``.
        skip_last (int, optional): Number of final runs to skip.
            Defaults to ``2``.
        precision (int, optional): Decimal places for printed float values.
            Defaults to ``tools_cfg.precision``.
        z_scores_t (float, optional): Z-score threshold for outlier removal
            before mean and standard deviation. Must be ``>= 0``. Percentiles
            are not filtered. Defaults to ``2.5``.
        return_raw_nums (bool, optional): If ``True``, return raw per-run times
            in milliseconds as a list. Defaults to ``False``.
        use_amp (bool, optional): If ``True``, run forward passes inside
            ``torch.autocast`` (mixed precision). Defaults to ``False``.
        amp_dtype (Optional[torch.dtype]): Autocast dtype. If ``None``, uses
            ``torch.float16`` on CUDA/MPS/XPU and ``torch.bfloat16`` on CPU.
            Defaults to ``None``.
        include_percentiles (bool, optional): If ``True``, each model maps to a
            dict with ``mean``, ``std``, ``ci95_low``, ``ci95_high``, ``p50``,
            ``p95``, and ``p99`` values in milliseconds. Percentiles use all
            post-warmup samples before outlier filtering. The 95% confidence
            interval is for the mean of the filtered samples. Defaults to
            ``False``.
        offload_per_iter (Optional[bool], optional): Controls CUDA offloading
            between iterations. If ``None``, offload only when the device is
            CUDA and more than one model is timed. If ``True`` and CUDA is
            used with more than one model, move each model to CPU and call
            ``torch.cuda.empty_cache()`` after every iteration. If ``False``,
            all models stay on the device. Offloading lowers GPU peak memory
            but can change allocator behavior and timings. Defaults to
            ``None``.
        **kwargs (Any): Extra options filled by ``@auto_update_defaults``.

    Returns:
        Union[Dict[str, Tuple[float, float]], Dict[str, List[float]], Dict[str, Dict[str, float]]]:
        Model name to ``(mean, std)`` by default, raw run lists when
        ``return_raw_nums=True``, or percentile dicts when
        ``include_percentiles=True``. All times are in milliseconds.

    Raises:
        ValueError: If ``skip_first`` or ``skip_last`` is negative, if
            ``frequency`` is not greater than ``skip_first + skip_last``, if
            ``z_scores_t < 0``, or if ``include_percentiles`` and
            ``return_raw_nums`` are both ``True``.
        RuntimeError: If the selected device or autocast backend is not
            available, or if CUDA is out of memory with ``ignore_oom=False``.

    Note:
        Models are evaluated in a fair, interleaved order. Initial inference
        runs often have high variance, so use ``skip_first >= 2``. When
        ``offload_per_iter=False`` and many large models do not fit on the GPU
        together, set ``offload_per_iter=True`` to reduce GPU memory use.

    Examples:
        >>> model = nn.Sequential(nn.Conv2d(8, 16, 3, 1), nn.BatchNorm2d(16), nn.ReLU())
        >>> inp1 = torch.randn(1, 8, 24, 24)
        >>> out = get_inference_time(model, inp1, fancy_print=False, precision=6)
        >>> len(out['model_1']) == 2
        True
        >>> out = get_inference_time(
        ...     model, inp1, fancy_print=False, frequency=10,
        ...     skip_first=3, skip_last=1, return_raw_nums=True,
        ... )
        >>> len(out['model_1']) > 0
        True
    """
    device = str(device).lower()
    # Check these before torch.device() so older PyTorch builds give a clear error.
    if device.startswith("mps") and not mps_available():
        raise RuntimeError("MPS is not available on this system.")
    if device.startswith("xpu") and not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        raise RuntimeError("XPU is not available on this system.")
    torch_dev = torch.device(device)
    dev_is_cuda = torch_dev.type == "cuda"

    if skip_first < 0 or skip_last < 0:
        raise ValueError(
            f"skip_first ({skip_first}) and skip_last ({skip_last}) must be >= 0."
        )
    if z_scores_t < 0:
        raise ValueError(f"z_scores_t must be >= 0, got {z_scores_t}.")
    if include_percentiles and return_raw_nums:
        raise ValueError(
            "include_percentiles=True and return_raw_nums=True cannot be used together."
        )
    if frequency <= skip_first + skip_last:
        raise ValueError(
            f"frequency ({frequency}) must be greater than skip_first + skip_last ({skip_first + skip_last})."
        )
    if dev_is_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. A CUDA-enabled GPU is required.")
    _amp_ctx = _make_amp_ctx(torch_dev.type, use_amp, amp_dtype)

    if kwargs["handle_args"]:
        models = model_handler(models)
        inputs = input_handler(models, inputs, kwargs["auto_unpacking"])

    out: Dict[str, Any] = {k: [] for k in models.keys()}
    ignore_list: List[str] = []

    orig_states = {k: (m.training, get_model_device(m)) for k, m in models.items()}
    if offload_per_iter is None:
        offload_per_iter = dev_is_cuda and len(models) > 1
    else:
        offload_per_iter = bool(offload_per_iter) and dev_is_cuda and len(models) > 1
    cuda_ctx = (
        torch.cuda.device(torch_dev)
        if (dev_is_cuda and torch_dev.index is not None and torch.cuda.device_count() > 1)
        else nullcontext()
    )

    cached_inputs: Dict[str, Any] = {}
    try:
        if not offload_per_iter:
            for model_idx, model in models.items():
                try:
                    model.to(device)
                    model.eval()
                    cached_inputs[model_idx] = push_to_device(inputs[model_idx], device)
                except RuntimeError as e:
                    err_type = classify_pt_error(e)
                    if kwargs["ignore_oom"] and dev_is_cuda and err_type == "OutOfMem":
                        warnings.warn(
                            f"CUDA OOM while preparing inference timing for model '{model_idx}'.",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                        ignore_list.append(model_idx)
                        model.to("cpu")
                        torch.cuda.empty_cache()
                    else:
                        raise

        for _ in range(frequency):
            for model_idx, model in models.items():
                if model_idx in ignore_list:
                    continue

                y = None
                inp = None
                try:
                    if offload_per_iter:
                        inp = push_to_device(inputs[model_idx], device)
                        model.to(device)
                        model.eval()
                    else:
                        inp = cached_inputs[model_idx]

                    if dev_is_cuda:
                        with cuda_ctx:
                            start_event = torch.cuda.Event(enable_timing=True)
                            end_event = torch.cuda.Event(enable_timing=True)
                            with torch.no_grad(), _amp_ctx():
                                start_event.record()
                                y = model(inp)
                                end_event.record()
                            torch.cuda.synchronize(torch_dev)
                            inf_time = start_event.elapsed_time(end_event)  # natively in ms
                        if offload_per_iter:
                            model.to("cpu")
                            torch.cuda.empty_cache()
                    else:
                        with torch.no_grad(), _amp_ctx():
                            sync_device(torch_dev)
                            ts = perf_counter()
                            y = model(inp)
                            sync_device(torch_dev)
                            tn = perf_counter()
                        inf_time = (tn - ts) * 1000.0

                    out[model_idx].append(inf_time)
                except RuntimeError as e:
                    err_type = classify_pt_error(e)
                    if kwargs["ignore_oom"] and dev_is_cuda and err_type == "OutOfMem":
                        warnings.warn(
                            f"CUDA OOM during inference timing for model '{model_idx}'.",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                        ignore_list.append(model_idx)
                        cached_inputs.pop(model_idx, None)
                        y = None
                        inp = None
                        model.to("cpu")
                        torch.cuda.empty_cache()
                    else:
                        raise
                finally:
                    del y, inp
    finally:
        cached_inputs.clear()
        any_cuda_restore = any(
            dev is not None and dev.type == "cuda" for _, dev in orig_states.values()
        )
        if dev_is_cuda or any_cuda_restore:
            torch.cuda.empty_cache()
        for model_idx, model in models.items():
            prev_training, orig_dev = orig_states[model_idx]
            if orig_dev is not None:
                try:
                    model.to(orig_dev)
                except RuntimeError as restore_err:
                    if classify_pt_error(restore_err) == "OutOfMem":
                        warnings.warn(
                            f"Could not restore model '{model_idx}' to {orig_dev} due to CUDA OOM; left on CPU.",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                        model.cpu()
                    else:
                        raise
            model.train(prev_training)
        if dev_is_cuda or any_cuda_restore:
            torch.cuda.empty_cache()

    for model_idx in out.keys():
        if model_idx not in ignore_list:
            valid_data = out[model_idx][(skip_first):(frequency-skip_last)]
            if return_raw_nums:
                out[model_idx] = remove_outliers(valid_data, z_scores_t)
            else:
                filtered_data = remove_outliers(valid_data, z_scores_t)
                mean, std = _mean_std(filtered_data)
                if include_percentiles:
                    sorted_data = sorted(valid_data)
                    ci_low, ci_high = mean_confidence_interval(filtered_data, 0.95)
                    out[model_idx] = {
                        "mean": mean,
                        "std": std,
                        "ci95_low": ci_low,
                        "ci95_high": ci_high,
                        "p50": _percentile(sorted_data, 50),
                        "p95": _percentile(sorted_data, 95),
                        "p99": _percentile(sorted_data, 99),
                    }
                else:
                    out[model_idx] = mean, std
        else:
            out[model_idx] = "OutOfMem"


    if fancy_print:
        printable_out = {}
        for model_idx, mean_std in out.items():
            if isinstance(mean_std, dict):
                printable_out[model_idx] = (
                    f"mean={round(mean_std['mean'], precision)}±{round(mean_std['std'], precision)} "
                    f"p50={round(mean_std['p50'], precision)} "
                    f"p95={round(mean_std['p95'], precision)} "
                    f"p99={round(mean_std['p99'], precision)}"
                )
            elif isinstance(mean_std, tuple):
                mean, std = mean_std
                printable_out[model_idx] = (
                    f"{round(mean, precision)}±{round(std, precision)}"
                )
            elif isinstance(mean_std, list):
                printable_out[model_idx] = str([round(i, precision) for i in mean_std])
            else:
                printable_out[model_idx] = mean_std

        fancy_printer(printable_out, title="inference time(ms)")
    return out


@auto_update_defaults
def get_throughput(models :Union [Dict[str, nn.Module], List[nn.Module], nn.Module],
                   inputs: Union [Dict[str, torch.Tensor], List [torch.Tensor], torch.Tensor],
                   device: Union[str, torch.device] = "cpu", batch_size: Optional[int] = None,
                   fancy_print: bool = tools_cfg.fancy_print,
                   frequency: int = 25, skip_first: int = 3, skip_last: int = 2,
                   precision: int = tools_cfg.precision, z_scores_t: float = 2.5,
                   use_amp: bool = False, amp_dtype: Optional[torch.dtype] = None,
                   **kwargs) -> Dict[str, Any]:
    r"""Estimate model throughput in samples per second.

    Throughput is ``batch_size * 1000 / mean_latency_ms``. Latency is measured
    with :func:`get_inference_time`. Models and inputs are normalized first, so
    each model can have its own inferred batch size. A zero or negative mean
    latency returns ``float('inf')``.

    Args:
        models : Model(s) to time. Same forms as :func:`get_inference_time`.
        inputs : Input tensor(s) or input mapping. When ``batch_size`` is
            ``None``, the batch size is inferred per model from the first
            tensor's leading dimension.
        device (Union[str, torch.device]): Device to run inference on. Defaults to ``'cpu'``.
        batch_size (int, optional): Explicit positive integer batch size override.
            Defaults to ``None``.
        fancy_print (bool): If ``True``, prints a table. Defaults to ``tools_cfg.fancy_print``.
        frequency, skip_first, skip_last, precision, z_scores_t, use_amp, amp_dtype:
            Passed to :func:`get_inference_time`.

    Returns:
        Dict[str, Any]: Mapping of model name to throughput in samples/second.

    Raises:
        ValueError: If ``batch_size`` is not a positive integer, or if no
            tensor batch size can be inferred.

    Example:
        >>> x = torch.randn(32, 8, 24, 24)
        >>> tools.get_throughput(model, x, fancy_print=False)
        {'model_1': 4210.53}
    """
    handle_args = kwargs.get("handle_args", tools_cfg.handle_args)
    if handle_args:
        norm_models = model_handler(models)
        norm_inputs = input_handler(
            norm_models, inputs, kwargs.get("auto_unpacking", tools_cfg.auto_unpacking)
        )
    else:
        norm_models = models
        norm_inputs = inputs

    per_model_batch: Dict[Any, int] = {}
    single_batch: Optional[int] = None
    if batch_size is not None:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError(
                f"Invalid batch size: batch_size must be a positive integer, got {batch_size!r}."
            )
        if isinstance(norm_models, Mapping):
            per_model_batch = {k: batch_size for k in norm_models.keys()}
        else:
            single_batch = batch_size
    elif isinstance(norm_models, Mapping):
        for model_idx in norm_models.keys():
            if isinstance(norm_inputs, Mapping) and model_idx in norm_inputs:
                model_inp = norm_inputs[model_idx]
            else:
                model_inp = norm_inputs
            inferred = _infer_batch_size(model_inp)
            if inferred is None or inferred <= 0:
                raise ValueError(
                    "Could not infer a positive batch size from inputs. Pass batch_size explicitly."
                )
            per_model_batch[model_idx] = inferred
    else:
        inferred = _infer_batch_size(norm_inputs)
        if inferred is None or inferred <= 0:
            raise ValueError(
                "Could not infer a positive batch size from inputs. Pass batch_size explicitly."
            )
        single_batch = inferred

    call_kwargs = dict(kwargs)
    call_kwargs["handle_args"] = False
    call_kwargs["auto_unpacking"] = False
    times = get_inference_time(
        norm_models, norm_inputs, device=device, fancy_print=False,
        frequency=frequency, skip_first=skip_first, skip_last=skip_last,
        precision=precision, z_scores_t=z_scores_t,
        use_amp=use_amp, amp_dtype=amp_dtype, **call_kwargs
    )

    out: Dict[str, Any] = {}
    for model_idx, value in times.items():
        if isinstance(value, tuple):
            mean, _ = value
            batch = per_model_batch.get(model_idx, single_batch)
            if batch is None:
                out[model_idx] = "ERROR"
            elif mean > 0:
                out[model_idx] = batch * 1000.0 / mean
            else:
                out[model_idx] = float("inf")
        else:
            out[model_idx] = value

    if fancy_print:
        printable_out = {
            k: round(v, precision)
            if isinstance(v, float) and v != float("inf")
            else v
            for k, v in out.items()
        }
        fancy_printer(printable_out, title="throughput(samples/s)")
    return out


class ExecutionTimer:
    r"""High-precision timing utility for Python and PyTorch workflows.

    Supports four usage modes:

    1. **Context manager**: ``with ExecutionTimer(cuda_sync=True) as t: ...``
    2. **Manual start/end markers**: ``ExecutionTimer.start()`` / ``ExecutionTimer.end()``
    3. **Single-call measurement**: ``ExecutionTimer.measure_function(...)``
    4. **Multi-run statistical benchmarking**: ``ExecutionTimer.benchmark_function(...)``

    All measurements use :func:`time.perf_counter` and report durations in seconds.
    Pass ``cuda_sync=True`` when timing asynchronous CUDA operations to ensure
    all queued GPU kernels finish before the clock starts and stops. For MPS or
    XPU devices, pass ``device='mps'`` or ``device='xpu'``; the timer calls
    :func:`pteval.utils.sync_device` before starting and stopping.

    Args:
        name (str, optional): Optional label printed when ``print_result=True``.
            Defaults to ``None``.
        print_result (bool, optional): If ``True``, prints elapsed time on context
            exit. Defaults to ``False``.
        cuda_sync (bool, optional): If ``True`` and CUDA is available, calls
            ``torch.cuda.synchronize()`` before starting and stopping the timer.
            Defaults to ``False``.
        device (str or torch.device, optional): Device to synchronize through
            ``sync_device`` (for example ``'mps'``, ``'xpu'``, or ``'cuda:0'``).
            Defaults to ``None``.

    Attributes:
        elapsed (Optional[float]): Elapsed time in seconds after exiting the
            context manager, or ``None`` if not yet completed.

    Example::

        >>> with ExecutionTimer(name="forward", cuda_sync=True) as t:
        ...     with torch.no_grad():
        ...         y = model(x)
        >>> print(f"Forward took {t.elapsed_ms:.3f} ms")
    """

    _thread_state = threading.local()

    def __init__(
        self,
        name: Optional[str] = None,
        print_result: bool = False,
        cuda_sync: bool = False,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        self.name = name
        self.print_result = print_result
        self.cuda_sync = cuda_sync
        self.device = device
        self.elapsed: Optional[float] = None
        self._ctx_start: Optional[float] = None

    @property
    def elapsed_ms(self) -> Optional[float]:
        """Optional[float]: Elapsed time in milliseconds, or ``None`` if unavailable."""
        return None if self.elapsed is None else self.elapsed * 1000.0

    @staticmethod
    def _sync_cuda(
        cuda_sync: bool,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        device_is_cuda = False
        if device is not None:
            try:
                device_is_cuda = torch.device(device).type == "cuda"
            except (RuntimeError, TypeError, ValueError):
                device_is_cuda = False
        if cuda_sync and torch.cuda.is_available() and not device_is_cuda:
            torch.cuda.synchronize()
        if device is not None:
            sync_device(device)

    @staticmethod
    def _get_callable_name(func: Callable[..., Any]) -> str:
        return getattr(func, "__name__", None) or type(func).__name__

    @staticmethod
    def timed(
        func: Optional[Callable[..., Any]] = None,
        *,
        cuda_sync: bool = False,
        device: Optional[Union[str, torch.device]] = None,
        print_result: bool = False,
        no_grad: bool = False,
        name: Optional[str] = None,
    ) -> Callable[..., Any]:
        r"""Decorator that measures how long a function takes.

        Can be used as ``@ExecutionTimer.timed`` or
        ``@ExecutionTimer.timed(cuda_sync=True, no_grad=True)``. The wrapped
        function returns its original result. The last elapsed time in seconds
        is stored on ``wrapper.last_elapsed``.
        """
        def decorator(target: Callable[..., Any]) -> Callable[..., Any]:
            @wraps(target)
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                ExecutionTimer._sync_cuda(cuda_sync, device)
                start = perf_counter()
                if no_grad:
                    with torch.no_grad():
                        result = target(*args, **kwargs)
                else:
                    result = target(*args, **kwargs)
                ExecutionTimer._sync_cuda(cuda_sync, device)
                elapsed = perf_counter() - start
                wrapper.last_elapsed = elapsed
                if print_result:
                    label = name or ExecutionTimer._get_callable_name(target)
                    print(f"[ExecutionTimer] {label} executed in {elapsed:.6f} seconds")
                return result

            wrapper.last_elapsed = None
            return wrapper

        if func is not None:
            if not callable(func):
                raise TypeError(
                    f"Expected a callable for timed, got {type(func).__name__}."
                )
            return decorator(func)
        return decorator

    profile = timed

    def __enter__(self) -> ExecutionTimer:
        self._sync_cuda(self.cuda_sync, self.device)
        self._ctx_start = perf_counter()
        self.elapsed = None
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._ctx_start is None:
            return
        self._sync_cuda(self.cuda_sync, self.device)
        self.elapsed = perf_counter() - self._ctx_start
        self._ctx_start = None

        if self.print_result:
            if self.name:
                print(f"[ExecutionTimer] {self.name} executed in {self.elapsed:.6f} seconds")
            else:
                print(f"[ExecutionTimer] Elapsed time: {self.elapsed:.6f} seconds")

    @staticmethod
    def start(
        cuda_sync: bool = False,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        r"""Mark the beginning of a manually timed code section.

        Must be paired with :meth:`end`. Calling :meth:`start` again before
        :meth:`end` overwrites the previous start timestamp.

        Args:
            cuda_sync (bool, optional): If ``True`` and CUDA is available,
                synchronizes CUDA before recording the start time and becomes the
                default sync behavior for the matching :meth:`end` call.
                Defaults to ``False``.
            device (str or torch.device, optional): Device to synchronize through
                ``sync_device``. Becomes the default device for the matching
                :meth:`end` call. Defaults to ``None``.

        Example::

            >>> ExecutionTimer.start(cuda_sync=True)
            >>> y = model(x)
            >>> elapsed = ExecutionTimer.end(print_result=False)
        """
        ExecutionTimer._sync_cuda(cuda_sync, device)
        state = ExecutionTimer._thread_state
        state.cuda_sync = cuda_sync
        state.device = device
        state.start_time = perf_counter()

    @staticmethod
    def end(print_result: bool = True, cuda_sync: Optional[bool] = None,
            device: Optional[Union[str, torch.device]] = None) -> float:
        r"""Mark the end of a manually timed code section and return elapsed seconds.

        Args:
            print_result (bool, optional): If ``True``, prints the elapsed time.
                Defaults to ``True``.
            cuda_sync (bool, optional): Whether to synchronize CUDA before stopping
                the timer. If ``None``, inherits the ``cuda_sync`` flag passed to
                :meth:`start`. Defaults to ``None``.
            device (str or torch.device, optional): Device to synchronize through
                ``sync_device``. If ``None``, inherits the ``device`` passed to
                :meth:`start`. Defaults to ``None``.

        Returns:
            float: Elapsed time in seconds between :meth:`start` and :meth:`end`.

        Raises:
            RuntimeError: If :meth:`start` was not called before :meth:`end`.

        Example::

            >>> ExecutionTimer.start()
            >>> time.sleep(0.1)
            >>> elapsed = ExecutionTimer.end(print_result=True)
        """
        state = ExecutionTimer._thread_state
        start_time = getattr(state, "start_time", None)
        if start_time is None:
            raise RuntimeError("ExecutionTimer.start() must be called before end().")

        default_sync = getattr(state, "cuda_sync", False)
        default_device = getattr(state, "device", None)
        should_sync = default_sync if cuda_sync is None else cuda_sync
        should_device = default_device if device is None else device
        try:
            ExecutionTimer._sync_cuda(should_sync, should_device)
            elapsed = perf_counter() - start_time
        finally:
            state.start_time = None
            state.cuda_sync = False
            state.device = None

        if print_result:
            print(f"[ExecutionTimer] Elapsed time: {elapsed:.6f} seconds")

        return elapsed

    @staticmethod
    def measure_function(
        func: Callable[..., Any],
        *args: Any,
        print_result: bool = False,
        cuda_sync: bool = False,
        device: Optional[Union[str, torch.device]] = None,
        no_grad: bool = False,
        **kwargs: Any,
    ) -> Tuple[float, Any]:
        r"""Measure the execution time of a single callable invocation.

        Args:
            func (Callable): Function or callable object (including ``nn.Module``)
                to time.
            *args: Positional arguments forwarded to ``func``.
            print_result (bool, optional): If ``True``, prints the elapsed time.
                Defaults to ``False``.
            cuda_sync (bool, optional): If ``True`` and CUDA is available,
                synchronizes CUDA before and after invoking ``func``.
                Defaults to ``False``.
            device (str or torch.device, optional): Device to synchronize through
                ``sync_device`` before and after invoking ``func``. Defaults to ``None``.
            no_grad (bool, optional): If ``True``, run ``func`` inside
                ``torch.no_grad()``. Defaults to ``False``.
            **kwargs: Keyword arguments forwarded to ``func``.

        Returns:
            Tuple[float, Any]: A ``(elapsed_seconds, result)`` tuple.

        Raises:
            TypeError: If ``func`` is not callable.

        Example::

            >>> model = torch.nn.Linear(100, 10)
            >>> x = torch.randn(32, 100)
            >>> with torch.no_grad():
            ...     elapsed, output = ExecutionTimer.measure_function(model, x)
            >>> print(f"Forward pass took {elapsed * 1000:.2f} ms")
        """
        if not callable(func):
            raise TypeError(f"Expected a callable for func, got {type(func).__name__}.")

        ExecutionTimer._sync_cuda(cuda_sync, device)
        start = perf_counter()
        if no_grad:
            with torch.no_grad():
                result = func(*args, **kwargs)
        else:
            result = func(*args, **kwargs)
        ExecutionTimer._sync_cuda(cuda_sync, device)
        end = perf_counter()

        elapsed = end - start
        func_name = ExecutionTimer._get_callable_name(func)

        if print_result:
            print(f"[ExecutionTimer] {func_name} executed in {elapsed:.6f} seconds")

        return elapsed, result

    @staticmethod
    def benchmark_function(
        func: Callable[..., Any],
        *args: Any,
        runs: int = 10,
        warmup: int = 0,
        print_result: bool = True,
        outlier_threshold: float = 3.0,
        cuda_sync: bool = False,
        device: Optional[Union[str, torch.device]] = None,
        no_grad: bool = False,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        r"""Benchmark a callable across multiple runs with outlier removal.

        Executes optional unmeasured warmup iterations, records per-run durations,
        filters statistical outliers using z-score thresholding for mean and
        sample standard deviation, computes percentiles on all recorded runs,
        and returns summary statistics in seconds.

        Args:
            func (Callable): Function or callable object (including ``nn.Module``)
                to benchmark.
            *args: Positional arguments forwarded to ``func``.
            runs (int, optional): Number of timed iterations. Must be ``>= 1``.
                Defaults to ``10``.
            warmup (int, optional): Number of unmeasured warmup iterations executed
                before timing begins. Must be ``>= 0``. Defaults to ``0``.
            print_result (bool, optional): If ``True``, prints summary statistics.
                Defaults to ``True``.
            outlier_threshold (float, optional): Z-score threshold for outlier
                removal before mean and standard deviation. Use
                ``float('inf')`` to keep all runs. Must be ``>= 0``. Percentiles
                are computed on all runs before filtering. Defaults to ``3.0``.
            cuda_sync (bool, optional): If ``True`` and CUDA is available,
                synchronizes CUDA before and after each timed run (and after warmup).
                Defaults to ``False``.
            device (str or torch.device, optional): Device to synchronize through
                ``sync_device`` before and after each timed run (and after warmup).
                Defaults to ``None``.
            no_grad (bool, optional): If ``True``, run ``func`` inside
                ``torch.no_grad()``. Defaults to ``False``.
            **kwargs: Keyword arguments forwarded to ``func``.

        Returns:
            Dict[str, Any]: Dictionary containing:
                - ``"avg"`` (float): Mean execution time in seconds.
                - ``"std"`` (float): Standard deviation in seconds.
                - ``"var"`` (float): Variance in seconds squared.
                - ``"min"`` (float): Minimum retained execution time in seconds.
                - ``"max"`` (float): Maximum retained execution time in seconds.
                - ``"p50"`` (float): Median (50th percentile) execution time in seconds.
                - ``"p95"`` (float): 95th percentile execution time in seconds.
                - ``"p99"`` (float): 99th percentile execution time in seconds.
                - ``"runs"`` (int): Number of runs retained after outlier removal.
                - ``"times"`` (List[float]): Retained individual run times in seconds.

        Raises:
            TypeError: If ``func`` is not callable.
            ValueError: If ``runs < 1``, ``warmup < 0``, or ``outlier_threshold < 0``.

        Example::

            >>> stats = ExecutionTimer.benchmark_function(
            ...     model, x, runs=20, warmup=5, cuda_sync=True, print_result=False
            ... )
            >>> print(f"Avg: {stats['avg'] * 1000:.3f} ms ± {stats['std'] * 1000:.3f} ms")
        """
        if not callable(func):
            raise TypeError(f"Expected a callable for func, got {type(func).__name__}.")
        if runs < 1:
            raise ValueError(f"runs must be >= 1, got {runs}.")
        if warmup < 0:
            raise ValueError(f"warmup must be >= 0, got {warmup}.")
        if outlier_threshold < 0:
            raise ValueError(f"outlier_threshold must be >= 0, got {outlier_threshold}.")

        def _invoke() -> Any:
            if no_grad:
                with torch.no_grad():
                    return func(*args, **kwargs)
            return func(*args, **kwargs)

        for _ in range(warmup):
            _invoke()

        times: List[float] = []
        for _ in range(runs):
            ExecutionTimer._sync_cuda(cuda_sync, device)
            start = perf_counter()
            _invoke()
            ExecutionTimer._sync_cuda(cuda_sync, device)
            end = perf_counter()
            times.append(end - start)

        valid_data = remove_outliers(times, threshold=outlier_threshold)
        mean, std = _mean_std(valid_data)
        var = std ** 2
        sorted_data = sorted(times)
        p50 = _percentile(sorted_data, 50)
        p95 = _percentile(sorted_data, 95)
        p99 = _percentile(sorted_data, 99)

        func_name = ExecutionTimer._get_callable_name(func)
        if print_result:
            print(
                f"[ExecutionTimer] Benchmark for '{func_name}' "
                f"({len(valid_data)}/{runs} valid runs):"
            )
            print(f"  Avg: {mean:.6f} seconds")
            print(f"  Std: {std:.6f} seconds")
            print(f"  p50: {p50:.6f} seconds")
            print(f"  p95: {p95:.6f} seconds")
            print(f"  p99: {p99:.6f} seconds")

        return {
            "avg": mean,
            "std": std,
            "var": var,
            "min": min(valid_data),
            "max": max(valid_data),
            "p50": p50,
            "p95": p95,
            "p99": p99,
            "runs": len(valid_data),
            "times": valid_data,
        }
