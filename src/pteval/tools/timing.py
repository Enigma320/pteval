"""Latency and throughput timing engine.

Times one forward pass per model, filters outliers, and reports mean, standard
deviation, percentiles, confidence intervals, throughput, and wall-clock
timing. Supports adaptive warmup, bootstrap CI early stopping, AMP, and
conversion of adaptive results into fixed run counts.

Key entry points: :func:`get_inference_time`, :func:`get_throughput`,
:func:`calibrate_inf_param`, and :class:`ExecutionTimer`.
"""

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
    bootstrap_ci,
    classify_pt_error,
    fancy_printer,
    get_model_device,
    input_handler,
    is_warmup_stable,
    mean_confidence_interval,
    model_handler,
    push_to_device,
    remove_outliers,
    sync_device,
)
from ..utils.device import _make_amp_ctx, _validate_device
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


def _inference_mode_ctx() -> Any:
    """Return ``torch.inference_mode()`` on PyTorch >= 1.9, else ``no_grad()``."""
    inference_mode = getattr(torch, "inference_mode", None)
    if callable(inference_mode):
        try:
            return inference_mode()
        except Exception:
            pass
    return torch.no_grad()


def _time_single_pass(
    model: nn.Module,
    model_input: Any,
    device: str,
    torch_dev: torch.device,
    dev_is_cuda: bool,
    amp_ctx: Callable[[], Any],
    cuda_ctx: Any,
    offload_per_iter: bool,
    l2_flush_buffer: Optional[torch.Tensor] = None,
) -> float:
    """Run one timed forward pass and return latency in milliseconds."""
    y = None
    inp = None
    try:
        if offload_per_iter:
            inp = push_to_device(model_input, device)
            model.to(device)
            model.eval()
        else:
            inp = model_input

        if dev_is_cuda:
            with cuda_ctx:
                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)
                with _inference_mode_ctx(), amp_ctx():
                    if l2_flush_buffer is not None:
                        l2_flush_buffer.zero_()
                    start_event.record()
                    y = model(inp)
                    end_event.record()
                torch.cuda.synchronize(torch_dev)
                inf_time = start_event.elapsed_time(end_event)
            if offload_per_iter:
                model.to("cpu")
                torch.cuda.empty_cache()
        else:
            with _inference_mode_ctx(), amp_ctx():
                sync_device(torch_dev)
                ts = perf_counter()
                y = model(inp)
                sync_device(torch_dev)
                tn = perf_counter()
            inf_time = (tn - ts) * 1000.0
        return inf_time
    finally:
        del y, inp


@auto_update_defaults
def get_inference_time(
    models: Union[Dict[str, nn.Module], List[nn.Module], nn.Module],
    inputs: Union[Dict[str, torch.Tensor], List[torch.Tensor], torch.Tensor],
    device: Union[str, torch.device] = "cpu",
    fancy_print: bool = tools_cfg.fancy_print,
    frequency: int = 25,
    skip_first: int = 3,
    skip_last: int = 2,
    precision: int = tools_cfg.precision,
    z_scores_t: float = 2.5,
    flush_l2_cache: bool = False,
    return_raw_nums: bool = False,
    use_amp: bool = False,
    amp_dtype: Optional[torch.dtype] = None,
    include_percentiles: bool = False,
    offload_per_iter: Optional[bool] = None,
    latency_runs_out: Optional[Dict[str, List[float]]] = None,
    latency_counts_out: Optional[Dict[str, Dict[str, int]]] = None,
    adaptive: bool = False,
    tol: float = 0.01,
    confidence: float = 0.95,
    min_warmup: int = 5,
    max_warmup: int = 50,
    warmup_window: int = 5,
    warmup_alpha: float = 0.05,
    warmup_rel_tol: float = 0.03,
    min_runs: int = 15,
    max_runs: int = 500,
    check_every: int = 5,
    ci_stat: str = "median",
    bootstrap_resamples: int = 1000,
    bootstrap_seed: Optional[int] = 42,
    adaptive_meta_out: Optional[Dict[str, Dict[str, Any]]] = None,
    **kwargs: Any,
) -> Union[
    Dict[str, Tuple[float, float]],
    Dict[str, List[float]],
    Dict[str, Dict[str, float]],
]:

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
        flush_l2_cache (bool, optional): If ``True`` on CUDA, touch a zeroed
            tensor of ``max(32 MiB, 2 * L2_cache_size)`` bytes before each
            timed event to flush the L2 cache for cold-cache measurements.
            Ignored on non-CUDA devices with a warning. Defaults to ``False``.
        return_raw_nums (bool, optional): If ``True``, return raw per-run times
            in milliseconds as a list. Z-score outlier removal with
            ``z_scores_t`` still applies; pass ``z_scores_t=float('inf')`` to
            keep all post-warmup runs. Defaults to ``False``.
        latency_runs_out (Dict[str, List[float]], optional): If given, fill
            this dictionary with the post-warmup raw latency runs for each
            model. The runs use the same pass as the summary statistics, so
            callers do not need a second timing loop. This works with
            ``return_raw_nums=False`` and ``include_percentiles=True``.
            Defaults to ``None``.
        latency_counts_out (Dict[str, Dict[str, int]], optional): If given,
            fill this dictionary for each model with ``n_total`` (post-warmup
            runs before outlier removal) and ``n_retained`` (runs used for
            mean and standard deviation after outlier removal). Defaults to
            ``None``.
        adaptive (bool, optional): If ``True``, use online warmup detection
            and bootstrap early stopping instead of the fixed ``frequency``,
            ``skip_first``, and ``skip_last`` schedule. Defaults to ``False``.
        tol (float, optional): Target relative bootstrap CI half-width when
            ``adaptive=True``. Must be ``> 0``. Defaults to ``0.01``.
        confidence (float, optional): Confidence level for the adaptive
            bootstrap CI. Must be between 0 and 1. Defaults to ``0.95``.
        min_warmup (int, optional): Minimum warmup runs before stability can
            end warmup. Warmup can end early only after at least
            ``min_warmup + 2 * warmup_window`` runs, unless ``max_warmup`` is
            reached first. Defaults to ``5``.
        max_warmup (int, optional): Maximum warmup runs. Defaults to ``50``.
        warmup_window (int, optional): Window size for warmup stationarity
            checks. Defaults to ``5``.
        warmup_alpha (float, optional): Significance level for the warmup
            Mann-Whitney U test. Defaults to ``0.05``.
        warmup_rel_tol (float, optional): Allowed relative median change for
            warmup stationarity. Defaults to ``0.03``.
        min_runs (int, optional): Minimum steady-state runs for adaptive
            timing. Defaults to ``15``.
        max_runs (int, optional): Maximum steady-state runs for adaptive
            timing. Defaults to ``500``.
        check_every (int, optional): Run interval between bootstrap checks in
            adaptive timing. Defaults to ``5``.
        ci_stat (str, optional): Bootstrap statistic, ``"median"`` or
            ``"mean"``. Defaults to ``"median"``.
        bootstrap_resamples (int, optional): Number of bootstrap resamples.
            Defaults to ``1000``.
        bootstrap_seed (Optional[int], optional): Seed for the local
            bootstrap generator. Defaults to ``42``.
        adaptive_meta_out (Dict[str, Dict[str, Any]], optional): If given and
            ``adaptive=True``, fill this dictionary with per-model warmup,
            steady-state, convergence, and bootstrap CI metadata. Defaults to
            ``None``.
        use_amp (bool, optional): If ``True``, run forward passes inside
            ``torch.autocast`` (mixed precision). Defaults to ``False``.
        amp_dtype (Optional[torch.dtype]): Autocast dtype. If ``None``, uses
            ``torch.float16`` on CUDA/MPS/XPU and ``torch.bfloat16`` on CPU.
            Defaults to ``None``.
        include_percentiles (bool, optional): If ``True``, each model maps to a
            dict with ``mean``, ``std``, ``ci95_low``, ``ci95_high``, ``p50``,
            ``p95``, and ``p99`` values in milliseconds. Percentiles use all
            post-warmup samples before outlier filtering. The 95% confidence
            interval is for the mean of the filtered samples. With
            ``adaptive=True``, the dict also has ``ci_low_ms``,
            ``ci_high_ms``, ``bootstrap_ci_low``, and ``bootstrap_ci_high``
            for the adaptive bootstrap interval. Defaults to ``False``.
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
        ``include_percentiles=True``. All times are in milliseconds. A model
        that runs out of memory with ``ignore_oom=True`` maps to the string
        ``"OutOfMem"``.

    Raises:
        ValueError: If ``skip_first`` or ``skip_last`` is negative, if
            ``frequency`` is not greater than ``skip_first + skip_last``, if
            ``z_scores_t < 0``, if ``include_percentiles`` and
            ``return_raw_nums`` are both ``True``, if a CUDA device index is
            out of range, or if an adaptive timing parameter is invalid.
        RuntimeError: If the selected device or autocast backend is not
            available, or if CUDA is out of memory with ``ignore_oom=False``.

    Note:
        Models are evaluated in a fair, interleaved order. Initial inference
        runs often have high variance, so use ``skip_first >= 2``. When
        ``offload_per_iter=False`` and many large models do not fit on the GPU
        together, set ``offload_per_iter=True`` to reduce GPU memory use. When
        ``adaptive=True``, warmup stationarity checks require at least
        ``min_warmup + 2 * warmup_window`` runs before warmup can end early,
        unless ``max_warmup`` is reached first.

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
    torch_dev = _validate_device(device)
    dev_is_cuda = torch_dev.type == "cuda"

    if z_scores_t < 0:
        raise ValueError(f"z_scores_t must be >= 0, got {z_scores_t}.")
    if include_percentiles and return_raw_nums:
        raise ValueError(
            "include_percentiles=True and return_raw_nums=True cannot be used together."
        )
    if adaptive:
        if tol <= 0:
            raise ValueError(f"tol must be > 0, got {tol}.")
        if not (0.0 < confidence < 1.0):
            raise ValueError(
                f"confidence must be between 0 and 1, got {confidence}."
            )
        if min_warmup < 0:
            raise ValueError(f"min_warmup must be >= 0, got {min_warmup}.")
        if max_warmup < min_warmup:
            raise ValueError(
                f"max_warmup ({max_warmup}) must be >= min_warmup ({min_warmup})."
            )
        if warmup_window < 2:
            raise ValueError(
                f"warmup_window must be >= 2, got {warmup_window}."
            )
        if max_warmup > 0 and max_warmup < min_warmup + 2 * warmup_window:
            warnings.warn(
                f"max_warmup ({max_warmup}) is less than min_warmup + "
                f"2 * warmup_window ({min_warmup + 2 * warmup_window}); "
                "warmup stability cannot be checked and warmup_stabilized "
                "will be False.",
                UserWarning,
                stacklevel=2,
            )
        if not (0.0 < warmup_alpha < 1.0):
            raise ValueError(
                f"warmup_alpha must be between 0 and 1, got {warmup_alpha}."
            )
        if warmup_rel_tol < 0.0:
            raise ValueError(
                f"warmup_rel_tol must be >= 0, got {warmup_rel_tol}."
            )
        if min_runs < 2:
            raise ValueError(f"min_runs must be >= 2, got {min_runs}.")
        if max_runs < min_runs:
            raise ValueError(
                f"max_runs ({max_runs}) must be >= min_runs ({min_runs})."
            )
        if check_every < 1:
            raise ValueError(
                f"check_every must be >= 1, got {check_every}."
            )
        if ci_stat not in ("median", "mean"):
            raise ValueError(
                f"ci_stat must be 'median' or 'mean', got {ci_stat!r}."
            )
        if bootstrap_resamples < 10:
            raise ValueError(
                f"bootstrap_resamples must be >= 10, got {bootstrap_resamples}."
            )
    else:
        if skip_first < 0 or skip_last < 0:
            raise ValueError(
                f"skip_first ({skip_first}) and skip_last ({skip_last}) must be >= 0."
            )
        if frequency <= skip_first + skip_last:
            raise ValueError(
                f"frequency ({frequency}) must be greater than skip_first + skip_last ({skip_first + skip_last})."
            )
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
    if adaptive and offload_per_iter:
        warnings.warn(
            "adaptive=True with offload_per_iter=True on multi-model CUDA runs "
            "moves models between CPU and GPU each iteration and can distort "
            "adaptive convergence.",
            RuntimeWarning,
            stacklevel=2,
        )
    l2_flush_buffer: Optional[torch.Tensor] = None
    cuda_ctx = (
        torch.cuda.device(torch_dev)
        if (dev_is_cuda and torch_dev.index is not None and torch.cuda.device_count() > 1)
        else nullcontext()
    )

    adaptive_states: Dict[str, Dict[str, Any]] = {}
    if adaptive:
        for model_idx in models.keys():
            adaptive_states[model_idx] = {
                "phase": "warmup" if max_warmup > 0 else "measure",
                "warmup_times": [],
                "steady_times": [],
                "warmup_stabilized": False,
                "converged": False,
                "stopped_reason": "",
                "ci_info": None,
            }

    def _warmup_is_stable(state: Dict[str, Any]) -> bool:
        warmup_times = state["warmup_times"]
        if len(warmup_times) < min_warmup + 2 * warmup_window:
            return False
        return is_warmup_stable(
            warmup_times[min_warmup:],
            window=warmup_window,
            alpha=warmup_alpha,
            rel_tol=warmup_rel_tol,
        )

    def _handle_oom(model_idx: str, model: nn.Module) -> None:
        warnings.warn(
            f"{'CUDA ' if dev_is_cuda else ''}OOM during inference timing for model '{model_idx}'.",
            RuntimeWarning,
            stacklevel=2,
        )
        ignore_list.append(model_idx)
        cached_inputs.pop(model_idx, None)
        model.to("cpu")
        if dev_is_cuda:
            torch.cuda.empty_cache()
        if adaptive:
            adaptive_states[model_idx]["converged"] = False
            adaptive_states[model_idx]["stopped_reason"] = "OutOfMem"

    cached_inputs: Dict[str, Any] = {}
    try:
        if flush_l2_cache:
            if dev_is_cuda:
                l2_bytes = int(
                    getattr(
                        torch.cuda.get_device_properties(torch_dev),
                        "L2_cache_size",
                        0,
                    )
                )
                buffer_bytes = max(32 * 1024 * 1024, 2 * l2_bytes)
                l2_flush_buffer = torch.zeros(
                    max(1, buffer_bytes // 4),
                    dtype=torch.float32,
                    device=device,
                )
            else:
                warnings.warn(
                    "flush_l2_cache=True is only supported on CUDA; ignoring on "
                    f"device '{device}'.",
                    UserWarning,
                    stacklevel=2,
                )
        if not offload_per_iter:
            for model_idx, model in models.items():
                try:
                    model.to(device)
                    model.eval()
                    cached_inputs[model_idx] = push_to_device(inputs[model_idx], device)
                except RuntimeError as e:
                    err_type = classify_pt_error(e)
                    if kwargs["ignore_oom"] and err_type == "OutOfMem":
                        warnings.warn(
                            f"{'CUDA ' if dev_is_cuda else ''}OOM while preparing inference timing for model '{model_idx}'.",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                        ignore_list.append(model_idx)
                        model.to("cpu")
                        if dev_is_cuda:
                            torch.cuda.empty_cache()
                        if adaptive:
                            adaptive_states[model_idx]["converged"] = False
                            adaptive_states[model_idx]["stopped_reason"] = "OutOfMem"
                    else:
                        raise

        if adaptive:
            active = [
                model_idx
                for model_idx in models.keys()
                if model_idx not in ignore_list
            ]
            while active:
                for model_idx in list(active):
                    if model_idx not in active:
                        continue
                    model = models[model_idx]
                    state = adaptive_states[model_idx]
                    try:
                        inf_time = _time_single_pass(
                            model,
                            inputs[model_idx] if offload_per_iter else cached_inputs[model_idx],
                            device,
                            torch_dev,
                            dev_is_cuda,
                            _amp_ctx,
                            cuda_ctx,
                            offload_per_iter,
                            l2_flush_buffer,
                        )
                    except RuntimeError as e:
                        err_type = classify_pt_error(e)
                        if kwargs["ignore_oom"] and err_type == "OutOfMem":
                            _handle_oom(model_idx, model)
                            active.remove(model_idx)
                        else:
                            raise
                    else:
                        if state["phase"] == "warmup":
                            state["warmup_times"].append(inf_time)
                            warmup_runs = len(state["warmup_times"])
                            if warmup_runs >= max_warmup:
                                state["warmup_stabilized"] = _warmup_is_stable(state)
                                state["phase"] = "measure"
                            elif _warmup_is_stable(state):
                                state["warmup_stabilized"] = True
                                state["phase"] = "measure"
                        else:
                            state["steady_times"].append(inf_time)
                            steady_runs = len(state["steady_times"])
                            should_check = steady_runs >= min_runs and (
                                steady_runs % check_every == 0
                                or steady_runs >= max_runs
                            )
                            if should_check:
                                ci_info = bootstrap_ci(
                                    state["steady_times"],
                                    stat=ci_stat,
                                    confidence=confidence,
                                    n_resamples=bootstrap_resamples,
                                    seed=bootstrap_seed,
                                )
                                state["ci_info"] = ci_info
                                if ci_info["relative_half_width"] <= tol:
                                    state["converged"] = True
                                    state["stopped_reason"] = "tol_reached"
                                    active.remove(model_idx)
                                elif steady_runs >= max_runs:
                                    state["converged"] = False
                                    state["stopped_reason"] = "max_runs"
                                    active.remove(model_idx)
        else:
            for _ in range(frequency):
                for model_idx, model in models.items():
                    if model_idx in ignore_list:
                        continue
                    try:
                        inf_time = _time_single_pass(
                            model,
                            inputs[model_idx] if offload_per_iter else cached_inputs[model_idx],
                            device,
                            torch_dev,
                            dev_is_cuda,
                            _amp_ctx,
                            cuda_ctx,
                            offload_per_iter,
                            l2_flush_buffer,
                        )
                        out[model_idx].append(inf_time)
                    except RuntimeError as e:
                        err_type = classify_pt_error(e)
                        if kwargs["ignore_oom"] and err_type == "OutOfMem":
                            _handle_oom(model_idx, model)
                        else:
                            raise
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
        l2_flush_buffer = None
        if dev_is_cuda or any_cuda_restore:
            torch.cuda.empty_cache()

    for model_idx in out.keys():
        if model_idx not in ignore_list:
            if adaptive:
                valid_data = list(adaptive_states[model_idx]["steady_times"])
            else:
                valid_data = out[model_idx][(skip_first):(frequency-skip_last)]
            filtered_data = remove_outliers(valid_data, z_scores_t)
            if latency_runs_out is not None:
                latency_runs_out[model_idx] = remove_outliers(
                    valid_data, float("inf")
                )
            if latency_counts_out is not None:
                latency_counts_out[model_idx] = {
                    "n_total": len(valid_data),
                    "n_retained": len(filtered_data),
                }
            if return_raw_nums:
                out[model_idx] = filtered_data
            else:
                mean, std = _mean_std(filtered_data)
                if include_percentiles:
                    sorted_data = sorted(valid_data)
                    ci95_low, ci95_high = mean_confidence_interval(
                        filtered_data, 0.95
                    )
                    if adaptive:
                        ci_info = adaptive_states[model_idx]["ci_info"]
                        if ci_info is None:
                            try:
                                ci_info = bootstrap_ci(
                                    valid_data,
                                    stat=ci_stat,
                                    confidence=confidence,
                                    n_resamples=bootstrap_resamples,
                                    seed=bootstrap_seed,
                                )
                            except ValueError:
                                ci_info = None
                        if ci_info is not None:
                            ci_low = ci_info["low"]
                            ci_high = ci_info["high"]
                        else:
                            ci_low, ci_high = ci95_low, ci95_high
                        out[model_idx] = {
                            "mean": mean,
                            "std": std,
                            "ci95_low": ci95_low,
                            "ci95_high": ci95_high,
                            "ci_low_ms": ci_low,
                            "ci_high_ms": ci_high,
                            "bootstrap_ci_low": ci_low,
                            "bootstrap_ci_high": ci_high,
                            "p50": _percentile(sorted_data, 50),
                            "p95": _percentile(sorted_data, 95),
                            "p99": _percentile(sorted_data, 99),
                        }
                    else:
                        out[model_idx] = {
                            "mean": mean,
                            "std": std,
                            "ci95_low": ci95_low,
                            "ci95_high": ci95_high,
                            "p50": _percentile(sorted_data, 50),
                            "p95": _percentile(sorted_data, 95),
                            "p99": _percentile(sorted_data, 99),
                        }
                else:
                    out[model_idx] = mean, std
        else:
            out[model_idx] = "OutOfMem"

    if adaptive and adaptive_meta_out is not None:
        for model_idx, state in adaptive_states.items():
            ci_info = state["ci_info"]
            warmup_runs = len(state["warmup_times"])
            steady_runs = len(state["steady_times"])
            stopped_reason = state["stopped_reason"]
            if not stopped_reason and model_idx in ignore_list:
                stopped_reason = "OutOfMem"
            adaptive_meta_out[model_idx] = {
                "warmup_runs": warmup_runs,
                "warmup_stabilized": bool(state["warmup_stabilized"]),
                "steady_runs": steady_runs,
                "total_runs": warmup_runs + steady_runs,
                "converged": bool(state["converged"]),
                "stopped_reason": stopped_reason,
                "ci_stat": ci_stat,
                "estimate_ms": ci_info["estimate"] if ci_info else None,
                "ci_low_ms": ci_info["low"] if ci_info else None,
                "ci_high_ms": ci_info["high"] if ci_info else None,
                "relative_half_width": (
                    ci_info["relative_half_width"] if ci_info else None
                ),
                "tol": tol,
                "confidence": confidence,
            }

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
def get_throughput(
    models: Union[Dict[str, nn.Module], List[nn.Module], nn.Module],
    inputs: Union[Dict[str, torch.Tensor], List[torch.Tensor], torch.Tensor],
    device: Union[str, torch.device] = "cpu",
    batch_size: Optional[int] = None,
    fancy_print: bool = tools_cfg.fancy_print,
    frequency: int = 25,
    skip_first: int = 3,
    skip_last: int = 2,
    precision: int = tools_cfg.precision,
    z_scores_t: float = 2.5,
    use_amp: bool = False,
    amp_dtype: Optional[torch.dtype] = None,
    adaptive: bool = False,
    tol: float = 0.01,
    min_runs: int = 15,
    max_runs: int = 500,
    stat: str = "mean",
    **kwargs: Any,
) -> Dict[str, Any]:
    r"""Estimate model throughput in samples per second.

    Throughput is ``batch_size * 1000 / mean_latency_ms`` by default.
    With ``stat='median'`` (or ``'p50'``) it uses median latency. Latency is measured
    with :func:`get_inference_time`. Models and inputs are normalized first, so
    each model can have its own inferred batch size. A zero or negative mean
    latency returns ``float('inf')``.

    Args:
        models (Union[Dict[str, nn.Module], List[nn.Module], nn.Module]):
            Model(s) to time. Same forms as :func:`get_inference_time`.
        inputs (Union[Dict[str, torch.Tensor], List[torch.Tensor], torch.Tensor]):
            Input tensor(s) or input mapping. When ``batch_size`` is ``None``,
            the batch size is inferred per model from the first tensor's
            leading dimension.
        device (Union[str, torch.device], optional): Device to run inference
            on. Defaults to ``'cpu'``.
        batch_size (int, optional): Explicit positive integer batch size
            override. Defaults to ``None``.
        fancy_print (bool, optional): If ``True``, print a table. Defaults to
            ``tools_cfg.fancy_print``.
        frequency (int, optional): Number of inference runs per model. Defaults
            to ``25``.
        skip_first (int, optional): Number of initial runs to skip. Defaults to
            ``3``.
        skip_last (int, optional): Number of final runs to skip. Defaults to
            ``2``.
        precision (int, optional): Decimal places for printed values. Defaults
            to ``tools_cfg.precision``.
        z_scores_t (float, optional): Z-score threshold for outlier removal
            before latency statistics. Defaults to ``2.5``.
        use_amp (bool, optional): If ``True``, time inside ``torch.autocast``.
            Defaults to ``False``.
        amp_dtype (Optional[torch.dtype]): Autocast dtype. Defaults to
            ``None``.
        adaptive (bool, optional): If ``True``, use adaptive timing from
            :func:`get_inference_time`. Defaults to ``False``.
        tol (float, optional): Adaptive relative CI half-width target. Defaults
            to ``0.01``.
        min_runs (int, optional): Minimum adaptive steady-state runs. Defaults
            to ``15``.
        max_runs (int, optional): Maximum adaptive steady-state runs. Defaults
            to ``500``.
        stat (str, optional): Latency statistic, ``"mean"``, ``"median"``, or
            ``"p50"``. Defaults to ``"mean"``.
        **kwargs (Any): Extra options filled by ``@auto_update_defaults`` and
            forwarded to :func:`get_inference_time`.

    Returns:
        Dict[str, Any]: Mapping of model name to throughput in samples/second.

    Raises:
        ValueError: If ``batch_size`` is not a positive integer, or if no
            tensor batch size can be inferred.

    Examples:
        >>> model = nn.Linear(8, 4)
        >>> x = torch.randn(32, 8)
        >>> out = get_throughput(
        ...     model, x, frequency=5, skip_first=1, skip_last=0,
        ...     fancy_print=False,
        ... )
        >>> out["model_1"] > 0
        True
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

    if stat not in ("mean", "median", "p50"):
        raise ValueError(
            f"stat must be 'mean', 'median', or 'p50', got {stat!r}."
        )
    call_kwargs = dict(kwargs)
    call_kwargs["handle_args"] = False
    call_kwargs["auto_unpacking"] = False
    call_kwargs.pop("include_percentiles", None)
    stat_key = "p50" if stat in ("median", "p50") else "mean"
    times = get_inference_time(
        norm_models, norm_inputs, device=device, fancy_print=False,
        frequency=frequency, skip_first=skip_first, skip_last=skip_last,
        precision=precision, z_scores_t=z_scores_t,
        use_amp=use_amp, amp_dtype=amp_dtype,
        include_percentiles=stat_key == "p50",
        adaptive=adaptive, tol=tol, min_runs=min_runs, max_runs=max_runs,
        **call_kwargs
    )

    out: Dict[str, Any] = {}
    for model_idx, value in times.items():
        latency: Any = None
        if isinstance(value, dict):
            latency = value.get(stat_key)
            if latency is None:
                latency = value.get("mean")
        elif isinstance(value, tuple):
            latency, _ = value
        if latency is not None:
            batch = per_model_batch.get(model_idx, single_batch)
            if batch is None:
                out[model_idx] = "ERROR"
            elif latency > 0:
                out[model_idx] = batch * 1000.0 / latency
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


@auto_update_defaults
def calibrate_inf_param(
    models: Union[Dict[str, nn.Module], List[nn.Module], nn.Module],
    inputs: Union[Dict[str, Any], List[torch.Tensor], torch.Tensor],
    device: Union[str, torch.device] = "cpu",
    tol: float = 0.01,
    confidence: float = 0.95,
    min_warmup: int = 5,
    max_warmup: int = 50,
    warmup_window: int = 5,
    warmup_alpha: float = 0.05,
    warmup_rel_tol: float = 0.03,
    min_runs: int = 15,
    max_runs: int = 500,
    check_every: int = 5,
    ci_stat: str = "median",
    bootstrap_resamples: int = 1000,
    bootstrap_seed: Optional[int] = 42,
    use_amp: bool = False,
    amp_dtype: Optional[torch.dtype] = None,
    offload_per_iter: Optional[bool] = None,
    precision: int = tools_cfg.precision,
    fancy_print: bool = tools_cfg.fancy_print,
    **kwargs: Any,
) -> Dict[str, Dict[str, Any]]:
    """Calibrate adaptive inference timing into fixed-schedule settings.

    Runs :func:`get_inference_time` with ``adaptive=True`` and returns the
    warmup and steady-state run counts as recommended fixed values. The
    recommendation is ``recommended_skip_first = warmup_runs``,
    ``recommended_frequency = warmup_runs + steady_runs``, and
    ``recommended_skip_last = 0``. Warmup stationarity checks require at least
    ``min_warmup + 2 * warmup_window`` runs before warmup can end early,
    unless ``max_warmup`` is reached first.

    Args:
        models (Union[Dict[str, nn.Module], List[nn.Module], nn.Module]):
            One model, a list of models, or a dictionary of named models.
        inputs (Union[Dict[str, Any], List[torch.Tensor], torch.Tensor]):
            Inputs for the models, same forms as
            :func:`get_inference_time`.
        device (Union[str, torch.device], optional): Device for timing.
            Defaults to ``"cpu"``.
        tol (float, optional): Target relative bootstrap CI half-width.
            Defaults to ``0.01``.
        confidence (float, optional): Bootstrap CI confidence level.
            Defaults to ``0.95``.
        min_warmup (int, optional): Minimum warmup runs. Warmup can end early
            only after at least ``min_warmup + 2 * warmup_window`` runs, unless
            ``max_warmup`` is reached first. Defaults to ``5``.
        max_warmup (int, optional): Maximum warmup runs. Defaults to ``50``.
        warmup_window (int, optional): Warmup stationarity window size.
            Defaults to ``5``.
        warmup_alpha (float, optional): Warmup test significance level.
            Defaults to ``0.05``.
        warmup_rel_tol (float, optional): Warmup relative median tolerance.
            Defaults to ``0.03``.
        min_runs (int, optional): Minimum steady-state runs. Defaults to
            ``15``.
        max_runs (int, optional): Maximum steady-state runs. Defaults to
            ``500``.
        check_every (int, optional): Runs between bootstrap checks. Defaults
            to ``5``.
        ci_stat (str, optional): Bootstrap statistic, ``"median"`` or
            ``"mean"``. Defaults to ``"median"``.
        bootstrap_resamples (int, optional): Bootstrap resamples. Defaults to
            ``1000``.
        bootstrap_seed (Optional[int], optional): Bootstrap seed. Defaults to
            ``42``.
        use_amp (bool, optional): Run forward passes inside autocast. Defaults
            to ``False``.
        amp_dtype (Optional[torch.dtype]): Autocast dtype. Defaults to
            ``None``.
        offload_per_iter (Optional[bool], optional): CUDA offload control.
            Defaults to ``None``.
        precision (int, optional): Decimal places for printing. Defaults to
            ``tools_cfg.precision``.
        fancy_print (bool, optional): If ``True``, print a summary table.
            Defaults to ``tools_cfg.fancy_print``.
        **kwargs (Any): Extra options filled by ``@auto_update_defaults`` and
            forwarded to :func:`get_inference_time`.

    Returns:
        Dict[str, Dict[str, Any]]: Model name to a mapping with the adaptive
        metadata (``warmup_runs``, ``warmup_stabilized``, ``steady_runs``,
        ``total_runs``, ``converged``, ``stopped_reason``, ``estimate_ms``,
        ``ci_low_ms``, ``ci_high_ms``, ``relative_half_width``, ``tol``, and
        ``confidence``), the latency summary (``mean_ms``, ``std_ms``,
        ``p50_ms``, ``p95_ms``, and ``p99_ms``), and the fixed-schedule
        recommendations (``recommended_skip_first``,
        ``recommended_frequency``, and ``recommended_skip_last``).

    Raises:
        ValueError: If timing or adaptive arguments are invalid.
        RuntimeError: If the device is unavailable or CUDA is out of memory
            with ``ignore_oom=False``.

    Examples:
        >>> model = nn.Linear(4, 2)
        >>> calibrated = calibrate_inf_param(
        ...     model, torch.randn(1, 4), fancy_print=False,
        ... )
        >>> "recommended_frequency" in calibrated["model_1"]
        True
    """
    meta: Dict[str, Dict[str, Any]] = {}
    results = get_inference_time(
        models,
        inputs,
        device=device,
        adaptive=True,
        tol=tol,
        confidence=confidence,
        min_warmup=min_warmup,
        max_warmup=max_warmup,
        warmup_window=warmup_window,
        warmup_alpha=warmup_alpha,
        warmup_rel_tol=warmup_rel_tol,
        min_runs=min_runs,
        max_runs=max_runs,
        check_every=check_every,
        ci_stat=ci_stat,
        bootstrap_resamples=bootstrap_resamples,
        bootstrap_seed=bootstrap_seed,
        adaptive_meta_out=meta,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
        offload_per_iter=offload_per_iter,
        precision=precision,
        include_percentiles=True,
        fancy_print=False,
        **kwargs,
    )

    calibrated: Dict[str, Dict[str, Any]] = {}
    for model_idx, item in results.items():
        info = dict(meta.get(model_idx, {}))
        if isinstance(item, dict):
            summary = {
                "mean_ms": item.get("mean"),
                "std_ms": item.get("std"),
                "p50_ms": item.get("p50"),
                "p95_ms": item.get("p95"),
                "p99_ms": item.get("p99"),
            }
        else:
            summary = {
                "mean_ms": None,
                "std_ms": None,
                "p50_ms": None,
                "p95_ms": None,
                "p99_ms": None,
            }
        warmup_runs = int(info.get("warmup_runs", 0) or 0)
        steady_runs = int(info.get("steady_runs", 0) or 0)
        merged = dict(info)
        merged.update(summary)
        merged["recommended_skip_first"] = warmup_runs
        merged["recommended_frequency"] = warmup_runs + steady_runs
        merged["recommended_skip_last"] = 0
        calibrated[model_idx] = merged

    if fancy_print:
        printable: Dict[str, str] = {}
        for model_idx, info in calibrated.items():
            rel = info.get("relative_half_width")
            rel_text = (
                f"{rel:.4g}"
                if isinstance(rel, (int, float)) and not isinstance(rel, bool)
                else "n/a"
            )
            printable[model_idx] = (
                f"recommended_frequency={info['recommended_frequency']} "
                f"recommended_skip_first={info['recommended_skip_first']} "
                f"converged={info['converged']} "
                f"relative_half_width={rel_text}"
            )
        fancy_printer(printable, title="adaptive calibration")
    return calibrated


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

    Examples:
        >>> import torch
        >>> import torch.nn as nn
        >>> from pteval.tools import ExecutionTimer
        >>> model = nn.Linear(4, 2)
        >>> x = torch.randn(2, 4)
        >>> with ExecutionTimer(name="forward", cuda_sync=True) as timer:
        ...     with torch.no_grad():
        ...         y = model(x)
        >>> elapsed_ms = timer.elapsed_ms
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
        r"""Elapsed time in milliseconds.

        Returns:
            Optional[float]: Elapsed time in milliseconds, or ``None`` if
            unavailable.

        Examples:
            >>> timer = ExecutionTimer()
            >>> timer.elapsed_ms is None
            True
            >>> timer.elapsed = 0.25
            >>> timer.elapsed_ms
            250.0
        """
        return None if self.elapsed is None else self.elapsed * 1000.0

    @staticmethod
    def _sync_cuda(
        cuda_sync: bool,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        """Synchronize CUDA or the given device before and after timing."""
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

        Args:
            func (Callable[..., Any], optional): Function to wrap when used as
                a bare decorator. If ``None``, return a decorator. Defaults to
                ``None``.
            cuda_sync (bool, optional): If ``True`` and CUDA is available,
                synchronizes CUDA before and after each call. Defaults to
                ``False``.
            device (str or torch.device, optional): Device to synchronize
                through ``sync_device``. Defaults to ``None``.
            print_result (bool, optional): If ``True``, print the elapsed time
                on each call. Defaults to ``False``.
            no_grad (bool, optional): If ``True``, run the wrapped function
                inside ``torch.no_grad()``. Defaults to ``False``.
            name (str, optional): Label used in printed output. Defaults to
                the wrapped function name.

        Returns:
            Callable[..., Any]: The wrapped callable with a ``last_elapsed``
            attribute in seconds, or a decorator when ``func`` is ``None``.
            The wrapper returns the original function result.

        Raises:
            TypeError: If ``func`` is given and is not callable.

        Examples:
            >>> @ExecutionTimer.timed(no_grad=True)
            ... def add(a, b):
            ...     return a + b
            >>> add(2, 3)
            5
            >>> add.last_elapsed >= 0.0
            True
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

        Returns:
            None: This method does not return a value.

        Examples:
            >>> import torch
            >>> import torch.nn as nn
            >>> from pteval.tools import ExecutionTimer
            >>> model = nn.Linear(4, 2)
            >>> x = torch.randn(2, 4)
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

        Examples:
            >>> import time
            >>> from pteval.tools import ExecutionTimer
            >>> ExecutionTimer.start()
            >>> time.sleep(0.1)
            >>> elapsed = ExecutionTimer.end(print_result=False)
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
        inference_mode: bool = False,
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
            inference_mode (bool, optional): If ``True``, run ``func`` inside
                ``torch.inference_mode()`` (or ``torch.no_grad()`` on PyTorch
                < 1.9). Takes precedence over ``no_grad``. Use this to match
                the context in :func:`get_inference_time` so compiled models
                are not built twice. Defaults to ``False``.
            **kwargs: Keyword arguments forwarded to ``func``.

        Returns:
            Tuple[float, Any]: A ``(elapsed_seconds, result)`` tuple.

        Raises:
            TypeError: If ``func`` is not callable.

        Examples:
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
        if inference_mode:
            with _inference_mode_ctx():
                result = func(*args, **kwargs)
        elif no_grad:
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

        Examples:
            >>> import torch
            >>> import torch.nn as nn
            >>> from pteval.tools import ExecutionTimer
            >>> model = nn.Linear(100, 10)
            >>> x = torch.randn(32, 100)
            >>> stats = ExecutionTimer.benchmark_function(
            ...     model, x, runs=20, warmup=5, cuda_sync=True, print_result=False
            ... )
            >>> avg_ms = stats["avg"] * 1000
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
