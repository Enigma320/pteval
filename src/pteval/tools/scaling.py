"""Batch-size scaling: OOM-free maximum batch size and batch sweeps.

Finds the largest out-of-memory-free batch size for a model, then measures
latency, throughput, peak GPU memory, and throughput per GB across a batch
sweep while keeping the model and input shapes valid.

Key entry points: :func:`get_max_batch_size` and :func:`sweep_batch_sizes`.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import torch
import torch.nn as nn

from ..utils import (
    classify_pt_error,
    fancy_printer,
    get_model_device,
    input_handler,
    model_handler,
    push_to_device,
    tail_ratio,
    throughput_per_gb,
)
from ..utils.device import _make_amp_ctx, _validate_device
from .config import auto_update_defaults, tools_cfg
from .memory import get_gpu_mem_usage
from .timing import get_inference_time


def _has_resizable_tensor(data: Any) -> bool:
    """Return True when ``data`` contains a tensor with at least one dimension."""
    if isinstance(data, torch.Tensor):
        return data.ndim >= 1
    if isinstance(data, Mapping):
        return any(_has_resizable_tensor(value) for value in data.values())
    if isinstance(data, (list, tuple)):
        return any(_has_resizable_tensor(item) for item in data)
    return False


def _resize_batch_impl(data: Any, batch_size: int) -> Any:
    """Resize tensors recursively without the upfront validation check."""
    if isinstance(data, torch.Tensor):
        if data.ndim == 0:
            return data
        current = int(data.shape[0])
        if current == batch_size:
            return data
        if current <= 0:
            raise ValueError("Cannot resize an input with a zero batch dimension.")
        if current > batch_size:
            return data[:batch_size]
        indices = torch.arange(batch_size, device=data.device) % current
        return data.index_select(0, indices)
    if isinstance(data, Mapping):
        return {
            key: _resize_batch_impl(value, batch_size)
            for key, value in data.items()
        }
    if isinstance(data, list):
        return [_resize_batch_impl(item, batch_size) for item in data]
    if isinstance(data, tuple):
        return tuple(_resize_batch_impl(item, batch_size) for item in data)
    return data


def _resize_batch(data: Any, batch_size: int) -> Any:
    """Resize the leading dimension of every tensor in a nested structure."""
    if not _has_resizable_tensor(data):
        raise ValueError(
            "Inputs must contain at least one tensor with a batch dimension "
            "(ndim >= 1) so batch sizes can be resized."
        )
    return _resize_batch_impl(data, batch_size)


def _normalize_models_inputs(
    models: Any, inputs: Any, kwargs: Dict[str, Any]
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    handle_args = kwargs.get("handle_args", tools_cfg.handle_args)
    if handle_args:
        norm_models = model_handler(models)
        norm_inputs = input_handler(
            norm_models, inputs, kwargs.get("auto_unpacking", tools_cfg.auto_unpacking)
        )
    else:
        norm_models = models
        norm_inputs = inputs
    return norm_models, norm_inputs


@auto_update_defaults
def get_max_batch_size(
    models: Union[Dict[str, nn.Module], List[nn.Module], nn.Module],
    inputs: Union[Dict[str, torch.Tensor], List[torch.Tensor], torch.Tensor],
    device: Union[str, torch.device] = "cpu",
    min_batch_size: int = 1,
    max_batch_size: int = 1024,
    use_amp: bool = False,
    amp_dtype: Optional[torch.dtype] = None,
    precision: int = tools_cfg.precision,
    fancy_print: bool = tools_cfg.fancy_print,
    **kwargs: Any,
) -> Dict[str, Union[int, str]]:
    r"""Find the largest OOM-free batch size for each model by exponential
    probing followed by binary search.

    The function probes forward passes with resized inputs. It grows the
    leading dimension of each input tensor by repeating samples when the
    requested batch is larger than the input batch, and slices when smaller.
    A CUDA out-of-memory error is classified with
    :func:`pteval.utils.classify_pt_error`. Model mode and device are
    restored, and the CUDA cache is cleared after probes.

    Args:
        models (Union[Dict[str, nn.Module], List[nn.Module], nn.Module]):
            One model, a list of models, or a dictionary of named models.
        inputs (Union[Dict[str, torch.Tensor], List[torch.Tensor], torch.Tensor]):
            Inputs with a leading batch dimension.
        device (Union[str, torch.device], optional): Device for the probes.
            Defaults to ``'cpu'``.
        min_batch_size (int, optional): Smallest batch size to try. Must be
            ``>= 1``. Defaults to ``1``.
        max_batch_size (int, optional): Largest batch size to try. Must be
            ``>= min_batch_size``. Defaults to ``1024``.
        use_amp (bool, optional): If ``True``, run probes inside
            ``torch.autocast``. Defaults to ``False``.
        amp_dtype (Optional[torch.dtype]): Autocast dtype. Defaults to
            ``None``.
        precision (int, optional): Decimal places for printed values. Defaults
            to ``tools_cfg.precision``.
        fancy_print (bool, optional): If ``True``, print a formatted table.
            Defaults to ``tools_cfg.fancy_print``.
        **kwargs (Any): Extra options filled by ``@auto_update_defaults``.
            ``ignore_oom=False`` makes OOM errors raise instead of returning
            ``"OutOfMem"``.

    Returns:
        Dict[str, Union[int, str]]: Model name to the maximum OOM-free batch
        size, or ``"OutOfMem"`` if even ``min_batch_size`` runs out of memory.

    Raises:
        ValueError: If batch size bounds are invalid, or if the CUDA device
            index is out of range.
        RuntimeError: If the selected device is not available, if
            ``ignore_oom`` is ``False`` and a probe runs out of memory, or if
            a non-OOM error occurs.

    Examples:
        >>> model = nn.Linear(4, 2)
        >>> get_max_batch_size(
        ...     model, torch.randn(1, 4), max_batch_size=8, fancy_print=False
        ... )
        {'model_1': 8}
    """
    torch_dev = _validate_device(device)
    dev_is_cuda = torch_dev.type == "cuda"
    if isinstance(min_batch_size, bool) or not isinstance(min_batch_size, int) or min_batch_size < 1:
        raise ValueError(f"min_batch_size must be an integer >= 1, got {min_batch_size!r}.")
    if (
        isinstance(max_batch_size, bool)
        or not isinstance(max_batch_size, int)
        or max_batch_size < min_batch_size
    ):
        raise ValueError(
            f"max_batch_size must be an integer >= min_batch_size, got {max_batch_size!r}."
        )

    norm_models, norm_inputs = _normalize_models_inputs(models, inputs, kwargs)
    amp_ctx = _make_amp_ctx(torch_dev.type, use_amp, amp_dtype)
    ignore_oom = kwargs.get("ignore_oom", tools_cfg.ignore_oom)
    out: Dict[str, Union[int, str]] = {}

    def fits(target_model: nn.Module, model_input: Any, batch: int) -> bool:
        inp = None
        out_tensor = None
        try:
            inp = push_to_device(_resize_batch(model_input, batch), torch_dev)
            with torch.no_grad(), amp_ctx():
                out_tensor = target_model(inp)
            if dev_is_cuda:
                torch.cuda.synchronize(torch_dev)
            return True
        except RuntimeError as exc:
            if classify_pt_error(exc) == "OutOfMem":
                if not ignore_oom:
                    raise
                # Drop references to both the input and any partial output
                # before returning memory to the caching allocator.
                out_tensor = None
                inp = None
                if dev_is_cuda:
                    torch.cuda.empty_cache()
                return False
            raise
        finally:
            if out_tensor is not None:
                out_tensor = None
            inp = None

    for model_idx, model in norm_models.items():
        prev_training = model.training
        orig_device = get_model_device(model)
        model_input = norm_inputs[model_idx]
        result: Union[int, str] = "ERROR"

        try:
            model.to(torch_dev)
            model.eval()
            if not fits(model, model_input, min_batch_size):
                result = "OutOfMem"
            else:
                # Grow exponentially until the first OOM or the cap, then
                # binary search in [last_ok, first_oom]. This avoids jumping
                # to the cap right after the minimum batch size.
                last_ok = min_batch_size
                first_oom: Optional[int] = None
                probe = min_batch_size * 2
                while probe > last_ok:
                    candidate = min(probe, max_batch_size)
                    if candidate <= last_ok:
                        break
                    if fits(model, model_input, candidate):
                        last_ok = candidate
                        if candidate >= max_batch_size:
                            break
                        probe = candidate * 2
                    else:
                        first_oom = candidate
                        break
                if last_ok >= max_batch_size:
                    result = max_batch_size
                elif first_oom is None:
                    result = last_ok
                else:
                    low, high = last_ok, first_oom
                    while low + 1 < high:
                        mid = (low + high) // 2
                        if fits(model, model_input, mid):
                            low = mid
                        else:
                            high = mid
                    result = low
        except RuntimeError as exc:
            if ignore_oom and classify_pt_error(exc) == "OutOfMem":
                if dev_is_cuda:
                    torch.cuda.empty_cache()
                result = "OutOfMem"
            else:
                raise
        finally:
            if orig_device is not None:
                try:
                    model.to(orig_device)
                except RuntimeError as restore_err:
                    if classify_pt_error(restore_err) == "OutOfMem":
                        warnings.warn(
                            f"Could not restore model '{model_idx}' to "
                            f"{orig_device} due to CUDA OOM; left on CPU.",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                        model.cpu()
                    else:
                        raise
            model.train(prev_training)
            if dev_is_cuda:
                torch.cuda.empty_cache()
        out[model_idx] = result

    if fancy_print:
        fancy_printer(out, title="max batch size")
    return out


@auto_update_defaults
def sweep_batch_sizes(
    models: Union[Dict[str, nn.Module], List[nn.Module], nn.Module],
    inputs: Union[Dict[str, torch.Tensor], List[torch.Tensor], torch.Tensor],
    batch_sizes: Optional[Iterable[int]] = None,
    device: Union[str, torch.device] = "cpu",
    max_batch_size: int = 64,
    frequency: int = 25,
    skip_first: int = 3,
    skip_last: int = 2,
    z_scores_t: float = 2.5,
    precision: int = tools_cfg.precision,
    use_amp: bool = False,
    amp_dtype: Optional[torch.dtype] = None,
    include_peak_gpu_mem: bool = False,
    adaptive: bool = False,
    tol: float = 0.01,
    min_runs: int = 15,
    max_runs: int = 500,
    fancy_print: bool = tools_cfg.fancy_print,
    **kwargs: Any,
) -> Dict[str, List[Dict[str, Any]]]:
    r"""Sweep batch sizes and measure latency and throughput per point.

    This builds latency-throughput Pareto curves. When ``batch_sizes`` is
    ``None``, the sweep uses doubling sizes ``1, 2, 4, 8, ...`` up to
    ``max_batch_size``. Each point reports latency statistics from
    :func:`get_inference_time`, including percentiles, the 95% confidence
    interval, the tail ratio ``p99 / p50``, and throughput in samples per
    second. When ``ignore_oom=True``, the sweep stops for a model after the
    first out-of-memory error and records that point with
    ``status='OutOfMem'``. With ``ignore_oom=False``, out-of-memory errors
    raise instead.

    Args:
        models (Union[Dict[str, nn.Module], List[nn.Module], nn.Module]):
            One model, a list of models, or a dictionary of named models.
        inputs (Union[Dict[str, torch.Tensor], List[torch.Tensor], torch.Tensor]):
            Inputs with a leading batch dimension. Inputs are resized for each
            batch size.
        batch_sizes (Iterable[int], optional): Batch sizes to test. All must be
            positive integers. Defaults to ``None`` (doubling sizes).
        device (Union[str, torch.device], optional): Device for timing.
            Defaults to ``'cpu'``.
        max_batch_size (int, optional): Upper bound for the default doubling
            sizes. Defaults to ``64``.
        frequency (int, optional): Timed runs per batch size. Defaults to
            ``25``.
        skip_first (int, optional): Initial runs skipped. Defaults to ``3``.
        skip_last (int, optional): Final runs skipped. Defaults to ``2``.
        z_scores_t (float, optional): Z-score threshold for outlier removal.
            Defaults to ``2.5``.
        precision (int, optional): Decimal places for printed values. Defaults
            to ``tools_cfg.precision``.
        use_amp (bool, optional): If ``True``, time inside ``torch.autocast``.
            Defaults to ``False``.
        amp_dtype (Optional[torch.dtype]): Autocast dtype. Defaults to
            ``None``.
        include_peak_gpu_mem (bool, optional): If ``True`` on CUDA, record
            ``peak_gpu_mem_bytes`` and ``throughput_per_gb`` for each point.
            Defaults to ``False``.
        adaptive (bool, optional): If ``True``, forward adaptive timing to
            :func:`get_inference_time`. Defaults to ``False``.
        tol (float, optional): Adaptive relative CI half-width target.
            Defaults to ``0.01``.
        min_runs (int, optional): Minimum adaptive steady-state runs. Defaults
            to ``15``.
        max_runs (int, optional): Maximum adaptive steady-state runs. Defaults
            to ``500``.
        fancy_print (bool, optional): If ``True``, print a summary table.
            Defaults to ``tools_cfg.fancy_print``.
        **kwargs (Any): Extra options filled by ``@auto_update_defaults``.

    Returns:
        Dict[str, List[Dict[str, Any]]]: Model name to a list of points. Each
        ``status='ok'`` point has ``batch_size``, ``latency_ms``, ``std_ms``,
        ``ci95_low_ms``, ``ci95_high_ms``, ``p50_ms``, ``p95_ms``,
        ``p99_ms``, ``tail_ratio``, and ``throughput_samples_per_s``. On CUDA
        with ``include_peak_gpu_mem=True``, each point also has
        ``peak_gpu_mem_bytes`` (raw bytes or ``None``) and
        ``throughput_per_gb`` (samples per second per decimal GB, SI
        ``1e9`` bytes, or ``None``). An OOM point has ``batch_size``,
        ``status='OutOfMem'``, and ``None`` values.

    Raises:
        ValueError: If ``batch_sizes`` is empty or has a non-positive value,
            if ``max_batch_size`` is not positive, or if timing arguments are
            invalid.
        RuntimeError: If the selected device is not available, or if
            ``ignore_oom`` is ``False`` and a point runs out of memory.

    Examples:
        >>> model = nn.Linear(4, 2)
        >>> points = sweep_batch_sizes(
        ...     model, torch.randn(1, 4), batch_sizes=[1, 2],
        ...     device="cpu", frequency=6, skip_first=1, skip_last=1,
        ...     fancy_print=False,
        ... )
        >>> points["model_1"][0]["batch_size"]
        1
    """
    _validate_device(device)
    if isinstance(max_batch_size, bool) or not isinstance(max_batch_size, int) or max_batch_size < 1:
        raise ValueError(f"max_batch_size must be a positive integer, got {max_batch_size!r}.")

    if batch_sizes is None:
        sizes: List[int] = []
        size = 1
        while size <= max_batch_size:
            sizes.append(size)
            size *= 2
    else:
        sizes = []
        for size in batch_sizes:
            if isinstance(size, bool) or not isinstance(size, int) or size < 1:
                raise ValueError(
                    f"Each batch size must be a positive integer, got {size!r}."
                )
            sizes.append(size)
        if not sizes:
            raise ValueError("batch_sizes must contain at least one batch size.")

    norm_models, norm_inputs = _normalize_models_inputs(models, inputs, kwargs)
    call_kwargs = {
        key: value
        for key, value in kwargs.items()
        if key not in ("handle_args", "auto_unpacking")
    }
    call_kwargs["handle_args"] = False
    call_kwargs["auto_unpacking"] = False
    call_kwargs["ignore_oom"] = kwargs.get("ignore_oom", tools_cfg.ignore_oom)

    result: Dict[str, List[Dict[str, Any]]] = {}
    for model_idx, model in norm_models.items():
        points: List[Dict[str, Any]] = []
        for batch in sizes:
            resized = _resize_batch(norm_inputs[model_idx], batch)
            measured = get_inference_time(
                {model_idx: model},
                {model_idx: resized},
                device=device,
                fancy_print=False,
                frequency=frequency,
                skip_first=skip_first,
                skip_last=skip_last,
                precision=precision,
                z_scores_t=z_scores_t,
                include_percentiles=True,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                adaptive=adaptive,
                tol=tol,
                min_runs=min_runs,
                max_runs=max_runs,
                **call_kwargs,
            )
            value = measured[model_idx]
            if isinstance(value, dict):
                mean = value["mean"]
                throughput = batch * 1000.0 / mean if mean > 0 else float("inf")
                peak_gpu_mem_bytes: Optional[int] = None
                if include_peak_gpu_mem and torch.device(device).type == "cuda":
                    try:
                        mem_values = get_gpu_mem_usage(
                            {model_idx: model},
                            {model_idx: resized},
                            fancy_print=False,
                            device=device,
                            peak=True,
                            use_amp=use_amp,
                            amp_dtype=amp_dtype,
                            handle_args=False,
                            auto_unpacking=False,
                            ignore_oom=True,
                        )
                        mem_value = mem_values.get(model_idx)
                        if isinstance(mem_value, int) and not isinstance(mem_value, bool):
                            peak_gpu_mem_bytes = mem_value
                    except Exception:
                        peak_gpu_mem_bytes = None
                per_gb: Optional[float] = None
                if peak_gpu_mem_bytes is not None and peak_gpu_mem_bytes > 0:
                    per_gb = throughput_per_gb(throughput, peak_gpu_mem_bytes)
                points.append(
                    {
                        "batch_size": batch,
                        "status": "ok",
                        "latency_ms": mean,
                        "std_ms": value["std"],
                        "ci95_low_ms": value.get("ci95_low", value.get("ci_low_ms")),
                        "ci95_high_ms": value.get("ci95_high", value.get("ci_high_ms")),
                        "p50_ms": value["p50"],
                        "p95_ms": value["p95"],
                        "p99_ms": value["p99"],
                        "tail_ratio": tail_ratio(value["p99"], value["p50"]),
                        "throughput_samples_per_s": throughput,
                        "peak_gpu_mem_bytes": peak_gpu_mem_bytes,
                        "throughput_per_gb": per_gb,
                    }
                )
            else:
                points.append(
                    {
                        "batch_size": batch,
                        "status": value if isinstance(value, str) else "ERROR",
                        "latency_ms": None,
                        "std_ms": None,
                        "ci95_low_ms": None,
                        "ci95_high_ms": None,
                        "p50_ms": None,
                        "p95_ms": None,
                        "p99_ms": None,
                        "tail_ratio": None,
                        "throughput_samples_per_s": None,
                        "peak_gpu_mem_bytes": None,
                        "throughput_per_gb": None,
                    }
                )
                if value == "OutOfMem":
                    del resized
                    break
            del resized
        result[model_idx] = points

    if fancy_print:
        printable: Dict[str, str] = {}
        for model_idx, points in result.items():
            for point in points:
                key = f"{model_idx} b={point['batch_size']}"
                if point["status"] == "ok":
                    printable[key] = (
                        f"lat={round(point['latency_ms'], precision)} ms "
                        f"tp={round(point['throughput_samples_per_s'], precision)}/s"
                    )
                else:
                    printable[key] = str(point["status"])
        fancy_printer(printable, title="batch scaling")
    return result
