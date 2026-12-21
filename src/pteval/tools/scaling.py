from __future__ import annotations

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
    mps_available,
    push_to_device,
    tail_ratio,
)
from ..utils.device import _make_amp_ctx
from .config import auto_update_defaults, tools_cfg
from .timing import get_inference_time


def _resize_batch(data: Any, batch_size: int) -> Any:
    """Resize the leading dimension of every tensor in a nested structure."""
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
        return {key: _resize_batch(value, batch_size) for key, value in data.items()}
    if isinstance(data, list):
        return [_resize_batch(item, batch_size) for item in data]
    if isinstance(data, tuple):
        return tuple(_resize_batch(item, batch_size) for item in data)
    return data


def _validate_device(device: Union[str, torch.device]) -> torch.device:
    device_str = str(device).lower()
    if device_str.startswith("mps") and not mps_available():
        raise RuntimeError("MPS is not available on this system.")
    if device_str.startswith("xpu") and not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        raise RuntimeError("XPU is not available on this system.")
    if device_str.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. A CUDA-enabled GPU is required.")
    return torch.device(device_str)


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
    r"""Find the largest OOM-free batch size for each model by binary search.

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
        ValueError: If batch size bounds are invalid, or if ``ignore_oom`` is
            ``False`` and a probe runs out of memory.
        RuntimeError: If the selected device is not available, or if a
            non-OOM error occurs.

    Example:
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
        try:
            inp = push_to_device(_resize_batch(model_input, batch), device)
            with torch.no_grad(), amp_ctx():
                _ = target_model(inp)
            return True
        except RuntimeError as exc:
            if classify_pt_error(exc) == "OutOfMem":
                if not ignore_oom:
                    raise
                if dev_is_cuda:
                    torch.cuda.empty_cache()
                return False
            raise
        finally:
            inp = None

    for model_idx, model in norm_models.items():
        prev_training = model.training
        orig_device = get_model_device(model)
        model_input = norm_inputs[model_idx]
        result: Union[int, str] = "ERROR"

        try:
            model.to(device)
            model.eval()
            if not fits(model, model_input, min_batch_size):
                result = "OutOfMem"
            elif fits(model, model_input, max_batch_size):
                result = max_batch_size
            else:
                low, high = min_batch_size, max_batch_size
                while low + 1 < high:
                    mid = (low + high) // 2
                    if fits(model, model_input, mid):
                        low = mid
                    else:
                        high = mid
                result = low
        except RuntimeError as exc:
            if ignore_oom and dev_is_cuda and classify_pt_error(exc) == "OutOfMem":
                if dev_is_cuda:
                    torch.cuda.empty_cache()
                result = "OutOfMem"
            else:
                raise
        finally:
            if orig_device is not None:
                try:
                    model.to(orig_device)
                except RuntimeError:
                    model.cpu()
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
    fancy_print: bool = tools_cfg.fancy_print,
    **kwargs: Any,
) -> Dict[str, List[Dict[str, Any]]]:
    r"""Sweep batch sizes and measure latency and throughput per point.

    This builds latency-throughput Pareto curves. When ``batch_sizes`` is
    ``None``, the sweep uses doubling sizes ``1, 2, 4, 8, ...`` up to
    ``max_batch_size``. Each point reports latency statistics from
    :func:`get_inference_time`, including percentiles, the 95% confidence
    interval, the tail ratio ``p99 / p50``, and throughput in samples per
    second. The sweep stops for a model after the first out-of-memory error
    and records that point with ``status='OutOfMem'``.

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
        fancy_print (bool, optional): If ``True``, print a summary table.
            Defaults to ``tools_cfg.fancy_print``.
        **kwargs (Any): Extra options filled by ``@auto_update_defaults``.

    Returns:
        Dict[str, List[Dict[str, Any]]]: Model name to a list of points. Each
        ``status='ok'`` point has ``batch_size``, ``latency_ms``, ``std_ms``,
        ``ci95_low_ms``, ``ci95_high_ms``, ``p50_ms``, ``p95_ms``,
        ``p99_ms``, ``tail_ratio``, and ``throughput_samples_per_s``. An OOM
        point has ``batch_size``, ``status='OutOfMem'``, and ``None`` values.

    Raises:
        ValueError: If ``batch_sizes`` is empty or has a non-positive value,
            if ``max_batch_size`` is not positive, or if timing arguments are
            invalid.
        RuntimeError: If the selected device is not available.

    Example:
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
    call_kwargs["ignore_oom"] = True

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
                **call_kwargs,
            )
            value = measured[model_idx]
            if isinstance(value, dict):
                mean = value["mean"]
                throughput = batch * 1000.0 / mean if mean > 0 else float("inf")
                points.append(
                    {
                        "batch_size": batch,
                        "status": "ok",
                        "latency_ms": mean,
                        "std_ms": value["std"],
                        "ci95_low_ms": value.get("ci95_low"),
                        "ci95_high_ms": value.get("ci95_high"),
                        "p50_ms": value["p50"],
                        "p95_ms": value["p95"],
                        "p99_ms": value["p99"],
                        "tail_ratio": tail_ratio(value["p99"], value["p50"]),
                        "throughput_samples_per_s": throughput,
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
                    }
                )
                if value == "OutOfMem":
                    break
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
