from __future__ import annotations

import os
import platform
from collections.abc import Mapping
from contextlib import nullcontext
from importlib.util import find_spec
from typing import Any, Callable, Dict, List, Optional, Union

import torch
import torch.nn as nn

from .._version import __version__
from .formatting import cprint


def _optional_tf32(backend: Any) -> Optional[bool]:
    value = getattr(backend, "allow_tf32", None)
    return None if value is None else bool(value)


def get_environment_info(
    device: Optional[Union[str, torch.device]] = None,
    use_amp: bool = False,
    amp_dtype: Optional[torch.dtype] = None,
    frequency: Optional[int] = None,
    skip_first: Optional[int] = None,
    skip_last: Optional[int] = None,
) -> Dict[str, Any]:
    r"""Capture software, hardware, and timing settings for reproducibility.

    The returned dictionary is JSON serializable and includes the pteval,
    Python, and PyTorch versions, the OS string, CPU model and count, thread
    count, CUDA and cuDNN versions, the GPU device name, TF32, FP16
    reduced-precision, and cuDNN flags, optional ONNX Runtime version and
    providers, AMP settings, and warmup and run counts. Use it in papers and
    benchmark logs.
    :func:`evaluate_models` embeds this block in JSON exports and, on request,
    in LaTeX comments.

    Args:
        device (Union[str, torch.device], optional): Device used for the
            measurement, for example ``'cuda:0'`` or ``'cpu'``. When it is a
            CUDA device, ``gpu_name`` reports that GPU. Defaults to ``None``.
        use_amp (bool, optional): Whether mixed precision was used. Defaults
            to ``False``.
        amp_dtype (torch.dtype, optional): Autocast dtype. If ``None`` and
            ``use_amp=True``, reports ``bfloat16`` for CPU and ``float16``
            for other devices. Defaults to ``None``.
        frequency (int, optional): Total timed runs per model. Defaults to
            ``None``.
        skip_first (int, optional): Warmup runs skipped at the start.
            Defaults to ``None``.
        skip_last (int, optional): Cooldown runs skipped at the end.
            Defaults to ``None``.

    Returns:
        Dict[str, Any]: Environment metadata. Keys include ``pteval_version``,
        ``python_version``, ``os``, ``torch_version``, ``cuda_version``,
        ``cudnn_version``, ``cuda_available``, ``cuda_device_count``,
        ``gpu_name``, ``cpu_model``, ``cpu_count``, ``torch_num_threads``,
        ``tf32_matmul``, ``tf32_cudnn``,
        ``allow_fp16_reduced_precision_reduction``, ``cudnn_benchmark``,
        ``cudnn_deterministic``, ``onnxruntime_version``,
        ``onnxruntime_providers``, ``device``, ``amp_enabled``, ``amp_dtype``,
        ``timed_runs``, ``skip_first_runs``, and ``skip_last_runs``. Missing
        values are ``None``.

    Example:
        >>> info = get_environment_info(device="cpu", use_amp=False, frequency=25)
        >>> info["python_version"]
        '3.8.6'
        >>> "torch_version" in info
        True
    """
    torch_version = getattr(torch, "__version__", None)
    cuda_version = getattr(getattr(torch, "version", None), "cuda", None)

    cudnn_version = None
    cudnn_available = getattr(torch.backends.cudnn, "is_available", None)
    try:
        if callable(cudnn_available) and cudnn_available():
            cudnn_version = torch.backends.cudnn.version()
    except Exception:
        cudnn_version = None

    cuda_available = bool(torch.cuda.is_available())
    cuda_device_count = torch.cuda.device_count() if cuda_available else 0

    device_str = str(device).lower() if device is not None else None
    gpu_name = None
    if cuda_available and cuda_device_count > 0:
        try:
            if device_str is not None and device_str.startswith("cuda"):
                parsed = torch.device(device_str)
                gpu_index = parsed.index if parsed.index is not None else 0
            else:
                gpu_index = 0
            if 0 <= gpu_index < cuda_device_count:
                gpu_name = torch.cuda.get_device_name(gpu_index)
        except Exception:
            gpu_name = None

    tf32_matmul = None
    allow_fp16_reduced_precision_reduction = None
    try:
        tf32_matmul = _optional_tf32(torch.backends.cuda.matmul)
    except Exception:
        tf32_matmul = None
    try:
        fp16_flag = getattr(
            torch.backends.cuda.matmul,
            "allow_fp16_reduced_precision_reduction",
            None,
        )
        allow_fp16_reduced_precision_reduction = (
            None if fp16_flag is None else bool(fp16_flag)
        )
    except Exception:
        allow_fp16_reduced_precision_reduction = None

    onnxruntime_version = None
    onnxruntime_providers = None
    if find_spec("onnxruntime") is not None:
        try:
            import onnxruntime as ort

            onnxruntime_version = getattr(ort, "__version__", None)
            onnxruntime_providers = list(ort.get_available_providers())
        except Exception:
            onnxruntime_version = None
            onnxruntime_providers = None

    amp_dtype_name = None
    if use_amp:
        if amp_dtype is not None:
            resolved_dtype = amp_dtype
        elif device_str is not None and device_str.startswith("cpu"):
            resolved_dtype = torch.bfloat16
        else:
            resolved_dtype = torch.float16
        amp_dtype_name = str(resolved_dtype).replace("torch.", "")

    return {
        "pteval_version": __version__,
        "python_version": platform.python_version(),
        "os": platform.platform(),
        "torch_version": torch_version,
        "cuda_version": cuda_version,
        "cudnn_version": cudnn_version,
        "cuda_available": cuda_available,
        "cuda_device_count": cuda_device_count,
        "gpu_name": gpu_name,
        "cpu_model": platform.processor() or None,
        "cpu_count": os.cpu_count(),
        "torch_num_threads": torch.get_num_threads(),
        "tf32_matmul": tf32_matmul,
        "tf32_cudnn": _optional_tf32(torch.backends.cudnn),
        "allow_fp16_reduced_precision_reduction": (
            allow_fp16_reduced_precision_reduction
        ),
        "onnxruntime_version": onnxruntime_version,
        "onnxruntime_providers": onnxruntime_providers,
        "cudnn_benchmark": bool(getattr(torch.backends.cudnn, "benchmark", False)),
        "cudnn_deterministic": bool(getattr(torch.backends.cudnn, "deterministic", False)),
        "device": device_str,
        "amp_enabled": bool(use_amp),
        "amp_dtype": amp_dtype_name,
        "timed_runs": frequency,
        "skip_first_runs": skip_first,
        "skip_last_runs": skip_last,
    }


def thop_exist():
    spec = find_spec("thop")
    return True if spec is not None else False

def calflops_exist():
    spec = find_spec("calflops")
    return True if spec is not None else False

def mps_available() -> bool:
    """Return True if Apple Silicon MPS backend is available."""
    return hasattr(torch.backends, "mps") and torch.backends.mps.is_available()

def require_cuda(context: Optional[str] = None) -> None:
    """Raise ``RuntimeError`` if CUDA is not available.

    Args:
        context (Optional[str]): Optional task name added to the message.

    Raises:
        RuntimeError: If CUDA is not available.
    """
    if not torch.cuda.is_available():
        suffix = f" for {context}" if context else ""
        raise RuntimeError(f"CUDA is not available. A CUDA-enabled GPU is required{suffix}.")


def get_available_devices(_all=False)-> List[str]:
    """Return available device names.

    Args:
        _all (bool, optional): If ``True``, include all CUDA or XPU devices.
            If ``False``, include only the first device of each backend.
            Defaults to ``False``.

    Returns:
        List[str]: Device names such as ``'cpu'``, ``'cuda:0'``, ``'mps'``, and
        ``'xpu'``.
    """

    devices= ['cpu']
    if torch.cuda.is_available():
        devices.append('cuda:0')
        if _all:
            for i in range(1, torch.cuda.device_count()):
                devices.append("cuda:" + str(i))
    if mps_available():
        devices.append("mps")
    try:
        if hasattr(torch, "xpu") and torch.xpu.is_available():  # Intel XPU in PyTorch >= 2.4
            if _all:
                try:
                    xpu_count = torch.xpu.device_count()
                except Exception:
                    xpu_count = 1
                if xpu_count > 1:
                    for i in range(xpu_count):
                        devices.append("xpu:" + str(i))
                else:
                    devices.append("xpu")
            else:
                devices.append("xpu")
    except Exception:
        pass

    return devices

def get_available_metrics(verbose: bool = False) -> List[str]:
    """Return metrics supported by the current hardware and libraries.

    Args:
        verbose (bool, optional): If ``True``, print optional dependency hints.
            Defaults to ``False``.

    Returns:
        List[str]: Supported metric names.
    """

    all_metrics = ['num_par', 'inf_cpu']
    if torch.cuda.is_available():
        all_metrics.append('inf_gpu')
        all_metrics.append('gpu_mem')
    elif mps_available():  # Apple Silicon MPS backend
        all_metrics.append('inf_gpu')
    else:
        try:
            if hasattr(torch, "xpu") and torch.xpu.is_available():
                all_metrics.append('inf_gpu')
        except Exception:
            pass

    if calflops_exist():
        all_metrics.append('flops')
        all_metrics.append('macs')
    elif thop_exist():
        all_metrics.append('macs')
    elif verbose:
        cprint.info(
            "If you want to estimate MACs or FLOPs too, You should install the required libraries. "
            "For PyTorch versions higher than 2.0.0, we recommend installing the calflops library, "
            "which provides estimation of both MACs and FLOPs metrics, Otherwise, you can use thop "
            "library for estimate MACs only. If neither of these metrics is important to you, "
            "feel free to ignore this message :) "
        )

    all_metrics.append('size')
    return all_metrics

def push_to_device(data, device='cpu', _detach=False):
    r"""Move all tensors in a nested input to a device.

    Args:
        data (Any): Tensor, mapping, list, tuple, or other object.
        device (Union[str, torch.device], optional): Target device.
            Defaults to ``'cpu'``.
        _detach (bool, optional): If ``True``, clone and detach each tensor.
            Defaults to ``False``.

    Returns:
        Any: Input with the same structure and tensors on ``device``.
    """

    if isinstance(data, torch.Tensor):
        return data.to(device) if not _detach else data.clone().detach().to(device)
    elif isinstance(data, Mapping):
        return {key: push_to_device(value, device, _detach) for key, value in data.items()}
    elif isinstance(data, list):
        return [push_to_device(item, device, _detach) for item in data]
    elif isinstance(data, tuple):
        return tuple(push_to_device(item, device, _detach) for item in data)
    else:
        return data

def find_tensor_device(data: Any) -> Optional[torch.device]:
    """Return the device of the first tensor in a nested structure.

    Args:
        data (Any): Tensor or nested mapping, list, or tuple.

    Returns:
        Optional[torch.device]: Device of the first tensor, or ``None`` if no
        tensor is found.
    """

    if isinstance(data, torch.Tensor):
        return data.device
    elif isinstance(data, (list, tuple)):
        for item in data:
            device = find_tensor_device(item)
            if device is not None:
                return device
    elif isinstance(data, Mapping):
        for value in data.values():
            device = find_tensor_device(value)
            if device is not None:
                return device
    return None


def get_model_device(model: nn.Module) -> Optional[torch.device]:
    """Return the device of the model's first parameter or buffer, or ``None`` if empty."""
    param = next(model.parameters(), None)
    if param is not None:
        return param.device
    buf = next(model.buffers(), None)
    if buf is not None:
        return buf.device
    return None


def sync_device(device: Union[str, torch.device]) -> None:
    """Synchronize accelerator execution for ``cuda``, ``mps``, or ``xpu`` devices."""
    torch_dev = torch.device(device)
    if torch_dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(torch_dev)
    elif torch_dev.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
        torch.mps.synchronize()
    elif torch_dev.type == "xpu" and hasattr(torch, "xpu") and hasattr(torch.xpu, "synchronize"):
        torch.xpu.synchronize()

def _resolve_amp_dtype(device_type: str, amp_dtype: Optional[torch.dtype]) -> torch.dtype:
    """Validate and return the autocast dtype for ``device_type``."""
    if amp_dtype is None:
        return torch.bfloat16 if device_type == "cpu" else torch.float16
    if amp_dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(
            f"amp_dtype must be torch.float16 or torch.bfloat16, got {amp_dtype}."
        )
    if device_type == "cpu" and amp_dtype == torch.float16:
        raise ValueError(
            "CPU autocast supports torch.bfloat16 only. Use amp_dtype=torch.bfloat16 or run on CUDA/MPS."
        )
    return amp_dtype


def _make_amp_ctx(device_type: str, use_amp: bool, amp_dtype: Optional[torch.dtype]) -> Callable[[], Any]:
    """Return a factory for the AMP autocast context.

    Falls back to ``torch.cuda.amp.autocast`` on PyTorch 1.6-1.9 for CUDA
    with ``float16``. Raises ``RuntimeError`` if autocast is missing or does
    not support the requested backend and dtype.
    """
    if not use_amp:
        return nullcontext
    autocast = getattr(torch, "autocast", None)
    if device_type == "cuda" and amp_dtype in (None, torch.float16) and autocast is None:
        cuda_amp = getattr(getattr(torch, "cuda", None), "amp", None)
        cuda_autocast = getattr(cuda_amp, "autocast", None)
        if callable(cuda_autocast):
            return cuda_autocast
        raise RuntimeError(
            "use_amp=True requires torch.autocast (PyTorch >= 1.10) or "
            "torch.cuda.amp.autocast (PyTorch 1.6-1.9)."
        )
    if autocast is None:
        raise RuntimeError("use_amp=True requires torch.autocast (PyTorch >= 1.10).")
    resolved_amp_dtype = _resolve_amp_dtype(device_type, amp_dtype)
    if device_type == "cuda" and resolved_amp_dtype == torch.bfloat16:
        is_bf16_supported = getattr(torch.cuda, "is_bf16_supported", None)
        if not callable(is_bf16_supported) or not is_bf16_supported():
            raise RuntimeError(
                "amp_dtype=torch.bfloat16 on CUDA is not supported by this PyTorch "
                "version or GPU. Use torch.float16 or an Ampere or newer GPU."
            )

    def _amp_ctx():
        try:
            return autocast(device_type=device_type, dtype=resolved_amp_dtype)
        except Exception as exc:
            raise RuntimeError(
                f"torch.autocast is not supported for device_type='{device_type}' "
                f"with dtype={resolved_amp_dtype} on this PyTorch version "
                f"({getattr(torch, '__version__', 'unknown')}): {exc}"
            ) from exc

    return _amp_ctx


class _MetricsMeta(type):
    @property
    def _all_available_metrics(cls) -> List[str]:
        return get_available_metrics()


class metrics(metaclass=_MetricsMeta):
    r"""Metric name constants and dynamic metric lists.

    Constants are ``num_par``, ``inf_cpu``, ``inf_gpu``, ``gpu_mem``, ``flops``,
    ``macs``, ``size``, ``throughput``, ``throughput_cpu``, and ``throughput_gpu``.
    ``flops`` needs ``calflops``; ``macs`` needs ``calflops`` or ``thop``;
    ``gpu_mem`` needs CUDA.

    Dynamic list properties include ``_all_metrics``, ``_all_available_metrics``,
    ``_all_cpu_metrics``, ``_all_cuda_metrics``, ``_all_mps_metrics``, and
    ``_all_xpu_metrics``. Aliases include ``inference_time_CPU``,
    ``inference_time_GPU``, ``gpu_memory_usage``, ``floating_point_operations``,
    ``multiply_accumulate_operations``, ``size_of_model``, and
    ``samples_per_second``. By default, GPU metrics use the first GPU unless
    ``devices`` selects another device.
    """

    num_par = "num_par"
    inf_cpu = "inf_cpu"
    inf_gpu = "inf_gpu"
    gpu_mem = "gpu_mem"
    flops = "flops"
    macs = "macs"
    size = "size"
    throughput = "throughput"
    throughput_cpu = "throughput_cpu"
    throughput_gpu = "throughput_gpu"

    number_of_parameters = num_par
    inference_time_CPU = inf_cpu
    inference_time_GPU = inf_gpu
    gpu_memory_usage = gpu_mem
    multiply_accumulate_operations = macs
    floating_point_operations = flops
    size_of_model = size
    samples_per_second = throughput

    _all_metrics = ["num_par", "inf_cpu", "inf_gpu", "gpu_mem","flops", "macs", "size", "throughput", "throughput_cpu", "throughput_gpu"]

    _all_cpu_metrics = ["num_par", "inf_cpu", "flops", "macs", "size"]
    _all_cuda_metrics = ["num_par", "inf_gpu","gpu_mem","flops", "macs", "size"]
    _all_xpu_metrics = ["num_par", "inf_gpu", "flops", "macs", "size"] # gpu_mem is based on cuda devices
    _all_mps_metrics = ["num_par", "inf_gpu", "flops", "macs", "size"]
    _all_cpu_specific_metrics = ["inf_cpu"]
    _all_cuda_specific_metrics = ["inf_gpu", "gpu_mem"]

    _all_gpu_metrics = _all_cuda_metrics



class _DevicesMeta(type):
    @property
    def _all_cuda_exist_devices(cls) -> List[str]:
        return ["cuda:" + str(i) for i in range(0, torch.cuda.device_count())]

    @property
    def _all_available_devices(cls) -> List[str]:
        return get_available_devices(True)

    @property
    def _default_devices(cls) -> List[str]:
        return get_available_devices(False)


class devices(metaclass=_DevicesMeta):
    r"""Device name constants and dynamic device lists.

    Constants are ``cpu`` (``'cpu'``), ``cuda`` (``'cuda:0'``), ``mps``
    (``'mps'`` for Apple Silicon GPUs), and ``xpu`` (``'xpu'`` for Intel XPU).
    ``cuda``, ``cuda_0``, ``gpu``, and ``gpu0`` are aliases. Dynamic list
    properties include ``_all_available_devices``, ``_all_cuda_exist_devices``,
    and ``_default_devices`` (CPU and the first available accelerator).

    Manual device selection limits the evaluated metrics. For example,
    ``devices='cpu'`` skips GPU metrics.
    """
    cpu = "cpu"
    cuda = "cuda:0"
    cuda_0, gpu, gpu0 = cuda, cuda, cuda
    cuda_1 = "cuda:1"
    cuda_2 = "cuda:2"
    cuda_3 = "cuda:3"
    cuda_4 = "cuda:4"
    mps = "mps"
    xpu = "xpu"  # Intel GPU

class pthelper:
    r"""

    this class helps to select devices and metrics for evaluation more easily.

    * :attr:`devices`: helps to select devices for evaluation more easily

    * :attr:`metrics`: helps to select metrics for evaluation more easily

    NOTE:

        Each item has it own documents.

    """
    metrics = metrics
    devices = devices
