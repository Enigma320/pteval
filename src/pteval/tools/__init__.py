r"""PyTorch evaluator tools.

This module contains the basic functions used in PyTorch model evaluation.
It also contains the tools called by :func:`pteval.evaluate_models`.
You can use any of these functions directly.
"""

from __future__ import annotations

from ..utils import devices, metrics, model_wrapper
from .complexity import (
    get_count_par,
    get_count_par_details,
    get_flops,
    get_macs,
    get_size,
)
from .config import auto_update_defaults, tools_cfg
from .environment import get_environment_info
from .memory import get_gpu_mem_usage
from .runtimes import (
    ONNXRuntimeWrapper,
    build_runtime_variants,
    compare_runtimes,
    get_output_drift,
)
from .scaling import get_max_batch_size, sweep_batch_sizes
from .statistics import compare_models
from .timing import (
    ExecutionTimer,
    calibrate_inf_param,
    get_inference_time,
    get_throughput,
)

__all__ = [
    "get_count_par",
    "get_count_par_details",
    "get_macs",
    "get_flops",
    "get_size",
    "get_gpu_mem_usage",
    "get_inference_time",
    "get_throughput",
    "calibrate_inf_param",
    "get_environment_info",
    "compare_models",
    "get_max_batch_size",
    "sweep_batch_sizes",
    "ONNXRuntimeWrapper",
    "build_runtime_variants",
    "compare_runtimes",
    "get_output_drift",
    "metrics",
    "devices",
    "tools_cfg",
    "model_wrapper",
    "ExecutionTimer",
]
