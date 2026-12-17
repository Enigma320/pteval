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
from .memory import get_gpu_mem_usage
from .timing import ExecutionTimer, get_inference_time, get_throughput

__all__ = [
    "get_count_par",
    "get_count_par_details",
    "get_macs",
    "get_flops",
    "get_size",
    "get_gpu_mem_usage",
    "get_inference_time",
    "get_throughput",
    "metrics",
    "devices",
    "tools_cfg",
    "model_wrapper",
    "ExecutionTimer",
]
