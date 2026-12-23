r"""Torch Model Evaluator

This package contains practical benchmarks to more fairly compare different
PyTorch-based neural network models.
It has two main sections: :func:`evaluate_models` and :mod:`pteval.tools`.
In the :func:`evaluate_models` section, general comparisons are made simply.
In the ``Tools`` section, the individual metrics are available as functions.
"""
from __future__ import annotations

from . import tools
from ._version import __version__
from .integrated_evaluation import evaluate_models
from .tools import (
    ExecutionTimer,
    ONNXRuntimeWrapper,
    build_runtime_variants,
    calibrate_inf_param,
    compare_models,
    compare_runtimes,
    devices,
    get_count_par,
    get_count_par_details,
    get_environment_info,
    get_flops,
    get_gpu_mem_usage,
    get_inference_time,
    get_macs,
    get_max_batch_size,
    get_output_drift,
    get_size,
    get_throughput,
    metrics,
    model_wrapper,
    sweep_batch_sizes,
    tools_cfg,
)

__all__ = ["tools", "evaluate_models", "__version__", *tools.__all__]
