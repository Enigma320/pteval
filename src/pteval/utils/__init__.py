"""Shared helpers for devices, errors, formatting, handlers, and statistics."""

from __future__ import annotations

from .device import (
    calflops_exist,
    devices,
    find_tensor_device,
    get_available_devices,
    get_available_metrics,
    get_environment_info,
    get_model_device,
    metrics,
    mps_available,
    push_to_device,
    require_cuda,
    sync_device,
    thop_exist,
)
from .errors import classify_pt_error, forward_errors, get_error_types_of_models
from .formatting import (
    adjust_dict_vals,
    cprint,
    export_table,
    fancy_printer,
    fx_str_len,
    get_byte_unit,
    get_numerical_unit,
    get_time_unit,
    numerical_unit_to_num,
    parse_parameter_details,
    time_unit_to_millisecond,
)
from .handlers import (
    convert_to_multi_input,
    device_handler,
    input_handler,
    metrics_handler,
    model_handler,
    model_wrapper,
    reconstruct_model,
)
from .stats import (
    _holm_bonferroni,  # noqa: F401
    bootstrap_ci,
    effective_gflops,
    flatten_iter,
    holm_bonferroni,
    is_warmup_stable,
    mann_whitney_u_test,
    mean_confidence_interval,
    remove_outliers,
    tail_ratio,
    throughput_per_gb,
    welch_t_test,
)

__all__ = [
    # device & env
    "thop_exist",
    "calflops_exist",
    "mps_available",
    "require_cuda",
    "get_available_devices",
    "get_available_metrics",
    "get_environment_info",
    "push_to_device",
    "find_tensor_device",
    "devices",
    "metrics",
    "get_model_device",
    "sync_device",
    # errors
    "classify_pt_error",
    "forward_errors",
    "get_error_types_of_models",
    # formatting
    "cprint",
    "fx_str_len",
    "adjust_dict_vals",
    "numerical_unit_to_num",
    "time_unit_to_millisecond",
    "get_time_unit",
    "get_numerical_unit",
    "get_byte_unit",
    "fancy_printer",
    "export_table",
    "parse_parameter_details",
    # handlers & wrappers
    "model_wrapper",
    "reconstruct_model",
    "convert_to_multi_input",
    "model_handler",
    "input_handler",
    "device_handler",
    "metrics_handler",
    # stats
    "flatten_iter",
    "holm_bonferroni",
    "remove_outliers",
    "mean_confidence_interval",
    "bootstrap_ci",
    "is_warmup_stable",
    "mann_whitney_u_test",
    "welch_t_test",
    "effective_gflops",
    "throughput_per_gb",
    "tail_ratio",
]
