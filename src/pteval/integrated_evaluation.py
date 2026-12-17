"""Integrated model evaluation.

Contains :func:`evaluate_models` for running many metrics on many models.
Author: Mahdi Amjadi Kolour. Repository: https://github.com/Enigma320/pteval
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Dict, Iterable, List, Optional, Union

import torch
import torch.nn as nn

from .tools import (
    get_count_par,
    get_flops,
    get_gpu_mem_usage,
    get_inference_time,
    get_macs,
    get_size,
)
from .tools.timing import _infer_batch_size
from .utils import (
    adjust_dict_vals,
    cprint,
    device_handler,
    export_table,
    fx_str_len,
    get_numerical_unit,
    get_time_unit,
    input_handler,
    metrics_handler,
    model_handler,
)
from .utils.formatting import normalize_export_format

__all__ = ['evaluate_models']


def evaluate_models(
    models:                 Union [Dict[str, nn.Module], List[nn.Module], nn.Module],
    inputs:                 Optional[Union [Dict[str, torch.Tensor], List [torch.Tensor], torch.Tensor]] = None,
    metrics:                Optional[Union[str, Iterable[str]]] = None,
    devices:                Optional[Union[str, Iterable[str]]] = None,
    frequency_inference:    int = 32,
    skip_first_inference:   int = 5,
    skip_last_inference:    int = 2,
    fpass_inp_gpu_mem:      bool = True,
    smart_units_format:     bool = True,
    precision:              int = 3,
    inputs_auto_unpacking:  bool = True,
    tb_cell_width:          int = 16,
    use_amp:                bool = False,
    amp_dtype:              Optional[torch.dtype] = None,
    export_format:          Optional[str] = None,
    export_path:            Optional[str] = None,
    peak_gpu_mem:           bool = False,
    trainable_only:         bool = True,
    z_scores_t:             float = 2.5,
    include_throughput:     bool = False,
    include_percentiles:    bool = False,
    return_raw:             bool = False,
    fancy_print:            bool = True,
    ) -> Dict[str, Dict[str, Any]]:

    r"""

    Evaluates PyTorch neural networks for given model(s) and input(s).


    Note:
        If you have multiple CUDA GPUs and ``devices`` is ``None``, the first
        CUDA device ``cuda:0`` is used. To select another device, pass for
        example ``'cuda:3'`` or ``['cuda:0', 'cuda:2']``.
        To use all available devices, pass
        ``pteval.devices._all_available_devices``. To use all CUDA devices,
        pass ``pteval.devices._all_cuda_exist_devices``.

        MACs and FLOPs need optional libraries. Install ``calflops`` for both
        MACs and FLOPs, or ``thop`` for MACs only::

            pip install calflops
            pip install thop

    Args:
        models (Union[Dict[str, nn.Module], List[nn.Module], nn.Module]):
            PyTorch model(s) to evaluate. Can be a single ``nn.Module``, a dictionary
            of named models, or a list of models. A list uses the same ``inputs`` for
            every model.
        inputs (Union[Dict[str, torch.Tensor], List[torch.Tensor], torch.Tensor], optional):
            Inputs for the model(s). Can be a single ``torch.Tensor``, a dictionary
            keyed by model names, or a list or tuple of tensors for multi-input
            models. Models with a forward such as ``forward(self, x1, x2)`` are
            wrapped with ``model_wrapper(..., unpack_positional=True)`` so each
            tensor is passed as a separate positional argument. Defaults to
            ``None``.
        metrics (Union[str, Iterable[str]], optional):
            Metrics to evaluate. Can be one string such as ``'size'`` or an iterable
            of strings such as ``['num_par', 'inf_cpu']``. Accepted metrics:

            - ``'num_par'``: Total number of learnable parameters
            - ``'inf_cpu'``: Inference time on CPU
            - ``'inf_gpu'``: Inference time on GPU (requires CUDA & GPU)
            - ``'gpu_mem'``: CUDA GPU memory usage during inference (requires CUDA & GPU)
            - ``'macs'``: Total number of estimated MACs (requires ``calflops`` or ``thop``)
            - ``'flops'``: Total number of estimated FLOPs (requires ``calflops``)
            - ``'size'``: Estimated model storage size
            - ``'throughput'``, ``'throughput_cpu'``, ``'throughput_gpu'``: Throughput
              in samples per second. Reuses latency measured for ``inf_cpu`` or
              ``inf_gpu``.

            If ``None``, all available metrics are used. See :mod:`pteval.tools`.
            Defaults to ``None``.
        devices (Union[str, Iterable[str]], optional):
            Device or devices to use for evaluation. Can be one string such as
            ``'cpu'`` or an iterable such as ``['cpu', 'cuda:0', 'cuda:1']``.
            If ``None``, use CPU and the first available accelerator. Defaults to
            ``None``.
        frequency_inference (int, optional): Number of inference tests for each
            model. Used for inference time metrics. Defaults to ``32``.
        skip_first_inference (int, optional): Number of initial inference tests
            to skip as outliers. Used for inference time metrics. Defaults to ``5``.
        skip_last_inference (int, optional): Number of final inference tests to
            skip as outliers. Used for inference time metrics. Defaults to ``2``.
        fpass_inp_gpu_mem (bool, optional): Whether to consider the input forward
            pass step in GPU memory usage estimation (``'gpu_mem'`` metric).
            Defaults to ``True``.
        smart_units_format (bool, optional): Whether to automatically convert
            values into proper units (e.g., MB, GB, and K, M, B and ns, µs, ms).
            Defaults to ``True``.
        precision (int, optional): Floating point precision for printed values.
            Defaults to ``3``.
        inputs_auto_unpacking (bool, optional): Mostly used for transformer
            models. When the model accepts a dictionary as input (e.g.,
            ``model(**input)``), the tools functions may raise an error. When this
            option is ``True``, the tools functions automatically select models
            with dictionary inputs that use common Transformer input keys
            (e.g., ``input_ids``, ``attention_mask``). Those models are reconstructed
            with ``model_wrapper`` to make them compatible with pteval functions.
            See ``tools.model_wrapper`` for more details. Defaults to ``True``.
        tb_cell_width (int, optional): Width of the table cells in the output.
            Defaults to ``16``.
        use_amp (bool, optional): If ``True``, run inference time metrics
            (``inf_cpu``, ``inf_gpu``) under ``torch.autocast`` (Mixed Precision).
            Defaults to ``False``.
        amp_dtype (torch.dtype, optional): Autocast dtype. If ``None``, uses
            ``torch.float16`` on CUDA/MPS/XPU and ``torch.bfloat16`` on CPU.
            Defaults to ``None``.
        export_format (str, optional): If set to ``'csv'``, ``'markdown'``,
            ``'latex'``, or ``'json'``, also build a table in that format.
            See :func:`pteval.utils.export_table`. Defaults to ``None``.
        export_path (str, optional): File path for the exported table. If
            ``None``, the exported table is printed. Defaults to ``None``.
        peak_gpu_mem (bool, optional): If ``True``, passes ``peak=True`` to
            ``get_gpu_mem_usage``. Defaults to ``False``.
        trainable_only (bool, optional): Passed to ``get_count_par``. If
            ``False``, includes frozen parameters. Defaults to ``True``.
        z_scores_t (float, optional): Z-score threshold for outlier removal in
            inference timing. Defaults to ``2.5``.
        include_throughput (bool, optional): If ``True``, also reports
            throughput in samples/second. It reuses the measured ``inf_cpu`` /
            ``inf_gpu`` latency and inferred batch size. Defaults to ``False``.
        include_percentiles (bool, optional): If ``True``, also reports ``p50``,
            ``p95``, and ``p99`` latency columns. Defaults to ``False``.
        return_raw (bool, optional): If ``True``, returns unscaled raw values
            instead of scaled display values. Defaults to ``False``.
        fancy_print (bool, optional): If ``False``, do not print the results
            table or exported table to stdout. Defaults to ``True``.

    Returns:
        Dict[str, Dict[str, Any]]: Metric name to a dictionary that maps model
        names to values. Keys stay unscaled when ``return_raw=True``.

    Raises:
        ValueError: If required inputs are missing, no valid models or metrics
            remain, or ``export_format`` is not supported.

    See Also:
        :mod:`pteval.tools`: Tool functions used by this function.
    """
    if export_format is not None:
        export_format = normalize_export_format(export_format)

    full_result: Dict[str, Dict[str, Any]] = {}
    raw_result: Dict[str, Dict[str, Any]] = {}
    latency_raw: Dict[str, Any] = {}
    resolved_devices = device_handler(devices)
    resolved_metrics = metrics_handler(metrics, resolved_devices)
    models = model_handler(models)
    if not models:
        raise ValueError("No valid models remaining to evaluate.")

    _metrics_needing_inputs = {
        "inf_cpu", "inf_gpu", "flops", "macs",
        "throughput", "throughput_cpu", "throughput_gpu",
    }
    if fpass_inp_gpu_mem:
        _metrics_needing_inputs.add("gpu_mem")
    if include_throughput:
        _metrics_needing_inputs.add("throughput")

    _needs_inputs = (
        any(m in _metrics_needing_inputs for m in resolved_metrics)
        or include_throughput
    )

    if _needs_inputs and inputs is None:
        needed = sorted(m for m in resolved_metrics if m in _metrics_needing_inputs)
        if include_throughput and "throughput" not in needed:
            needed.append("throughput")
            needed.sort()
        raise ValueError(f"Inputs must be provided for metrics: {needed}.")

    if inputs is not None:
        models_inp = input_handler(models, inputs, auto_unpacking=inputs_auto_unpacking)
        if not models:
            raise ValueError("No valid models remaining to evaluate after matching inputs.")
    else:
        models_inp = None

    _tool_kwargs = {"handle_args": False, "auto_unpacking": inputs_auto_unpacking}

    _cuda_devs = [d for d in resolved_devices if "cuda" in d]
    _gpu_devs = [
        d for d in resolved_devices if ("cuda" in d or d == "mps" or "xpu" in d)
    ]
    _has_multiple_gpu = len(_gpu_devs) > 1

    _ln = tb_cell_width
    _lns = max([len(str(model_name)) for model_name in models.keys()])
    _ln_md_name = max(_lns + 2, _ln, len('Model') + 1)

    columns = []

    def _latency_means(values: Dict[str, Any]) -> List[float]:
        means = []
        for item in values.values():
            if isinstance(item, dict):
                mean = item.get("mean")
                if isinstance(mean, (int, float)) and not isinstance(mean, bool):
                    means.append(mean)
            elif isinstance(item, tuple) and len(item) == 2:
                mean = item[0]
                if isinstance(mean, (int, float)) and not isinstance(mean, bool):
                    means.append(mean)
        return means

    def _store_latency(
        key: str,
        label_prefix: str,
        values: Dict[str, Any],
        div: Union[int, float],
        symbol: str,
    ) -> None:
        latency_raw[key] = values
        if include_percentiles:
            tuple_map: Dict[str, Any] = {}
            for model_name, item in values.items():
                if (
                    isinstance(item, dict)
                    and isinstance(item.get("mean"), (int, float))
                    and isinstance(item.get("std"), (int, float))
                ):
                    tuple_map[model_name] = (item["mean"], item["std"])
                else:
                    tuple_map[model_name] = item
            full_result[key] = adjust_dict_vals(tuple_map, div, precision)
        else:
            full_result[key] = adjust_dict_vals(values, div, precision)
        raw_result[key] = values
        columns.append((key, label_prefix + '(' + symbol + ')'))
        if include_percentiles:
            for percentile in ("p50", "p95", "p99"):
                p_key = key + "_" + percentile
                p_values = {
                    model_name: (
                        item[percentile]
                        if isinstance(item, dict) and percentile in item
                        else item
                    )
                    for model_name, item in values.items()
                }
                raw_result[p_key] = p_values
                full_result[p_key] = adjust_dict_vals(p_values, div, precision)
                columns.append((p_key, p_key + '(' + symbol + ')'))

    def _batch_size_for(model_name: str) -> Optional[int]:
        if models_inp is None:
            return None
        try:
            if isinstance(models_inp, Mapping) and model_name in models_inp:
                model_input = models_inp[model_name]
            else:
                model_input = models_inp
        except Exception:
            return None
        return _infer_batch_size(model_input)

    def _store_throughput(key: str, values: Dict[str, Any]) -> None:
        tp_values: Dict[str, Any] = {}
        for model_name, item in values.items():
            mean = None
            if isinstance(item, dict):
                mean = item.get("mean")
            elif isinstance(item, tuple) and len(item) == 2:
                mean = item[0]
            if isinstance(mean, (int, float)) and not isinstance(mean, bool):
                batch = _batch_size_for(model_name)
                if batch is None or batch <= 0:
                    tp_values[model_name] = "ERROR"
                elif mean > 0:
                    tp_values[model_name] = batch * 1000.0 / mean
                else:
                    tp_values[model_name] = float("inf")
            else:
                tp_values[model_name] = item
        rounded: Dict[str, Any] = {}
        for model_name, item in tp_values.items():
            if isinstance(item, float) and math.isfinite(item):
                rounded[model_name] = round(item, precision)
            else:
                rounded[model_name] = item
        full_result[key] = rounded
        raw_result[key] = dict(tp_values)
        columns.append((key, key + '(samples/s)'))

    for metric in resolved_metrics:
        div, symbol = 1, ''
        if metric == 'inf_cpu':
            values = get_inference_time(
                models, models_inp, "cpu", False, frequency_inference,
                skip_first_inference, skip_last_inference, precision,
                z_scores_t=z_scores_t, include_percentiles=include_percentiles,
                use_amp=use_amp, amp_dtype=amp_dtype, **_tool_kwargs,
            )
            div, symbol = (1, 'ms')
            if smart_units_format:
                div, symbol = get_time_unit(_latency_means(values))
            _store_latency('inf_cpu', 'inf_cpu', values, div, symbol)

        elif metric == 'inf_gpu':
            if _has_multiple_gpu:
                _mean_vals = []
                per_dev = []
                for dev in _gpu_devs:
                    key = 'inf_gpu[' + dev + ']'
                    values = get_inference_time(
                        models, models_inp, dev, False, frequency_inference,
                        skip_first_inference, skip_last_inference, precision,
                        z_scores_t=z_scores_t, include_percentiles=include_percentiles,
                        use_amp=use_amp, amp_dtype=amp_dtype, **_tool_kwargs,
                    )
                    per_dev.append((key, values))
                    if smart_units_format:
                        _mean_vals.extend(_latency_means(values))
                div, symbol = (1, 'ms')
                if smart_units_format:
                    div, symbol = get_time_unit(_mean_vals)
                for key, values in per_dev:
                    _store_latency(key, key, values, div, symbol)
            else:
                values = get_inference_time(
                    models, models_inp, _gpu_devs[0], False,
                    frequency_inference, skip_first_inference, skip_last_inference, precision,
                    z_scores_t=z_scores_t, include_percentiles=include_percentiles,
                    use_amp=use_amp, amp_dtype=amp_dtype, **_tool_kwargs,
                )
                div, symbol = (1, 'ms')
                if smart_units_format:
                    div, symbol = get_time_unit(_latency_means(values))
                _store_latency('inf_gpu', 'inf_gpu', values, div, symbol)

        elif metric == 'gpu_mem':
            div, symbol = (1, '')
            mem_inputs = models_inp if fpass_inp_gpu_mem else None
            if len(_cuda_devs) > 1:
                per_dev = []
                _mean_vals = []
                for dev in _cuda_devs:
                    key = 'gpu_mem[' + dev + ']'
                    values = get_gpu_mem_usage(
                        models, mem_inputs, fancy_print=False, device=dev,
                        peak=peak_gpu_mem, use_amp=use_amp, amp_dtype=amp_dtype,
                        **_tool_kwargs,
                    )
                    per_dev.append((key, values))
                    if smart_units_format:
                        _mean_vals.extend(values.values())
                if smart_units_format:
                    div, symbol = get_numerical_unit(_mean_vals)
                for key, values in per_dev:
                    raw_result[key] = dict(values)
                    full_result[key] = adjust_dict_vals(values, div, precision)
                    columns.append((key, key + '(' + symbol + 'B)'))
            else:
                values = get_gpu_mem_usage(
                    models, mem_inputs, fancy_print=False, device=_cuda_devs[0],
                    peak=peak_gpu_mem, use_amp=use_amp, amp_dtype=amp_dtype,
                    **_tool_kwargs,
                )
                if smart_units_format:
                    div, symbol = get_numerical_unit(values.values())
                raw_result['gpu_mem'] = dict(values)
                full_result['gpu_mem'] = adjust_dict_vals(values, div, precision)
                columns.append(('gpu_mem', 'mem_gpu(' + symbol + 'B)'))

        elif metric == 'num_par':
            values = get_count_par(
                models, trainable_only=trainable_only, fancy_print=False, **_tool_kwargs
            )
            label = 'num_par'
            div, symbol = 1, ''
            if smart_units_format:
                div, symbol = get_numerical_unit(values.values(), True)
                if div != 1:
                    label = 'num_par(' + symbol + ')'
            raw_result['num_par'] = dict(values)
            full_result['num_par'] = adjust_dict_vals(values, div, precision)
            columns.append(('num_par', label))

        elif metric == 'size':
            values = get_size(models, fancy_print=False, **_tool_kwargs)
            div, symbol = 1, ''
            if smart_units_format:
                div, symbol = get_numerical_unit(values.values())
            raw_result['size'] = dict(values)
            full_result['size'] = adjust_dict_vals(values, div, precision)
            columns.append(('size', 'Size(' + symbol + 'B)'))

        elif metric == 'flops':
            values = get_flops(models, models_inp, fancy_print=False, **_tool_kwargs)
            label = 'FLOPs'
            div, symbol = 1, ''
            if smart_units_format:
                div, symbol = get_numerical_unit(values.values())
                if div != 1:
                    label = 'FLOPs(' + symbol + ')'
            raw_result['flops'] = dict(values)
            full_result['flops'] = adjust_dict_vals(values, div, precision)
            columns.append(('flops', label))

        elif metric == 'macs':
            values = get_macs(models, models_inp, fancy_print=False, **_tool_kwargs)
            label = 'MACs'
            div, symbol = 1, ''
            if smart_units_format:
                div, symbol = get_numerical_unit(values.values())
                if div != 1:
                    label = 'MACs(' + symbol + ')'
            raw_result['macs'] = dict(values)
            full_result['macs'] = adjust_dict_vals(values, div, precision)
            columns.append(('macs', label))

    _requested_metrics = set(resolved_metrics.keys())
    want_tp_cpu = (
        (include_throughput and "cpu" in resolved_devices)
        or "throughput_cpu" in _requested_metrics
        or ("throughput" in _requested_metrics and "cpu" in resolved_devices)
    )
    want_tp_gpu = (
        (include_throughput and bool(_gpu_devs))
        or "throughput_gpu" in _requested_metrics
        or ("throughput" in _requested_metrics and bool(_gpu_devs))
    )
    if want_tp_cpu:
        if 'inf_cpu' not in latency_raw:
            values = get_inference_time(
                models, models_inp, "cpu", False, frequency_inference,
                skip_first_inference, skip_last_inference, precision,
                z_scores_t=z_scores_t, include_percentiles=include_percentiles,
                use_amp=use_amp, amp_dtype=amp_dtype, **_tool_kwargs,
            )
            latency_raw['inf_cpu'] = values
        _store_throughput('throughput_cpu', latency_raw['inf_cpu'])
    if want_tp_gpu:
        for dev in _gpu_devs:
            latency_key = ('inf_gpu[' + dev + ']') if _has_multiple_gpu else 'inf_gpu'
            if latency_key not in latency_raw:
                values = get_inference_time(
                    models, models_inp, dev, False, frequency_inference,
                    skip_first_inference, skip_last_inference, precision,
                    z_scores_t=z_scores_t, include_percentiles=include_percentiles,
                    use_amp=use_amp, amp_dtype=amp_dtype, **_tool_kwargs,
                )
                latency_raw[latency_key] = values
            tp_key = (
                ('throughput_gpu[' + dev + ']') if _has_multiple_gpu else 'throughput_gpu'
            )
            _store_throughput(tp_key, latency_raw[latency_key])

    if fancy_print:
        widths = []
        for key, label in columns:
            values = full_result[key]
            max_value_len = max(
                (
                    len(str(values[model_name]))
                    for model_name in models.keys()
                    if model_name in values
                ),
                default=0,
            )
            widths.append(max(_ln, len(label) + 1, max_value_len + 1))

        header_row = fx_str_len('Model', _ln_md_name) + '|'
        for (_, label), width in zip(columns, widths):
            header_row += fx_str_len(label, width) + '|'

        hf = '*' * len(header_row)
        print(hf)
        cprint.header(header_row)
        print(len(header_row) * '-')
        for model_name in models.keys():
            print_str = fx_str_len(model_name, _ln_md_name) + '|'
            for (key, _), width in zip(columns, widths):
                print_str += fx_str_len(full_result[key][model_name], width) + '|'
            print(print_str)
        print(hf)

    if export_format is not None:
        export_headers = {key: label for key, label in columns}
        exported = export_table(
            full_result,
            list(models.keys()),
            export_format,
            export_path,
            headers=export_headers,
        )
        if export_path is None and fancy_print:
            print()
            print(exported, end="")

    # so Users can use the results directly in their own code (e.g. saving to CSV or drawing a chart).
    return raw_result if return_raw else full_result
