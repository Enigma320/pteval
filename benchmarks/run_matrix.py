"""Run the reproducible pteval runtime benchmark matrix.

The script benchmarks each registered model across devices, precisions, batch
sizes, and requested runtimes. It uses ``pteval.compare_runtimes`` for latency,
percentiles, confidence intervals, throughput, speedup, compile overhead,
break-even runs, output drift, and significance. It writes one JSON file per
``(device, precision, batch_size)`` cell and one combined ``raw_results.json``.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import logging
import math
import os
import random
import sys
import tempfile
import time
import zlib
from datetime import datetime, timezone
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

_BENCH_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _BENCH_DIR.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path and _SRC_DIR.is_dir():
    sys.path.insert(0, str(_SRC_DIR))
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))

from models import VOCAB_SIZE, get_model_registry  # noqa: E402

from pteval import (  # noqa: E402
    __version__,
    compare_runtimes,
    get_count_par,
    get_environment_info,
    get_flops,
    get_gpu_mem_usage,
    get_macs,
)
from pteval.utils import (  # noqa: E402
    calflops_exist,
    classify_pt_error,
    holm_bonferroni,
    thop_exist,
)

_DEFAULT_RUNTIMES = "eager,torch_compile,torchscript,onnx"
_PRECISION_DTYPES = {
    "fp32": None,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}
_PRECISION_MODES = {
    "fp32": "fp32",
    "fp16": "pure_cast",
    "bf16": "pure_cast",
}
_RUNTIME_ALIASES = {
    "eager": "eager",
    "compile": "compile",
    "torch_compile": "compile",
    "torchscript": "torchscript",
    "onnx": "onnx",
    "onnx_int8": "onnx_int8",
    "amp": "amp",
    "fp16": "fp16",
    "bf16": "bf16",
    "int8": "int8",
}
_COMPARE_RUNTIMES = {
    "eager",
    "compile",
    "torchscript",
    "amp",
    "fp16",
    "bf16",
    "int8",
    "onnx",
    "onnx_int8",
}


class _StrictModelError(RuntimeError):
    """Raised when strict mode refuses to run a fallback model."""


def _parse_csv(value: str) -> List[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _precision_mode(precision: str) -> str:
    return _PRECISION_MODES.get(precision, "pure_cast")


def _parse_int_list(value: str, label: str) -> List[int]:
    parsed: List[int] = []
    for item in _parse_csv(value):
        try:
            number = int(item)
        except ValueError as exc:
            raise ValueError(f"{label} must contain integers, got '{item}'.") from exc
        if number <= 0:
            raise ValueError(f"{label} values must be positive, got {number}.")
        if number not in parsed:
            parsed.append(number)
    if not parsed:
        raise ValueError(f"{label} must not be empty.")
    return parsed


def _json_safe(value: Any) -> Any:
    """Convert values into standard JSON without NaN or Infinity."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(_json_safe(payload), handle, indent=2)
        handle.write("\n")


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    """Write JSON through a temporary file and atomic rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(_json_safe(payload), handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.remove(tmp_name)
        except OSError:
            pass
        raise


def _cell_key(
    model_name: str, device: str, precision: str, batch_size: int
) -> str:
    return f"{model_name}|{device}|{precision}|{batch_size}"


def _load_checkpoint(checkpoint_path: Path) -> Dict[str, Dict[str, Any]]:
    """Load completed records keyed by cell key, or return an empty map."""
    if not checkpoint_path.is_file():
        return {}
    try:
        with checkpoint_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError) as exc:
        logging.warning("Ignoring unreadable checkpoint %s: %s", checkpoint_path, exc)
        return {}
    records = payload.get("records") if isinstance(payload, dict) else payload
    if not isinstance(records, list):
        return {}
    index: Dict[str, Dict[str, Any]] = {}
    for record in records:
        if not isinstance(record, dict):
            continue
        model = record.get("model")
        device = record.get("device")
        precision = record.get("precision")
        batch_size = record.get("batch_size")
        if not isinstance(model, str) or not isinstance(device, str):
            continue
        if not isinstance(precision, str) or isinstance(batch_size, bool):
            continue
        if not isinstance(batch_size, int):
            continue
        index[_cell_key(model, device, precision, batch_size)] = record
    return index


def _seed_for(base_seed: int, *parts: Any) -> int:
    key = "|".join(str(part) for part in parts).encode("utf-8")
    return int((int(base_seed) + zlib.crc32(key)) % (2**31 - 1))


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _device_available(device: str) -> bool:
    try:
        parsed = torch.device(device)
    except (RuntimeError, TypeError, ValueError):
        return False
    if parsed.type == "cpu":
        return True
    if parsed.type == "cuda":
        if not torch.cuda.is_available():
            return False
        count = torch.cuda.device_count()
        return parsed.index is None or (0 <= parsed.index < count)
    if parsed.type == "mps":
        mps = getattr(torch.backends, "mps", None)
        return bool(mps is not None and mps.is_available())
    if parsed.type == "xpu":
        xpu = getattr(torch, "xpu", None)
        return bool(xpu is not None and xpu.is_available())
    return False


def _cuda_bf16_supported() -> bool:
    checker = getattr(torch.cuda, "is_bf16_supported", None)
    if not callable(checker):
        return False
    try:
        return bool(checker())
    except Exception:
        return False


def _effective_precisions(
    requested: Optional[Sequence[str]], device: str, smoke: bool
) -> List[str]:
    device_type = torch.device(device).type
    if smoke:
        return ["fp32"]
    bf16_supported = device_type != "cuda" or _cuda_bf16_supported()
    if requested is None:
        if device_type == "cuda":
            precisions = ["fp32", "fp16"]
            if bf16_supported:
                precisions.append("bf16")
            else:
                logging.warning(
                    "Skipping precision 'bf16' on device '%s': CUDA BF16 "
                    "is not supported on this GPU.",
                    device,
                )
            return precisions
        return ["fp32"]
    effective: List[str] = []
    for name in requested:
        precision = name.strip().lower()
        if precision not in _PRECISION_DTYPES:
            logging.warning("Skipping unknown precision '%s'.", name)
            continue
        if device_type == "cpu" and precision == "fp16":
            logging.warning(
                "Skipping precision 'fp16' on device '%s': CPU FP16 is not supported.",
                device,
            )
            continue
        if precision == "bf16" and not bf16_supported:
            logging.warning(
                "Skipping precision 'bf16' on device '%s': CUDA BF16 is "
                "not supported on this GPU.",
                device,
            )
            continue
        if precision not in effective:
            effective.append(precision)
    return effective


def _canonical_runtimes(requested: Sequence[str]) -> Tuple[List[str], Dict[str, str]]:
    canonical: List[str] = []
    unknown: Dict[str, str] = {}
    for raw_name in requested:
        key = raw_name.strip().lower().replace("-", "_").replace(".", "_")
        mapped = _RUNTIME_ALIASES.get(key)
        if mapped is None:
            unknown[raw_name] = (
                "unknown runtime name; supported names are eager, torch_compile, "
                "torchscript, onnx, onnx_int8, int8, amp, fp16, and bf16"
            )
            continue
        if mapped not in canonical:
            canonical.append(mapped)
    if "eager" not in canonical:
        canonical.insert(0, "eager")
    else:
        canonical.remove("eager")
        canonical.insert(0, "eager")
    return canonical, unknown


def _prescreen_runtime(
    runtime: str, device_type: str, precision: str
) -> Optional[str]:
    if runtime in ("amp", "fp16", "bf16") and precision != "fp32":
        return (
            f"the '{runtime}' runtime wraps inference in torch.autocast and "
            f"is skipped for pure-cast {precision} cells to avoid a redundant "
            f"or conflicting autocast context"
        )
    if runtime == "compile":
        if not callable(getattr(torch, "compile", None)):
            return "torch.compile requires PyTorch >= 2.0"
    elif runtime in ("onnx", "onnx_int8"):
        if precision != "fp32":
            return (
                f"ONNX export and io_binding are skipped for pure-cast "
                f"{precision}; use FP32 or pteval's autocast runtime"
            )
        if find_spec("onnx") is None:
            return "the 'onnx' package is not installed"
        if find_spec("onnxruntime") is None:
            return "the 'onnxruntime' package is not installed"
    elif runtime == "fp16" and device_type == "cpu":
        return "the 'fp16' runtime is not supported on CPU"
    elif (
        runtime == "bf16"
        and device_type == "cuda"
        and not _cuda_bf16_supported()
    ):
        return "the 'bf16' runtime requires CUDA BF16 support on this GPU"
    elif runtime == "int8" and device_type != "cpu":
        return "the PyTorch 'int8' runtime runs on CPU only"
    return None


def _find_throughput_key(result: Dict[str, Any], device_type: str) -> str:
    if device_type == "cpu":
        return "throughput_cpu"
    for key in result:
        if key.startswith("throughput_gpu"):
            return key
    return "throughput_gpu"


def _merge_runtime_result(
    merged: Dict[str, Any], single: Dict[str, Any], runtime: str
) -> None:
    for key, values in single.items():
        if key == "environment" or not isinstance(values, dict):
            continue
        target = merged.setdefault(key, {})
        if runtime in values:
            target[runtime] = values[runtime]


def _compare_once(
    model: nn.Module,
    inputs: Any,
    runtimes: Sequence[str],
    device: str,
    warmup: int,
    runs: int,
    adaptive: bool = False,
    tol: float = 0.01,
    bootstrap_seed: Optional[int] = None,
) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {}
    if bootstrap_seed is not None:
        kwargs["bootstrap_seed"] = bootstrap_seed
    return compare_runtimes(
        model,
        inputs,
        runtimes=tuple(runtimes),
        device=device,
        frequency=warmup + runs,
        skip_first=warmup,
        skip_last=0,
        include_percentiles=True,
        include_throughput=True,
        include_environment=False,
        compute_significance=True,
        alpha=0.05,
        adaptive=adaptive,
        tol=tol,
        fancy_print=False,
        **kwargs,
    )


def _runtime_error_reason(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}"


def _is_host_level_runtime_failure(exc: Exception) -> bool:
    """Return True only for host or toolchain failures, not model failures."""
    if isinstance(exc, (ImportError, ModuleNotFoundError)):
        return True
    error_type = classify_pt_error(exc)
    if error_type == "OutOfMem":
        return False
    if error_type in ("BadShape", "BadArgs", "DtypeErr", "DevErr"):
        return False
    message = str(exc).lower()
    markers = (
        "cudaexecutionprovider",
        "cuda execution provider",
        "execution provider",
        "onnxruntime-gpu",
        "onnxruntime is not installed",
        "onnx is not installed",
        "onnx export needs",
        "onnx runtime needs",
        "triton",
        "inductor compiler",
        "inductor is not available",
        "inductor is unavailable",
        "missing inductor",
        "torchinductor",
        "requires pytorch >= 2.0",
        "torch.compile is not available",
        "torch.compile unavailable",
        "compile backend",
        "backend unavailable",
        "backend is not available",
        "not compiled with",
        "no module named",
        "cuda is not available",
    )
    return any(marker in message for marker in markers)


def _recompute_holm_adjusted(merged: Dict[str, Any]) -> None:
    """Recompute Holm-Bonferroni corrected p-values across merged runtimes."""
    for raw_key, adj_key, sig_key in (
        ("p_value", "p_value_adj", "significant_adj"),
        (
            "p_value_mann_whitney",
            "p_value_mann_whitney_adj",
            "significant_mann_whitney_adj",
        ),
    ):
        raw = merged.get(raw_key)
        if not isinstance(raw, dict):
            continue
        names: List[str] = []
        p_values: List[float] = []
        for name, value in raw.items():
            if name == "eager" or isinstance(value, bool):
                continue
            if not isinstance(value, (int, float)):
                continue
            number = float(value)
            if not math.isfinite(number):
                continue
            names.append(str(name))
            p_values.append(number)
        adjusted = holm_bonferroni(p_values) if p_values else []
        target = merged.get(adj_key)
        if not isinstance(target, dict):
            target = {}
            merged[adj_key] = target
        target["eager"] = 1.0
        sig_target = merged.get(sig_key)
        if not isinstance(sig_target, dict):
            sig_target = {}
            merged[sig_key] = sig_target
        sig_target["eager"] = False
        for name, p_adj in zip(names, adjusted):
            target[name] = float(p_adj)
            sig_target[name] = bool(p_adj < 0.05)


def _compare_with_fallback(
    model: nn.Module,
    inputs: Any,
    runtimes: Sequence[str],
    device: str,
    warmup: int,
    runs: int,
    adaptive: bool = False,
    tol: float = 0.01,
    host_failures: Optional[Dict[Tuple[str, str], str]] = None,
    bootstrap_seed: Optional[int] = None,
) -> Tuple[Dict[str, Any], Dict[str, str], bool]:
    device_type = torch.device(device).type
    seed_kwargs: Dict[str, Any] = {}
    if bootstrap_seed is not None:
        seed_kwargs["bootstrap_seed"] = bootstrap_seed
    skipped: Dict[str, str] = {}
    active_runtimes: List[str] = []
    for runtime in runtimes:
        key = (device_type, runtime)
        if (
            host_failures is not None
            and runtime != "eager"
            and key in host_failures
        ):
            reason = host_failures[key]
            skipped[runtime] = reason
            logging.warning("Skipping runtime '%s': %s", runtime, reason)
        else:
            active_runtimes.append(runtime)
    if not active_runtimes:
        active_runtimes = ["eager"]
    try:
        return (
            _compare_once(
                model,
                inputs,
                active_runtimes,
                device,
                warmup,
                runs,
                adaptive=adaptive,
                tol=tol,
                **seed_kwargs,
            ),
            skipped,
            False,
        )
    except Exception as exc:
        if len(active_runtimes) == 1:
            runtime = active_runtimes[0]
            if (
                host_failures is not None
                and runtime != "eager"
                and _is_host_level_runtime_failure(exc)
            ):
                host_failures[(device_type, runtime)] = _runtime_error_reason(
                    exc
                )
            raise
        logging.warning(
            "compare_runtimes failed with runtimes %s: %s. "
            "Pruning failing runtimes before one joint comparison against eager.",
            active_runtimes,
            exc,
        )
    requested = [
        runtime for runtime in active_runtimes if runtime != "eager"
    ]
    surviving: List[str] = []
    for runtime in requested:
        key = (device_type, runtime)
        if host_failures is not None and key in host_failures:
            reason = host_failures[key]
            skipped[runtime] = reason
            logging.warning("Skipping runtime '%s': %s", runtime, reason)
            continue
        try:
            _compare_once(
                model,
                inputs,
                ("eager", runtime),
                device,
                1,
                2,
                adaptive=False,
                tol=tol,
                **seed_kwargs,
            )
        except Exception as runtime_exc:
            reason = _runtime_error_reason(runtime_exc)
            skipped[runtime] = reason
            if (
                host_failures is not None
                and _is_host_level_runtime_failure(runtime_exc)
            ):
                host_failures[key] = reason
            logging.warning("Skipping runtime '%s': %s", runtime, reason)
        else:
            surviving.append(runtime)
    surviving_runtimes = ["eager"]
    surviving_runtimes.extend(runtime for runtime in surviving)
    try:
        return (
            _compare_once(
                model,
                inputs,
                surviving_runtimes,
                device,
                warmup,
                runs,
                adaptive=adaptive,
                tol=tol,
                **seed_kwargs,
            ),
            skipped,
            False,
        )
    except Exception as joint_exc:
        logging.warning(
            "Joint fallback comparison failed with runtimes %s: %s. "
            "Retrying each surviving runtime separately against eager.",
            surviving_runtimes,
            joint_exc,
        )
    merged = _compare_once(
        model,
        inputs,
        ("eager",),
        device,
        warmup,
        runs,
        adaptive=adaptive,
        tol=tol,
        **seed_kwargs,
    )
    for runtime in surviving:
        key = (device_type, runtime)
        if host_failures is not None and key in host_failures:
            skipped[runtime] = host_failures[key]
            continue
        try:
            single = _compare_once(
                model,
                inputs,
                ("eager", runtime),
                device,
                warmup,
                runs,
                adaptive=adaptive,
                tol=tol,
                **seed_kwargs,
            )
        except Exception as runtime_exc:
            reason = _runtime_error_reason(runtime_exc)
            skipped[runtime] = reason
            if (
                host_failures is not None
                and _is_host_level_runtime_failure(runtime_exc)
            ):
                host_failures[key] = reason
            logging.warning("Skipping runtime '%s': %s", runtime, reason)
        else:
            _merge_runtime_result(merged, single, runtime)
    _recompute_holm_adjusted(merged)
    return merged, skipped, True


def _build_model_and_input(
    model_name: str,
    spec: Tuple[Any, Any, str, bool],
    batch_size: int,
    precision: str,
    seed: int,
) -> Tuple[nn.Module, Any, str, str]:
    model_fn, shape_fn, family, dtype_supported = spec
    if precision != "fp32" and not dtype_supported:
        raise RuntimeError(
            f"Model '{model_name}' does not support precision '{precision}'."
        )
    _seed_everything(seed)
    model, source = model_fn()
    shape = tuple(int(dim) for dim in shape_fn(batch_size))
    generator = torch.Generator().manual_seed(_seed_for(seed, "input"))
    if family == "sequence_transformer":
        inputs = torch.randint(
            0, VOCAB_SIZE, shape, generator=generator, dtype=torch.long
        )
    else:
        inputs = torch.randn(shape, generator=generator)
    return model, inputs, family, source


def _cast_model_and_input(
    model: nn.Module, inputs: Any, precision: str
) -> Tuple[nn.Module, Any]:
    dtype = _PRECISION_DTYPES[precision]
    if dtype is None:
        return model, inputs
    cast_model = copy.deepcopy(model).to(dtype=dtype)
    if isinstance(inputs, torch.Tensor) and inputs.is_floating_point():
        inputs = inputs.to(dtype=dtype)
    return cast_model, inputs


def _measure_macs(model: nn.Module, inputs: Any) -> Optional[int]:
    if not (calflops_exist() or thop_exist()):
        return None
    try:
        usage = get_macs(
            {"model": model},
            {"model": inputs},
            fancy_print=False,
            handle_args=False,
        )
    except Exception as exc:
        logging.warning("MAC measurement failed: %s", exc)
        return None
    return _as_int(usage.get("model"))


def _measure_flops(model: nn.Module, inputs: Any) -> Optional[int]:
    try:
        usage = get_flops(
            {"model": model},
            {"model": inputs},
            backend="auto",
            fancy_print=False,
            handle_args=False,
        )
    except Exception as exc:
        logging.warning("FLOPs measurement failed: %s", exc)
        return None
    return _as_int(usage.get("model"))


def _measure_peak_gpu_memory(
    model: nn.Module, inputs: Any, device: str
) -> Optional[int]:
    if torch.device(device).type != "cuda":
        return None
    try:
        usage = get_gpu_mem_usage(
            {"model": model},
            {"model": inputs},
            device=device,
            peak=True,
            fancy_print=False,
            handle_args=False,
        )
    except Exception as exc:
        logging.warning("Peak GPU memory measurement failed: %s", exc)
        return None
    value = usage.get("model")
    if isinstance(value, int) and not isinstance(value, bool):
        return int(value)
    return None


def _as_number(value: Any) -> Optional[float]:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def _as_int(value: Any) -> Optional[int]:
    number = _as_number(value)
    if number is None or not math.isfinite(number):
        return None
    return int(number)


def _as_bool(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    return None


def _latency_entry(
    result: Dict[str, Any], latency_metric: str, runtime: str
) -> Dict[str, Optional[float]]:
    def pick(suffix: str) -> Optional[float]:
        values = result.get(latency_metric + suffix)
        if not isinstance(values, dict):
            return None
        return _as_number(values.get(runtime))

    return {
        "mean_ms": pick(""),
        "std_ms": pick("_std"),
        "p50_ms": pick("_p50"),
        "p95_ms": pick("_p95"),
        "p99_ms": pick("_p99"),
        "ci95_low_ms": pick("_ci95_low"),
        "ci95_high_ms": pick("_ci95_high"),
        "tail_ratio": pick("_tail_ratio"),
    }


def _build_record(
    model_name: str,
    family: str,
    model_source: str,
    num_params: Optional[int],
    device: str,
    precision: str,
    precision_mode: str,
    batch_size: int,
    model_seed: int,
    result: Dict[str, Any],
    runtime_status: Dict[str, str],
    canonical_runtimes: Sequence[str],
    peak_gpu_mem_bytes: Optional[int],
    adaptive_enabled: bool = False,
    num_macs: Optional[int] = None,
    num_flops: Optional[int] = None,
    fallback_isolated_runtimes: bool = False,
) -> Dict[str, Any]:
    device_type = torch.device(device).type
    latency_metric = "inf_cpu" if device_type == "cpu" else "inf_gpu"
    throughput_key = _find_throughput_key(result, device_type)
    executed = [
        runtime
        for runtime in canonical_runtimes
        if runtime_status.get(runtime) == "ok"
    ]

    def per_runtime(
        key: str, converter: Any
    ) -> Dict[str, Any]:
        values = result.get(key)
        output: Dict[str, Any] = {}
        for runtime in executed:
            value = values.get(runtime) if isinstance(values, dict) else None
            output[runtime] = converter(value)
        return output

    latency = {
        runtime: _latency_entry(result, latency_metric, runtime)
        for runtime in executed
    }
    drift: Dict[str, Dict[str, Optional[float]]] = {}
    for runtime in executed:
        drift[runtime] = {}
        for key in (
            "max_abs_err",
            "mean_abs_err",
            "cosine_sim",
            "rel_l2_err",
            "nonfinite_count",
            "top1_match",
        ):
            values = result.get(key)
            value = values.get(runtime) if isinstance(values, dict) else None
            drift[runtime][key] = _as_number(value)

    adaptive: Dict[str, Dict[str, Any]] = {}
    adaptive_values = result.get("adaptive")
    if adaptive_enabled and isinstance(adaptive_values, dict):
        for runtime in executed:
            meta = adaptive_values.get(runtime)
            if isinstance(meta, dict):
                adaptive[runtime] = {
                    "warmup_runs": _as_int(meta.get("warmup_runs")),
                    "steady_runs": _as_int(meta.get("steady_runs")),
                    "total_runs": _as_int(meta.get("total_runs")),
                    "converged": _as_bool(meta.get("converged")),
                    "relative_half_width": _as_number(
                        meta.get("relative_half_width")
                    ),
                }

    record: Dict[str, Any] = {
        "model": model_name,
        "family": family,
        "model_source": model_source,
        "num_params": num_params,
        "num_macs": num_macs,
        "num_flops": num_flops,
        "device": device,
        "precision": precision,
        "precision_mode": precision_mode,
        "batch_size": batch_size,
        "seed": model_seed,
        "peak_gpu_mem_bytes": peak_gpu_mem_bytes,
        "runtime_status": dict(runtime_status),
        "latency": latency,
        "throughput": per_runtime(throughput_key, _as_number),
        "speedup": per_runtime("speedup", _as_number),
        "size_bytes": per_runtime("size", _as_int),
        "p_value": per_runtime("p_value", _as_number),
        "significant": per_runtime("significant", _as_bool),
        "p_value_adj": per_runtime("p_value_adj", _as_number),
        "significant_adj": per_runtime("significant_adj", _as_bool),
        "p_value_mann_whitney": per_runtime(
            "p_value_mann_whitney", _as_number
        ),
        "significant_mann_whitney": per_runtime(
            "significant_mann_whitney", _as_bool
        ),
        "p_value_mann_whitney_adj": per_runtime(
            "p_value_mann_whitney_adj", _as_number
        ),
        "significant_mann_whitney_adj": per_runtime(
            "significant_mann_whitney_adj", _as_bool
        ),
        "n_total": per_runtime("n_total", _as_int),
        "n_retained": per_runtime("n_retained", _as_int),
        "compile_overhead_ms": per_runtime("compile_overhead_ms", _as_number),
        "breakeven_runs": per_runtime("breakeven_runs", _as_int),
        "fallback_isolated_runtimes": bool(fallback_isolated_runtimes),
        "drift": drift,
    }
    if adaptive_enabled:
        record["adaptive"] = adaptive
    return record


def _cleanup(device_type: str) -> None:
    gc.collect()
    if device_type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _safe_device_name(device: str) -> str:
    return device.replace(":", "_").replace("/", "_")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the pteval empirical runtime benchmark matrix."
    )
    parser.add_argument(
        "--devices",
        default=None,
        help="Comma-separated devices (default: cpu, plus cuda if available).",
    )
    parser.add_argument(
        "--runtimes",
        default=_DEFAULT_RUNTIMES,
        help=(
            "Comma-separated runtimes. Available names: eager, torch_compile "
            "(alias compile), torchscript, onnx, onnx_int8, int8, amp, fp16, "
            "bf16."
        ),
    )
    parser.add_argument(
        "--batch-sizes",
        default="1,4,16,32",
        help="Comma-separated positive batch sizes. Defaults to 1,4,16,32.",
    )
    parser.add_argument(
        "--precisions",
        default=None,
        help=(
            "Comma-separated precisions. Defaults to fp32 on CPU and "
            "fp32,fp16,bf16 on CUDA (bf16 is skipped when the GPU does "
            "not support it)."
        ),
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=20,
        help="Warmup runs per runtime. Defaults to 20.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=100,
        help="Timed runs per runtime after warmup. Defaults to 100.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base random seed. Defaults to 42.",
    )
    parser.add_argument(
        "--adaptive",
        action="store_true",
        help="Use adaptive warmup detection and bootstrap early stopping.",
    )
    parser.add_argument(
        "--tol",
        type=float,
        default=0.01,
        help="Target relative bootstrap CI half-width for --adaptive. Defaults to 0.01.",
    )
    parser.add_argument(
        "--output-dir",
        default="benchmarks/results",
        help="Directory for raw JSON files. Defaults to benchmarks/results.",
    )
    parser.add_argument(
        "--strict-models",
        dest="strict_models",
        action="store_true",
        default=None,
        help=(
            "Refuse to run fallback models under real architecture names. "
            "On by default when --smoke is not used."
        ),
    )
    parser.add_argument(
        "--no-strict-models",
        dest="strict_models",
        action="store_false",
        default=None,
        help="Allow fallback models and record their source as 'fallback'.",
    )
    parser.add_argument(
        "--models",
        default=None,
        help=(
            "Comma-separated model names from benchmarks/models.py. "
            "Defaults to all models in the selected registry."
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Load completed cell records from checkpoint.json and skip "
            "cells that are already present."
        ),
    )
    parser.add_argument(
        "--time-budget-s",
        dest="time_budget_s",
        type=float,
        default=None,
        help=(
            "Soft wall-clock budget in seconds. Stop cleanly before the "
            "next cell when the remaining budget is below a safe margin."
        ),
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run 2 tiny CPU models with batch sizes 1,2, warmup 2, runs 5.",
    )
    return parser


def _parse_args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.warmup < 0:
        parser.error("--warmup must be >= 0.")
    if args.runs < 2:
        parser.error("--runs must be >= 2 for Welch significance tests.")
    if args.tol <= 0:
        parser.error("--tol must be > 0.")
    try:
        args.batch_sizes = _parse_int_list(args.batch_sizes, "--batch-sizes")
    except ValueError as exc:
        parser.error(str(exc))
    if args.devices is not None:
        args.devices = [item.lower() for item in _parse_csv(args.devices)]
        if not args.devices:
            parser.error("--devices must not be empty.")
    if args.precisions is not None:
        args.precisions = [
            item.lower() for item in _parse_csv(args.precisions)
        ]
        if not args.precisions:
            parser.error("--precisions must not be empty.")
    if args.models is not None:
        args.models = _parse_csv(args.models)
        if not args.models:
            parser.error("--models must not be empty.")
    if args.time_budget_s is not None:
        if not math.isfinite(args.time_budget_s) or args.time_budget_s < 0:
            parser.error("--time-budget-s must be a finite number >= 0.")
    if args.smoke:
        args.devices = ["cpu"]
        args.batch_sizes = [1, 2]
        args.warmup = 2
        args.runs = 5
        args.precisions = ["fp32"]
    return args


def _run(args: argparse.Namespace) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    strict_models = (
        not bool(args.smoke)
        if args.strict_models is None
        else bool(args.strict_models)
    )
    if strict_models:
        logging.info(
            "Strict model mode is on: fallback architectures are refused."
        )
    resume = bool(getattr(args, "resume", False))
    time_budget_s = getattr(args, "time_budget_s", None)
    started_wall = time.monotonic()
    budget_deadline: Optional[float] = None
    budget_margin_s = 0.0
    if time_budget_s is not None:
        budget_s = max(0.0, float(time_budget_s))
        budget_deadline = started_wall + budget_s
        budget_margin_s = min(5.0, max(0.0, 0.05 * budget_s))
    if args.devices is None:
        devices = ["cpu"]
        if torch.cuda.is_available():
            devices.append("cuda")
    else:
        devices = list(args.devices)

    effective_devices: List[str] = []
    for device in devices:
        if device not in effective_devices and _device_available(device):
            effective_devices.append(device)
        elif device not in effective_devices:
            logging.warning("Skipping unavailable device '%s'.", device)
    if not effective_devices:
        logging.error("No available device to benchmark.")
        return 1

    requested_runtimes = _parse_csv(args.runtimes)
    canonical_runtimes, unknown_runtimes = _canonical_runtimes(
        requested_runtimes
    )
    for name, reason in unknown_runtimes.items():
        logging.warning("Skipping runtime '%s': %s", name, reason)

    precisions_by_device: Dict[str, List[str]] = {}
    for device in effective_devices:
        precisions = _effective_precisions(
            args.precisions, device, bool(args.smoke)
        )
        if not precisions:
            logging.warning(
                "No supported precision to benchmark on device '%s'.", device
            )
            continue
        precisions_by_device[device] = precisions
    effective_devices = [
        device for device in effective_devices if device in precisions_by_device
    ]
    if not effective_devices:
        logging.error("No device and precision combination to benchmark.")
        return 1

    environments: Dict[str, Any] = {}
    for device in effective_devices:
        try:
            environments[device] = get_environment_info(
                device=device,
                frequency=None if args.adaptive else args.warmup + args.runs,
                skip_first=None if args.adaptive else args.warmup,
                skip_last=None if args.adaptive else 0,
            )
        except Exception as exc:
            logging.warning(
                "Environment metadata failed for device '%s': %s", device, exc
            )
            environments[device] = {}

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "checkpoint.json"
    if not resume and checkpoint_path.is_file():
        try:
            checkpoint_path.unlink()
        except OSError:
            pass
    checkpoint_index: Dict[str, Dict[str, Any]] = (
        _load_checkpoint(checkpoint_path) if resume else {}
    )
    registry = get_model_registry(smoke=bool(args.smoke))
    requested_models = getattr(args, "models", None)
    if requested_models:
        unknown_models = [
            name for name in requested_models if name not in registry
        ]
        if unknown_models:
            logging.error(
                "Unknown model(s): %s. Available: %s.",
                ", ".join(unknown_models),
                ", ".join(registry),
            )
            return 2
        registry = {name: registry[name] for name in requested_models}
    metadata: Dict[str, Any] = {
        "pteval_version": __version__,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": {
            "smoke": bool(args.smoke),
            "seed": args.seed,
            "warmup": args.warmup,
            "runs": args.runs,
            "frequency": args.warmup + args.runs,
            "skip_first": args.warmup,
            "skip_last": 0,
            "adaptive": bool(args.adaptive),
            "adaptive_tol": args.tol,
            "devices": effective_devices,
            "requested_runtimes": requested_runtimes,
            "runtimes": canonical_runtimes,
            "batch_sizes": args.batch_sizes,
            "precisions": precisions_by_device,
            "precision_modes": {
                device: {
                    precision: _precision_mode(precision)
                    for precision in precisions_by_device[device]
                }
                for device in effective_devices
            },
            "strict_models": strict_models,
            "models": list(registry),
            "resume": resume,
            "time_budget_s": (
                None if time_budget_s is None else float(time_budget_s)
            ),
            "budget_reached": False,
            "skipped_cells": [],
        },
        "environment": environments.get(effective_devices[0], {}),
        "environments": environments,
    }
    combined: Dict[str, Any] = {"metadata": metadata, "results": []}
    combined_path = output_dir / "raw_results.json"
    host_failed_runtimes: Dict[Tuple[str, str], str] = {}

    cells: List[Tuple[str, str, int]] = [
        (device, precision, batch_size)
        for device in effective_devices
        for precision in precisions_by_device[device]
        for batch_size in args.batch_sizes
    ]
    budget_reached = False
    skipped_cells: List[Dict[str, Any]] = []
    for cell_index, (device, precision, batch_size) in enumerate(cells):
        if budget_deadline is not None:
            remaining = budget_deadline - time.monotonic()
            if remaining <= budget_margin_s:
                budget_reached = True
                for skip_device, skip_precision, skip_batch in cells[
                    cell_index:
                ]:
                    skipped_cells.append(
                        {
                            "device": skip_device,
                            "precision": skip_precision,
                            "batch_size": skip_batch,
                            "reason": "time_budget",
                        }
                    )
                logging.info(
                    "Time budget reached; skipping %d remaining cell(s).",
                    len(skipped_cells),
                )
                break
        device_type = torch.device(device).type
        precision_mode = _precision_mode(precision)
        logging.info(
            "Cell device=%s precision=%s batch_size=%d",
            device,
            precision,
            batch_size,
        )
        cell_records: List[Dict[str, Any]] = []
        cell_budget_exhausted = False
        registry_names = list(registry)
        for model_index, (model_name, spec) in enumerate(registry.items()):
            if budget_deadline is not None and model_index > 0:
                remaining = budget_deadline - time.monotonic()
                if remaining <= budget_margin_s:
                    budget_reached = True
                    logging.info(
                        "Time budget reached; skipping remaining models in "
                        "cell device=%s precision=%s batch_size=%d.",
                        device,
                        precision,
                        batch_size,
                    )
                    for skip_name in registry_names[model_index:]:
                        skipped_cells.append(
                            {
                                "model": skip_name,
                                "device": device,
                                "precision": precision,
                                "batch_size": batch_size,
                                "reason": "time_budget",
                            }
                        )
                    for skip_device, skip_precision, skip_batch in cells[
                        cell_index + 1:
                    ]:
                        for skip_name in registry_names:
                            skipped_cells.append(
                                {
                                    "model": skip_name,
                                    "device": skip_device,
                                    "precision": skip_precision,
                                    "batch_size": skip_batch,
                                    "reason": "time_budget",
                                }
                            )
                    cell_budget_exhausted = True
                    break
            key = _cell_key(model_name, device, precision, batch_size)
            if resume and key in checkpoint_index:
                logging.info(
                    "Resuming: skipping completed cell model=%s device=%s "
                    "precision=%s batch=%d",
                    model_name,
                    device,
                    precision,
                    batch_size,
                )
                cell_records.append(checkpoint_index[key])
                continue
            family = spec[2]
            model_seed = _seed_for(
                args.seed, device, precision, batch_size, model_name
            )
            logging.info(
                "Benchmarking model=%s device=%s precision=%s batch=%d",
                model_name,
                device,
                precision,
                batch_size,
            )
            model: Optional[nn.Module] = None
            model_source: Optional[str] = None
            num_params: Optional[int] = None
            num_macs: Optional[int] = None
            num_flops: Optional[int] = None
            stored_record: Optional[Dict[str, Any]] = None
            try:
                (
                    model,
                    inputs,
                    family,
                    model_source,
                ) = _build_model_and_input(
                    model_name,
                    spec,
                    batch_size,
                    precision,
                    model_seed,
                )
                if strict_models and model_source == "fallback":
                    raise _StrictModelError(
                        f"Strict model mode refused fallback "
                        f"architecture for '{model_name}'. Install a "
                        "torchvision or timm version that provides this "
                        "model, or pass --no-strict-models to allow a "
                        "fallback run. Fallback models are recorded "
                        "with model_source='fallback'."
                    )
                counts = get_count_par(model, fancy_print=False)
                raw_count = counts.get("model_1")
                if raw_count is None and counts:
                    raw_count = next(iter(counts.values()))
                num_params = _as_int(raw_count)
                num_macs = _measure_macs(model, inputs)
                num_flops = _measure_flops(model, inputs)
                model, inputs = _cast_model_and_input(
                    model, inputs, precision
                )
                peak_mem = _measure_peak_gpu_memory(model, inputs, device)
                runtime_status: Dict[str, str] = {}
                compare_requested: List[str] = []
                for runtime in canonical_runtimes:
                    host_reason = host_failed_runtimes.get(
                        (device_type, runtime)
                    )
                    if host_reason is not None:
                        runtime_status[runtime] = f"skipped: {host_reason}"
                        logging.warning(
                            "Skipping runtime '%s': %s", runtime, host_reason
                        )
                        continue
                    reason = _prescreen_runtime(
                        runtime, device_type, precision
                    )
                    if reason is not None:
                        runtime_status[runtime] = f"skipped: {reason}"
                        logging.warning(
                            "Skipping runtime '%s': %s", runtime, reason
                        )
                    elif runtime in _COMPARE_RUNTIMES:
                        compare_requested.append(runtime)
                    else:
                        runtime_status[runtime] = (
                            "skipped: runtime is not supported by "
                            "compare_runtimes"
                        )
                if "eager" not in compare_requested:
                    compare_requested.insert(0, "eager")

                result: Optional[Dict[str, Any]]
                fallback_isolated = False
                eager_error: Optional[str] = None
                try:
                    fallback_kwargs: Dict[str, Any] = {}
                    if args.adaptive:
                        fallback_kwargs["bootstrap_seed"] = model_seed
                    (
                        result,
                        fallback_skipped,
                        fallback_isolated,
                    ) = _compare_with_fallback(
                        model,
                        inputs,
                        compare_requested,
                        device,
                        args.warmup,
                        args.runs,
                        adaptive=bool(args.adaptive),
                        tol=args.tol,
                        host_failures=host_failed_runtimes,
                        **fallback_kwargs,
                    )
                except Exception as exc:
                    reason = f"{type(exc).__name__}: {exc}"
                    logging.warning(
                        "Runtime comparison failed for model '%s': %s",
                        model_name,
                        reason,
                    )
                    result = None
                    fallback_skipped = {}
                    fallback_isolated = False
                    for runtime in compare_requested:
                        runtime_status[runtime] = f"skipped: {reason}"
                for runtime, reason in fallback_skipped.items():
                    runtime_status[runtime] = f"skipped: {reason}"
                if result is not None:
                    latency_metric = (
                        "inf_cpu" if device_type == "cpu" else "inf_gpu"
                    )
                    latency_values = result.get(latency_metric)
                    if not isinstance(latency_values, dict):
                        latency_values = {}
                    eager_latency = latency_values.get("eager")
                    if isinstance(eager_latency, str):
                        eager_error = eager_latency
                    for runtime in compare_requested:
                        if runtime in runtime_status:
                            continue
                        lat_val = latency_values.get(runtime)
                        if isinstance(lat_val, str):
                            runtime_status[runtime] = f"error: {lat_val}"
                        else:
                            runtime_status[runtime] = "ok"
                    if fallback_isolated:
                        logging.warning(
                            "Model '%s' device=%s precision=%s batch=%d used "
                            "isolated runtime fallback comparisons.",
                            model_name,
                            device,
                            precision,
                            batch_size,
                        )
                if eager_error is not None:
                    result = None

                if result is None:
                    error_detail = (
                        f"eager runtime failed: {eager_error}"
                        if eager_error is not None
                        else "all runtimes failed"
                    )
                    stored_record = {
                        "model": model_name,
                        "family": family,
                        "model_source": model_source,
                        "num_params": num_params,
                        "num_macs": num_macs,
                        "num_flops": num_flops,
                        "device": device,
                        "precision": precision,
                        "batch_size": batch_size,
                        "seed": model_seed,
                        "runtime_status": runtime_status,
                        "fallback_isolated_runtimes": bool(
                            fallback_isolated
                        ),
                        "error": error_detail,
                    }
                else:
                    record = _build_record(
                        model_name=model_name,
                        family=family,
                        model_source=model_source or "unknown",
                        num_params=num_params,
                        device=device,
                        precision=precision,
                        precision_mode=precision_mode,
                        batch_size=batch_size,
                        model_seed=model_seed,
                        result=result,
                        runtime_status=runtime_status,
                        canonical_runtimes=canonical_runtimes,
                        peak_gpu_mem_bytes=peak_mem,
                        adaptive_enabled=bool(args.adaptive),
                        num_macs=num_macs,
                        num_flops=num_flops,
                        fallback_isolated_runtimes=fallback_isolated,
                    )
                    stored_record = record
                    logging.info(
                        "Finished model=%s runtimes=%s retained=%s",
                        model_name,
                        ",".join(
                            runtime
                            for runtime, status in runtime_status.items()
                            if status == "ok"
                        ),
                        json.dumps(
                            record.get("n_retained", {}), sort_keys=True
                        ),
                    )
            except _StrictModelError:
                raise
            except Exception as exc:
                reason = f"{type(exc).__name__}: {exc}"
                logging.warning(
                    "Model '%s' failed: %s", model_name, reason
                )
                stored_record = {
                    "model": model_name,
                    "family": family,
                    "model_source": model_source,
                    "num_params": num_params,
                    "num_macs": num_macs,
                    "num_flops": num_flops,
                    "device": device,
                    "precision": precision,
                    "batch_size": batch_size,
                    "seed": model_seed,
                    "error": reason,
                }
            finally:
                del model
                _cleanup(device_type)
            if stored_record is not None:
                cell_records.append(stored_record)
                checkpoint_index[key] = stored_record
                _atomic_write_json(
                    checkpoint_path,
                    {
                        "updated_at_utc": datetime.now(
                            timezone.utc
                        ).isoformat(),
                        "records": list(checkpoint_index.values()),
                    },
                )

        metadata["config"]["budget_reached"] = budget_reached
        metadata["config"]["skipped_cells"] = skipped_cells
        cell_metadata = dict(metadata)
        cell_metadata["cell"] = {
            "device": device,
            "precision": precision,
            "precision_mode": precision_mode,
            "batch_size": batch_size,
        }
        cell_payload = {
            "metadata": cell_metadata,
            "results": cell_records,
        }
        cell_name = (
            f"raw_{_safe_device_name(device)}_{precision}"
            f"_bs{batch_size}.json"
        )
        _write_json(output_dir / cell_name, cell_payload)
        combined["results"].extend(cell_records)
        _write_json(combined_path, combined)
        _cleanup(device_type)
        if cell_budget_exhausted:
            break

    metadata["budget_reached"] = budget_reached
    metadata["skipped_cells"] = skipped_cells
    metadata["config"]["budget_reached"] = budget_reached
    metadata["config"]["skipped_cells"] = skipped_cells
    metadata["elapsed_s"] = round(time.monotonic() - started_wall, 3)
    _write_json(combined_path, combined)
    logging.info(
        "Wrote %d records to %s", len(combined["results"]), combined_path
    )
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Parse arguments and run the benchmark matrix."""
    args = _parse_args(argv)
    try:
        return _run(args)
    except _StrictModelError as exc:
        logging.error("%s", exc)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
