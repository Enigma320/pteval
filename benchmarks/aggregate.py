"""Aggregate pteval benchmark results into publication-ready tables.

The script reads ``raw_results.json`` from ``run_matrix.py``. It applies a
Holm-Bonferroni correction to runtime p-values within each
``(model, device, precision, batch_size)`` cell and writes LaTeX booktabs and
Markdown tables:
``table1_runtime_speedup``, ``table2_batch_scaling``,
``table3_compile_overhead``, and ``environment_summary``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_BENCH_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _BENCH_DIR.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path and _SRC_DIR.is_dir():
    sys.path.insert(0, str(_SRC_DIR))

from pteval.utils import holm_bonferroni  # noqa: E402

_RUNTIME_ORDER = [
    "eager",
    "compile",
    "torchscript",
    "onnx",
    "onnx_int8",
    "amp",
    "fp16",
    "bf16",
    "int8",
]
_RUNTIME_LABELS = {
    "eager": "Eager",
    "compile": "torch.compile",
    "torchscript": "TorchScript",
    "onnx": "ONNX Runtime",
    "onnx_int8": "ONNX Runtime INT8",
    "amp": "AMP",
    "fp16": "FP16",
    "bf16": "BF16",
    "int8": "INT8",
}
_ENVIRONMENT_ROWS = [
    ("pteval_version", "pteval version"),
    ("python_version", "Python"),
    ("os", "Operating system"),
    ("cpu_model", "CPU model"),
    ("cpu_count", "CPU count"),
    ("torch_version", "PyTorch"),
    ("torch_num_threads", "PyTorch threads"),
    ("cuda_available", "CUDA available"),
    ("cuda_version", "CUDA runtime"),
    ("cuda_device_count", "CUDA device count"),
    ("cudnn_version", "cuDNN"),
    ("gpu_name", "GPU"),
    ("tf32_matmul", "TF32 matmul"),
    ("tf32_cudnn", "TF32 cuDNN"),
    ("allow_fp16_reduced_precision_reduction", "FP16 reduced-precision reduction"),
    ("cudnn_benchmark", "cuDNN benchmark"),
    ("cudnn_deterministic", "cuDNN deterministic"),
    ("onnxruntime_version", "ONNX Runtime"),
    ("onnxruntime_providers", "ONNX Runtime providers"),
    ("device", "Device"),
    ("amp_enabled", "AMP enabled"),
    ("amp_dtype", "AMP dtype"),
    ("timed_runs", "Timed runs including warmup"),
    ("skip_first_runs", "Warmup runs"),
    ("skip_last_runs", "Skipped tail runs"),
]


def _runtime_sort_key(runtime: str) -> Tuple[int, str]:
    if runtime in _RUNTIME_ORDER:
        return (_RUNTIME_ORDER.index(runtime), runtime)
    return (len(_RUNTIME_ORDER), runtime)


def _runtime_label(runtime: str) -> str:
    return _RUNTIME_LABELS.get(runtime, runtime)


def _latex_escape(value: Any) -> str:
    text = "" if value is None else str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(char, char) for char in text)


def _markdown_escape(value: Any) -> str:
    text = "" if value is None else str(value)
    return text.replace("|", r"\|")


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _fmt(value: Any, digits: int = 3) -> str:
    if not _is_number(value):
        return "n/a"
    return f"{float(value):.{digits}f}"


def _fmt_p(value: Any) -> str:
    if not _is_number(value):
        return "n/a"
    number = float(value)
    if number == 0.0:
        return "0"
    if number < 0.001:
        return f"{number:.2e}"
    return f"{number:.3g}"


def _fmt_int(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, int):
        return "n/a"
    return str(value)


def _format_cell_for_tex(value: Any) -> str:
    text = str(value)
    if text in ("n/a", "ref", "*", "n.s."):
        return text
    return _latex_escape(text)


def _row_to_tex(values: Sequence[Any]) -> str:
    return " & ".join(_format_cell_for_tex(value) for value in values) + r" \\"


def _row_to_md(values: Sequence[Any]) -> str:
    return "| " + " | ".join(_markdown_escape(value) for value in values) + " |"


def _write_latex_table(
    path: Path,
    caption: str,
    label: str,
    colspec: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
) -> None:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        rf"\caption{{{_latex_escape(caption)}}}",
        rf"\label{{{label}}}",
        rf"\begin{{tabular}}{{{colspec}}}",
        r"\toprule",
        _row_to_tex(headers),
        r"\midrule",
    ]
    lines.extend(_row_to_tex(row) for row in rows)
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_markdown_table(
    path: Path,
    title: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
) -> None:
    lines = [
        f"# {title}",
        "",
        _row_to_md(headers),
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend(_row_to_md(row) for row in rows)
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_table_pair(
    output_dir: Path,
    stem: str,
    title: str,
    caption: str,
    label: str,
    colspec: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
) -> None:
    _write_latex_table(
        output_dir / f"{stem}.tex", caption, label, colspec, headers, rows
    )
    _write_markdown_table(output_dir / f"{stem}.md", title, headers, rows)


def _record_runtimes(record: Dict[str, Any]) -> List[str]:
    status = record.get("runtime_status")
    if isinstance(status, dict) and status:
        runtimes = [
            runtime for runtime, value in status.items() if value == "ok"
        ]
    else:
        runtimes = list(record.get("latency", {}).keys())
    return sorted(runtimes, key=_runtime_sort_key)


def _adjusted_p_for_record(
    record: Dict[str, Any], key: str = "p_value"
) -> Dict[str, float]:
    p_values = record.get(key, {})
    if not isinstance(p_values, dict):
        return {}
    raw: Dict[str, float] = {}
    for runtime, value in p_values.items():
        if runtime == "eager" or not _is_number(value):
            continue
        raw[runtime] = float(value)
    adjusted = holm_bonferroni(raw)
    return adjusted if isinstance(adjusted, dict) else {}


def _select_group(
    records: Sequence[Dict[str, Any]],
    device_arg: Optional[str],
    precision_arg: Optional[str],
) -> Tuple[str, str, List[Dict[str, Any]]]:
    valid = [record for record in records if not record.get("error")]
    if not valid:
        raise ValueError("No valid benchmark records found.")
    devices: List[str] = []
    for record in valid:
        device = str(record.get("device"))
        if device not in devices:
            devices.append(device)
    if device_arg is not None:
        if device_arg in devices:
            device = device_arg
        else:
            matches = [
                item
                for item in devices
                if item.startswith(device_arg) or device_arg.startswith(item)
            ]
            if not matches:
                raise ValueError(
                    f"Device '{device_arg}' not found in results: {devices}."
                )
            device = matches[0]
    elif any(item.startswith("cuda") for item in devices):
        device = next(item for item in devices if item.startswith("cuda"))
    else:
        device = devices[0]

    device_records = [
        record for record in valid if str(record.get("device")) == device
    ]
    precisions: List[str] = []
    for record in device_records:
        precision = str(record.get("precision"))
        if precision not in precisions:
            precisions.append(precision)
    if precision_arg is not None:
        if precision_arg not in precisions:
            raise ValueError(
                f"Precision '{precision_arg}' not found for device '{device}': "
                f"{precisions}."
            )
        precision = precision_arg
    elif "fp32" in precisions:
        precision = "fp32"
    else:
        precision = precisions[0]
    selected = [
        record
        for record in device_records
        if str(record.get("precision")) == precision
    ]
    return device, precision, selected


def _model_order(records: Sequence[Dict[str, Any]]) -> List[str]:
    order: List[str] = []
    for record in records:
        model = str(record.get("model"))
        if model not in order:
            order.append(model)
    return order


def _batch_sizes(records: Sequence[Dict[str, Any]]) -> List[int]:
    values = sorted(
        {
            int(record["batch_size"])
            for record in records
            if isinstance(record.get("batch_size"), int)
        }
    )
    return values


def _cell_maps(
    records: Sequence[Dict[str, Any]]
) -> Dict[Tuple[str, int], Dict[str, Any]]:
    index: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for record in records:
        index[(str(record.get("model")), int(record.get("batch_size")))] = record
    return index


def _table1_rows(
    records: Sequence[Dict[str, Any]], batches: Sequence[int]
) -> List[List[Any]]:
    index = _cell_maps(records)
    rows: List[List[Any]] = []
    for model in _model_order(records):
        for batch_size in batches:
            record = index.get((model, batch_size))
            if record is None:
                continue
            mann_whitney = record.get("p_value_mann_whitney")
            has_mann_whitney = isinstance(mann_whitney, dict) and any(
                runtime != "eager" and _is_number(value)
                for runtime, value in mann_whitney.items()
            )
            adjusted = _adjusted_p_for_record(
                record,
                "p_value_mann_whitney" if has_mann_whitney else "p_value",
            )
            for runtime in _record_runtimes(record):
                latency = record.get("latency", {}).get(runtime, {})
                speedup = record.get("speedup", {}).get(runtime)
                if runtime == "eager":
                    p_text = "ref"
                    sig_text = "ref"
                else:
                    adjusted_p = adjusted.get(runtime)
                    p_text = _fmt_p(adjusted_p)
                    if adjusted_p is None:
                        sig_text = "n/a"
                    elif adjusted_p < 0.05:
                        sig_text = "*"
                    else:
                        sig_text = "n.s."
                rows.append(
                    [
                        model,
                        batch_size,
                        _runtime_label(runtime),
                        _fmt(speedup, 2) if runtime != "eager" else "1.00",
                        _fmt(latency.get("p95_ms"), 3),
                        _fmt(latency.get("p99_ms"), 3),
                        p_text,
                        sig_text,
                    ]
                )
    return rows


def _table2_rows(
    records: Sequence[Dict[str, Any]]
) -> List[List[Any]]:
    rows: List[List[Any]] = []
    batches = _batch_sizes(records)
    ordered_models = []
    for record in records:
        model = str(record.get("model"))
        family = str(record.get("family", ""))
        key = (family, model)
        if key not in ordered_models:
            ordered_models.append(key)
    ordered_models.sort()
    index = _cell_maps(records)
    for family, model in ordered_models:
        for batch_size in batches:
            record = index.get((model, batch_size))
            if record is None:
                continue
            throughput_map = record.get("throughput", {})
            eager_throughput = throughput_map.get("eager")
            throughput = (
                float(eager_throughput)
                if _is_number(eager_throughput)
                else None
            )
            peak = record.get("peak_gpu_mem_bytes")
            peak_bytes = int(peak) if isinstance(peak, int) and peak > 0 else None
            peak_mib = _fmt(
                peak_bytes / (1024.0**2) if peak_bytes is not None else None,
                1,
            )
            if throughput is not None and peak_bytes is not None:
                per_gb = throughput / (peak_bytes / 1e9)
                efficiency = _fmt(per_gb, 1)
            else:
                efficiency = "n/a"
            rows.append(
                [
                    model,
                    family,
                    batch_size,
                    _fmt(throughput, 1),
                    peak_mib,
                    efficiency,
                ]
            )
    return rows


def _table3_rows(
    records: Sequence[Dict[str, Any]], batches: Sequence[int]
) -> List[List[Any]]:
    index = _cell_maps(records)
    rows: List[List[Any]] = []
    for model in _model_order(records):
        for batch_size in batches:
            record = index.get((model, batch_size))
            if record is None:
                continue
            available = _record_runtimes(record)
            for runtime in ("compile", "torchscript", "onnx", "onnx_int8"):
                if runtime not in available:
                    continue
                overhead = record.get("compile_overhead_ms", {}).get(runtime)
                breakeven = record.get("breakeven_runs", {}).get(runtime)
                rows.append(
                    [
                        model,
                        batch_size,
                        _runtime_label(runtime),
                        _fmt(overhead, 3),
                        _fmt_int(breakeven),
                    ]
                )
    return rows


def _write_environment_table(
    output_dir: Path,
    metadata: Dict[str, Any],
    device: str,
    precision: str,
    precision_mode: Optional[str] = None,
) -> None:
    environment = None
    environments = metadata.get("environments")
    if isinstance(environments, dict):
        environment = environments.get(device)
    if not isinstance(environment, dict) or not environment:
        environment = metadata.get("environment")
    if not isinstance(environment, dict):
        environment = {}
    rows: List[List[Any]] = [
        ["Benchmark device", device],
        ["Benchmark precision", precision],
        ["Benchmark precision mode", precision_mode or "n/a"],
    ]
    for key, label in _ENVIRONMENT_ROWS:
        value = environment.get(key)
        if isinstance(value, list):
            text = ", ".join(str(item) for item in value)
        elif value is None:
            text = "n/a"
        elif isinstance(value, bool):
            text = "yes" if value else "no"
        else:
            text = str(value)
        rows.append([label, text])
    _write_latex_table(
        output_dir / "environment_summary.tex",
        "Hardware and software environment metadata captured by "
        "pteval.get_environment_info.",
        "tab:environment",
        "ll",
        ["Field", "Value"],
        rows,
    )
    _write_markdown_table(
        output_dir / "environment_summary.md",
        "Environment",
        ["Field", "Value"],
        rows,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Aggregate pteval raw benchmark results into tables."
    )
    parser.add_argument(
        "--input",
        default="benchmarks/results/raw_results.json",
        help="Path to raw_results.json. Defaults to benchmarks/results/raw_results.json.",
    )
    parser.add_argument(
        "--output-dir",
        default="benchmarks/results/tables",
        help="Directory for LaTeX and Markdown tables.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Device to aggregate (default: cuda if present, otherwise first).",
    )
    parser.add_argument(
        "--precision",
        default=None,
        help="Precision to aggregate (default: fp32 if present, otherwise first).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Read raw results and write publication tables."""
    args = _build_parser().parse_args(argv)
    input_path = Path(args.input)
    if not input_path.is_file():
        raise SystemExit(f"Input file not found: {input_path}")
    with input_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    metadata = payload.get("metadata", {})
    records = payload.get("results", [])
    if not isinstance(records, list) or not records:
        raise SystemExit(f"No benchmark records found in {input_path}.")
    device, precision, selected = _select_group(
        records, args.device, args.precision
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    batches = _batch_sizes(selected)
    if not batches:
        raise SystemExit(f"No batch sizes found for {device}/{precision}.")
    selected_batches = [batches[0]]
    if batches[-1] != batches[0]:
        selected_batches.append(batches[-1])

    table1_headers = [
        "Model",
        "Batch",
        "Runtime",
        "Speedup",
        "p95 (ms)",
        "p99 (ms)",
        "p_adj",
        "Sig.",
    ]
    table1_rows = _table1_rows(selected, selected_batches)
    _write_table_pair(
        output_dir,
        "table1_runtime_speedup",
        "Table 1: Cross-runtime speedup and tail latency",
        "Cross-runtime speedup, p95 and p99 latency, and Holm-Bonferroni "
        f"adjusted significance versus eager ({device}, {precision}). "
        "Speedup uses p50. Significance uses the Mann-Whitney U test when "
        "available, with the Welch t-test as fallback. Smallest and largest "
        "batch sizes are shown. 'ref' marks the eager baseline; '*' marks "
        "adjusted p < 0.05; 'n.s.' marks not significant.",
        "tab:runtime_speedup",
        "lllrrrrl",
        table1_headers,
        table1_rows,
    )

    table2_headers = [
        "Model",
        "Family",
        "Batch",
        "Throughput (samples/s)",
        "Peak VRAM (MiB)",
        "Throughput/GB (SI)",
    ]
    table2_rows = _table2_rows(selected)
    _write_table_pair(
        output_dir,
        "table2_batch_scaling",
        "Table 2: Batch-scaling throughput and peak VRAM efficiency",
        "Batch-scaling throughput and peak VRAM efficiency by model family "
        f"({device}, {precision}). Throughput is the eager runtime baseline. "
        "Peak VRAM uses IEC MiB; throughput per GB uses decimal GB (SI, 1e9 bytes).",
        "tab:batch_scaling",
        "lllrrr",
        table2_headers,
        table2_rows,
    )

    table3_headers = [
        "Model",
        "Batch",
        "Runtime",
        "Compile overhead (ms)",
        "Break-even runs",
    ]
    table3_rows = _table3_rows(selected, selected_batches)
    _write_table_pair(
        output_dir,
        "table3_compile_overhead",
        "Table 3: Compile overhead and break-even runs",
        "Compile overhead and break-even run counts for torch.compile, "
        "TorchScript, ONNX Runtime, and ONNX Runtime INT8 "
        f"({device}, {precision}). Smallest and largest batch "
        "sizes are shown. n/a means compare_runtimes does not measure setup "
        "overhead for that runtime.",
        "tab:compile_overhead",
        "lllrl",
        table3_headers,
        table3_rows,
    )

    precision_modes = {
        record.get("precision_mode")
        for record in selected
        if isinstance(record.get("precision_mode"), str)
    }
    precision_mode: Optional[str] = None
    if len(precision_modes) == 1:
        precision_mode = next(iter(precision_modes))
    else:
        config_modes = metadata.get("config", {}).get("precision_modes", {})
        device_modes = config_modes.get(device, {}) if isinstance(config_modes, dict) else {}
        value = device_modes.get(precision) if isinstance(device_modes, dict) else None
        precision_mode = value if isinstance(value, str) else None
    _write_environment_table(
        output_dir, metadata, device, precision, precision_mode
    )
    print(
        f"Wrote tables for device={device} precision={precision} "
        f"to {output_dir}"
    )
    print(f"  table1_runtime_speedup: {len(table1_rows)} rows")
    print(f"  table2_batch_scaling: {len(table2_rows)} rows")
    print(f"  table3_compile_overhead: {len(table3_rows)} rows")
    print("  environment_summary: tex/md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
