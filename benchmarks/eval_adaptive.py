"""Evaluate adaptive statistical benchmarking against fixed-run schedules.

The script measures a high-budget ground-truth latency for each model and
batch size. It then compares fixed ``(warmup, runs)`` schedules with adaptive
benchmarking across tolerances on relative error, 95% CI coverage, wall-clock
time, and run count. It writes ``adaptive_eval_results.json`` plus Markdown
and LaTeX booktabs tables.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import tempfile
import time
import zlib
from datetime import datetime, timezone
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

from pteval import get_environment_info, get_inference_time  # noqa: E402
from pteval.utils import bootstrap_ci  # noqa: E402


class _StrictModelError(RuntimeError):
    """Raised when strict mode refuses to run a fallback model."""


def _parse_csv(value: str, label: str) -> List[str]:
    items = [item.strip() for item in value.split(",") if item.strip()]
    if not items:
        raise ValueError(f"{label} must not be empty.")
    return items


def _parse_int_list(value: str, label: str, minimum: int = 1) -> List[int]:
    parsed: List[int] = []
    for item in _parse_csv(value, label):
        try:
            number = int(item)
        except ValueError as exc:
            raise ValueError(f"{label} must contain integers, got '{item}'.") from exc
        if number < minimum:
            raise ValueError(
                f"{label} values must be >= {minimum}, got {number}."
            )
        if number not in parsed:
            parsed.append(number)
    return parsed


def _parse_float_list(value: str, label: str) -> List[float]:
    parsed: List[float] = []
    for item in _parse_csv(value, label):
        try:
            number = float(item)
        except ValueError as exc:
            raise ValueError(f"{label} must contain numbers, got '{item}'.") from exc
        if not math.isfinite(number) or number <= 0.0:
            raise ValueError(f"{label} values must be > 0, got {item}.")
        if number not in parsed:
            parsed.append(number)
    return parsed


def _seed_for(base_seed: int, *parts: Any) -> int:
    key = "|".join(str(part) for part in parts).encode("utf-8")
    return int((int(base_seed) + zlib.crc32(key)) % (2**31 - 1))


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _cleanup(device: str) -> None:
    gc.collect()
    if torch.device(device).type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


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


def _json_safe(value: Any) -> Any:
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


def _format_num(value: Any, digits: int = 4) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "n/a"
    if not math.isfinite(float(value)):
        return "n/a"
    return f"{float(value):.{digits}f}"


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


def _select_models(
    smoke: bool, requested: Optional[Sequence[str]]
) -> List[Tuple[str, Tuple[Any, Any, str, bool]]]:
    registry = get_model_registry(smoke=smoke)
    if requested is None:
        return list(registry.items())
    unknown = [name for name in requested if name not in registry]
    if unknown:
        available = ", ".join(registry)
        raise ValueError(
            f"Unknown model(s): {', '.join(unknown)}. Available: {available}."
        )
    return [(name, registry[name]) for name in requested]


def _build_model_and_inputs(
    model_name: str,
    spec: Tuple[Any, Any, str, bool],
    batch_size: int,
    seed: int,
) -> Tuple[nn.Module, Any, str, str]:
    model_fn, shape_fn, family, _dtype_supported = spec
    _seed_everything(_seed_for(seed, "model", model_name))
    model, source = model_fn()
    model.eval()
    shape = tuple(int(dim) for dim in shape_fn(batch_size))
    generator = torch.Generator().manual_seed(
        _seed_for(seed, model_name, batch_size, "input")
    )
    if family == "sequence_transformer":
        inputs = torch.randint(
            0, VOCAB_SIZE, shape, generator=generator, dtype=torch.long
        )
    else:
        inputs = torch.randn(shape, generator=generator)
    return model, inputs, family, source


def _extract_stats(result: Dict[str, Any], model_name: str) -> Tuple[Optional[float], Optional[float]]:
    item = result.get(model_name)
    if not isinstance(item, dict):
        return None, None
    median = item.get("p50")
    mean = item.get("mean")
    median_val = (
        float(median)
        if isinstance(median, (int, float)) and not isinstance(median, bool)
        else None
    )
    mean_val = (
        float(mean)
        if isinstance(mean, (int, float)) and not isinstance(mean, bool)
        else None
    )
    return median_val, mean_val


def _measure_ground_truth(
    model: nn.Module,
    inputs: torch.Tensor,
    device: str,
    runs: int,
    warmup: int,
) -> Dict[str, Any]:
    started = time.perf_counter()
    result = get_inference_time(
        model,
        inputs,
        device=device,
        frequency=warmup + runs,
        skip_first=warmup,
        skip_last=0,
        include_percentiles=True,
        fancy_print=False,
    )
    wall_time = time.perf_counter() - started
    median_ms, mean_ms = _extract_stats(result, "model_1")
    return {
        "median_ms": median_ms,
        "mean_ms": mean_ms,
        "timed_runs": runs,
        "warmup_runs": warmup,
        "wall_time_s": wall_time,
    }


def _coverage(
    low: Optional[float], high: Optional[float], truth: Optional[float]
) -> Optional[bool]:
    if low is None or high is None or truth is None:
        return None
    return bool(low <= truth <= high)


def _relative_error(
    estimate: Optional[float], truth: Optional[float]
) -> Optional[float]:
    if estimate is None or truth is None or truth == 0.0:
        return None
    return abs(estimate - truth) / abs(truth)


def _run_fixed_trial(
    model: nn.Module,
    inputs: torch.Tensor,
    device: str,
    warmup: int,
    runs: int,
    trial_seed: int,
) -> Dict[str, Any]:
    runs_out: Dict[str, List[float]] = {}
    started = time.perf_counter()
    result = get_inference_time(
        model,
        inputs,
        device=device,
        frequency=warmup + runs,
        skip_first=warmup,
        skip_last=0,
        include_percentiles=True,
        latency_runs_out=runs_out,
        fancy_print=False,
    )
    wall_time = time.perf_counter() - started
    median_ms, _ = _extract_stats(result, "model_1")
    samples = runs_out.get("model_1", [])
    if len(samples) >= 2:
        ci = bootstrap_ci(
            samples,
            stat="median",
            confidence=0.95,
            n_resamples=1000,
            seed=trial_seed,
        )
        ci_low = float(ci["low"])
        ci_high = float(ci["high"])
    else:
        ci_low = None
        ci_high = None
    return {
        "method": "fixed",
        "fixed_runs": runs,
        "tol": None,
        "total_runs": warmup + runs,
        "wall_time_s": wall_time,
        "estimate_ms": median_ms,
        "ci_low_ms": ci_low,
        "ci_high_ms": ci_high,
        "converged": None,
        "stopped_reason": None,
    }


def _run_adaptive_trial(
    model: nn.Module,
    inputs: torch.Tensor,
    device: str,
    tol: float,
    trial_seed: int,
    smoke: bool,
) -> Dict[str, Any]:
    meta: Dict[str, Dict[str, Any]] = {}
    adaptive_kwargs: Dict[str, Any] = {
        "adaptive": True,
        "tol": tol,
        "include_percentiles": True,
        "adaptive_meta_out": meta,
        "bootstrap_seed": trial_seed,
        "fancy_print": False,
    }
    if smoke:
        adaptive_kwargs.update(
            {
                "min_warmup": 3,
                "max_warmup": 20,
                "warmup_window": 5,
                "min_runs": 10,
                "max_runs": 60,
                "check_every": 5,
                "bootstrap_resamples": 300,
            }
        )
    started = time.perf_counter()
    get_inference_time(model, inputs, device=device, **adaptive_kwargs)
    wall_time = time.perf_counter() - started
    info = meta.get("model_1", {})
    return {
        "method": "adaptive",
        "fixed_runs": None,
        "tol": tol,
        "total_runs": info.get("total_runs"),
        "wall_time_s": wall_time,
        "estimate_ms": info.get("estimate_ms"),
        "ci_low_ms": info.get("ci_low_ms"),
        "ci_high_ms": info.get("ci_high_ms"),
        "converged": info.get("converged"),
        "stopped_reason": info.get("stopped_reason"),
        "warmup_runs": info.get("warmup_runs"),
        "steady_runs": info.get("steady_runs"),
        "relative_half_width": info.get("relative_half_width"),
    }


def _mean(values: Sequence[Any]) -> Optional[float]:
    numbers = [
        float(value)
        for value in values
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    ]
    if not numbers:
        return None
    return sum(numbers) / len(numbers)


def _median(values: Sequence[Any]) -> Optional[float]:
    numbers = sorted(
        float(value)
        for value in values
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    )
    if not numbers:
        return None
    middle = len(numbers) // 2
    if len(numbers) % 2 == 1:
        return numbers[middle]
    return (numbers[middle - 1] + numbers[middle]) / 2.0


def _std(values: Sequence[Any]) -> Optional[float]:
    numbers = [
        float(value)
        for value in values
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    ]
    if not numbers:
        return None
    if len(numbers) < 2:
        return 0.0
    mean = sum(numbers) / len(numbers)
    variance = sum((value - mean) ** 2 for value in numbers) / (
        len(numbers) - 1
    )
    return variance ** 0.5


def _reference_fixed_runs(fixed_runs: Sequence[int]) -> List[int]:
    preferred = [number for number in (100, 200) if number in fixed_runs]
    if preferred:
        return preferred
    ordered = sorted(fixed_runs)
    return ordered[-2:]


def _attach_savings(cell_trials: List[Dict[str, Any]], fixed_runs: Sequence[int]) -> None:
    fixed_lookup: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for record in cell_trials:
        if record["method"] == "fixed":
            fixed_lookup[(int(record["fixed_runs"]), int(record["trial"]))] = record
    for record in cell_trials:
        time_saved: Dict[str, Optional[float]] = {}
        run_reduction: Dict[str, Optional[float]] = {}
        paired_speedup: Dict[str, Optional[float]] = {}
        for runs in fixed_runs:
            reference = fixed_lookup.get((int(runs), int(record["trial"])))
            if reference is None:
                time_saved[str(runs)] = None
                run_reduction[str(runs)] = None
                paired_speedup[str(runs)] = None
                continue
            ref_wall = reference.get("wall_time_s")
            rec_wall = record.get("wall_time_s")
            if (
                isinstance(ref_wall, (int, float))
                and ref_wall > 0
                and isinstance(rec_wall, (int, float))
            ):
                time_saved[str(runs)] = (
                    (float(ref_wall) - float(rec_wall)) / float(ref_wall) * 100.0
                )
                if float(rec_wall) > 0:
                    paired_speedup[str(runs)] = (
                        float(ref_wall) / float(rec_wall)
                    )
                else:
                    paired_speedup[str(runs)] = None
            else:
                time_saved[str(runs)] = None
                paired_speedup[str(runs)] = None
            ref_runs = reference.get("total_runs")
            rec_runs = record.get("total_runs")
            if (
                isinstance(ref_runs, (int, float))
                and ref_runs > 0
                and isinstance(rec_runs, (int, float))
            ):
                run_reduction[str(runs)] = (
                    (float(ref_runs) - float(rec_runs)) / float(ref_runs) * 100.0
                )
            else:
                run_reduction[str(runs)] = None
        record["time_saved_pct"] = time_saved
        record["run_reduction_pct"] = run_reduction
        record["wall_clock_speedup"] = paired_speedup


def _summarize(
    model_name: str, batch_size: int, records: List[Dict[str, Any]], fixed_runs: Sequence[int]
) -> Dict[str, Any]:
    first = records[0]
    time_saved = {
        str(runs): _mean([record["time_saved_pct"].get(str(runs)) for record in records])
        for runs in fixed_runs
    }
    run_reduction = {
        str(runs): _mean(
            [record["run_reduction_pct"].get(str(runs)) for record in records]
        )
        for runs in fixed_runs
    }
    speedup_mean_by_runs = {
        str(runs): _mean(
            [
                (record.get("wall_clock_speedup") or {}).get(str(runs))
                for record in records
            ]
        )
        for runs in fixed_runs
    }
    speedup_median_by_runs = {
        str(runs): _median(
            [
                (record.get("wall_clock_speedup") or {}).get(str(runs))
                for record in records
            ]
        )
        for runs in fixed_runs
    }
    return {
        "model": model_name,
        "batch_size": batch_size,
        "method": first["method"],
        "fixed_runs": first.get("fixed_runs"),
        "tol": first.get("tol"),
        "trials": len(records),
        "total_runs_mean": _mean([record.get("total_runs") for record in records]),
        "warmup_runs_mean": _mean(
            [record.get("warmup_runs") for record in records]
        ),
        "steady_runs_mean": _mean(
            [record.get("steady_runs") for record in records]
        ),
        "wall_time_s_mean": _mean([record.get("wall_time_s") for record in records]),
        "wall_time_s_std": _std([record.get("wall_time_s") for record in records]),
        "relative_error_mean": _mean(
            [record.get("relative_error") for record in records]
        ),
        "relative_error_median": _median(
            [record.get("relative_error") for record in records]
        ),
        "coverage_rate": _mean(
            [
                1.0 if value else 0.0
                for value in (record.get("ci_covers_gt") for record in records)
                if value is not None
            ]
        ),
        "time_saved_pct": time_saved,
        "run_reduction_pct": run_reduction,
        "wall_clock_speedup_mean": speedup_mean_by_runs,
        "wall_clock_speedup_median": speedup_median_by_runs,
        "converged_rate": _mean(
            [
                1.0 if record.get("converged") is True else 0.0
                for record in records
            ]
        )
        if first["method"] == "adaptive"
        else None,
    }


def _method_label(row: Dict[str, Any]) -> str:
    if row["method"] == "fixed":
        return f"Fixed N={row['fixed_runs']}"
    return f"Adaptive tol={float(row['tol']):g}"


def _build_table_rows(
    summary: Sequence[Dict[str, Any]], reference_runs: Sequence[int]
) -> Tuple[List[str], List[List[Any]]]:
    headers = [
        "Model",
        "Batch",
        "Method",
        "Runs",
        "Time (s)",
        "Rel. err",
        "Coverage",
    ]
    for runs in reference_runs:
        headers.append(f"Time saved vs {runs} (%)")
        headers.append(f"Runs saved vs {runs} (%)")
    rows: List[List[Any]] = []
    for row in summary:
        values: List[Any] = [
            row["model"],
            row["batch_size"],
            _method_label(row),
            _format_num(row.get("total_runs_mean"), 1),
            _format_num(row.get("wall_time_s_mean"), 4),
            _format_num(row.get("relative_error_mean"), 4),
            _format_num(row.get("coverage_rate"), 2),
        ]
        for runs in reference_runs:
            values.append(
                _format_num(row.get("time_saved_pct", {}).get(str(runs)), 1)
            )
            values.append(
                _format_num(row.get("run_reduction_pct", {}).get(str(runs)), 1)
            )
        rows.append(values)
    return headers, rows


def _write_markdown_table(
    path: Path, headers: Sequence[str], rows: Sequence[Sequence[Any]]
) -> None:
    def escape(value: Any) -> str:
        return str(value).replace("|", r"\|")

    lines = [
        "# Adaptive statistical benchmarking vs fixed-run schedules",
        "",
        "| " + " | ".join(escape(header) for header in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(escape(cell) for cell in row) + " |")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_latex_table(
    path: Path, headers: Sequence[str], rows: Sequence[Sequence[Any]]
) -> None:
    colspec = "lll" + "r" * (len(headers) - 3)
    wide = len(headers) > 8
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Adaptive statistical benchmarking versus fixed-run schedules.}",
        r"\label{tab:adaptive_vs_fixed}",
    ]
    if wide:
        lines.extend(
            [
                r"% Requires \usepackage{graphicx}",
                r"\resizebox{\textwidth}{!}{",
            ]
        )
    lines.extend(
        [
            rf"\begin{{tabular}}{{{colspec}}}",
            r"\toprule",
            " & ".join(_latex_escape(header) for header in headers) + r" \\",
            r"\midrule",
        ]
    )
    for row in rows:
        lines.append(
            " & ".join(_latex_escape(cell) for cell in row) + r" \\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    if wide:
        lines.append("}")
    lines.extend([r"\end{table}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate adaptive statistical benchmarking against fixed-run "
            "schedules."
        )
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Device for timing. Defaults to cpu.",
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
        "--batch-sizes",
        default="1,16",
        help="Comma-separated positive batch sizes. Defaults to 1,16.",
    )
    parser.add_argument(
        "--tols",
        default="0.005,0.01,0.02",
        help="Comma-separated adaptive relative tolerances. Defaults to 0.005,0.01,0.02.",
    )
    parser.add_argument(
        "--fixed-runs",
        default="10,25,50,100,200",
        help="Comma-separated fixed steady-run counts. Defaults to 10,25,50,100,200.",
    )
    parser.add_argument(
        "--fixed-warmup",
        type=int,
        default=20,
        help="Fixed-schedule warmup runs. Defaults to 20.",
    )
    parser.add_argument(
        "--ground-truth-runs",
        type=int,
        default=1000,
        help="Timed runs for the ground-truth reference. Defaults to 1000.",
    )
    parser.add_argument(
        "--ground-truth-warmup",
        type=int,
        default=50,
        help="Warmup runs for the ground-truth reference. Defaults to 50.",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=5,
        help="Repeated trials per model, batch size, and method. Defaults to 5.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base random seed. Defaults to 42.",
    )
    parser.add_argument(
        "--output-dir",
        default="benchmarks/results_adaptive",
        help="Directory for JSON and table outputs. Defaults to benchmarks/results_adaptive.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Load completed trials and ground-truth rows from "
            "adaptive_checkpoint.json and skip them."
        ),
    )
    parser.add_argument(
        "--time-budget-s",
        dest="time_budget_s",
        type=float,
        default=None,
        help=(
            "Soft wall-clock budget in seconds. Stop cleanly before the next "
            "trial or cell when the remaining budget is below a safe margin."
        ),
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help=(
            "Run a fast smoke experiment with 2 tiny CPU models, batch size 1, "
            "80 ground-truth runs, fixed schedules 10 and 25, tolerances "
            "0.02 and 0.05, and 2 trials."
        ),
    )
    return parser


def _parse_args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        args.batch_sizes = _parse_int_list(args.batch_sizes, "--batch-sizes")
        args.tols = _parse_float_list(args.tols, "--tols")
        args.fixed_runs = _parse_int_list(args.fixed_runs, "--fixed-runs", minimum=2)
        args.models = (
            _parse_csv(args.models, "--models")
            if args.models is not None
            else None
        )
    except ValueError as exc:
        parser.error(str(exc))
    if args.fixed_warmup < 0:
        parser.error("--fixed-warmup must be >= 0.")
    if args.ground_truth_runs < 2:
        parser.error("--ground-truth-runs must be >= 2.")
    if args.ground_truth_warmup < 0:
        parser.error("--ground-truth-warmup must be >= 0.")
    if args.trials < 1:
        parser.error("--trials must be >= 1.")
    if args.time_budget_s is not None:
        if not math.isfinite(args.time_budget_s) or args.time_budget_s < 0:
            parser.error("--time-budget-s must be a finite number >= 0.")
    if args.smoke:
        args.device = "cpu"
        args.batch_sizes = [1]
        args.ground_truth_runs = 80
        args.ground_truth_warmup = 5
        args.fixed_warmup = 3
        args.fixed_runs = [10, 25]
        args.tols = [0.02, 0.05]
        args.trials = 2
    args.device = str(args.device).lower()
    if not _device_available(args.device):
        parser.error(f"Device '{args.device}' is not available.")
    return args


def _run(args: argparse.Namespace) -> int:
    _seed_everything(args.seed)
    strict_models = (
        not bool(args.smoke)
        if args.strict_models is None
        else bool(args.strict_models)
    )
    try:
        selected_models = _select_models(bool(args.smoke), args.models)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    output_dir = Path(getattr(args, "output_dir", "benchmarks/results_adaptive"))
    checkpoint_path = output_dir / "adaptive_checkpoint.json"
    resume = bool(getattr(args, "resume", False))
    if not resume and checkpoint_path.is_file():
        try:
            checkpoint_path.unlink()
        except OSError:
            pass
    ground_truth: List[Dict[str, Any]] = []
    trials: List[Dict[str, Any]] = []
    summary: List[Dict[str, Any]] = []
    if resume and checkpoint_path.is_file():
        try:
            with checkpoint_path.open("r", encoding="utf-8") as handle:
                checkpoint = json.load(handle)
        except (OSError, ValueError) as exc:
            print(
                f"Warning: ignoring unreadable checkpoint "
                f"{checkpoint_path}: {exc}",
                file=sys.stderr,
            )
            checkpoint = {}
        if isinstance(checkpoint, dict):
            loaded_gt = checkpoint.get("ground_truth")
            if isinstance(loaded_gt, list):
                ground_truth = [
                    item for item in loaded_gt if isinstance(item, dict)
                ]
            loaded_trials = checkpoint.get("trials")
            if isinstance(loaded_trials, list):
                trials = [
                    item for item in loaded_trials if isinstance(item, dict)
                ]
    gt_map: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for record in ground_truth:
        try:
            gt_map[
                (str(record.get("model")), int(record.get("batch_size")))
            ] = record
        except (TypeError, ValueError):
            continue
    trial_map: Dict[Tuple[str, int, int], List[Dict[str, Any]]] = {}
    for record in trials:
        try:
            trial_key = (
                str(record.get("model")),
                int(record.get("batch_size")),
                int(record.get("trial")),
            )
        except (TypeError, ValueError):
            continue
        trial_map.setdefault(trial_key, []).append(record)

    def save_checkpoint() -> None:
        _atomic_write_json(
            checkpoint_path,
            {
                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                "device": args.device,
                "ground_truth": ground_truth,
                "trials": trials,
            },
        )

    time_budget_s = getattr(args, "time_budget_s", None)
    started_wall = time.monotonic()
    budget_deadline: Optional[float] = None
    budget_margin_s = 0.0
    if time_budget_s is not None:
        budget_s = max(0.0, float(time_budget_s))
        budget_deadline = started_wall + budget_s
        budget_margin_s = min(5.0, max(0.0, 0.05 * budget_s))
    budget_reached = False
    skipped_cells: List[Dict[str, Any]] = []
    skipped_trials: List[Dict[str, Any]] = []
    cells: List[Tuple[str, Tuple[Any, Any, str, bool], int]] = [
        (model_name, spec, batch_size)
        for model_name, spec in selected_models
        for batch_size in args.batch_sizes
    ]

    for cell_index, (model_name, spec, batch_size) in enumerate(cells):
        if budget_deadline is not None:
            remaining = budget_deadline - time.monotonic()
            if remaining <= budget_margin_s:
                budget_reached = True
                for skip_name, _skip_spec, skip_batch in cells[cell_index:]:
                    skipped_cells.append(
                        {
                            "model": skip_name,
                            "batch_size": skip_batch,
                            "reason": "time_budget",
                        }
                    )
                break
        model = None
        inputs = None
        try:
            model, inputs, family, model_source = _build_model_and_inputs(
                model_name, spec, batch_size, args.seed
            )
            if strict_models and model_source == "fallback":
                raise _StrictModelError(
                    f"Strict model mode refused fallback architecture for "
                    f"'{model_name}'. Install a torchvision or timm version "
                    "that provides this model, or pass --no-strict-models to "
                    "allow a fallback run. Fallback models are recorded with "
                    "model_source='fallback'."
                )
            cell_key = (model_name, int(batch_size))
            gt_record = gt_map.get(cell_key) if resume else None
            if gt_record is None:
                gt = _measure_ground_truth(
                    model,
                    inputs,
                    args.device,
                    args.ground_truth_runs,
                    args.ground_truth_warmup,
                )
                gt_record = {
                    "model": model_name,
                    "family": family,
                    "model_source": model_source,
                    "batch_size": batch_size,
                    "gt_pre_ms": gt.get("median_ms"),
                    "gt_post_ms": None,
                    "gt_drift_pct": None,
                    **gt,
                }
                ground_truth.append(gt_record)
                gt_map[cell_key] = gt_record
                save_checkpoint()
            gt_median = gt_record.get("median_ms")

            for trial in range(args.trials):
                trial_key = (model_name, int(batch_size), int(trial))
                if resume and trial_key in trial_map:
                    continue
                if budget_deadline is not None:
                    remaining = budget_deadline - time.monotonic()
                    if remaining <= budget_margin_s:
                        budget_reached = True
                        for skip_trial in range(trial, args.trials):
                            skipped_trials.append(
                                {
                                    "model": model_name,
                                    "batch_size": batch_size,
                                    "trial": skip_trial,
                                    "reason": "time_budget",
                                }
                            )
                        for skip_name, _spec, skip_batch in cells[
                            cell_index + 1:
                        ]:
                            skipped_cells.append(
                                {
                                    "model": skip_name,
                                    "batch_size": skip_batch,
                                    "reason": "time_budget",
                                }
                            )
                        break
                # Randomize block order per trial to remove thermal and cache bias.
                order_rng = random.Random(
                    _seed_for(args.seed, model_name, batch_size, trial)
                )
                blocks = ["fixed", "adaptive"]
                order_rng.shuffle(blocks)
                block_order = f"{blocks[0]}_first"
                trial_records: List[Dict[str, Any]] = []

                for block in blocks:
                    if block == "fixed":
                        for fixed_runs in args.fixed_runs:
                            trial_seed = _seed_for(
                                args.seed,
                                model_name,
                                batch_size,
                                "fixed",
                                fixed_runs,
                                trial,
                            )
                            record = _run_fixed_trial(
                                model,
                                inputs,
                                args.device,
                                args.fixed_warmup,
                                fixed_runs,
                                trial_seed,
                            )
                            record.update(
                                {
                                    "model": model_name,
                                    "batch_size": batch_size,
                                    "trial": trial,
                                    "block_order": block_order,
                                    "relative_error": _relative_error(
                                        record.get("estimate_ms"), gt_median
                                    ),
                                    "ci_covers_gt": _coverage(
                                        record.get("ci_low_ms"),
                                        record.get("ci_high_ms"),
                                        gt_median,
                                    ),
                                }
                            )
                            trial_records.append(record)
                    else:
                        for tol in args.tols:
                            trial_seed = _seed_for(
                                args.seed,
                                model_name,
                                batch_size,
                                "adaptive",
                                tol,
                                trial,
                            )
                            record = _run_adaptive_trial(
                                model,
                                inputs,
                                args.device,
                                tol,
                                trial_seed,
                                bool(args.smoke),
                            )
                            record.update(
                                {
                                    "model": model_name,
                                    "batch_size": batch_size,
                                    "trial": trial,
                                    "block_order": block_order,
                                    "relative_error": _relative_error(
                                        record.get("estimate_ms"), gt_median
                                    ),
                                    "ci_covers_gt": _coverage(
                                        record.get("ci_low_ms"),
                                        record.get("ci_high_ms"),
                                        gt_median,
                                    ),
                                }
                            )
                            trial_records.append(record)
                trials.extend(trial_records)
                trial_map[trial_key] = trial_records
                save_checkpoint()
            if gt_record.get("gt_post_ms") is None:
                can_measure_post = True
                if budget_deadline is not None:
                    can_measure_post = (
                        budget_deadline - time.monotonic() > budget_margin_s
                    )
                if can_measure_post:
                    post = _measure_ground_truth(
                        model,
                        inputs,
                        args.device,
                        max(2, args.ground_truth_runs // 2),
                        args.ground_truth_warmup,
                    )
                    pre_median = gt_record.get("gt_pre_ms")
                    post_median = post.get("median_ms")
                    gt_record["gt_post_ms"] = post_median
                    if (
                        isinstance(pre_median, (int, float))
                        and not isinstance(pre_median, bool)
                        and pre_median != 0.0
                        and isinstance(post_median, (int, float))
                        and not isinstance(post_median, bool)
                    ):
                        gt_record["gt_drift_pct"] = (
                            (float(post_median) - float(pre_median))
                            / float(pre_median)
                            * 100.0
                        )
                    save_checkpoint()
        finally:
            model = None
            inputs = None
            _cleanup(getattr(args, "device", "cpu"))

        if budget_reached:
            break

    cell_groups: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    for record in trials:
        try:
            key = (str(record.get("model")), int(record.get("batch_size")))
        except (TypeError, ValueError):
            continue
        cell_groups.setdefault(key, []).append(record)
    for cell_trials in cell_groups.values():
        _attach_savings(cell_trials, args.fixed_runs)
        group_order: List[Tuple[Any, ...]] = []
        groups: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
        for record in cell_trials:
            key = (
                record["method"],
                record.get("fixed_runs"),
                record.get("tol"),
            )
            if key not in group_order:
                group_order.append(key)
                groups[key] = []
            groups[key].append(record)
        for key in group_order:
            summary.append(
                _summarize(
                    str(cell_trials[0].get("model")),
                    int(cell_trials[0].get("batch_size")),
                    groups[key],
                    args.fixed_runs,
                )
            )

    try:
        environment = get_environment_info(
            device=args.device,
            frequency=args.fixed_warmup + max(args.fixed_runs),
            skip_first=args.fixed_warmup,
            skip_last=0,
        )
    except Exception as exc:
        print(f"Warning: environment capture failed: {exc}", file=sys.stderr)
        environment = {}
    metadata = {
        "device": args.device,
        "models": [name for name, _spec in selected_models],
        "strict_models": strict_models,
        "batch_sizes": list(args.batch_sizes),
        "tols": list(args.tols),
        "fixed_runs": list(args.fixed_runs),
        "fixed_warmup": args.fixed_warmup,
        "ground_truth_runs": args.ground_truth_runs,
        "ground_truth_warmup": args.ground_truth_warmup,
        "trials": args.trials,
        "seed": args.seed,
        "smoke": bool(args.smoke),
        "resume": resume,
        "time_budget_s": (
            None if time_budget_s is None else float(time_budget_s)
        ),
        "budget_reached": budget_reached,
        "skipped_cells": skipped_cells,
        "skipped_trials": skipped_trials,
        "elapsed_s": round(time.monotonic() - started_wall, 3),
        "environment": environment,
    }
    payload = {
        "metadata": metadata,
        "ground_truth": ground_truth,
        "trials": trials,
        "summary": summary,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "adaptive_eval_results.json"
    _atomic_write_json(json_path, payload)

    reference_runs = _reference_fixed_runs(args.fixed_runs)
    headers, rows = _build_table_rows(summary, reference_runs)
    _write_markdown_table(
        output_dir / "table_adaptive_vs_fixed.md", headers, rows
    )
    _write_latex_table(
        output_dir / "table_adaptive_vs_fixed.tex", headers, rows
    )
    print(
        f"Wrote adaptive evaluation for {len(selected_models)} models to "
        f"{output_dir}"
    )
    print(f"  adaptive_eval_results.json: {len(trials)} trials")
    print(f"  table_adaptive_vs_fixed.md/.tex: {len(rows)} rows")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Parse arguments and run the adaptive benchmark experiment."""
    args = _parse_args(argv)
    try:
        return _run(args)
    except _StrictModelError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
