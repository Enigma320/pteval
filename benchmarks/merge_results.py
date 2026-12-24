"""Merge portable machine result archives into paper-ready tables.

The script verifies every archive against its manifest checksums before
producing five LaTeX (booktabs) and Markdown tables plus a compact
``paper_summary.json`` and ``paper_summary.md`` manuscript summary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_BENCH_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _BENCH_DIR.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path and _SRC_DIR.is_dir():
    sys.path.insert(0, str(_SRC_DIR))

from pteval.utils import holm_bonferroni  # noqa: E402

_SCHEMA_VERSION = 1
_RUNTIME_ORDER = (
    "compile",
    "torchscript",
    "onnx",
    "onnx_int8",
    "int8",
    "amp",
    "fp16",
    "bf16",
)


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


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def _fmt_int(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, int):
        return "n/a"
    return str(value)


def _fmt_p(value: Any) -> str:
    if not _is_number(value):
        return "n/a"
    number = float(value)
    if number == 0.0:
        return "0"
    if number < 0.001:
        return f"{number:.2e}"
    return f"{number:.3g}"


def _write_latex_table(
    path: Path,
    caption: str,
    label: str,
    colspec: str,
    headers: Sequence[Any],
    rows: Sequence[Sequence[Any]],
) -> None:
    def row_tex(values: Sequence[Any]) -> str:
        return " & ".join(_latex_escape(value) for value in values) + r" \\"

    wide = len(headers) > 8
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        rf"\caption{{{_latex_escape(caption)}}}",
        rf"\label{{{label}}}",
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
            row_tex(headers),
            r"\midrule",
        ]
    )
    lines.extend(row_tex(row) for row in rows)
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    if wide:
        lines.append("}")
    lines.extend([r"\end{table}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_markdown_table(
    path: Path,
    title: str,
    headers: Sequence[Any],
    rows: Sequence[Sequence[Any]],
) -> None:
    def row_md(values: Sequence[Any]) -> str:
        return "| " + " | ".join(
            _markdown_escape(value) for value in values
        ) + " |"

    lines = [
        f"# {title}",
        "",
        row_md(headers),
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend(row_md(row) for row in rows)
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_table_pair(
    output_dir: Path,
    stem: str,
    title: str,
    caption: str,
    label: str,
    colspec: str,
    headers: Sequence[Any],
    rows: Sequence[Sequence[Any]],
) -> None:
    _write_latex_table(
        output_dir / f"{stem}.tex", caption, label, colspec, headers, rows
    )
    _write_markdown_table(
        output_dir / f"{stem}.md", title, headers, rows
    )


def _collect_archives(inputs: Sequence[str]) -> List[Path]:
    items = list(inputs) if inputs else ["benchmarks/results"]
    archives: List[Path] = []
    for item in items:
        path = Path(item)
        if path.is_dir():
            found = sorted(
                entry for entry in path.glob("*.zip") if entry.is_file()
            )
            if not found:
                raise ValueError(
                    f"No .zip archives found in directory: {path}"
                )
            archives.extend(found)
        elif path.is_file() and path.suffix.lower() == ".zip":
            archives.append(path)
        else:
            raise ValueError(
                f"Input is not a .zip archive or directory: {path}"
            )
    if not archives:
        raise ValueError("No archive inputs to merge.")
    return archives


def _verify_and_extract(
    archive_path: Path, staging_dir: Path
) -> Tuple[Path, Dict[str, Any]]:
    extract_dir = staging_dir
    try:
        with zipfile.ZipFile(archive_path, "r") as archive:
            corrupted = archive.testzip()
            if corrupted is not None:
                raise ValueError(
                    f"Archive {archive_path} is corrupted at member "
                    f"'{corrupted}'."
                )
            extract_root = extract_dir.resolve()
            for member in archive.namelist():
                target = (extract_dir / member).resolve()
                if extract_root != target and extract_root not in target.parents:
                    raise ValueError(
                        f"Archive {archive_path} has an unsafe member path: "
                        f"{member}"
                    )
            archive.extractall(extract_dir)
    except zipfile.BadZipFile as exc:
        raise ValueError(
            f"Archive {archive_path} is corrupted or not a valid zip: {exc}"
        ) from exc
    except (OSError, RuntimeError) as exc:
        raise ValueError(
            f"Archive {archive_path} could not be extracted: {exc}"
        ) from exc

    manifests = sorted(
        (path for path in extract_dir.rglob("manifest.json") if path.is_file()),
        key=lambda path: len(path.parts),
    )
    if not manifests:
        raise ValueError(
            f"Archive {archive_path} is incomplete: manifest.json was not "
            "found."
        )
    manifest_path = manifests[0]
    root = manifest_path.parent
    try:
        with manifest_path.open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"Archive {archive_path} has an unreadable manifest.json: {exc}"
        ) from exc
    if not isinstance(manifest, dict):
        raise ValueError(
            f"Archive {archive_path} has an invalid manifest.json."
        )
    machine_id = manifest.get("machine_id")
    if not isinstance(machine_id, str) or not machine_id.strip():
        raise ValueError(
            f"Archive {archive_path} manifest has no valid machine_id."
        )
    files = manifest.get("files")
    if not isinstance(files, dict):
        files = manifest.get("checksums")
    if not isinstance(files, dict):
        raise ValueError(
            f"Archive {archive_path} manifest has no file checksum map."
        )
    root_resolved = root.resolve()
    for relative, expected in files.items():
        if not isinstance(relative, str):
            raise ValueError(
                f"Archive {archive_path} manifest has an invalid file path."
            )
        file_path = (root / relative).resolve()
        if root_resolved != file_path and root_resolved not in file_path.parents:
            raise ValueError(
                f"Archive {archive_path} manifest path escapes the staging "
                f"folder: {relative}"
            )
        if not file_path.is_file():
            raise ValueError(
                f"Archive {archive_path} is incomplete: missing file "
                f"'{relative}' listed in manifest.json."
            )
        if isinstance(expected, dict):
            expected_sha = expected.get("sha256")
            expected_bytes = expected.get("bytes")
        else:
            expected_sha = expected
            expected_bytes = None
        if not isinstance(expected_sha, str):
            raise ValueError(
                f"Archive {archive_path} manifest has no checksum for "
                f"'{relative}'."
            )
        actual_sha = _sha256_file(file_path)
        if actual_sha.lower() != expected_sha.lower():
            raise ValueError(
                f"Archive {archive_path} failed integrity verification for "
                f"'{relative}': SHA-256 mismatch."
            )
        if isinstance(expected_bytes, int) and not isinstance(
            expected_bytes, bool
        ):
            if file_path.stat().st_size != expected_bytes:
                raise ValueError(
                    f"Archive {archive_path} failed integrity verification "
                    f"for '{relative}': byte size mismatch."
                )
    listed = {
        str(relative).replace("\\", "/")
        for relative in files
        if isinstance(relative, str)
    }
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        if relative == "manifest.json":
            continue
        if relative not in listed:
            raise ValueError(
                f"Archive {archive_path} contains file '{relative}' that is "
                "not listed in manifest.json."
            )
    return root, manifest


def _read_json_file(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _load_scaling_data(root: Path) -> List[Dict[str, Any]]:
    payloads: List[Any] = []
    scaling_dir = root / "scaling"
    if scaling_dir.is_dir():
        for path in sorted(scaling_dir.glob("*.json")):
            payload = _read_json_file(path)
            if payload:
                payloads.append(payload)
    for name in (
        "scaling_results.json",
        "batch_scaling.json",
        "max_batch_size.json",
    ):
        for path in sorted(root.rglob(name)):
            if scaling_dir.is_dir() and scaling_dir in path.parents:
                continue
            payload = _read_json_file(path)
            if payload:
                payloads.append(payload)
    entries: List[Dict[str, Any]] = []
    for payload in payloads:
        if isinstance(payload, list):
            entries.extend(
                item for item in payload if isinstance(item, dict)
            )
            continue
        if not isinstance(payload, dict):
            continue
        for key in ("results", "scaling", "entries"):
            value = payload.get(key)
            if isinstance(value, list):
                entries.extend(
                    item for item in value if isinstance(item, dict)
                )
                break
        else:
            if "model" in payload and (
                "max_batch_size" in payload or "batch_size" in payload
            ):
                entries.append(payload)
            else:
                for model_name, value in payload.items():
                    if not isinstance(value, list):
                        continue
                    for item in value:
                        if isinstance(item, dict):
                            entry = dict(item)
                            entry.setdefault("model", str(model_name))
                            entries.append(entry)
    return entries


def _load_machine(root: Path, manifest: Dict[str, Any]) -> Dict[str, Any]:
    machine_id = str(manifest["machine_id"])
    machine_info = _read_json_file(root / "machine_info.json")
    matrix_payload: Dict[str, Any] = {}
    for candidate in (
        root / "matrix" / "raw_results.json",
        root / "raw_results.json",
    ):
        payload = _read_json_file(candidate)
        if payload:
            matrix_payload = payload
            break
    adaptive_payload: Dict[str, Any] = {}
    for candidate in (
        root / "adaptive" / "adaptive_eval_results.json",
        root / "adaptive_eval_results.json",
    ):
        payload = _read_json_file(candidate)
        if payload:
            adaptive_payload = payload
            break
    matrix_results = matrix_payload.get("results")
    if not isinstance(matrix_results, list):
        matrix_results = []
    adaptive_summary = adaptive_payload.get("summary")
    if not isinstance(adaptive_summary, list):
        adaptive_summary = []
    adaptive_metadata = adaptive_payload.get("metadata")
    if not isinstance(adaptive_metadata, dict):
        adaptive_metadata = {}
    adaptive_ground_truth = adaptive_payload.get("ground_truth")
    if not isinstance(adaptive_ground_truth, list):
        adaptive_ground_truth = []
    return {
        "machine_id": machine_id,
        "manifest": manifest,
        "machine_info": machine_info,
        "matrix_metadata": matrix_payload.get("metadata")
        if isinstance(matrix_payload.get("metadata"), dict)
        else {},
        "records": [item for item in matrix_results if isinstance(item, dict)],
        "adaptive_summary": [
            item for item in adaptive_summary if isinstance(item, dict)
        ],
        "adaptive_metadata": adaptive_metadata,
        "adaptive_ground_truth": [
            item for item in adaptive_ground_truth if isinstance(item, dict)
        ],
        "scaling": _load_scaling_data(root),
    }


def _machine_info_value(info: Dict[str, Any], key: str) -> Any:
    value = info.get(key)
    if value is not None:
        return value
    environment = info.get("environment")
    if isinstance(environment, dict):
        return environment.get(key)
    return None


def _hardware_rows(machines: Sequence[Dict[str, Any]]) -> List[List[Any]]:
    rows: List[List[Any]] = []
    for machine in machines:
        info = machine["machine_info"]
        manifest = machine["manifest"]
        ram_bytes = _machine_info_value(info, "ram_bytes")
        ram_gib = (
            _fmt(float(ram_bytes) / (1024.0**3), 1)
            if _is_number(ram_bytes)
            else "n/a"
        )
        cuda_version = _machine_info_value(info, "cuda_version")
        cuda_available = _machine_info_value(info, "cuda_available")
        if cuda_version:
            cuda_text = str(cuda_version)
        elif cuda_available is False:
            cuda_text = "not available"
        else:
            cuda_text = "n/a"
        mps_value = _machine_info_value(info, "mps_available")
        mps_text = (
            "yes" if mps_value else "no" if mps_value is False else "n/a"
        )
        rows.append(
            [
                machine["machine_id"],
                _machine_info_value(info, "cpu_model") or "n/a",
                _machine_info_value(info, "gpu_name") or "n/a",
                ram_gib,
                _machine_info_value(info, "os") or "n/a",
                _machine_info_value(info, "torch_version") or "n/a",
                cuda_text,
                mps_text,
                _machine_info_value(info, "onnxruntime_version") or "n/a",
                manifest.get("profile") or "n/a",
                manifest.get("completion_status") or "n/a",
            ]
        )
    if not rows:
        rows.append(["N/A"] * 11)
    return rows


def _sorted_records(machines: Sequence[Dict[str, Any]]) -> List[Tuple[str, Dict[str, Any]]]:
    entries: List[Tuple[str, Dict[str, Any]]] = []
    for machine in machines:
        for record in machine["records"]:
            entries.append((machine["machine_id"], record))
    entries.sort(
        key=lambda item: (
            item[0],
            str(item[1].get("device", "")),
            str(item[1].get("precision", "")),
            str(item[1].get("model", "")),
            int(item[1].get("batch_size", 0))
            if isinstance(item[1].get("batch_size"), int)
            and not isinstance(item[1].get("batch_size"), bool)
            else 0,
        )
    )
    return entries


def _primary_runtime(record: Dict[str, Any]) -> str:
    latency = record.get("latency")
    if isinstance(latency, dict) and "eager" in latency:
        return "eager"
    status = record.get("runtime_status")
    if isinstance(status, dict):
        for runtime, value in status.items():
            if value == "ok":
                return str(runtime)
    return "eager"


def _core_rows(
    machines: Sequence[Dict[str, Any]]
) -> List[List[Any]]:
    rows: List[List[Any]] = []
    for machine_id, record in _sorted_records(machines):
        if record.get("error"):
            continue
        runtime = _primary_runtime(record)
        latency_map = record.get("latency")
        latency = (
            latency_map.get(runtime, {})
            if isinstance(latency_map, dict)
            else {}
        )
        if not isinstance(latency, dict):
            latency = {}
        throughput_map = record.get("throughput")
        throughput = (
            throughput_map.get(runtime)
            if isinstance(throughput_map, dict)
            else None
        )
        peak_bytes = record.get("peak_gpu_mem_bytes")
        peak_text = (
            _fmt(float(peak_bytes) / (1024.0**2), 1)
            if _is_number(peak_bytes)
            else "n/a"
        )
        num_macs = record.get("num_macs")
        num_flops = record.get("num_flops")
        rows.append(
            [
                machine_id,
                record.get("device", "n/a"),
                record.get("precision", "n/a"),
                record.get("batch_size", "n/a"),
                record.get("model", "n/a"),
                runtime,
                _fmt(latency.get("mean_ms"), 4),
                _fmt(latency.get("ci95_low_ms"), 4),
                _fmt(latency.get("ci95_high_ms"), 4),
                _fmt(latency.get("p50_ms"), 4),
                _fmt(latency.get("p95_ms"), 4),
                _fmt(latency.get("p99_ms"), 4),
                _fmt(throughput, 1),
                peak_text,
                _fmt_int(record.get("num_params")),
                _fmt_int(num_macs) if num_macs is not None else "n/a",
                (
                    _fmt_int(num_flops)
                    if _is_number(num_flops)
                    else "n/a"
                ),
            ]
        )
    if not rows:
        rows.append(["N/A"] * 17)
    return rows


def _runtime_adjusted_maps(
    record: Dict[str, Any],
) -> Tuple[Dict[str, float], Dict[str, float]]:
    output: List[Dict[str, float]] = []
    for key in ("p_value_mann_whitney", "p_value"):
        values = record.get(key)
        raw: Dict[str, float] = {}
        if isinstance(values, dict):
            for runtime, value in values.items():
                if runtime == "eager" or not _is_number(value):
                    continue
                raw[str(runtime)] = float(value)
        adjusted = holm_bonferroni(raw) if raw else {}
        output.append(adjusted if isinstance(adjusted, dict) else {})
    return output[0], output[1]


def _runtime_backend_rows(
    machines: Sequence[Dict[str, Any]]
) -> List[List[Any]]:
    rows: List[List[Any]] = []
    for machine_id, record in _sorted_records(machines):
        if record.get("error"):
            continue
        status = record.get("runtime_status")
        status = status if isinstance(status, dict) else {}
        latency_map = record.get("latency")
        latency_map = latency_map if isinstance(latency_map, dict) else {}
        speedup_map = record.get("speedup")
        speedup_map = speedup_map if isinstance(speedup_map, dict) else {}
        overhead_map = record.get("compile_overhead_ms")
        overhead_map = overhead_map if isinstance(overhead_map, dict) else {}
        breakeven_map = record.get("breakeven_runs")
        breakeven_map = breakeven_map if isinstance(breakeven_map, dict) else {}
        drift_map = record.get("drift")
        drift_map = drift_map if isinstance(drift_map, dict) else {}
        adjusted_mw, adjusted_welch = _runtime_adjusted_maps(record)
        p_adj_mw_map = record.get("p_value_mann_whitney_adj")
        p_adj_mw_map = p_adj_mw_map if isinstance(p_adj_mw_map, dict) else {}
        p_adj_w_map = record.get("p_value_adj")
        p_adj_w_map = p_adj_w_map if isinstance(p_adj_w_map, dict) else {}
        sig_adj_mw_map = record.get("significant_mann_whitney_adj")
        sig_adj_mw_map = (
            sig_adj_mw_map if isinstance(sig_adj_mw_map, dict) else {}
        )
        sig_adj_w_map = record.get("significant_adj")
        sig_adj_w_map = sig_adj_w_map if isinstance(sig_adj_w_map, dict) else {}
        for runtime in _RUNTIME_ORDER:
            available = status.get(runtime) == "ok" or runtime in latency_map
            if not available:
                continue
            drift = drift_map.get(runtime)
            drift = drift if isinstance(drift, dict) else {}
            p_adj: Optional[float] = None
            for candidate in (
                p_adj_mw_map.get(runtime),
                adjusted_mw.get(runtime),
                p_adj_w_map.get(runtime),
                adjusted_welch.get(runtime),
            ):
                if _is_number(candidate):
                    p_adj = float(candidate)
                    break
            sig: Any = sig_adj_mw_map.get(runtime)
            if not isinstance(sig, bool):
                sig = sig_adj_w_map.get(runtime)
            if not isinstance(sig, bool):
                sig = (
                    bool(p_adj < 0.05) if p_adj is not None else None
                )
            sig_text = (
                "yes" if sig is True else "no" if sig is False else "n/a"
            )
            rows.append(
                [
                    machine_id,
                    record.get("device", "n/a"),
                    record.get("precision", "n/a"),
                    record.get("batch_size", "n/a"),
                    record.get("model", "n/a"),
                    runtime,
                    _fmt(speedup_map.get(runtime), 3),
                    _fmt(overhead_map.get(runtime), 3),
                    _fmt(drift.get("max_abs_err"), 6),
                    _fmt(drift.get("cosine_sim"), 6),
                    _fmt_p(p_adj),
                    sig_text,
                    _fmt_int(breakeven_map.get(runtime)),
                ]
            )
    if not rows:
        rows.append(["N/A"] * 13)
    return rows


def _reference_key(time_saved: Any) -> Optional[str]:
    if not isinstance(time_saved, dict) or not time_saved:
        return None
    numeric: List[Tuple[int, str]] = []
    for key in time_saved:
        try:
            numeric.append((int(str(key)), str(key)))
        except ValueError:
            continue
    for preferred in ("100", "200"):
        if preferred in time_saved:
            return preferred
    if numeric:
        numeric.sort()
        return numeric[-1][1]
    return next(iter(time_saved))


def _adaptive_rows(
    machines: Sequence[Dict[str, Any]]
) -> List[List[Any]]:
    rows: List[List[Any]] = []
    for machine in machines:
        metadata = machine["adaptive_metadata"]
        device = metadata.get("device", "n/a")
        summary_rows = list(machine["adaptive_summary"])
        summary_rows.sort(
            key=lambda row: (
                str(row.get("model", "")),
                int(row.get("batch_size", 0))
                if isinstance(row.get("batch_size"), int)
                and not isinstance(row.get("batch_size"), bool)
                else 0,
                str(row.get("method", "")),
                str(row.get("fixed_runs", "")),
                str(row.get("tol", "")),
            )
        )
        for row in summary_rows:
            time_saved = row.get("time_saved_pct")
            reference = _reference_key(time_saved)
            saved_pct = (
                time_saved.get(reference)
                if isinstance(time_saved, dict) and reference is not None
                else None
            )
            measured_speedup = row.get("wall_clock_speedup_mean")
            if isinstance(measured_speedup, dict) and reference is not None:
                measured_speedup = measured_speedup.get(reference)
            if _is_number(measured_speedup):
                speedup = float(measured_speedup)
            elif _is_number(saved_pct):
                saved_number = float(saved_pct)
                speedup = (
                    100.0 / (100.0 - saved_number)
                    if saved_number < 100.0
                    else float("inf")
                )
            else:
                speedup = None
            if row.get("method") == "fixed":
                method_label = "Fixed"
                tolerance: Any = row.get("fixed_runs")
            else:
                method_label = "Adaptive"
                tolerance = row.get("tol")
            rows.append(
                [
                    machine["machine_id"],
                    device,
                    row.get("model", "n/a"),
                    row.get("batch_size", "n/a"),
                    method_label,
                    tolerance if tolerance is not None else "n/a",
                    _fmt_int(row.get("trials")),
                    _fmt(row.get("relative_error_mean"), 4),
                    _fmt(row.get("relative_error_median"), 4),
                    _fmt(row.get("warmup_runs_mean"), 1),
                    _fmt(row.get("steady_runs_mean"), 1),
                    _fmt(row.get("total_runs_mean"), 1),
                    _fmt(row.get("wall_time_s_mean"), 4),
                    _fmt(row.get("wall_time_s_std"), 4),
                    reference if reference is not None else "n/a",
                    _fmt(saved_pct, 1),
                    _fmt(speedup, 3),
                    _fmt(row.get("coverage_rate"), 2),
                    _fmt(row.get("converged_rate"), 2),
                ]
            )
    if not rows:
        rows.append(["N/A"] * 19)
    return rows


def _point_batch_size(entry: Dict[str, Any]) -> Optional[int]:
    for key in ("batch_size", "max_batch_size", "max_feasible_batch_size"):
        value = entry.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    points = entry.get("points")
    if isinstance(points, list):
        batches = [
            point.get("batch_size")
            for point in points
            if isinstance(point, dict)
            and isinstance(point.get("batch_size"), int)
            and not isinstance(point.get("batch_size"), bool)
        ]
        if batches:
            return max(batches)
    return None


def _point_throughputs(entry: Dict[str, Any]) -> List[Tuple[int, float]]:
    points = entry.get("points")
    if not isinstance(points, list):
        return []
    values: List[Tuple[int, float]] = []
    for point in points:
        if not isinstance(point, dict):
            continue
        batch = point.get("batch_size")
        throughput = point.get(
            "throughput_samples_per_s", point.get("throughput")
        )
        if (
            isinstance(batch, int)
            and not isinstance(batch, bool)
            and _is_number(throughput)
        ):
            values.append((batch, float(throughput)))
    values.sort()
    return values


def _point_metric_max(entry: Dict[str, Any], key: str) -> Optional[float]:
    points = entry.get("points")
    if not isinstance(points, list):
        return None
    values = [
        float(point[key])
        for point in points
        if isinstance(point, dict) and _is_number(point.get(key))
    ]
    return max(values) if values else None


def _batch_scaling_rows(
    machines: Sequence[Dict[str, Any]]
) -> List[List[Any]]:
    rows: List[List[Any]] = []
    for machine in machines:
        scaling_entries = machine["scaling"]
        if scaling_entries:
            for entry in scaling_entries:
                points = _point_throughputs(entry)
                max_batch = _point_batch_size(entry)
                raw_max_batch = entry.get("max_batch_size")
                hit_oom = entry.get("hit_oom_boundary")
                cap = entry.get("max_batch_cap")
                if entry.get("error"):
                    max_batch_text = "error"
                elif raw_max_batch == "OutOfMem":
                    max_batch_text = "OutOfMem"
                elif (
                    isinstance(raw_max_batch, str)
                    and raw_max_batch.upper() == "ERROR"
                ):
                    max_batch_text = "error"
                elif (
                    hit_oom is False
                    and isinstance(cap, int)
                    and not isinstance(cap, bool)
                ):
                    max_batch_text = f">={cap}"
                elif max_batch is not None:
                    max_batch_text = _fmt_int(max_batch)
                else:
                    max_batch_text = "n/a"
                peak_vram = _point_metric_max(entry, "peak_gpu_mem_bytes")
                peak_per_gb = _point_metric_max(entry, "throughput_per_gb")
                peak_vram_text = (
                    _fmt(peak_vram / (1024.0**2), 1)
                    if peak_vram is not None
                    else "n/a"
                )
                peak_per_gb_text = _fmt(peak_per_gb, 1)
                if points:
                    first_throughput = points[0][1]
                    last_throughput = points[-1][1]
                    ratio = (
                        last_throughput / first_throughput
                        if first_throughput > 0
                        else None
                    )
                    scaling_text = (
                        f"{_fmt(first_throughput, 1)} -> "
                        f"{_fmt(last_throughput, 1)}"
                    )
                    ratio_text = _fmt(ratio, 3)
                else:
                    scaling_text = "n/a"
                    ratio_text = "n/a"
                rows.append(
                    [
                        machine["machine_id"],
                        entry.get("device", "n/a"),
                        entry.get("model", "n/a"),
                        max_batch_text,
                        scaling_text,
                        ratio_text,
                        peak_vram_text,
                        peak_per_gb_text,
                        "scaling_sweep",
                    ]
                )
            continue
        grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        for record in machine["records"]:
            if record.get("error"):
                continue
            device = str(record.get("device", "n/a"))
            model = str(record.get("model", "n/a"))
            grouped.setdefault((device, model), []).append(record)
        if not grouped:
            rows.append(
                [
                    machine["machine_id"],
                    "n/a",
                    "n/a",
                    "N/A",
                    "n/a",
                    "n/a",
                    "n/a",
                    "n/a",
                    "no scaling data",
                ]
            )
            continue
        for (device, model), records in sorted(grouped.items()):
            points: List[Tuple[int, float]] = []
            for record in records:
                batch = record.get("batch_size")
                throughput_map = record.get("throughput")
                if not isinstance(throughput_map, dict):
                    continue
                throughput = throughput_map.get("eager")
                if (
                    isinstance(batch, int)
                    and not isinstance(batch, bool)
                    and _is_number(throughput)
                ):
                    points.append((batch, float(throughput)))
            points.sort()
            if not points:
                continue
            max_tested = max(batch for batch, _value in points)
            first_throughput = points[0][1]
            last_throughput = points[-1][1]
            ratio = (
                last_throughput / first_throughput
                if first_throughput > 0
                else None
            )
            rows.append(
                [
                    machine["machine_id"],
                    device,
                    model,
                    max_tested,
                    f"{_fmt(first_throughput, 1)} -> "
                    f"{_fmt(last_throughput, 1)}",
                    _fmt(ratio, 3),
                    "n/a",
                    "n/a",
                    "matrix_tested",
                ]
            )
    if not rows:
        rows.append(["N/A"] * 9)
    return rows


def _parse_number(value: Any) -> Optional[float]:
    if _is_number(value):
        return float(value)
    if isinstance(value, str):
        try:
            number = float(value)
        except ValueError:
            return None
        return number if math.isfinite(number) else None
    return None


def _numeric_stats(values: Sequence[Any]) -> Dict[str, Any]:
    numbers = [
        float(number)
        for number in (_parse_number(value) for value in values)
        if number is not None
    ]
    if not numbers:
        return {"min": None, "max": None, "mean": None, "count": 0}
    return {
        "min": min(numbers),
        "max": max(numbers),
        "mean": sum(numbers) / len(numbers),
        "count": len(numbers),
    }


def _build_summary(
    machines: Sequence[Dict[str, Any]],
    backend_rows: Sequence[Sequence[Any]],
    adaptive_rows: Sequence[Sequence[Any]],
) -> Dict[str, Any]:
    speedups: List[float] = []
    speedup_by_runtime: Dict[str, List[float]] = {}
    significant_wins: List[Dict[str, Any]] = []
    significant_slowdowns: List[Dict[str, Any]] = []
    by_runtime_wins: Dict[str, int] = {}
    by_runtime_slowdowns: Dict[str, int] = {}
    for row in backend_rows:
        runtime = row[5]
        if not isinstance(runtime, str) or runtime == "N/A":
            continue
        speedup = row[6]
        if speedup != "n/a":
            try:
                number = float(speedup)
            except (TypeError, ValueError):
                number = None
            if number is not None and math.isfinite(number):
                speedups.append(number)
                speedup_by_runtime.setdefault(runtime, []).append(number)
        significant = row[11]
        if significant == "yes":
            speedup_number = _parse_number(row[6])
            entry = {
                "machine_id": row[0],
                "device": row[1],
                "precision": row[2],
                "batch_size": row[3],
                "model": row[4],
                "runtime": runtime,
                "speedup": row[6],
                "p_value_adj": row[10],
            }
            if speedup_number is not None and speedup_number > 1.0:
                by_runtime_wins[runtime] = by_runtime_wins.get(runtime, 0) + 1
                significant_wins.append(entry)
            elif speedup_number is not None and speedup_number < 1.0:
                by_runtime_slowdowns[runtime] = (
                    by_runtime_slowdowns.get(runtime, 0) + 1
                )
                significant_slowdowns.append(entry)

    adaptive_error_mean: List[Any] = []
    adaptive_error_median: List[Any] = []
    adaptive_saved: List[Any] = []
    adaptive_speedups: List[Any] = []
    adaptive_coverage: List[Any] = []
    adaptive_converged: List[Any] = []
    adaptive_trials = 0
    adaptive_by_tol: Dict[str, Dict[str, List[Any]]] = {}
    for row in adaptive_rows:
        if row[0] == "N/A":
            continue
        if row[4] == "Adaptive":
            error_mean = _parse_number(row[7])
            if error_mean is not None:
                adaptive_error_mean.append(error_mean)
            error_median = _parse_number(row[8])
            if error_median is not None:
                adaptive_error_median.append(error_median)
            speedup = _parse_number(row[16])
            if speedup is not None:
                adaptive_speedups.append(speedup)
            saved = _parse_number(row[15])
            if saved is not None:
                adaptive_saved.append(saved)
            coverage = _parse_number(row[17])
            if coverage is not None:
                adaptive_coverage.append(coverage)
            trials = _parse_number(row[6])
            if trials is not None:
                adaptive_trials += int(trials)
            tol_key = str(row[5])
            bucket = adaptive_by_tol.setdefault(
                tol_key,
                {
                    "relative_error_mean": [],
                    "time_saved_pct": [],
                    "wall_clock_speedup": [],
                    "coverage_rate": [],
                },
            )
            if error_mean is not None:
                bucket["relative_error_mean"].append(error_mean)
            if saved is not None:
                bucket["time_saved_pct"].append(saved)
            if speedup is not None:
                bucket["wall_clock_speedup"].append(speedup)
            if coverage is not None:
                bucket["coverage_rate"].append(coverage)
    for machine in machines:
        for row in machine["adaptive_summary"]:
            if row.get("method") == "fixed":
                continue
            converged = _parse_number(row.get("converged_rate"))
            if converged is not None:
                adaptive_converged.append(converged)

    notes: List[Dict[str, Any]] = []
    for machine in machines:
        for record in machine["records"]:
            status = record.get("runtime_status")
            status = status if isinstance(status, dict) else {}
            base = {
                "machine_id": machine["machine_id"],
                "device": record.get("device"),
                "precision": record.get("precision"),
                "model": record.get("model"),
                "batch_size": record.get("batch_size"),
            }
            if record.get("error"):
                note = dict(base)
                note.update(
                    {"kind": "error", "detail": str(record.get("error"))}
                )
                notes.append(note)
            for runtime, value in status.items():
                if value == "ok":
                    continue
                text = str(value)
                lowered = text.strip().lower()
                if lowered.startswith("error:"):
                    kind = (
                        "outofmem"
                        if "outofmem" in lowered
                        else "error"
                    )
                else:
                    kind = "unsupported_backend"
                note = dict(base)
                note.update(
                    {
                        "kind": kind,
                        "runtime": runtime,
                        "detail": text,
                    }
                )
                notes.append(note)
        for entry in machine.get("scaling", []):
            if not isinstance(entry, dict):
                continue
            base = {
                "machine_id": machine["machine_id"],
                "device": entry.get("device"),
                "precision": entry.get("precision"),
                "model": entry.get("model"),
                "source": "scaling",
            }
            if entry.get("error"):
                note = dict(base)
                note.update(
                    {"kind": "error", "detail": str(entry.get("error"))}
                )
                notes.append(note)
            raw_max_batch = entry.get("max_batch_size")
            if raw_max_batch == "OutOfMem":
                note = dict(base)
                note.update(
                    {
                        "kind": "outofmem",
                        "detail": "OutOfMem",
                        "max_batch_size": "OutOfMem",
                    }
                )
                notes.append(note)
            elif (
                isinstance(raw_max_batch, str)
                and raw_max_batch.upper() == "ERROR"
            ):
                note = dict(base)
                note.update({"kind": "error", "detail": raw_max_batch})
                notes.append(note)
        for key in ("skipped_cells", "skipped_trials"):
            items = machine["adaptive_metadata"].get(key)
            if isinstance(items, list):
                for item in items:
                    notes.append(
                        {
                            "machine_id": machine["machine_id"],
                            "kind": f"adaptive_{key}",
                            "detail": item,
                        }
                    )

    provenance_warnings: List[Dict[str, Any]] = []
    for machine in machines:
        machine_id = machine["machine_id"]
        manifest = machine["manifest"]
        matrix_metadata = machine["matrix_metadata"]
        adaptive_metadata = machine["adaptive_metadata"]
        matrix_config = matrix_metadata.get("config")
        matrix_config = (
            matrix_config if isinstance(matrix_config, dict) else {}
        )
        if manifest.get("budget_reached") is True or str(
            manifest.get("completion_status") or ""
        ) == "budget_reached":
            provenance_warnings.append(
                {
                    "machine_id": machine_id,
                    "kind": "budget_reached",
                    "source": "manifest",
                    "detail": manifest.get("completion_status"),
                }
            )
        if (
            matrix_metadata.get("budget_reached") is True
            or matrix_config.get("budget_reached") is True
        ):
            provenance_warnings.append(
                {
                    "machine_id": machine_id,
                    "kind": "budget_reached",
                    "source": "matrix",
                    "detail": matrix_metadata.get("skipped_cells")
                    or matrix_config.get("skipped_cells"),
                }
            )
        if adaptive_metadata.get("budget_reached") is True:
            provenance_warnings.append(
                {
                    "machine_id": machine_id,
                    "kind": "budget_reached",
                    "source": "adaptive",
                    "detail": adaptive_metadata.get("skipped_trials")
                    or adaptive_metadata.get("skipped_cells"),
                }
            )
        info = machine.get("machine_info")
        if isinstance(info, dict) and info.get("git_dirty") is True:
            provenance_warnings.append(
                {
                    "machine_id": machine_id,
                    "kind": "git_dirty",
                    "detail": "benchmarks ran from a dirty git work tree",
                }
            )
        for gt_entry in machine.get("adaptive_ground_truth", []):
            if gt_entry.get("model_source") == "fallback":
                provenance_warnings.append(
                    {
                        "machine_id": machine_id,
                        "kind": "adaptive_model_fallback",
                        "model": gt_entry.get("model"),
                        "batch_size": gt_entry.get("batch_size"),
                        "detail": "adaptive ground truth used a fallback model",
                    }
                )
            drift_pct = gt_entry.get("gt_drift_pct")
            if _is_number(drift_pct) and abs(float(drift_pct)) >= 5.0:
                provenance_warnings.append(
                    {
                        "machine_id": machine_id,
                        "kind": "ground_truth_drift",
                        "model": gt_entry.get("model"),
                        "batch_size": gt_entry.get("batch_size"),
                        "detail": float(drift_pct),
                    }
                )
        for record in machine["records"]:
            base = {
                "machine_id": machine_id,
                "device": record.get("device"),
                "precision": record.get("precision"),
                "model": record.get("model"),
                "batch_size": record.get("batch_size"),
            }
            if record.get("model_source") == "fallback":
                warning = dict(base)
                warning.update(
                    {
                        "kind": "model_source_fallback",
                        "detail": "model_source is 'fallback'",
                    }
                )
                provenance_warnings.append(warning)
            if record.get("fallback_isolated_runtimes") is True:
                warning = dict(base)
                warning.update(
                    {
                        "kind": "fallback_isolated_runtimes",
                        "detail": "isolated runtime fallback comparisons were used",
                    }
                )
                provenance_warnings.append(warning)
            if record.get("budget_reached") is True:
                warning = dict(base)
                warning.update(
                    {
                        "kind": "budget_reached",
                        "source": "record",
                        "detail": "record was produced under a budget limit",
                    }
                )
                provenance_warnings.append(warning)
            drift_map = record.get("drift")
            if isinstance(drift_map, dict):
                for runtime, entry in drift_map.items():
                    if not isinstance(entry, dict):
                        continue
                    count = entry.get("nonfinite_count")
                    if _is_number(count) and float(count) > 0.0:
                        warning = dict(base)
                        warning.update(
                            {
                                "kind": "nonfinite_output",
                                "runtime": runtime,
                                "detail": int(float(count)),
                            }
                        )
                        provenance_warnings.append(warning)
        for scaling_entry in machine.get("scaling", []):
            if not isinstance(scaling_entry, dict):
                continue
            if scaling_entry.get("model_source") == "fallback":
                provenance_warnings.append(
                    {
                        "machine_id": machine_id,
                        "kind": "scaling_model_fallback",
                        "device": scaling_entry.get("device"),
                        "precision": scaling_entry.get("precision"),
                        "model": scaling_entry.get("model"),
                        "source": "scaling",
                        "detail": "scaling entry used a fallback model",
                    }
                )

    machine_status = []
    for machine in machines:
        manifest = machine["manifest"]
        machine_status.append(
            {
                "machine_id": machine["machine_id"],
                "profile": manifest.get("profile"),
                "completion_status": manifest.get("completion_status"),
                "schema_version": manifest.get("schema_version"),
                "budget_skipped_count": len(
                    manifest.get("budget_skipped", [])
                    if isinstance(manifest.get("budget_skipped"), list)
                    else []
                ),
                "matrix_records": len(machine["records"]),
                "adaptive_summary_rows": len(machine["adaptive_summary"]),
                "scaling_entries": len(machine["scaling"]),
            }
        )

    return {
        "schema_version": _SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "machines": machine_status,
        "runtime_speedup": {
            "overall": _numeric_stats(speedups),
            "by_runtime": {
                runtime: _numeric_stats(values)
                for runtime, values in sorted(speedup_by_runtime.items())
            },
        },
        "adaptive_stopping": {
            "trials_total": adaptive_trials,
            "by_tol": {
                tol: {
                    key: _numeric_stats(values)
                    for key, values in sorted(buckets.items())
                }
                for tol, buckets in sorted(adaptive_by_tol.items())
            },
            "relative_error_mean": _numeric_stats(adaptive_error_mean),
            "relative_error_median": _numeric_stats(
                adaptive_error_median
            ),
            "time_saved_pct": _numeric_stats(adaptive_saved),
            "wall_clock_speedup": _numeric_stats(adaptive_speedups),
            "coverage_rate": _numeric_stats(adaptive_coverage),
            "converged_rate": _numeric_stats(adaptive_converged),
        },
        "significant_runtime_wins": {
            "count": len(significant_wins),
            "by_runtime": dict(sorted(by_runtime_wins.items())),
            "cells": significant_wins,
        },
        "significant_slowdowns": {
            "count": len(significant_slowdowns),
            "by_runtime": dict(sorted(by_runtime_slowdowns.items())),
            "cells": significant_slowdowns,
        },
        "oom_and_unsupported_notes": {
            "count": len(notes),
            "notes": notes,
        },
        "provenance_warnings": {
            "count": len(provenance_warnings),
            "warnings": provenance_warnings,
        },
    }


def _summary_markdown(summary: Dict[str, Any]) -> str:
    lines = [
        "# pteval paper summary",
        "",
        f"Generated at: {summary.get('generated_at_utc')}",
        "",
        "## Per-machine completion status",
        "",
        "| Machine | Profile | Status | Matrix records | Adaptive rows | Budget skips |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for machine in summary.get("machines", []):
        lines.append(
            "| {machine} | {profile} | {status} | {matrix} | {adaptive} | "
            "{skipped} |".format(
                machine=machine.get("machine_id", "n/a"),
                profile=machine.get("profile", "n/a"),
                status=machine.get("completion_status", "n/a"),
                matrix=machine.get("matrix_records", 0),
                adaptive=machine.get("adaptive_summary_rows", 0),
                skipped=machine.get("budget_skipped_count", 0),
            )
        )
    speedup = summary.get("runtime_speedup", {}).get("overall", {})
    lines.extend(
        [
            "",
            "## Headline numbers",
            "",
            f"- Runtime speedup vs eager: min={_fmt(speedup.get('min'), 3)}, "
            f"max={_fmt(speedup.get('max'), 3)}, "
            f"mean={_fmt(speedup.get('mean'), 3)} "
            f"(n={speedup.get('count', 0)}).",
        ]
    )
    adaptive = summary.get("adaptive_stopping", {})
    error_stats = adaptive.get("relative_error_mean", {})
    saved_stats = adaptive.get("time_saved_pct", {})
    speedup_stats = adaptive.get("wall_clock_speedup", {})
    lines.extend(
        [
            f"- Adaptive relative error (mean of means): "
            f"{_fmt(error_stats.get('mean'), 4)} "
            f"(trials={adaptive.get('trials_total', 0)}).",
            f"- Adaptive wall-clock time saved: "
            f"mean={_fmt(saved_stats.get('mean'), 1)}%, "
            f"range=[{_fmt(saved_stats.get('min'), 1)}, "
            f"{_fmt(saved_stats.get('max'), 1)}]%.",
            f"- Adaptive wall-clock speedup vs fixed: "
            f"min={_fmt(speedup_stats.get('min'), 3)}, "
            f"max={_fmt(speedup_stats.get('max'), 3)}, "
            f"mean={_fmt(speedup_stats.get('mean'), 3)}.",
        ]
    )
    by_tol = adaptive.get("by_tol")
    if isinstance(by_tol, dict) and by_tol:
        lines.append("- Adaptive stopping by tolerance:")
        for tol, buckets in sorted(by_tol.items()):
            if not isinstance(buckets, dict):
                continue
            tol_error = buckets.get("relative_error_mean", {})
            tol_saved = buckets.get("time_saved_pct", {})
            tol_speedup = buckets.get("wall_clock_speedup", {})
            lines.append(
                f"  - tol={tol}: relative error mean="
                f"{_fmt(tol_error.get('mean'), 4)}, time saved mean="
                f"{_fmt(tol_saved.get('mean'), 1)}%, wall-clock speedup mean="
                f"{_fmt(tol_speedup.get('mean'), 3)}."
            )
    wins = summary.get("significant_runtime_wins", {})
    lines.append(
        f"- Statistically significant runtime wins after Holm-Bonferroni: "
        f"{wins.get('count', 0)}."
    )
    for runtime, count in sorted(wins.get("by_runtime", {}).items()):
        lines.append(f"  - {runtime}: {count}")
    slowdowns = summary.get("significant_slowdowns", {})
    lines.append(
        "- Statistically significant runtime slowdowns after "
        f"Holm-Bonferroni: {slowdowns.get('count', 0)}."
    )
    for runtime, count in sorted(slowdowns.get("by_runtime", {}).items()):
        lines.append(f"  - {runtime}: {count}")
    notes = summary.get("oom_and_unsupported_notes", {})
    lines.append(
        f"- OOM, unsupported-backend, and budget-skip notes: "
        f"{notes.get('count', 0)}."
    )
    provenance = summary.get("provenance_warnings", {})
    lines.extend(
        [
            "",
            "## Provenance warnings",
            "",
            f"- Provenance warnings: {provenance.get('count', 0)}.",
        ]
    )
    for warning in provenance.get("warnings", []):
        if not isinstance(warning, dict):
            continue
        lines.append(
            "  - {kind} ({machine_id}): {detail}".format(
                kind=warning.get("kind", "unknown"),
                machine_id=warning.get("machine_id", "n/a"),
                detail=warning.get("detail", ""),
            )
        )
    lines.append("")
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Verify machine result zip archives and merge them into "
            "publication-ready tables."
        )
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        help=(
            "Zip archives and/or directories containing *.zip archives. "
            "Defaults to benchmarks/results."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="benchmarks/results/merged",
        help=(
            "Dedicated folder for merged tables and the paper summary. "
            "Defaults to benchmarks/results/merged."
        ),
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        archives = _collect_archives(args.inputs)
    except ValueError as exc:
        raise SystemExit(f"Merge failed: {exc}") from exc

    machines: List[Dict[str, Any]] = []
    seen_machine_ids: Dict[str, Path] = {}
    with tempfile.TemporaryDirectory(prefix="pteval_merge_") as tmp_dir:
        staging_root = Path(tmp_dir)
        for index, archive_path in enumerate(archives):
            try:
                root, manifest = _verify_and_extract(
                    archive_path, staging_root / f"archive_{index}"
                )
            except ValueError as exc:
                raise SystemExit(f"Merge failed: {exc}") from exc
            machine_id = str(manifest["machine_id"])
            if machine_id in seen_machine_ids:
                raise SystemExit(
                    "Merge failed: duplicate machine_id "
                    f"'{machine_id}' found in {archive_path} "
                    f"(already loaded from {seen_machine_ids[machine_id]})."
                )
            seen_machine_ids[machine_id] = archive_path
            machine = _load_machine(root, manifest)
            machine["archive"] = str(archive_path)
            machines.append(machine)

    machines.sort(key=lambda item: item["machine_id"])
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    hardware_headers = [
        "Machine",
        "CPU",
        "GPU",
        "RAM (GiB)",
        "OS",
        "PyTorch",
        "CUDA",
        "MPS",
        "ONNX Runtime",
        "Profile",
        "Status",
    ]
    hardware_rows = _hardware_rows(machines)
    _write_table_pair(
        output_dir,
        "table1_hardware_software",
        "Table 1: Hardware and software matrix",
        "Hardware and software matrix per machine.",
        "tab:hardware_software",
        "lll" + "r" + "l" * 7,
        hardware_headers,
        hardware_rows,
    )

    core_headers = [
        "Machine",
        "Device",
        "Precision",
        "Batch",
        "Model",
        "Runtime",
        "Mean latency (ms)",
        "CI95 low (ms)",
        "CI95 high (ms)",
        "P50 (ms)",
        "P95 (ms)",
        "P99 (ms)",
        "Throughput (samples/s)",
        "Peak memory (MiB)",
        "Params",
        "MACs",
        "FLOPs",
    ]
    core_rows = _core_rows(machines)
    _write_table_pair(
        output_dir,
        "table2_core_evaluation",
        "Table 2: Core evaluation matrix",
        "Core evaluation matrix grouped by machine, device, precision, and "
        "model. Latency and throughput use the eager runtime baseline.",
        "tab:core_evaluation",
        "lllrl" + "l" + "r" * 11,
        core_headers,
        core_rows,
    )

    backend_headers = [
        "Machine",
        "Device",
        "Precision",
        "Batch",
        "Model",
        "Runtime",
        "Speedup vs eager",
        "Build overhead (ms)",
        "Max abs error",
        "Cosine similarity",
        "p_adj",
        "Significant",
        "Breakeven runs",
    ]
    backend_rows = _runtime_backend_rows(machines)
    _write_table_pair(
        output_dir,
        "table3_runtime_backends",
        "Table 3: Runtime backend comparison",
        "Runtime backend comparison for compile, torchscript, onnx, "
        "onnx_int8, int8, amp, fp16, and bf16 with Holm-Bonferroni adjusted "
        "significance.",
        "tab:runtime_backends",
        "lllrl" + "l" + "r" * 5 + "l" + "r",
        backend_headers,
        backend_rows,
    )

    adaptive_headers = [
        "Machine",
        "Device",
        "Model",
        "Batch",
        "Method",
        "Tol/Fixed N",
        "Trials",
        "Rel. error mean",
        "Rel. error median",
        "Warmup runs",
        "Steady runs",
        "Total runs",
        "Wall time (s)",
        "Wall time std (s)",
        "Ref. fixed N",
        "Time saved (%)",
        "Wall-clock speedup",
        "Coverage",
        "Converged",
    ]
    adaptive_rows = _adaptive_rows(machines)
    _write_table_pair(
        output_dir,
        "table4_adaptive_vs_fixed",
        "Table 4: Adaptive versus fixed stopping",
        "Adaptive and fixed-run stopping accuracy, run counts, and "
        "wall-clock speedup across tolerances.",
        "tab:adaptive_vs_fixed",
        "lllrl" + "r" * 14,
        adaptive_headers,
        adaptive_rows,
    )

    scaling_headers = [
        "Machine",
        "Device",
        "Model",
        "Max batch size",
        "Throughput scaling (samples/s)",
        "Throughput ratio",
        "Peak VRAM (MiB)",
        "Peak Throughput/GB",
        "Source",
    ]
    scaling_rows = _batch_scaling_rows(machines)
    _write_table_pair(
        output_dir,
        "table5_batch_scaling",
        "Table 5: Batch-size scaling",
        "Maximum feasible or tested batch size, throughput scaling, peak "
        "CUDA VRAM, and peak throughput per GB. Rows marked no scaling data "
        "or N/A show machines and devices where scaling sweeps were skipped.",
        "tab:batch_scaling",
        "lllrlrrrl",
        scaling_headers,
        scaling_rows,
    )

    summary = _build_summary(machines, backend_rows, adaptive_rows)
    _atomic_write_json(output_dir / "paper_summary.json", summary)
    (output_dir / "paper_summary.md").write_text(
        _summary_markdown(summary), encoding="utf-8"
    )

    print(f"Merged {len(machines)} machine archive(s) into {output_dir}")
    print(f"  table1_hardware_software: {len(hardware_rows)} rows")
    print(f"  table2_core_evaluation: {len(core_rows)} rows")
    print(f"  table3_runtime_backends: {len(backend_rows)} rows")
    print(f"  table4_adaptive_vs_fixed: {len(adaptive_rows)} rows")
    print(f"  table5_batch_scaling: {len(scaling_rows)} rows")
    print("  paper_summary.json/.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
