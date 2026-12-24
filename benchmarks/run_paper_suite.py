"""Run the turnkey single-machine pteval paper benchmark suite.

This script is the plain-Python entry point that runs on each computer, one
machine at a time. It captures an environment snapshot, runs the benchmark
matrix and adaptive evaluation sequentially inside one time budget, then
writes an integrity manifest and a portable zip archive for offline merging.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_BENCH_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _BENCH_DIR.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path and _SRC_DIR.is_dir():
    sys.path.insert(0, str(_SRC_DIR))
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))

from pteval.utils import get_environment_info, mps_available  # noqa: E402

_SCHEMA_VERSION = 1
_PAPER_MODELS = (
    "resnet18,resnet50,mobilenet_v3_large,vit_b_16,"
    "transformer_encoder_6l"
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


def _sanitize_machine_id(value: str) -> str:
    text = re.sub(r"[^A-Za-z0-9._-]+", "-", str(value).strip().lower())
    text = text.strip("-._")
    return text or "machine"


def _auto_machine_id(environment: Dict[str, Any]) -> str:
    parts = [platform.node() or "host"]
    cpu_model = environment.get("cpu_model")
    if isinstance(cpu_model, str) and cpu_model.strip():
        parts.append(cpu_model.strip()[:40])
    gpu_name = environment.get("gpu_name")
    if isinstance(gpu_name, str) and gpu_name.strip():
        parts.append(gpu_name.strip()[:40])
    return _sanitize_machine_id("-".join(parts))


def _git_commit() -> Optional[str]:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    if completed.returncode != 0:
        return None
    commit = (completed.stdout or "").strip()
    return commit or None


def _total_ram_bytes() -> Optional[int]:
    try:
        system = platform.system().lower()
        if system == "linux":
            with open(
                "/proc/meminfo", "r", encoding="utf-8", errors="ignore"
            ) as handle:
                for line in handle:
                    if line.startswith("MemTotal:"):
                        fields = line.split()
                        if len(fields) >= 2:
                            return int(fields[1]) * 1024
        elif system == "darwin":
            completed = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                check=False,
            )
            value = (completed.stdout or "").strip()
            if completed.returncode == 0 and value.isdigit():
                return int(value)
        elif system == "windows":
            import ctypes

            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = _MemoryStatusEx()
            status.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(
                ctypes.byref(status)
            ):
                return int(status.ullTotalPhys)
    except Exception:
        return None
    return None


def _stage_budgets(total_s: float) -> Tuple[float, float, float, float]:
    """Split the budget into matrix, adaptive, scaling, and validation seconds."""
    total_s = max(0.0, float(total_s))
    validation_reserve = min(30.0, total_s * 0.1)
    usable = max(0.0, total_s - validation_reserve)
    matrix_s = usable * 0.55
    adaptive_s = usable * 0.25
    scaling_s = max(0.0, usable - matrix_s - adaptive_s)
    return matrix_s, adaptive_s, scaling_s, validation_reserve


def _profile_stage_args(
    profile: str, primary_device: str
) -> Tuple[List[str], List[str], List[str]]:
    if profile == "smoke":
        return ["--smoke"], ["--smoke"], ["--smoke"]
    if primary_device == "cuda":
        runtimes = [
            "eager",
            "compile",
            "torchscript",
            "onnx",
            "onnx_int8",
            "fp16",
            "bf16",
        ]
    elif primary_device == "mps":
        runtimes = ["eager", "torchscript", "fp16"]
    else:
        runtimes = [
            "eager",
            "torchscript",
            "onnx",
            "onnx_int8",
            "int8",
        ]
    matrix_args = [
        "--models",
        _PAPER_MODELS,
        "--devices",
        primary_device,
        "--precisions",
        "fp32",
        "--runtimes",
        ",".join(runtimes),
        "--batch-sizes",
        "1,16",
        "--warmup",
        "10",
        "--runs",
        "30",
    ]
    adaptive_args = [
        "--models",
        "resnet18,mobilenet_v3_large,transformer_encoder_6l",
        "--device",
        primary_device,
        "--batch-sizes",
        "1",
        "--tols",
        "0.01,0.02",
        "--fixed-runs",
        "10,25,50,100",
        "--fixed-warmup",
        "10",
        "--ground-truth-warmup",
        "30",
        "--ground-truth-runs",
        "400",
        "--trials",
        "10",
    ]
    scaling_args = [
        "--models",
        _PAPER_MODELS,
        "--device",
        primary_device,
        "--batch-sizes",
        "1,2,4,8,16,32",
        "--frequency",
        "20",
        "--warmup",
        "5",
    ]
    if primary_device == "cpu":
        scaling_args.extend(["--max-batch-size", "32"])
    return matrix_args, adaptive_args, scaling_args


def _run_stage(
    script: Path,
    stage_args: Sequence[str],
    stage_output_dir: Path,
    budget_s: float,
    resume: bool,
) -> Dict[str, Any]:
    command = [
        sys.executable,
        str(script),
        *stage_args,
        "--output-dir",
        str(stage_output_dir),
        "--time-budget-s",
        f"{max(0.0, budget_s):.3f}",
    ]
    if resume:
        command.append("--resume")
    started = time.monotonic()
    completed = subprocess.run(command, check=False)
    return {
        "command": command,
        "exit_code": int(completed.returncode),
        "duration_s": round(time.monotonic() - started, 3),
        "budget_s": round(max(0.0, budget_s), 3),
    }


def _read_json_if_exists(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _package_version(package: str) -> Optional[str]:
    try:
        from importlib import metadata
    except ImportError:
        return None
    try:
        return str(metadata.version(package))
    except Exception:
        return None


def _git_dirty() -> Optional[bool]:
    try:
        completed = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    if completed.returncode != 0:
        return None
    return bool((completed.stdout or "").strip())


def _torch_interop_threads() -> Optional[int]:
    try:
        import torch

        return int(torch.get_num_interop_threads())
    except Exception:
        return None


def _collect_budget_skipped(machine_dir: Path) -> Tuple[List[Any], bool]:
    skipped: List[Any] = []
    budget_reached = False
    matrix_payload = _read_json_if_exists(
        machine_dir / "matrix" / "raw_results.json"
    )
    matrix_meta = matrix_payload.get("metadata")
    if isinstance(matrix_meta, dict):
        if matrix_meta.get("budget_reached") is True:
            budget_reached = True
        items = matrix_meta.get("skipped_cells")
        if isinstance(items, list):
            skipped.extend(
                {"stage": "matrix", **item}
                if isinstance(item, dict)
                else {"stage": "matrix", "item": item}
                for item in items
            )
    adaptive_payload = _read_json_if_exists(
        machine_dir / "adaptive" / "adaptive_eval_results.json"
    )
    adaptive_meta = adaptive_payload.get("metadata")
    if isinstance(adaptive_meta, dict):
        if adaptive_meta.get("budget_reached") is True:
            budget_reached = True
        for key in ("skipped_cells", "skipped_trials"):
            items = adaptive_meta.get(key)
            if isinstance(items, list):
                skipped.extend(
                    {"stage": "adaptive", "kind": key, **item}
                    if isinstance(item, dict)
                    else {"stage": "adaptive", "kind": key, "item": item}
                    for item in items
                )
    scaling_payload = _read_json_if_exists(
        machine_dir / "scaling" / "scaling_results.json"
    )
    scaling_meta = scaling_payload.get("metadata")
    if isinstance(scaling_meta, dict):
        if scaling_meta.get("budget_reached") is True:
            budget_reached = True
        items = scaling_meta.get("skipped_models")
        if isinstance(items, list):
            skipped.extend(
                {"stage": "scaling", "kind": "skipped_models", **item}
                if isinstance(item, dict)
                else {
                    "stage": "scaling",
                    "kind": "skipped_models",
                    "item": item,
                }
                for item in items
            )
    return skipped, budget_reached


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_manifest(
    machine_dir: Path,
    machine_id: str,
    profile: str,
    started_at: str,
    finished_at: str,
    completion_status: str,
    stages: Dict[str, Any],
    budget_skipped: List[Any],
    budget_plan: Optional[Dict[str, float]] = None,
    budget_reached: bool = False,
) -> Dict[str, Any]:
    files: Dict[str, Dict[str, Any]] = {}
    for path in sorted(machine_dir.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(machine_dir).as_posix()
        if relative == "manifest.json":
            continue
        files[relative] = {
            "sha256": _sha256_file(path),
            "bytes": path.stat().st_size,
        }
    manifest = {
        "schema_version": _SCHEMA_VERSION,
        "machine_id": machine_id,
        "profile": profile,
        "started_at_utc": started_at,
        "finished_at_utc": finished_at,
        "completion_status": completion_status,
        "stages": stages,
        "budget_plan": budget_plan or {},
        "budget_reached": bool(budget_reached),
        "budget_skipped": budget_skipped,
        "files": files,
        "checksums": {
            relative: entry["sha256"]
            for relative, entry in files.items()
        },
    }
    _atomic_write_json(machine_dir / "manifest.json", manifest)
    return manifest


def _zip_machine_dir(machine_dir: Path, zip_path: Path, machine_id: str) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = zip_path.with_name(zip_path.name + ".tmp")
    try:
        with zipfile.ZipFile(
            tmp_path, "w", compression=zipfile.ZIP_DEFLATED
        ) as archive:
            for path in sorted(machine_dir.rglob("*")):
                if not path.is_file():
                    continue
                arcname = (
                    Path(machine_id) / path.relative_to(machine_dir)
                ).as_posix()
                archive.write(path, arcname)
        os.replace(tmp_path, zip_path)
    except BaseException:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        raise


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the turnkey single-machine pteval paper benchmark suite."
        )
    )
    parser.add_argument(
        "--machine-id",
        default=None,
        help=(
            "Machine identifier used in the results folder and manifest. "
            "Defaults to a sanitized hostname and hardware identifier."
        ),
    )
    parser.add_argument(
        "--profile",
        choices=("paper_fast", "smoke"),
        default="paper_fast",
        help=(
            "Benchmark profile. paper_fast is the 15-minute default; smoke "
            "is a sub-minute dry run."
        ),
    )
    parser.add_argument(
        "--time-budget-min",
        dest="time_budget_min",
        type=float,
        default=15.0,
        help="Total soft time budget in minutes. Defaults to 15.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Forward --resume to all benchmark stages.",
    )
    parser.add_argument(
        "--output-dir",
        default="benchmarks/results",
        help="Root results directory. Defaults to benchmarks/results.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if not math.isfinite(args.time_budget_min) or args.time_budget_min <= 0:
        parser.error("--time-budget-min must be a finite number > 0.")

    started_at = datetime.now(timezone.utc).isoformat()
    started_monotonic = time.monotonic()
    total_budget_s = float(args.time_budget_min) * 60.0
    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    try:
        environment = get_environment_info()
    except Exception:
        environment = {}
    if args.machine_id and str(args.machine_id).strip():
        machine_id = _sanitize_machine_id(str(args.machine_id))
    else:
        machine_id = _auto_machine_id(environment)
    machine_dir = output_root / machine_id
    machine_dir.mkdir(parents=True, exist_ok=True)
    matrix_dir = machine_dir / "matrix"
    adaptive_dir = machine_dir / "adaptive"
    scaling_dir = machine_dir / "scaling"

    machine_info: Dict[str, Any] = dict(environment)
    machine_info.update(
        {
            "machine_id": machine_id,
            "profile": args.profile,
            "generated_at_utc": started_at,
            "git_commit": _git_commit(),
            "git_dirty": _git_dirty(),
            "hostname": platform.node(),
            "ram_bytes": _total_ram_bytes(),
            "mps_available": bool(mps_available()),
            "torch_num_interop_threads": _torch_interop_threads(),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            "torchvision_version": _package_version("torchvision"),
            "timm_version": _package_version("timm"),
        }
    )
    _atomic_write_json(machine_dir / "machine_info.json", machine_info)

    (
        matrix_plan,
        adaptive_plan,
        scaling_plan,
        validation_reserve,
    ) = _stage_budgets(total_budget_s)
    deadline = started_monotonic + total_budget_s
    if environment.get("cuda_available"):
        primary_device = "cuda"
    elif machine_info.get("mps_available"):
        primary_device = "mps"
    else:
        primary_device = "cpu"
    matrix_args, adaptive_args, scaling_args = _profile_stage_args(
        args.profile, primary_device
    )

    stages: Dict[str, Any] = {}
    remaining_before_matrix = max(
        0.0, deadline - time.monotonic() - validation_reserve
    )
    matrix_budget = min(matrix_plan, remaining_before_matrix)
    stages["matrix"] = _run_stage(
        _BENCH_DIR / "run_matrix.py",
        matrix_args,
        matrix_dir,
        matrix_budget,
        bool(args.resume),
    )

    remaining_before_adaptive = max(
        0.0, deadline - time.monotonic() - validation_reserve
    )
    matrix_leftover = max(
        0.0, matrix_plan - float(stages["matrix"]["duration_s"])
    )
    adaptive_budget = min(
        adaptive_plan + matrix_leftover, remaining_before_adaptive
    )
    stages["adaptive"] = _run_stage(
        _BENCH_DIR / "eval_adaptive.py",
        adaptive_args,
        adaptive_dir,
        adaptive_budget,
        bool(args.resume),
    )

    remaining_before_scaling = max(
        0.0, deadline - time.monotonic() - validation_reserve
    )
    adaptive_leftover = max(
        0.0, adaptive_plan - float(stages["adaptive"]["duration_s"])
    )
    scaling_budget = min(
        scaling_plan + matrix_leftover + adaptive_leftover,
        remaining_before_scaling,
    )
    stages["scaling"] = _run_stage(
        _BENCH_DIR / "run_scaling.py",
        scaling_args,
        scaling_dir,
        scaling_budget,
        bool(args.resume),
    )

    budget_skipped, budget_reached = _collect_budget_skipped(machine_dir)
    stage_failed = any(
        int(stage.get("exit_code", 0)) != 0 for stage in stages.values()
    )
    if stage_failed:
        completion_status = "failed"
    elif budget_reached:
        completion_status = "budget_reached"
    else:
        completion_status = "complete"
    finished_at = datetime.now(timezone.utc).isoformat()
    manifest = _write_manifest(
        machine_dir,
        machine_id,
        args.profile,
        started_at,
        finished_at,
        completion_status,
        stages,
        budget_skipped,
        budget_plan={
            "matrix_s": round(matrix_plan, 3),
            "adaptive_s": round(adaptive_plan, 3),
            "scaling_s": round(scaling_plan, 3),
            "validation_reserve_s": round(validation_reserve, 3),
        },
        budget_reached=budget_reached,
    )
    zip_path = output_root / f"{machine_id}.zip"
    _zip_machine_dir(machine_dir, zip_path, machine_id)
    from merge_results import _verify_and_extract

    try:
        with tempfile.TemporaryDirectory(prefix="pteval_selfcheck_") as tmp:
            _verify_and_extract(zip_path, Path(tmp) / "archive")
    except ValueError as exc:
        print(f"Archive self-check failed: {exc}", file=sys.stderr)
        return 1

    print(f"Machine: {machine_id}")
    print(f"Profile: {args.profile}")
    print(f"Completion status: {completion_status}")
    print(f"Manifest files: {len(manifest['files'])}")
    print(f"Archive: {zip_path}")
    print(f"Elapsed wall time: {time.monotonic() - started_monotonic:.1f} s")
    return 0 if completion_status != "failed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
