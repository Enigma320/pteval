from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import random
import re
import subprocess
import sys
import zipfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

_REPO_ROOT = Path(__file__).resolve().parents[1]
_BENCH_DIR = _REPO_ROOT / "benchmarks"


def _load_benchmark_module(name: str):
    script = _BENCH_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(
        f"pteval_benchmark_{name}_test", str(script)
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, script


def _fake_registry(names=("model_a", "model_b")) -> Dict[str, Any]:
    def model_fn():
        return nn.Linear(4, 2), "torch_nn"

    return {
        name: (model_fn, lambda batch_size: (batch_size, 4), "cnn", True)
        for name in names
    }


def _fake_compare_result(
    runtimes: List[str], adaptive: bool = False
) -> Dict[str, Any]:
    latency = {name: 2.0 + index for index, name in enumerate(runtimes)}
    result: Dict[str, Any] = {
        "size": {name: 12 for name in runtimes},
        "inf_cpu": latency,
        "inf_cpu_std": {name: 0.1 for name in runtimes},
        "inf_cpu_p50": latency,
        "inf_cpu_p95": {name: value * 1.1 for name, value in latency.items()},
        "inf_cpu_p99": {name: value * 1.2 for name, value in latency.items()},
        "inf_cpu_ci95_low": {
            name: value * 0.9 for name, value in latency.items()
        },
        "inf_cpu_ci95_high": {
            name: value * 1.1 for name, value in latency.items()
        },
        "inf_cpu_tail_ratio": {name: 1.1 for name in runtimes},
        "throughput_cpu": {name: 100.0 for name in runtimes},
        "speedup": {
            name: 1.0 if name == "eager" else 1.5 for name in runtimes
        },
        "p_value": {name: 0.01 for name in runtimes},
        "significant": {name: name != "eager" for name in runtimes},
        "p_value_adj": {
            name: 1.0 if name == "eager" else 0.02 for name in runtimes
        },
        "significant_adj": {name: name != "eager" for name in runtimes},
        "p_value_mann_whitney": {name: 0.01 for name in runtimes},
        "significant_mann_whitney": {
            name: name != "eager" for name in runtimes
        },
        "p_value_mann_whitney_adj": {
            name: 1.0 if name == "eager" else 0.03 for name in runtimes
        },
        "significant_mann_whitney_adj": {
            name: name != "eager" for name in runtimes
        },
        "n_total": {name: 10 for name in runtimes},
        "n_retained": {name: 8 for name in runtimes},
        "compile_overhead_ms": {
            name: None if name == "eager" else 5.0 for name in runtimes
        },
        "breakeven_runs": {
            name: None if name == "eager" else 3 for name in runtimes
        },
        "max_abs_err": {name: 0.0 for name in runtimes},
        "mean_abs_err": {name: 0.0 for name in runtimes},
        "cosine_sim": {name: 1.0 for name in runtimes},
        "top1_match": {name: 1.0 for name in runtimes},
    }
    if adaptive:
        result["adaptive"] = {
            name: {
                "warmup_runs": 2,
                "steady_runs": 5,
                "total_runs": 7,
                "converged": True,
                "relative_half_width": 0.01,
            }
            for name in runtimes
        }
    return result


@contextmanager
def _patch_run_matrix(
    module: Any,
    built: List[str],
    compare_calls: List[List[str]],
    isolated: bool = True,
) -> Iterator[None]:
    def fake_build(model_name, spec, batch_size, precision, seed):
        del spec, precision, seed
        built.append(model_name)
        return (
            nn.Linear(4, 2),
            torch.randn(batch_size, 4),
            "cnn",
            "torch_nn",
        )

    def fake_compare(
        model,
        inputs,
        runtimes,
        device,
        warmup,
        runs,
        adaptive=False,
        tol=0.01,
        host_failures=None,
    ):
        del model, inputs, device, warmup, runs, tol, host_failures
        runtimes_list = list(runtimes)
        compare_calls.append(runtimes_list)
        return (
            _fake_compare_result(runtimes_list, adaptive=adaptive),
            {},
            isolated,
        )

    with patch.object(
        module, "get_model_registry", return_value=_fake_registry()
    ), patch.object(
        module, "_build_model_and_input", side_effect=fake_build
    ), patch.object(
        module, "_compare_with_fallback", side_effect=fake_compare
    ), patch.object(
        module, "_measure_macs", return_value=None
    ), patch.object(
        module, "get_environment_info", return_value={"cpu_count": 4}
    ):
        yield


def test_run_matrix_models_resume_budget_adjusted_fields_and_compat(tmp_path):
    module, _script = _load_benchmark_module("run_matrix")

    built: List[str] = []
    compare_calls: List[List[str]] = []
    subset_dir = tmp_path / "subset"
    with _patch_run_matrix(module, built, compare_calls, isolated=True):
        args = module._parse_args(
            [
                "--models",
                "model_b",
                "--batch-sizes",
                "1",
                "--warmup",
                "1",
                "--runs",
                "2",
                "--runtimes",
                "eager,torchscript",
                "--output-dir",
                str(subset_dir),
            ]
        )
        assert module._run(args) == 0
    assert built == ["model_b"]
    payload = json.loads(
        (subset_dir / "raw_results.json").read_text(encoding="utf-8")
    )
    assert payload["metadata"]["config"]["models"] == ["model_b"]
    assert payload["metadata"]["config"]["resume"] is False
    assert payload["metadata"]["config"]["time_budget_s"] is None
    assert len(payload["results"]) == 1
    record = payload["results"][0]
    assert record["model"] == "model_b"
    assert record["runtime_status"] == {"eager": "ok", "torchscript": "ok"}
    assert record["p_value_adj"]["torchscript"] == pytest.approx(0.02)
    assert record["significant_adj"]["torchscript"] is True
    assert record["p_value_mann_whitney_adj"]["torchscript"] == pytest.approx(
        0.03
    )
    assert record["significant_mann_whitney_adj"]["torchscript"] is True
    assert record["fallback_isolated_runtimes"] is True

    built.clear()
    compare_calls.clear()
    resume_dir = tmp_path / "resume"
    with _patch_run_matrix(module, built, compare_calls, isolated=False):
        args = module._parse_args(
            [
                "--models",
                "model_a",
                "--batch-sizes",
                "1,2",
                "--warmup",
                "1",
                "--runs",
                "2",
                "--runtimes",
                "eager",
                "--output-dir",
                str(resume_dir),
            ]
        )
        assert module._run(args) == 0
        assert len(compare_calls) == 2
        assert len(built) == 2
        built.clear()
        compare_calls.clear()
        resumed_args = module._parse_args(
            [
                "--models",
                "model_a",
                "--batch-sizes",
                "1,2",
                "--warmup",
                "1",
                "--runs",
                "2",
                "--runtimes",
                "eager",
                "--resume",
                "--output-dir",
                str(resume_dir),
            ]
        )
        assert module._run(resumed_args) == 0
    assert built == []
    assert compare_calls == []
    resumed_payload = json.loads(
        (resume_dir / "raw_results.json").read_text(encoding="utf-8")
    )
    assert resumed_payload["metadata"]["config"]["resume"] is True
    assert len(resumed_payload["results"]) == 2

    built.clear()
    compare_calls.clear()
    budget_dir = tmp_path / "budget"
    ticks = [0.0, 0.0, 100.0, 100.0]

    def fake_monotonic():
        return ticks.pop(0) if ticks else 100.0

    with _patch_run_matrix(module, built, compare_calls, isolated=False):
        budget_args = module._parse_args(
            [
                "--models",
                "model_a",
                "--batch-sizes",
                "1,2",
                "--warmup",
                "1",
                "--runs",
                "2",
                "--runtimes",
                "eager",
                "--time-budget-s",
                "10",
                "--output-dir",
                str(budget_dir),
            ]
        )
        with patch.object(
            module.time, "monotonic", side_effect=fake_monotonic
        ):
            assert module._run(budget_args) == 0
    budget_payload = json.loads(
        (budget_dir / "raw_results.json").read_text(encoding="utf-8")
    )
    assert budget_payload["metadata"]["budget_reached"] is True
    assert budget_payload["metadata"]["skipped_cells"] == [
        {
            "device": "cpu",
            "precision": "fp32",
            "batch_size": 2,
            "reason": "time_budget",
        }
    ]
    assert budget_payload["metadata"]["config"]["budget_reached"] is True
    assert budget_payload["metadata"]["config"]["skipped_cells"] == [
        {
            "device": "cpu",
            "precision": "fp32",
            "batch_size": 2,
            "reason": "time_budget",
        }
    ]
    assert len(budget_payload["results"]) == 1
    assert budget_payload["results"][0]["batch_size"] == 1
    assert (budget_dir / "raw_cpu_fp32_bs1.json").is_file()

    built.clear()
    compare_calls.clear()
    compat_dir = tmp_path / "compat"
    old_args = argparse.Namespace(
        smoke=True,
        strict_models=None,
        devices=["cpu"],
        runtimes="eager",
        batch_sizes=[1],
        precisions=["fp32"],
        warmup=1,
        runs=2,
        seed=1,
        adaptive=False,
        tol=0.01,
        output_dir=str(compat_dir),
    )
    with _patch_run_matrix(module, built, compare_calls, isolated=False):
        assert module._run(old_args) == 0
    compat_payload = json.loads(
        (compat_dir / "raw_results.json").read_text(encoding="utf-8")
    )
    assert compat_payload["metadata"]["config"]["resume"] is False
    assert compat_payload["metadata"]["config"]["time_budget_s"] is None
    assert len(compat_payload["results"]) == 2
    assert {row["model"] for row in compat_payload["results"]} == {
        "model_a",
        "model_b",
    }


@contextmanager
def _install_eval_fake_models(module: Any) -> Iterator[None]:
    def fake_select(smoke, requested):
        del smoke, requested
        return [("fake_model", (None, None, "cnn", True))]

    def fake_build(model_name, spec, batch_size, seed):
        del model_name, spec, seed
        return (
            nn.Linear(4, 2),
            torch.randn(batch_size, 4),
            "cnn",
            "torch_nn",
        )

    with patch.object(module, "_select_models", side_effect=fake_select), patch.object(
        module, "_build_model_and_inputs", side_effect=fake_build
    ):
        yield


@contextmanager
def _patch_eval_timing(module: Any, calls: Dict[str, int]) -> Iterator[None]:
    def fake_ground_truth(model, inputs, device, runs, warmup):
        del model, inputs, device
        calls["gt"] += 1
        return {
            "median_ms": 1.0,
            "mean_ms": 1.0,
            "timed_runs": runs,
            "warmup_runs": warmup,
            "wall_time_s": 0.01,
        }

    def fake_fixed(model, inputs, device, warmup, runs, trial_seed):
        del model, inputs, device
        calls["fixed"] += 1
        noise = (trial_seed % 7) / 1000.0
        return {
            "method": "fixed",
            "fixed_runs": runs,
            "tol": None,
            "total_runs": warmup + runs,
            "wall_time_s": 0.01 + noise,
            "estimate_ms": 1.0,
            "ci_low_ms": 0.9,
            "ci_high_ms": 1.1,
            "converged": None,
            "stopped_reason": None,
        }

    def fake_adaptive(model, inputs, device, tol, trial_seed, smoke):
        del model, inputs, device, smoke
        calls["adaptive"] += 1
        noise = (trial_seed % 5) / 1000.0
        return {
            "method": "adaptive",
            "fixed_runs": None,
            "tol": tol,
            "total_runs": 20,
            "wall_time_s": 0.02 + noise,
            "estimate_ms": 1.0 + tol,
            "ci_low_ms": 0.95,
            "ci_high_ms": 1.0 + tol,
            "converged": True,
            "stopped_reason": "tol_reached",
            "warmup_runs": 8,
            "steady_runs": 12,
            "relative_half_width": 0.01,
        }

    with patch.object(
        module, "_measure_ground_truth", side_effect=fake_ground_truth
    ), patch.object(
        module, "_run_fixed_trial", side_effect=fake_fixed
    ), patch.object(
        module, "_run_adaptive_trial", side_effect=fake_adaptive
    ):
        yield


def test_effective_precisions_skips_cuda_bf16_when_unsupported():
    module, _script = _load_benchmark_module("run_matrix")
    with patch.object(
        module.torch.cuda, "is_bf16_supported", return_value=False, create=True
    ), patch.object(module.logging, "warning") as warning:
        assert module._effective_precisions(None, "cuda", False) == [
            "fp32",
            "fp16",
        ]
        assert module._effective_precisions(
            ["fp32", "bf16"], "cuda", False
        ) == ["fp32"]
    logged = [str(call.args) for call in warning.call_args_list]
    assert any("bf16" in message for message in logged)
    with patch.object(
        module.torch.cuda, "is_bf16_supported", return_value=True, create=True
    ):
        assert module._effective_precisions(None, "cuda", False) == [
            "fp32",
            "fp16",
            "bf16",
        ]
    assert module._effective_precisions(None, "cpu", False) == ["fp32"]


def test_compare_with_fallback_prunes_and_runs_one_joint_comparison():
    module, _script = _load_benchmark_module("run_matrix")
    calls: List[List[str]] = []
    joint_result = {"marker": "joint"}

    def fake_compare(
        model, inputs, runtimes, device, warmup, runs, adaptive=False, tol=0.01
    ):
        del model, inputs, device, warmup, runs, adaptive, tol
        runtime_list = list(runtimes)
        calls.append(runtime_list)
        if "compile" in runtime_list and len(runtime_list) > 1:
            raise RuntimeError("Triton is not available")
        if len(runtime_list) > 1:
            return joint_result
        return {"marker": "eager"}

    with patch.object(module, "_compare_once", side_effect=fake_compare):
        result, skipped, isolated = module._compare_with_fallback(
            nn.Linear(4, 2),
            torch.randn(1, 4),
            ("eager", "compile", "torchscript", "onnx"),
            "cpu",
            1,
            2,
        )
    assert result is joint_result
    assert isolated is False
    assert set(skipped) == {"compile"}
    assert calls == [
        ["eager", "compile", "torchscript", "onnx"],
        ["eager", "compile"],
        ["eager", "torchscript"],
        ["eager", "onnx"],
        ["eager", "torchscript", "onnx"],
    ]


def test_recompute_holm_adjusted_across_merged_runtimes():
    module, _script = _load_benchmark_module("run_matrix")
    merged: Dict[str, Any] = {
        "p_value": {"eager": 1.0, "a": 0.01, "b": 0.04},
        "p_value_adj": {"eager": 1.0, "a": 0.01, "b": 0.04},
        "significant_adj": {"eager": False, "a": True, "b": True},
        "p_value_mann_whitney": {"eager": 1.0, "a": 0.02, "b": 0.03},
        "p_value_mann_whitney_adj": {
            "eager": 1.0,
            "a": 0.02,
            "b": 0.03,
        },
        "significant_mann_whitney_adj": {
            "eager": False,
            "a": True,
            "b": True,
        },
    }
    module._recompute_holm_adjusted(merged)
    assert merged["p_value_adj"]["a"] == pytest.approx(0.02)
    assert merged["p_value_adj"]["b"] == pytest.approx(0.04)
    assert merged["p_value_mann_whitney_adj"]["a"] == pytest.approx(0.04)
    assert merged["p_value_mann_whitney_adj"]["b"] == pytest.approx(0.04)
    assert merged["significant_mann_whitney_adj"]["a"] is True
    assert merged["significant_mann_whitney_adj"]["b"] is True


def test_eval_adaptive_order_resume_budget_and_summary(tmp_path):
    module, _script = _load_benchmark_module("eval_adaptive")
    calls = {"gt": 0, "fixed": 0, "adaptive": 0}
    run_one = tmp_path / "run_one"
    run_two = tmp_path / "run_two"
    with _install_eval_fake_models(module), _patch_eval_timing(module, calls):
        args_one = module._parse_args(
            ["--smoke", "--output-dir", str(run_one)]
        )
        args_one.trials = 4
        assert module._run(args_one) == 0
        args_two = module._parse_args(
            ["--smoke", "--output-dir", str(run_two)]
        )
        args_two.trials = 4
        assert module._run(args_two) == 0
    payload_one = json.loads(
        (run_one / "adaptive_eval_results.json").read_text(encoding="utf-8")
    )
    payload_two = json.loads(
        (run_two / "adaptive_eval_results.json").read_text(encoding="utf-8")
    )
    expected_orders = []
    for trial in range(4):
        rng = random.Random(
            module._seed_for(42, "fake_model", 1, trial)
        )
        blocks = ["fixed", "adaptive"]
        rng.shuffle(blocks)
        expected_orders.append(f"{blocks[0]}_first")
    orders_one = []
    orders_two = []
    for trial in range(4):
        records_one = [
            row for row in payload_one["trials"] if row["trial"] == trial
        ]
        records_two = [
            row for row in payload_two["trials"] if row["trial"] == trial
        ]
        assert len({row["block_order"] for row in records_one}) == 1
        orders_one.append(records_one[0]["block_order"])
        orders_two.append(records_two[0]["block_order"])
    assert orders_one == expected_orders
    assert orders_two == expected_orders
    assert set(orders_one) == {"adaptive_first", "fixed_first"}
    assert payload_one["metadata"]["environment"]["torch_version"] == (
        torch.__version__
    )
    for key in ("cpu_count", "python_version", "os"):
        assert key in payload_one["metadata"]["environment"]
    summary = payload_one["summary"]
    assert summary
    for key in (
        "warmup_runs_mean",
        "steady_runs_mean",
        "wall_time_s_std",
        "relative_error_median",
    ):
        assert all(key in row for row in summary)
    adaptive_rows = [row for row in summary if row["method"] == "adaptive"]
    fixed_rows = [row for row in summary if row["method"] == "fixed"]
    assert adaptive_rows and fixed_rows
    row_adapt = next(
        row for row in adaptive_rows if row["tol"] == pytest.approx(0.02)
    )
    assert row_adapt["warmup_runs_mean"] == pytest.approx(8.0)
    assert row_adapt["steady_runs_mean"] == pytest.approx(12.0)
    assert row_adapt["relative_error_median"] == pytest.approx(0.02)
    assert row_adapt["wall_time_s_std"] is not None
    assert row_adapt["wall_time_s_std"] >= 0.0
    assert all(row["warmup_runs_mean"] is None for row in fixed_rows)
    assert all(row["steady_runs_mean"] is None for row in fixed_rows)

    calls_resume = {"gt": 0, "fixed": 0, "adaptive": 0}
    with _install_eval_fake_models(module), _patch_eval_timing(
        module, calls_resume
    ):
        args_resume = module._parse_args(
            ["--smoke", "--resume", "--output-dir", str(run_one)]
        )
        assert module._run(args_resume) == 0
    assert calls_resume == {"gt": 0, "fixed": 0, "adaptive": 0}
    resumed_payload = json.loads(
        (run_one / "adaptive_eval_results.json").read_text(encoding="utf-8")
    )
    assert resumed_payload["metadata"]["resume"] is True
    assert len(resumed_payload["trials"]) == len(payload_one["trials"])

    budget_calls = {"gt": 0, "fixed": 0, "adaptive": 0}
    budget_dir = tmp_path / "budget"
    ticks = [0.0, 0.0, 0.0, 100.0]

    def fake_monotonic():
        return ticks.pop(0) if ticks else 100.0

    with _install_eval_fake_models(module), _patch_eval_timing(
        module, budget_calls
    ):
        budget_args = module._parse_args(
            [
                "--smoke",
                "--time-budget-s",
                "10",
                "--output-dir",
                str(budget_dir),
            ]
        )
        budget_args.trials = 2
        with patch.object(
            module.time, "monotonic", side_effect=fake_monotonic
        ):
            assert module._run(budget_args) == 0
    budget_payload = json.loads(
        (budget_dir / "adaptive_eval_results.json").read_text(encoding="utf-8")
    )
    assert budget_payload["metadata"]["budget_reached"] is True
    assert budget_payload["metadata"]["skipped_trials"] == [
        {
            "model": "fake_model",
            "batch_size": 1,
            "trial": 1,
            "reason": "time_budget",
        }
    ]
    assert len(budget_payload["ground_truth"]) == 1
    assert len(budget_payload["trials"]) == 4
    assert budget_calls == {"gt": 1, "fixed": 2, "adaptive": 2}


def _synthetic_matrix_record(batch_size: int) -> Dict[str, Any]:
    runtimes = ["eager", "compile", "torchscript", "onnx"]
    latency = {}
    for index, runtime in enumerate(runtimes):
        value = 2.0 + index * 0.2
        latency[runtime] = {
            "mean_ms": value,
            "std_ms": 0.1,
            "p50_ms": value,
            "p95_ms": value * 1.1,
            "p99_ms": value * 1.2,
            "ci95_low_ms": value * 0.9,
            "ci95_high_ms": value * 1.1,
            "tail_ratio": 1.1,
        }
    return {
        "model": "smoke_cnn",
        "family": "cnn",
        "model_source": "torch_nn",
        "num_params": 1000,
        "num_macs": None,
        "device": "cpu",
        "precision": "fp32",
        "precision_mode": "float32",
        "batch_size": batch_size,
        "runtime_status": {runtime: "ok" for runtime in runtimes},
        "latency": latency,
        "throughput": {
            runtime: 100.0 * batch_size / (2.0 + index * 0.2)
            for index, runtime in enumerate(runtimes)
        },
        "speedup": {
            "eager": 1.0,
            "compile": 1.4,
            "torchscript": 1.2,
            "onnx": 1.1,
        },
        "size_bytes": {runtime: 4096 for runtime in runtimes},
        "p_value": {
            "eager": 1.0,
            "compile": 0.01,
            "torchscript": 0.02,
            "onnx": 0.2,
        },
        "significant": {
            "eager": False,
            "compile": True,
            "torchscript": True,
            "onnx": False,
        },
        "p_value_adj": {
            "eager": 1.0,
            "compile": 0.03,
            "torchscript": 0.04,
            "onnx": 0.2,
        },
        "significant_adj": {
            "eager": False,
            "compile": True,
            "torchscript": True,
            "onnx": False,
        },
        "p_value_mann_whitney": {
            "eager": 1.0,
            "compile": 0.01,
            "torchscript": 0.02,
            "onnx": 0.2,
        },
        "significant_mann_whitney": {
            "eager": False,
            "compile": True,
            "torchscript": True,
            "onnx": False,
        },
        "p_value_mann_whitney_adj": {
            "eager": 1.0,
            "compile": 0.03,
            "torchscript": 0.04,
            "onnx": 0.2,
        },
        "significant_mann_whitney_adj": {
            "eager": False,
            "compile": True,
            "torchscript": True,
            "onnx": False,
        },
        "n_total": {runtime: 10 for runtime in runtimes},
        "n_retained": {runtime: 8 for runtime in runtimes},
        "compile_overhead_ms": {
            "eager": None,
            "compile": 12.5,
            "torchscript": 2.5,
            "onnx": 6.0,
        },
        "breakeven_runs": {
            "eager": None,
            "compile": 20,
            "torchscript": 10,
            "onnx": 15,
        },
        "fallback_isolated_runtimes": False,
        "peak_gpu_mem_bytes": None,
        "drift": {
            runtime: {
                "max_abs_err": 0.0,
                "mean_abs_err": 0.0,
                "cosine_sim": 1.0,
                "top1_match": 1.0,
            }
            for runtime in runtimes
        },
    }


def _synthetic_adaptive_payload() -> Dict[str, Any]:
    return {
        "metadata": {
            "device": "cpu",
            "models": ["smoke_cnn"],
            "skipped_cells": [],
            "skipped_trials": [],
        },
        "ground_truth": [],
        "trials": [],
        "summary": [
            {
                "model": "smoke_cnn",
                "batch_size": 1,
                "method": "fixed",
                "fixed_runs": 25,
                "tol": None,
                "trials": 2,
                "total_runs_mean": 30.0,
                "warmup_runs_mean": None,
                "steady_runs_mean": None,
                "wall_time_s_mean": 0.04,
                "wall_time_s_std": 0.002,
                "relative_error_mean": 0.01,
                "relative_error_median": 0.01,
                "coverage_rate": 1.0,
                "time_saved_pct": {"25": 0.0},
                "run_reduction_pct": {"25": 0.0},
                "converged_rate": None,
            },
            {
                "model": "smoke_cnn",
                "batch_size": 1,
                "method": "adaptive",
                "fixed_runs": None,
                "tol": 0.02,
                "trials": 2,
                "total_runs_mean": 20.0,
                "warmup_runs_mean": 8.0,
                "steady_runs_mean": 12.0,
                "wall_time_s_mean": 0.03,
                "wall_time_s_std": 0.001,
                "relative_error_mean": 0.015,
                "relative_error_median": 0.015,
                "coverage_rate": 1.0,
                "time_saved_pct": {"25": 25.0},
                "run_reduction_pct": {"25": 33.3},
                "converged_rate": 1.0,
            },
        ],
    }


def _write_machine_archive(
    base_dir: Path,
    machine_id: str,
    *,
    tamper: bool = False,
    archive_name: str = "",
    matrix_record: Optional[Dict[str, Any]] = None,
    adaptive_payload: Optional[Dict[str, Any]] = None,
    scaling_entries: Optional[List[Dict[str, Any]]] = None,
    extra_file: bool = False,
) -> Path:
    root = base_dir / machine_id
    files: Dict[str, Any] = {
        "machine_info.json": {
            "machine_id": machine_id,
            "pteval_version": "1.3.1",
            "python_version": "3.8.6",
            "os": "TestOS",
            "cpu_model": "Test CPU",
            "cpu_count": 4,
            "torch_version": torch.__version__,
            "cuda_available": False,
            "gpu_name": None,
            "ram_bytes": 16 * 1024**3,
            "mps_available": False,
            "profile": "smoke",
        },
        "matrix/raw_results.json": {
            "metadata": {
                "config": {"smoke": True},
                "environment": {
                    "pteval_version": "1.3.1",
                    "device": "cpu",
                    "python_version": "3.8.6",
                },
            },
            "results": [matrix_record or _synthetic_matrix_record(1)],
        },
        "adaptive/adaptive_eval_results.json": (
            adaptive_payload or _synthetic_adaptive_payload()
        ),
        "scaling/scaling_results.json": {
            "results": (
                scaling_entries
                if scaling_entries is not None
                else [
                    {
                        "model": "smoke_cnn",
                        "device": "cpu",
                        "max_batch_size": 4,
                        "max_batch_cap": 64,
                        "hit_oom_boundary": False,
                        "points": [
                            {
                                "batch_size": 1,
                                "throughput_samples_per_s": 500.0,
                                "peak_gpu_mem_bytes": 512 * 1024**2,
                                "throughput_per_gb": 500.0,
                            },
                            {
                                "batch_size": 4,
                                "throughput_samples_per_s": 1800.0,
                                "peak_gpu_mem_bytes": 1024 * 1024**2,
                                "throughput_per_gb": 1800.0,
                            },
                        ],
                    }
                ]
            )
        },
    }
    manifest_files: Dict[str, Dict[str, Any]] = {}
    for relative, payload in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        data = path.read_bytes()
        manifest_files[relative] = {
            "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data),
        }
    if extra_file:
        extra_path = root / "matrix" / "unlisted.json"
        extra_path.write_text("{}", encoding="utf-8")
    if tamper:
        manifest_files["matrix/raw_results.json"]["sha256"] = "0" * 64
    manifest = {
        "schema_version": 1,
        "machine_id": machine_id,
        "profile": "smoke",
        "completion_status": "complete",
        "budget_skipped": [],
        "files": manifest_files,
        "checksums": {
            relative: entry["sha256"]
            for relative, entry in manifest_files.items()
        },
    }
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    zip_path = base_dir / (archive_name or f"{machine_id}.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            arcname = (
                Path(machine_id) / path.relative_to(root)
            ).as_posix()
            archive.write(path, arcname)
    return zip_path


def test_aggregate_tables_include_torchscript_and_environment(tmp_path):
    module, _script = _load_benchmark_module("aggregate")
    records = [
        _synthetic_matrix_record(1),
        _synthetic_matrix_record(16),
    ]
    raw_path = tmp_path / "raw_results.json"
    raw_path.write_text(
        json.dumps(
            {
                "metadata": {
                    "config": {"precision_modes": {"cpu": {"fp32": "float32"}}},
                    "environment": {
                        "pteval_version": "1.3.1",
                        "device": "cpu",
                        "cpu_count": 4,
                        "torch_version": torch.__version__,
                    },
                },
                "results": records,
            }
        ),
        encoding="utf-8",
    )
    output_dir = tmp_path / "tables"
    assert module.main(
        [
            "--input",
            str(raw_path),
            "--output-dir",
            str(output_dir),
            "--device",
            "cpu",
            "--precision",
            "fp32",
        ]
    ) == 0
    for stem in (
        "table1_runtime_speedup",
        "table2_batch_scaling",
        "table3_compile_overhead",
        "environment_summary",
    ):
        assert (output_dir / f"{stem}.md").is_file()
        assert (output_dir / f"{stem}.tex").is_file()
    table3_md = (output_dir / "table3_compile_overhead.md").read_text(
        encoding="utf-8"
    )
    table3_tex = (output_dir / "table3_compile_overhead.tex").read_text(
        encoding="utf-8"
    )
    assert "TorchScript" in table3_md
    assert "TorchScript" in table3_tex
    assert r"\toprule" in table3_tex
    assert r"\bottomrule" in table3_tex
    table1_md = (output_dir / "table1_runtime_speedup.md").read_text(
        encoding="utf-8"
    )
    assert "p_adj" in table1_md
    assert "|" in table1_md
    env_md = (output_dir / "environment_summary.md").read_text(
        encoding="utf-8"
    )
    assert "Benchmark device" in env_md
    assert "1.3.1" in env_md


def test_merge_results_verifies_and_builds_all_tables_and_summary(tmp_path):
    module, _script = _load_benchmark_module("merge_results")
    archives_dir = tmp_path / "archives"
    zip_a = _write_machine_archive(archives_dir, "machine-a")
    zip_b = _write_machine_archive(archives_dir, "machine-b")
    merged_dir = tmp_path / "merged"
    assert module.main(
        [str(zip_a), str(zip_b), "--output-dir", str(merged_dir)]
    ) == 0
    stems = (
        "table1_hardware_software",
        "table2_core_evaluation",
        "table3_runtime_backends",
        "table4_adaptive_vs_fixed",
        "table5_batch_scaling",
    )
    for stem in stems:
        md_path = merged_dir / f"{stem}.md"
        tex_path = merged_dir / f"{stem}.tex"
        assert md_path.is_file()
        assert tex_path.is_file()
        assert md_path.read_text(encoding="utf-8").strip()
        tex_text = tex_path.read_text(encoding="utf-8")
        assert r"\toprule" in tex_text
        assert r"\bottomrule" in tex_text
        assert r"% Requires \usepackage{graphicx}" in tex_text
        assert r"\resizebox{\textwidth}{!}{" in tex_text
        assert tex_text.index(r"\resizebox{") < tex_text.index(
            r"\begin{tabular}"
        )
        assert tex_text.index(r"\end{tabular}") < tex_text.index("\n}\n")
    table3_md = (merged_dir / "table3_runtime_backends.md").read_text(
        encoding="utf-8"
    )
    assert "torchscript" in table3_md
    assert "machine-a" in table3_md
    assert "machine-b" in table3_md
    assert "Breakeven runs" in table3_md
    table4_md = (merged_dir / "table4_adaptive_vs_fixed.md").read_text(
        encoding="utf-8"
    )
    assert "Converged" in table4_md
    table5_md = (merged_dir / "table5_batch_scaling.md").read_text(
        encoding="utf-8"
    )
    assert "500.0 -> 1800.0" in table5_md
    assert ">=64" in table5_md
    assert "Peak VRAM (MiB)" in table5_md
    assert "Peak Throughput/GB" in table5_md
    assert "1024.0" in table5_md
    assert "1800.0" in table5_md
    summary_json = json.loads(
        (merged_dir / "paper_summary.json").read_text(encoding="utf-8")
    )
    assert len(summary_json["machines"]) == 2
    assert summary_json["runtime_speedup"]["overall"]["count"] > 0
    adaptive_summary = summary_json["adaptive_stopping"]
    assert adaptive_summary["trials_total"] > 0
    assert adaptive_summary["time_saved_pct"]["count"] == 2
    assert adaptive_summary["time_saved_pct"]["mean"] == pytest.approx(25.0)
    assert adaptive_summary["coverage_rate"]["count"] == 2
    assert adaptive_summary["coverage_rate"]["mean"] == pytest.approx(1.0)
    assert adaptive_summary["coverage_rate"]["min"] == pytest.approx(1.0)
    assert adaptive_summary["coverage_rate"]["max"] == pytest.approx(1.0)
    assert adaptive_summary["converged_rate"]["count"] == 2
    assert adaptive_summary["converged_rate"]["mean"] == pytest.approx(1.0)
    assert "significant_runtime_wins" in summary_json
    assert "oom_and_unsupported_notes" in summary_json
    assert summary_json["provenance_warnings"]["count"] == 0
    assert summary_json["provenance_warnings"]["warnings"] == []
    summary_md = (merged_dir / "paper_summary.md").read_text(encoding="utf-8")
    assert "# pteval paper summary" in summary_md
    assert "machine-a" in summary_md
    assert "machine-b" in summary_md

    tampered_dir = tmp_path / "tampered"
    bad_zip = _write_machine_archive(
        tampered_dir, "machine-bad", tamper=True
    )
    with pytest.raises(SystemExit, match="SHA-256 mismatch"):
        module.main(
            [str(bad_zip), "--output-dir", str(tmp_path / "bad_merged")]
        )

    duplicate_zip = archives_dir / "duplicate-a.zip"
    duplicate_zip.write_bytes(zip_a.read_bytes())
    with pytest.raises(SystemExit, match="duplicate machine_id"):
        module.main(
            [
                str(zip_a),
                str(duplicate_zip),
                "--output-dir",
                str(tmp_path / "dup_merged"),
            ]
        )


def test_run_paper_suite_smoke_end_to_end_and_resume(tmp_path):
    _module, script = _load_benchmark_module("run_paper_suite")
    output_root = tmp_path / "results"
    command = [
        sys.executable,
        str(script),
        "--machine-id",
        "testbox",
        "--profile",
        "smoke",
        "--output-dir",
        str(output_root),
    ]
    completed = subprocess.run(
        command, capture_output=True, text=True, timeout=300
    )
    assert completed.returncode == 0, completed.stderr
    machine_dir = output_root / "testbox"
    manifest_path = machine_dir / "manifest.json"
    assert (machine_dir / "machine_info.json").is_file()
    assert manifest_path.is_file()
    archive_path = output_root / "testbox.zip"
    assert archive_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["machine_id"] == "testbox"
    assert manifest["profile"] == "smoke"
    assert manifest["completion_status"] in ("complete", "budget_reached")
    assert isinstance(manifest["budget_reached"], bool)
    assert "machine_info.json" in manifest["files"]
    assert "manifest.json" not in manifest["files"]
    for relative, entry in manifest["files"].items():
        file_path = machine_dir / relative
        assert file_path.is_file()
        data = file_path.read_bytes()
        assert entry["sha256"] == hashlib.sha256(data).hexdigest()
        assert entry["bytes"] == len(data)
        assert manifest["checksums"][relative] == entry["sha256"]
    with zipfile.ZipFile(archive_path, "r") as archive:
        names = set(archive.namelist())
    assert "testbox/manifest.json" in names
    assert "testbox/machine_info.json" in names
    adaptive_before = json.loads(
        (machine_dir / "adaptive" / "adaptive_eval_results.json").read_text(
            encoding="utf-8"
        )
    )
    matrix_before = json.loads(
        (machine_dir / "matrix" / "raw_results.json").read_text(
            encoding="utf-8"
        )
    )
    assert adaptive_before["trials"]
    assert matrix_before["results"]
    assert (machine_dir / "scaling" / "scaling_results.json").is_file()
    machine_info = json.loads(
        (machine_dir / "machine_info.json").read_text(encoding="utf-8")
    )
    for key in (
        "git_dirty",
        "torch_num_interop_threads",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "torchvision_version",
        "timm_version",
    ):
        assert key in machine_info

    resume_command = command + ["--resume"]
    resumed = subprocess.run(
        resume_command, capture_output=True, text=True, timeout=300
    )
    assert resumed.returncode == 0, resumed.stderr
    resumed_manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )
    assert "--resume" in resumed_manifest["stages"]["matrix"]["command"]
    assert "--resume" in resumed_manifest["stages"]["adaptive"]["command"]
    assert "--resume" in resumed_manifest["stages"]["scaling"]["command"]
    for relative, entry in resumed_manifest["files"].items():
        file_path = machine_dir / relative
        assert file_path.is_file()
        data = file_path.read_bytes()
        assert entry["sha256"] == hashlib.sha256(data).hexdigest()
        assert entry["bytes"] == len(data)
    adaptive_after = json.loads(
        (machine_dir / "adaptive" / "adaptive_eval_results.json").read_text(
            encoding="utf-8"
        )
    )
    matrix_after = json.loads(
        (machine_dir / "matrix" / "raw_results.json").read_text(
            encoding="utf-8"
        )
    )
    assert adaptive_after["metadata"]["resume"] is True
    assert matrix_after["metadata"]["config"]["resume"] is True
    assert len(adaptive_after["trials"]) == len(adaptive_before["trials"])
    assert len(matrix_after["results"]) == len(matrix_before["results"])
    assert archive_path.is_file()


def test_packaging_excludes_benchmarks_and_keeps_torch_only_dependency():
    manifest_text = (_REPO_ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    manifest_lines = [
        line.strip()
        for line in manifest_text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    assert "prune benchmarks" in manifest_lines
    assert any(line.startswith("global-exclude") for line in manifest_lines)

    pyproject = (_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    find_section = re.search(
        r"\[tool\.setuptools\.packages\.find\](.*?)(?=\n\[|\Z)",
        pyproject,
        re.S,
    )
    assert find_section is not None
    find_text = find_section.group(1)
    assert 'where = ["src"]' in find_text
    assert 'include = ["pteval*"]' in find_text
    assert "benchmarks" not in find_text

    package_dir = re.search(
        r"\[tool\.setuptools\](.*?)(?=\n\[|\Z)", pyproject, re.S
    )
    assert package_dir is not None
    assert 'package-dir = { "" = "src" }' in package_dir.group(1)

    deps_match = re.search(
        r"^dependencies\s*=\s*\[(.*?)\]", pyproject, re.S | re.M
    )
    assert deps_match is not None
    deps = re.findall(r'"([^"]+)"', deps_match.group(1))
    assert deps == ["torch>=1.6.0"]


def test_onnx_cuda_cache_hit_allocates_without_clone():
    from types import SimpleNamespace

    from pteval.tools.runtimes import ONNXRuntimeWrapper

    class FakeIoBinding:
        def bind_input(self, **kwargs: Any) -> None:
            pass

        def bind_output(self, **kwargs: Any) -> None:
            pass

        def synchronize_inputs(self) -> None:
            pass

        def synchronize_outputs(self) -> None:
            pass

        def run_with_iobinding(self, binding: Any) -> None:
            pass

    wrapper = object.__new__(ONNXRuntimeWrapper)
    nn.Module.__init__(wrapper)
    wrapper._device = torch.device("cpu")
    wrapper._output_infos = [
        SimpleNamespace(name="out", shape=[1, 2], type="tensor(float)")
    ]
    wrapper._output_names = ["out"]
    wrapper._io_output_cache = None
    wrapper.session = SimpleNamespace(
        io_binding=lambda: FakeIoBinding(),
        run_with_iobinding=lambda binding: None,
    )
    tensor = torch.randn(1, 2)
    first = wrapper._forward_io_binding({"x": tensor})
    second = wrapper._forward_io_binding({"x": tensor})
    assert first.shape == (1, 2)
    assert second.shape == (1, 2)
    assert second.data_ptr() != first.data_ptr()
    assert "out_tensor" not in wrapper._io_output_cache


def test_build_runtime_variants_charges_onnx_export_to_every_onnx_runtime():
    from pteval.tools import runtimes as module

    class DummyWrapper:
        def __init__(self, onnx_path, device="cpu"):
            self.onnx_path = onnx_path
            self._shared_owner = None

    clock = {"now": 0.0}

    def fake_perf_counter() -> float:
        clock["now"] += 0.001
        return clock["now"]

    def fake_export(model, inputs, path, opset=None) -> None:
        del model, inputs, opset
        clock["now"] += 1.0
        Path(path).write_text("fake", encoding="utf-8")

    def run(order):
        setup: Dict[str, float] = {}
        with patch.object(module, "ONNXRuntimeWrapper", DummyWrapper), patch.object(
            module, "_export_onnx", side_effect=fake_export
        ), patch.object(
            module, "_quantize_onnx_model", side_effect=lambda src, dst: None
        ), patch.object(
            module.time, "perf_counter", side_effect=fake_perf_counter
        ):
            module.build_runtime_variants(
                nn.Linear(4, 2),
                torch.randn(1, 4),
                runtimes=order,
                setup_times_out=setup,
            )
        return setup

    forward = run(("onnx", "onnx_int8"))
    reverse = run(("onnx_int8", "onnx"))
    for name in ("onnx", "onnx_int8"):
        assert forward[name] >= 1000.0
        assert reverse[name] >= 1000.0
        assert forward[name] == pytest.approx(reverse[name], abs=20.0)


def test_get_max_batch_size_doubles_then_bisects_and_handles_cpu_oom():
    from pteval import tools

    class CappedModel(nn.Module):
        def __init__(self, capacity: int) -> None:
            super().__init__()
            self.capacity = capacity
            self.calls: List[int] = []

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.calls.append(int(x.shape[0]))
            if int(x.shape[0]) > self.capacity:
                raise RuntimeError("CUDA out of memory")
            return x

    model = CappedModel(12)
    result = tools.get_max_batch_size(
        model,
        torch.randn(1, 4),
        device="cpu",
        max_batch_size=1024,
        ignore_oom=True,
        fancy_print=False,
    )
    assert result["model_1"] == 12
    assert model.calls[:5] == [1, 2, 4, 8, 16]

    always_oom = CappedModel(0)
    assert tools.get_max_batch_size(
        always_oom,
        torch.randn(1, 4),
        device="cpu",
        max_batch_size=8,
        ignore_oom=True,
        fancy_print=False,
    )["model_1"] == "OutOfMem"


def test_run_scaling_writes_incremental_checkpoint_and_resumes(tmp_path):
    module, _script = _load_benchmark_module("run_scaling")
    sweep_calls: List[str] = []
    fail_second = {"active": True}

    def fake_max_batch_size(model, inputs, **kwargs):
        del model, inputs, kwargs
        return {"model_1": 4}

    def fake_sweep(models, inputs, **kwargs):
        del inputs, kwargs
        name = next(iter(models))
        sweep_calls.append(name)
        if name == "model_b" and fail_second["active"]:
            raise KeyboardInterrupt
        return {
            name: [
                {
                    "batch_size": 1,
                    "status": "ok",
                    "throughput_samples_per_s": 100.0,
                }
            ]
        }

    args = module._parse_args(
        [
            "--device",
            "cpu",
            "--batch-sizes",
            "1",
            "--warmup",
            "1",
            "--frequency",
            "3",
            "--output-dir",
            str(tmp_path),
        ]
    )
    with patch.object(
        module, "get_model_registry", return_value=_fake_registry()
    ), patch.object(
        module, "get_max_batch_size", side_effect=fake_max_batch_size
    ), patch.object(module, "sweep_batch_sizes", side_effect=fake_sweep):
        with pytest.raises(KeyboardInterrupt):
            module._run(args)
    results_path = tmp_path / "scaling_results.json"
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    assert [entry["model"] for entry in payload["results"]] == ["model_a"]
    entry = payload["results"][0]
    assert entry["max_batch_cap"] == 64
    assert entry["hit_oom_boundary"] is True

    fail_second["active"] = False
    sweep_calls.clear()
    resume_args = module._parse_args(
        [
            "--device",
            "cpu",
            "--batch-sizes",
            "1",
            "--warmup",
            "1",
            "--frequency",
            "3",
            "--resume",
            "--output-dir",
            str(tmp_path),
        ]
    )
    with patch.object(
        module, "get_model_registry", return_value=_fake_registry()
    ), patch.object(
        module, "get_max_batch_size", side_effect=fake_max_batch_size
    ), patch.object(module, "sweep_batch_sizes", side_effect=fake_sweep):
        assert module._run(resume_args) == 0
    assert sweep_calls == ["model_b"]


def test_run_paper_suite_routes_primary_device_and_sanitizes_machine_id():
    module, _script = _load_benchmark_module("run_paper_suite")
    matrix_args, adaptive_args, scaling_args = module._profile_stage_args(
        "paper_fast", "cuda"
    )
    assert matrix_args[matrix_args.index("--devices") + 1] == "cuda"
    assert matrix_args[matrix_args.index("--precisions") + 1] == "fp32"
    runtimes = matrix_args[matrix_args.index("--runtimes") + 1].split(",")
    assert runtimes == [
        "eager",
        "compile",
        "torchscript",
        "onnx",
        "onnx_int8",
        "fp16",
        "bf16",
    ]
    assert "int8" not in runtimes
    assert "amp" not in runtimes
    assert adaptive_args[adaptive_args.index("--device") + 1] == "cuda"
    assert scaling_args[scaling_args.index("--device") + 1] == "cuda"
    assert "--max-batch-size" not in scaling_args

    cpu_matrix, _cpu_adaptive, _cpu_scaling = module._profile_stage_args(
        "paper_fast", "cpu"
    )
    assert cpu_matrix[cpu_matrix.index("--precisions") + 1] == "fp32"
    cpu_scaling = _cpu_scaling
    assert cpu_scaling[cpu_scaling.index("--max-batch-size") + 1] == "32"
    assert cpu_matrix[cpu_matrix.index("--runtimes") + 1].split(",") == [
        "eager",
        "torchscript",
        "onnx",
        "onnx_int8",
        "int8",
    ]

    mps_matrix, _mps_adaptive, _mps_scaling = module._profile_stage_args(
        "paper_fast", "mps"
    )
    assert mps_matrix[mps_matrix.index("--precisions") + 1] == "fp32"
    mps_runtimes = mps_matrix[
        mps_matrix.index("--runtimes") + 1
    ].split(",")
    assert mps_runtimes == ["eager", "torchscript", "fp16"]
    assert "amp" not in mps_runtimes
    assert module._sanitize_machine_id("  My Box!! ") == "my-box"


def test_eval_adaptive_records_paired_speedup_and_ground_truth_drift(tmp_path):
    module, _script = _load_benchmark_module("eval_adaptive")
    calls = {"gt": 0, "fixed": 0, "adaptive": 0}
    with _install_eval_fake_models(module), _patch_eval_timing(module, calls):
        args = module._parse_args(["--smoke", "--output-dir", str(tmp_path)])
        assert module._run(args) == 0
    payload = json.loads(
        (tmp_path / "adaptive_eval_results.json").read_text(encoding="utf-8")
    )
    ground_truth = payload["ground_truth"]
    assert ground_truth
    for entry in ground_truth:
        assert "gt_pre_ms" in entry
        assert "gt_post_ms" in entry
        assert "gt_drift_pct" in entry
    for record in payload["trials"]:
        assert "wall_clock_speedup" in record
        assert set(record["wall_clock_speedup"]) == {"10", "25"}
    adaptive_rows = [
        row for row in payload["summary"] if row["method"] == "adaptive"
    ]
    assert adaptive_rows
    assert all(
        row["wall_clock_speedup_mean"] is not None for row in adaptive_rows
    )


def test_merge_results_splits_wins_and_rejects_unlisted_files(tmp_path):
    module, _script = _load_benchmark_module("merge_results")
    record = _synthetic_matrix_record(1)
    record["speedup"]["compile"] = 0.5
    archives = tmp_path / "archives"
    zip_path = _write_machine_archive(
        archives, "machine-slow", matrix_record=record
    )
    merged = tmp_path / "merged"
    assert module.main([str(zip_path), "--output-dir", str(merged)]) == 0
    summary = json.loads(
        (merged / "paper_summary.json").read_text(encoding="utf-8")
    )
    assert summary["significant_slowdowns"]["count"] == 1
    assert summary["significant_slowdowns"]["by_runtime"] == {"compile": 1}
    assert "compile" not in summary["significant_runtime_wins"]["by_runtime"]
    table2 = (merged / "table2_core_evaluation.md").read_text(encoding="utf-8")
    assert "P50 (ms)" in table2
    assert "FLOPs" in table2

    extra = _write_machine_archive(
        tmp_path / "extra", "machine-extra", extra_file=True
    )
    with pytest.raises(SystemExit, match="not listed in manifest"):
        module.main([str(extra), "--output-dir", str(tmp_path / "extra_merged")])


def test_merge_results_uses_per_fixed_runs_wall_clock_speedup(tmp_path):
    module, _script = _load_benchmark_module("merge_results")
    payload = _synthetic_adaptive_payload()
    adaptive_row = next(
        row for row in payload["summary"] if row["method"] == "adaptive"
    )
    adaptive_row["time_saved_pct"] = {"25": 25.0, "100": 50.0}
    adaptive_row["wall_clock_speedup_mean"] = {"25": 2.5, "100": 4.25}
    adaptive_row["wall_clock_speedup_median"] = {"25": 2.4, "100": 4.0}
    archives = tmp_path / "archives"
    zip_path = _write_machine_archive(
        archives, "machine-speed", adaptive_payload=payload
    )
    merged = tmp_path / "merged"
    assert module.main([str(zip_path), "--output-dir", str(merged)]) == 0
    table4 = (merged / "table4_adaptive_vs_fixed.md").read_text(
        encoding="utf-8"
    )
    adaptive_line = next(
        line
        for line in table4.splitlines()
        if line.startswith("| machine-speed") and "Adaptive" in line
    )
    cells = [cell.strip() for cell in adaptive_line.strip("|").split("|")]
    assert cells[14] == "100"
    assert cells[15] == "50.0"
    assert cells[16] == "4.250"


def test_merge_results_counts_wins_only_strictly_above_one(tmp_path):
    module, _script = _load_benchmark_module("merge_results")
    record = _synthetic_matrix_record(1)
    record["speedup"]["torchscript"] = 1.0
    record["speedup"]["onnx"] = None
    record["significant_adj"]["onnx"] = True
    record["significant_mann_whitney_adj"]["onnx"] = True
    record["p_value_adj"]["onnx"] = 0.01
    record["p_value_mann_whitney_adj"]["onnx"] = 0.01
    archives = tmp_path / "archives"
    zip_path = _write_machine_archive(
        archives, "machine-tie", matrix_record=record
    )
    merged = tmp_path / "merged"
    assert module.main([str(zip_path), "--output-dir", str(merged)]) == 0
    summary = json.loads(
        (merged / "paper_summary.json").read_text(encoding="utf-8")
    )
    wins = summary["significant_runtime_wins"]
    assert wins["count"] == 1
    assert wins["by_runtime"] == {"compile": 1}
    assert summary["significant_slowdowns"]["count"] == 0


def test_run_scaling_parse_args_rejects_unavailable_device(capsys):
    module, _script = _load_benchmark_module("run_scaling")
    with pytest.raises(SystemExit) as excinfo:
        module._parse_args(["--device", "not-a-real-device"])
    assert excinfo.value.code == 2
    assert "not available" in capsys.readouterr().err


def test_get_output_drift_stages_reference_and_candidates_sequentially():
    from pteval.tools.runtimes import get_output_drift

    events: List[str] = []

    class TrackingModel(nn.Module):
        def __init__(self, name: str) -> None:
            super().__init__()
            self.name = name
            self.lin = nn.Linear(4, 2)

        def forward(self, x):
            events.append(f"{self.name}:forward")
            return self.lin(x)

        def to(self, *args, **kwargs):
            target = args[0] if args else kwargs.get("device")
            events.append(f"{self.name}:to:{target}")
            return super().to(*args, **kwargs)

    ref = TrackingModel("ref")
    cand = TrackingModel("cand")
    drift = get_output_drift(
        ref, {"cand": cand}, torch.randn(1, 4), device="cpu"
    )
    assert "cand" in drift
    assert events == [
        "ref:to:cpu",
        "ref:forward",
        "ref:to:cpu",
        "cand:to:cpu",
        "cand:forward",
        "cand:to:cpu",
    ]


def test_run_matrix_measures_macs_and_flops_before_precision_cast(tmp_path):
    module, _script = _load_benchmark_module("run_matrix")
    seen: List[tuple] = []

    def fake_macs(model, inputs):
        seen.append(
            (
                "macs",
                next(model.parameters()).dtype,
                inputs.dtype,
            )
        )
        return 8

    def fake_flops(model, inputs):
        seen.append(
            (
                "flops",
                next(model.parameters()).dtype,
                inputs.dtype,
            )
        )
        return 16

    def fake_compare(
        model,
        inputs,
        runtimes,
        device,
        warmup,
        runs,
        adaptive=False,
        tol=0.01,
        host_failures=None,
    ):
        del model, inputs, device, warmup, runs, tol, host_failures
        runtime_list = list(runtimes)
        return _fake_compare_result(runtime_list, adaptive=adaptive), {}, False

    args = module._parse_args(
        [
            "--devices",
            "cpu",
            "--precisions",
            "fp16",
            "--runtimes",
            "eager",
            "--batch-sizes",
            "1",
            "--warmup",
            "1",
            "--runs",
            "2",
            "--output-dir",
            str(tmp_path),
        ]
    )
    with patch.object(
        module,
        "get_model_registry",
        return_value=_fake_registry(("model_a",)),
    ), patch.object(
        module, "_effective_precisions", return_value=["fp16"]
    ), patch.object(module, "_measure_macs", side_effect=fake_macs), patch.object(
        module, "_measure_flops", side_effect=fake_flops
    ), patch.object(
        module, "_compare_with_fallback", side_effect=fake_compare
    ), patch.object(module, "get_environment_info", return_value={}):
        assert module._run(args) == 0
    assert seen == [
        ("macs", torch.float32, torch.float32),
        ("flops", torch.float32, torch.float32),
    ]
    payload = json.loads(
        (tmp_path / "raw_results.json").read_text(encoding="utf-8")
    )
    record = payload["results"][0]
    assert record["precision"] == "fp16"
    assert record["num_macs"] == 8
    assert record["num_flops"] == 16


def test_prescreen_runtime_rejects_cpu_fp16_and_unsupported_cuda_bf16():
    module, _script = _load_benchmark_module("run_matrix")
    assert module._prescreen_runtime("fp16", "cpu", "fp32") is not None
    assert module._prescreen_runtime("fp16", "cuda", "fp32") is None
    with patch.object(module, "_cuda_bf16_supported", return_value=False):
        assert module._prescreen_runtime("bf16", "cuda", "fp32") is not None
    with patch.object(module, "_cuda_bf16_supported", return_value=True):
        assert module._prescreen_runtime("bf16", "cuda", "fp32") is None


def test_prescreen_runtime_skips_autocast_runtimes_for_pure_cast_cells():
    module, _script = _load_benchmark_module("run_matrix")
    for precision in ("fp16", "bf16", "int8"):
        for runtime in ("amp", "fp16", "bf16"):
            reason = module._prescreen_runtime(runtime, "cuda", precision)
            assert reason is not None
            assert "autocast" in reason
    for runtime in ("amp", "fp16"):
        assert module._prescreen_runtime(runtime, "cuda", "fp32") is None
    with patch.object(module, "_cuda_bf16_supported", return_value=True):
        assert module._prescreen_runtime("bf16", "cuda", "fp32") is None


def test_compare_with_fallback_remembers_host_runtime_failures():
    module, _script = _load_benchmark_module("run_matrix")
    calls: List[List[str]] = []

    def fake_compare(
        model, inputs, runtimes, device, warmup, runs, adaptive=False, tol=0.01
    ):
        del model, inputs, device, warmup, runs, adaptive, tol
        runtime_list = list(runtimes)
        calls.append(runtime_list)
        if "compile" in runtime_list:
            raise RuntimeError("Triton is not available")
        return {"marker": "joint"}

    host_failures: Dict[str, str] = {}
    with patch.object(module, "_compare_once", side_effect=fake_compare):
        result, skipped, isolated = module._compare_with_fallback(
            nn.Linear(4, 2),
            torch.randn(1, 4),
            ("eager", "compile", "torchscript"),
            "cpu",
            1,
            2,
            host_failures=host_failures,
        )
        assert result == {"marker": "joint"}
        assert "compile" in skipped
        assert ("cpu", "compile") in host_failures
        assert isolated is False
        calls.clear()
        second_result, second_skipped, _ = module._compare_with_fallback(
            nn.Linear(4, 2),
            torch.randn(1, 4),
            ("eager", "compile", "torchscript"),
            "cpu",
            1,
            2,
            host_failures=host_failures,
        )
    assert second_result == {"marker": "joint"}
    assert "compile" in second_skipped
    assert calls == [["eager", "torchscript"]]


def test_compare_with_fallback_does_not_cache_model_specific_or_oom_failures():
    module, _script = _load_benchmark_module("run_matrix")
    for runtime_name, message in (
        ("onnx", "ONNX export failed: unsupported operator aten::foo"),
        ("onnx", "CUDA out of memory. Tried to allocate 1 GiB"),
        (
            "compile",
            "torch.compile failed for mode 'default' and backend "
            "'inductor': unsupported graph break",
        ),
    ):
        calls: List[List[str]] = []

        def fake_compare(
            model,
            inputs,
            runtimes,
            device,
            warmup,
            runs,
            adaptive=False,
            tol=0.01,
            *,
            runtime_name=runtime_name,
            message=message,
            calls=calls,
        ):
            del model, inputs, device, warmup, runs, adaptive, tol
            runtime_list = list(runtimes)
            calls.append(runtime_list)
            if runtime_name in runtime_list:
                raise RuntimeError(message)
            return {"marker": "ok"}

        host_failures: Dict[Any, str] = {}
        match_runtimes = ("eager", runtime_name)
        with patch.object(module, "_compare_once", side_effect=fake_compare):
            module._compare_with_fallback(
                nn.Linear(4, 2),
                torch.randn(1, 4),
                match_runtimes,
                "cpu",
                1,
                2,
                host_failures=host_failures,
            )
            calls.clear()
            module._compare_with_fallback(
                nn.Linear(4, 2),
                torch.randn(1, 4),
                match_runtimes,
                "cpu",
                1,
                2,
                host_failures=host_failures,
            )
        assert host_failures == {}
        assert ["eager", runtime_name] in calls


def test_run_matrix_records_outofmem_latency_as_error_and_summary_note(
    tmp_path,
):
    module, _script = _load_benchmark_module("run_matrix")

    def fake_compare(
        model,
        inputs,
        runtimes,
        device,
        warmup,
        runs,
        adaptive=False,
        tol=0.01,
        host_failures=None,
    ):
        del model, inputs, device, warmup, runs, tol, host_failures
        runtime_list = list(runtimes)
        result = _fake_compare_result(runtime_list, adaptive=adaptive)
        result["inf_cpu"]["torchscript"] = "OutOfMem"
        return result, {}, False

    matrix_dir = tmp_path / "matrix"
    args = module._parse_args(
        [
            "--devices",
            "cpu",
            "--runtimes",
            "eager,torchscript",
            "--batch-sizes",
            "1",
            "--warmup",
            "1",
            "--runs",
            "2",
            "--output-dir",
            str(matrix_dir),
        ]
    )
    with patch.object(
        module,
        "get_model_registry",
        return_value=_fake_registry(("model_a",)),
    ), patch.object(
        module, "_compare_with_fallback", side_effect=fake_compare
    ), patch.object(
        module, "get_environment_info", return_value={}
    ), patch.object(
        module, "_measure_macs", return_value=None
    ):
        assert module._run(args) == 0
    payload = json.loads(
        (matrix_dir / "raw_results.json").read_text(encoding="utf-8")
    )
    record = payload["results"][0]
    assert record["runtime_status"]["eager"] == "ok"
    assert record["runtime_status"]["torchscript"] == "error: OutOfMem"

    merge_module, _merge_script = _load_benchmark_module("merge_results")
    archive = _write_machine_archive(
        tmp_path / "archives", "machine-oom", matrix_record=record
    )
    merged = tmp_path / "merged"
    assert merge_module.main([str(archive), "--output-dir", str(merged)]) == 0
    summary = json.loads(
        (merged / "paper_summary.json").read_text(encoding="utf-8")
    )
    notes = summary["oom_and_unsupported_notes"]["notes"]
    assert any(
        note.get("runtime") == "torchscript"
        and "OutOfMem" in str(note.get("detail"))
        for note in notes
    )


def test_run_matrix_marks_record_failed_when_eager_latency_is_error_tag(
    tmp_path,
):
    module, _script = _load_benchmark_module("run_matrix")

    def fake_compare(
        model,
        inputs,
        runtimes,
        device,
        warmup,
        runs,
        adaptive=False,
        tol=0.01,
        host_failures=None,
    ):
        del model, inputs, device, warmup, runs, tol, host_failures
        runtime_list = list(runtimes)
        result = _fake_compare_result(runtime_list, adaptive=adaptive)
        result["inf_cpu"]["eager"] = "OutOfMem"
        return result, {}, False

    args = module._parse_args(
        [
            "--devices",
            "cpu",
            "--runtimes",
            "eager,torchscript",
            "--batch-sizes",
            "1",
            "--warmup",
            "1",
            "--runs",
            "2",
            "--output-dir",
            str(tmp_path),
        ]
    )
    with patch.object(
        module,
        "get_model_registry",
        return_value=_fake_registry(("model_a",)),
    ), patch.object(
        module, "_compare_with_fallback", side_effect=fake_compare
    ), patch.object(
        module, "get_environment_info", return_value={}
    ), patch.object(
        module, "_measure_macs", return_value=None
    ):
        assert module._run(args) == 0
    payload = json.loads(
        (tmp_path / "raw_results.json").read_text(encoding="utf-8")
    )
    record = payload["results"][0]
    assert record["runtime_status"]["eager"] == "error: OutOfMem"
    assert "error" in record
    assert "OutOfMem" in record["error"]


def test_merge_results_preserves_scaling_outofmem_and_error_entries(tmp_path):
    module, _script = _load_benchmark_module("merge_results")
    scaling_entries = [
        {
            "model": "oom_model",
            "device": "cuda",
            "precision": "fp32",
            "max_batch_size": "OutOfMem",
            "max_batch_cap": 64,
            "hit_oom_boundary": True,
            "points": [],
        },
        {
            "model": "broken_model",
            "device": "cuda",
            "precision": "fp32",
            "error": "RuntimeError: scaling boom",
            "points": [],
        },
    ]
    archive = _write_machine_archive(
        tmp_path / "archives",
        "machine-scaling",
        scaling_entries=scaling_entries,
    )
    merged = tmp_path / "merged"
    assert module.main([str(archive), "--output-dir", str(merged)]) == 0
    table5 = (merged / "table5_batch_scaling.md").read_text(encoding="utf-8")
    oom_line = next(
        line for line in table5.splitlines() if "oom_model" in line
    )
    error_line = next(
        line for line in table5.splitlines() if "broken_model" in line
    )
    assert "OutOfMem" in oom_line
    assert "error" in error_line
    summary = json.loads(
        (merged / "paper_summary.json").read_text(encoding="utf-8")
    )
    notes = summary["oom_and_unsupported_notes"]["notes"]
    assert any(
        note.get("kind") == "outofmem"
        and note.get("model") == "oom_model"
        for note in notes
    )
    assert any(
        note.get("kind") == "error"
        and "scaling boom" in str(note.get("detail"))
        for note in notes
    )


def test_build_runtime_variants_charges_quant_only_to_ort_wrappers():
    from pteval.tools import runtimes as module

    class DummyWrapper:
        def __init__(self, onnx_path, device="cpu"):
            self.onnx_path = onnx_path
            self._shared_owner = None

    class FailingWrapper:
        def __init__(self, onnx_path, device="cpu"):
            del onnx_path, device
            raise RuntimeError("ORT session failed")

    clock = {"now": 0.0}

    def fake_perf_counter() -> float:
        clock["now"] += 0.001
        return clock["now"]

    def fake_export(model, inputs, path, opset=None) -> None:
        del model, inputs, opset
        clock["now"] += 1.0
        Path(path).write_text("fake", encoding="utf-8")

    def fake_quant(src, dst) -> None:
        del src
        clock["now"] += 2.0
        Path(dst).write_text("fake", encoding="utf-8")

    def run(order, wrapper_cls):
        setup: Dict[str, float] = {}
        with patch.object(
            module, "ONNXRuntimeWrapper", wrapper_cls
        ), patch.object(
            module, "_export_onnx", side_effect=fake_export
        ), patch.object(
            module, "_quantize_onnx_model", side_effect=fake_quant
        ), patch.object(
            module, "_quantize_torch_dynamic", side_effect=lambda model: model
        ), patch.object(
            module, "_is_conv_heavy", return_value=True
        ), patch.object(
            module, "find_spec", return_value=object()
        ), patch.object(
            module.time, "perf_counter", side_effect=fake_perf_counter
        ):
            module.build_runtime_variants(
                nn.Linear(4, 2),
                torch.randn(1, 4),
                runtimes=order,
                setup_times_out=setup,
            )
        return setup

    forward = run(("onnx_int8", "int8"), DummyWrapper)
    reverse = run(("int8", "onnx_int8"), DummyWrapper)
    for setup in (forward, reverse):
        assert setup["onnx_int8"] >= 3000.0
        assert setup["int8"] < 100.0
    assert forward["onnx_int8"] == pytest.approx(
        reverse["onnx_int8"], abs=100.0
    )
    alone = run(("int8",), DummyWrapper)
    assert alone["int8"] >= 3000.0
    fallback = run(("int8",), FailingWrapper)
    assert fallback["int8"] < 100.0
