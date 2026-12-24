from __future__ import annotations

import argparse
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

import pteval
from pteval import evaluate_models, tools
from pteval.tools.config import tools_cfg
from pteval.tools.runtimes import compare_runtimes
from pteval.utils import bootstrap_ci, is_warmup_stable, mean_confidence_interval


class _TaggedModel(nn.Module):
    def __init__(self, tag: str, active: Dict[str, str]) -> None:
        super().__init__()
        self.lin = nn.Linear(4, 2)
        self.tag = tag
        self.active = active

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.active["name"] = self.tag
        return self.lin(x)


class _FakeCudaEvent:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def record(self) -> None:
        pass

    def elapsed_time(self, other: Any) -> float:
        return 1.0


def _install_ticks(
    monkeypatch: pytest.MonkeyPatch,
    streams: Dict[str, List[float]],
    active: Dict[str, str],
) -> None:
    state = {"turn": 0, "time": 0.0}
    indexes = {name: 0 for name in streams}

    def tick() -> float:
        if state["turn"] == 0:
            state["turn"] = 1
            return state["time"]
        name = active["name"]
        stream = streams[name]
        index = indexes[name]
        latency = stream[index] if index < len(stream) else stream[-1]
        indexes[name] = index + 1
        state["time"] += latency / 1000.0
        state["turn"] = 0
        return state["time"]

    monkeypatch.setattr("pteval.tools.timing.perf_counter", tick)


def _steady_stream(count: int = 400) -> List[float]:
    base = [1.0, 1.01, 0.99, 1.0, 1.02, 0.98, 1.0, 1.01, 0.99, 1.0]
    return (base * ((count // len(base)) + 1))[:count]


def test_bootstrap_ci_reproducible_zero_variance_and_relative_width():
    values = [1.0, 1.1, 0.9, 1.0, 1.2, 0.95, 1.05, 1.0]
    first = bootstrap_ci(values, stat="median", confidence=0.95, n_resamples=300, seed=7)
    second = bootstrap_ci(values, stat="median", confidence=0.95, n_resamples=300, seed=7)
    assert first == second
    assert first["n"] == len(values)
    assert first["estimate"] == pytest.approx(1.0)
    assert first["relative_half_width"] == pytest.approx(
        (first["high"] - first["low"]) / (2.0 * abs(first["estimate"]))
    )

    constant = bootstrap_ci([2.0, 2.0, 2.0], seed=1)
    assert constant["low"] == constant["high"] == 2.0
    assert constant["half_width"] == 0.0
    assert constant["relative_half_width"] == 0.0

    median_result = bootstrap_ci([1.0, 1.0, 1.0, 10.0], stat="median", seed=1)
    mean_result = bootstrap_ci([1.0, 1.0, 1.0, 10.0], stat="mean", seed=1)
    assert median_result["estimate"] == pytest.approx(1.0)
    assert mean_result["estimate"] == pytest.approx(3.25)

    filtered = bootstrap_ci(
        [1.0, float("nan"), 2.0, float("inf"), True], seed=1
    )
    assert filtered["n"] == 2


def test_bootstrap_ci_validation_errors():
    with pytest.raises(ValueError, match="confidence"):
        bootstrap_ci([1.0, 2.0], confidence=1.0)
    with pytest.raises(ValueError, match="stat"):
        bootstrap_ci([1.0, 2.0], stat="mode")
    with pytest.raises(ValueError, match="n_resamples"):
        bootstrap_ci([1.0, 2.0], n_resamples=9)
    with pytest.raises(ValueError, match="at least two"):
        bootstrap_ci([1.0, float("nan")])


def test_is_warmup_stable_decay_plateau_and_drift():
    with pytest.raises(ValueError, match="window"):
        is_warmup_stable([1.0, 1.0], window=1)
    with pytest.raises(ValueError, match="alpha"):
        is_warmup_stable([1.0] * 10, alpha=0.0)
    with pytest.raises(ValueError, match="rel_tol"):
        is_warmup_stable([1.0] * 10, rel_tol=-0.1)
    assert is_warmup_stable([1.0] * 9, window=5) is False

    decay = [100.0, 80.0, 60.0, 40.0, 30.0, 20.0, 10.0, 8.0, 6.0, 4.0]
    plateau = [1.0, 1.01, 0.99, 1.0, 1.02] * 4
    assert is_warmup_stable(decay, window=5) is False
    assert is_warmup_stable(decay + plateau, window=5) is True
    assert is_warmup_stable([1.0] * 10, window=5) is True

    drift = [100.0 - 2.0 * index for index in range(20)]
    assert is_warmup_stable(drift, window=5) is False

    assert is_warmup_stable([1.0] * 9 + [float("nan")], window=5) is False
    with_nonfinite = (
        [1.0, 1.01, 0.99, 1.0, 1.02]
        + [float("nan")]
        + [1.0, 1.01, 0.99, 1.0, 1.02, 1.0, 1.0, 1.0, 1.0]
    )
    assert is_warmup_stable(with_nonfinite, window=5) is True


def test_adaptive_get_inference_time_stops_early_and_reports_metadata(monkeypatch):
    active = {"name": "model_1"}
    model = _TaggedModel("model_1", active)
    streams = {"model_1": [10.0] * 5 + _steady_stream(400)}
    _install_ticks(monkeypatch, streams, active)
    meta: Dict[str, Dict[str, Any]] = {}
    runs_out: Dict[str, List[float]] = {}
    counts_out: Dict[str, Dict[str, int]] = {}

    result = tools.get_inference_time(
        model,
        torch.randn(1, 4),
        device="cpu",
        adaptive=True,
        tol=0.02,
        min_warmup=5,
        max_warmup=50,
        warmup_window=5,
        min_runs=15,
        max_runs=100,
        check_every=5,
        bootstrap_resamples=200,
        adaptive_meta_out=meta,
        include_percentiles=True,
        latency_runs_out=runs_out,
        latency_counts_out=counts_out,
        fancy_print=False,
    )
    info = meta["model_1"]
    assert info["stopped_reason"] == "tol_reached"
    assert info["converged"] is True
    assert info["steady_runs"] < 100
    assert info["warmup_runs"] >= 5 + 2 * 5
    assert info["warmup_stabilized"] is True
    assert info["total_runs"] == info["warmup_runs"] + info["steady_runs"]
    assert info["estimate_ms"] is not None
    assert info["relative_half_width"] <= 0.02
    assert counts_out["model_1"]["n_total"] == info["steady_runs"]
    assert len(runs_out["model_1"]) == info["steady_runs"]
    assert "p50" in result["model_1"] and "mean" in result["model_1"]


def test_adaptive_ci95_uses_mean_confidence_interval(monkeypatch):
    active = {"name": "model_1"}
    model = _TaggedModel("model_1", active)
    _install_ticks(monkeypatch, {"model_1": [10.0] * 5 + _steady_stream(300)}, active)
    runs_out: Dict[str, List[float]] = {}
    result = tools.get_inference_time(
        model,
        torch.randn(1, 4),
        device="cpu",
        adaptive=True,
        tol=0.02,
        min_warmup=5,
        max_warmup=20,
        warmup_window=5,
        min_runs=15,
        max_runs=60,
        check_every=5,
        bootstrap_resamples=200,
        include_percentiles=True,
        latency_runs_out=runs_out,
        fancy_print=False,
    )
    summary = result["model_1"]
    expected_low, expected_high = mean_confidence_interval(runs_out["model_1"], 0.95)
    assert summary["ci95_low"] == pytest.approx(expected_low)
    assert summary["ci95_high"] == pytest.approx(expected_high)
    assert summary["bootstrap_ci_low"] == summary["ci_low_ms"]
    assert summary["bootstrap_ci_high"] == summary["ci_high_ms"]


def test_adaptive_get_inference_time_noisy_hits_max_runs(monkeypatch):
    active = {"name": "model_1"}
    model = _TaggedModel("model_1", active)
    noisy = [1.0 if index % 2 == 0 else 100.0 for index in range(1000)]
    _install_ticks(monkeypatch, {"model_1": noisy}, active)
    meta: Dict[str, Dict[str, Any]] = {}
    tools.get_inference_time(
        model,
        torch.randn(1, 4),
        device="cpu",
        adaptive=True,
        tol=0.001,
        min_warmup=5,
        max_warmup=15,
        min_runs=10,
        max_runs=30,
        check_every=5,
        bootstrap_resamples=200,
        adaptive_meta_out=meta,
        fancy_print=False,
    )
    info = meta["model_1"]
    assert info["stopped_reason"] == "max_runs"
    assert info["converged"] is False
    assert info["steady_runs"] == 30


def test_adaptive_get_inference_time_interleaves_models(monkeypatch):
    active = {"name": "stable"}
    stable = _TaggedModel("stable", active)
    noisy = _TaggedModel("noisy", active)
    streams = {
        "stable": [10.0] * 5 + [1.0] * 200,
        "noisy": [1.0 if index % 2 == 0 else 100.0 for index in range(1000)],
    }
    _install_ticks(monkeypatch, streams, active)
    meta: Dict[str, Dict[str, Any]] = {}
    x = torch.randn(1, 4)
    tools.get_inference_time(
        {"stable": stable, "noisy": noisy},
        {"stable": x, "noisy": x},
        device="cpu",
        adaptive=True,
        tol=0.02,
        min_warmup=5,
        max_warmup=20,
        min_runs=10,
        max_runs=30,
        check_every=5,
        bootstrap_resamples=200,
        adaptive_meta_out=meta,
        fancy_print=False,
    )
    assert meta["stable"]["stopped_reason"] == "tol_reached"
    assert meta["stable"]["converged"] is True
    assert meta["stable"]["steady_runs"] < 30
    assert meta["noisy"]["stopped_reason"] == "max_runs"
    assert meta["noisy"]["converged"] is False
    assert meta["noisy"]["steady_runs"] == 30


def test_adaptive_get_inference_time_raw_mode_and_ignores_fixed_schedule(monkeypatch):
    active = {"name": "model_1"}
    model = _TaggedModel("model_1", active)
    _install_ticks(monkeypatch, {"model_1": [1.0] * 200}, active)
    meta: Dict[str, Dict[str, Any]] = {}
    result = tools.get_inference_time(
        model,
        torch.randn(1, 4),
        device="cpu",
        frequency=1,
        skip_first=5,
        skip_last=5,
        adaptive=True,
        tol=0.01,
        min_warmup=5,
        max_warmup=15,
        min_runs=10,
        max_runs=20,
        check_every=5,
        bootstrap_resamples=100,
        adaptive_meta_out=meta,
        return_raw_nums=True,
        fancy_print=False,
    )
    assert isinstance(result["model_1"], list)
    assert len(result["model_1"]) == meta["model_1"]["steady_runs"]
    assert meta["model_1"]["stopped_reason"] == "tol_reached"


def test_adaptive_get_inference_time_oom_handling():
    class OOMModel(nn.Module):
        def to(self, *args: Any, **kwargs: Any) -> "OOMModel":
            return self

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2 GiB")

    meta: Dict[str, Dict[str, Any]] = {}
    with patch("torch.cuda.is_available", return_value=True), patch(
        "torch.cuda.device_count", return_value=1
    ), patch("torch.cuda.synchronize"), patch(
        "torch.cuda.empty_cache"
    ), patch("torch.cuda.Event", _FakeCudaEvent), patch(
        "pteval.tools.timing.push_to_device", side_effect=lambda data, dev: data
    ):
        with pytest.warns(RuntimeWarning, match="CUDA OOM"):
            result = tools.get_inference_time(
                OOMModel(),
                torch.randn(1, 4),
                device="cuda:0",
                adaptive=True,
                adaptive_meta_out=meta,
                ignore_oom=True,
                fancy_print=False,
            )
        assert result["model_1"] == "OutOfMem"
        assert meta["model_1"]["stopped_reason"] == "OutOfMem"
        with pytest.raises(RuntimeError, match="CUDA out of memory"):
            tools.get_inference_time(
                OOMModel(),
                torch.randn(1, 4),
                device="cuda:0",
                adaptive=True,
                ignore_oom=False,
                fancy_print=False,
            )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"tol": 0.0}, "tol"),
        ({"confidence": 1.0}, "confidence"),
        ({"min_warmup": -1}, "min_warmup"),
        ({"min_warmup": 10, "max_warmup": 5}, "max_warmup"),
        ({"warmup_window": 1}, "warmup_window"),
        ({"warmup_rel_tol": -0.1}, "warmup_rel_tol"),
        ({"min_runs": 1}, "min_runs"),
        ({"min_runs": 20, "max_runs": 10}, "max_runs"),
        ({"check_every": 0}, "check_every"),
        ({"ci_stat": "mode"}, "ci_stat"),
        ({"bootstrap_resamples": 9}, "bootstrap_resamples"),
    ],
)
def test_adaptive_parameter_validation(kwargs, match):
    with pytest.raises(ValueError, match=match):
        tools.get_inference_time(
            nn.Linear(4, 2),
            torch.randn(1, 4),
            device="cpu",
            adaptive=True,
            fancy_print=False,
            **kwargs,
        )


def test_calibrate_inf_param_uses_tools_cfg_override():
    captured: Dict[str, Any] = {}

    def fake_timing(*args: Any, **kwargs: Any) -> Dict[str, Any]:
        captured.update(kwargs)
        meta_out = kwargs.get("adaptive_meta_out")
        if isinstance(meta_out, dict):
            meta_out["model_1"] = {
                "warmup_runs": 5,
                "steady_runs": 10,
                "total_runs": 15,
                "converged": True,
                "relative_half_width": 0.01,
            }
        return {
            "model_1": {
                "mean": 1.0,
                "std": 0.1,
                "p50": 1.0,
                "p95": 1.1,
                "p99": 1.2,
            }
        }

    with patch(
        "pteval.tools.timing.get_inference_time", side_effect=fake_timing
    ), patch("pteval.tools.timing.fancy_printer") as printer:
        with tools_cfg.override(fancy_print=False, precision=5):
            tools.calibrate_inf_param(nn.Linear(4, 2), torch.randn(1, 4))
        assert captured["precision"] == 5
        printer.assert_not_called()

    with patch(
        "pteval.tools.timing.get_inference_time", side_effect=fake_timing
    ), patch("pteval.tools.timing.fancy_printer") as printer:
        with tools_cfg.override(fancy_print=True, precision=4):
            tools.calibrate_inf_param(nn.Linear(4, 2), torch.randn(1, 4))
        assert captured["precision"] == 4
        printer.assert_called_once()


def test_calibrate_inf_param_and_exports(monkeypatch):
    active = {"name": "model_1"}
    model = _TaggedModel("model_1", active)
    _install_ticks(monkeypatch, {"model_1": [1.0] * 200}, active)
    calibrated = tools.calibrate_inf_param(
        model,
        torch.randn(1, 4),
        tol=0.01,
        min_warmup=5,
        max_warmup=15,
        min_runs=10,
        max_runs=20,
        check_every=5,
        bootstrap_resamples=100,
        fancy_print=False,
    )
    info = calibrated["model_1"]
    for key in (
        "recommended_skip_first",
        "recommended_frequency",
        "recommended_skip_last",
        "converged",
        "estimate_ms",
        "relative_half_width",
        "warmup_runs",
        "steady_runs",
        "total_runs",
        "mean_ms",
        "std_ms",
        "p50_ms",
        "p95_ms",
        "p99_ms",
    ):
        assert key in info
    assert info["recommended_skip_first"] == info["warmup_runs"]
    assert info["recommended_frequency"] == info["total_runs"]
    assert info["recommended_skip_last"] == 0
    assert info["converged"] is True
    assert pteval.calibrate_inf_param is tools.calibrate_inf_param
    assert "calibrate_inf_param" in pteval.tools.__all__


def test_evaluate_models_forwards_adaptive_flags():
    captured: Dict[str, Any] = {}
    meta: Dict[str, Dict[str, Any]] = {}

    def fake_timing(*args: Any, **kwargs: Any) -> Dict[str, Any]:
        captured.update(kwargs)
        return {"model_1": (1.0, 0.1)}

    with patch("pteval.integrated_evaluation.get_inference_time", side_effect=fake_timing):
        evaluate_models(
            nn.Linear(4, 2),
            torch.randn(1, 4),
            metrics=["inf_cpu"],
            devices="cpu",
            adaptive_inference=True,
            adaptive_tol=0.02,
            adaptive_min_runs=8,
            adaptive_max_runs=60,
            adaptive_meta_out=meta,
            bootstrap_seed=123,
            fancy_print=False,
        )
    assert captured["adaptive"] is True
    assert captured["tol"] == pytest.approx(0.02)
    assert captured["min_runs"] == 8
    assert captured["max_runs"] == 60
    assert captured["adaptive_meta_out"] is meta
    assert captured["bootstrap_seed"] == 123


def test_evaluate_models_rejects_adaptive_meta_out_with_multiple_devices():
    with patch(
        "pteval.integrated_evaluation.device_handler",
        return_value=["cpu", "cuda:0"],
    ), patch(
        "pteval.integrated_evaluation.metrics_handler",
        return_value={"inf_cpu": None, "inf_gpu": None},
    ):
        with pytest.raises(ValueError, match="adaptive_meta_out"):
            evaluate_models(
                nn.Linear(4, 2),
                torch.randn(1, 4),
                metrics=["inf_cpu", "inf_gpu"],
                devices=["cpu", "cuda:0"],
                adaptive_inference=True,
                adaptive_meta_out={},
                fancy_print=False,
            )


def test_evaluate_models_json_environment_omits_fixed_counts_when_adaptive(
    tmp_path,
):
    export_path = tmp_path / "adaptive_env.json"

    def fake_timing(*args: Any, **kwargs: Any) -> Dict[str, Any]:
        return {"model_1": (1.0, 0.1)}

    with patch(
        "pteval.integrated_evaluation.get_inference_time",
        side_effect=fake_timing,
    ):
        evaluate_models(
            nn.Linear(4, 2),
            torch.randn(1, 4),
            metrics=["inf_cpu"],
            devices="cpu",
            adaptive_inference=True,
            adaptive_tol=0.02,
            adaptive_min_runs=8,
            adaptive_max_runs=60,
            export_format="json",
            export_path=str(export_path),
            fancy_print=False,
        )
    payload = json.loads(export_path.read_text(encoding="utf-8"))
    environment = payload["_environment"]
    assert environment["timed_runs"] is None
    assert environment["skip_first_runs"] is None
    assert environment["skip_last_runs"] is None


def test_run_matrix_environment_omits_fixed_counts_when_adaptive(tmp_path):
    script = (
        Path(__file__).resolve().parents[1] / "benchmarks" / "run_matrix.py"
    )
    spec = importlib.util.spec_from_file_location(
        "run_matrix_adaptive_test_module", str(script)
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    captured: List[Dict[str, Any]] = []

    def fake_environment(**kwargs: Any) -> Dict[str, Any]:
        captured.append(kwargs)
        return {}

    args = argparse.Namespace(
        smoke=True,
        strict_models=None,
        devices=["cpu"],
        runtimes="eager",
        batch_sizes=[1],
        precisions=["fp32"],
        warmup=2,
        runs=5,
        seed=1,
        adaptive=True,
        tol=0.01,
        output_dir=str(tmp_path / "adaptive"),
    )
    with patch.object(
        module, "get_environment_info", side_effect=fake_environment
    ), patch.object(module, "get_model_registry", return_value={}):
        assert module._run(args) == 0
    assert captured[0]["frequency"] is None
    assert captured[0]["skip_first"] is None
    assert captured[0]["skip_last"] is None

    captured.clear()
    args.adaptive = False
    args.output_dir = str(tmp_path / "fixed")
    with patch.object(
        module, "get_environment_info", side_effect=fake_environment
    ), patch.object(module, "get_model_registry", return_value={}):
        assert module._run(args) == 0
    assert captured[0]["frequency"] == 7
    assert captured[0]["skip_first"] == 2
    assert captured[0]["skip_last"] == 0


def test_compare_runtimes_adaptive_metadata_and_export(tmp_path):
    model = nn.Linear(4, 2)
    x = torch.randn(2, 4)
    captured: Dict[str, Any] = {}
    fake_raw = {
        "inf_cpu": {
            "eager": {
                "mean": 2.0,
                "std": 0.2,
                "p50": 2.0,
                "p95": 2.2,
                "p99": 2.3,
            },
            "compile": {
                "mean": 1.0,
                "std": 0.1,
                "p50": 1.0,
                "p95": 1.1,
                "p99": 1.2,
            },
        },
        "size": {"eager": 12, "compile": 12},
    }

    def fake_evaluate(*args: Any, **kwargs: Any) -> Dict[str, Any]:
        captured.update(kwargs)
        meta_out = kwargs.get("adaptive_meta_out")
        if meta_out is not None:
            meta_out.update(
                {
                    "eager": {
                        "warmup_runs": 10,
                        "steady_runs": 15,
                        "total_runs": 25,
                        "converged": True,
                        "relative_half_width": 0.005,
                    },
                    "compile": {
                        "warmup_runs": 10,
                        "steady_runs": 20,
                        "total_runs": 30,
                        "converged": True,
                        "relative_half_width": 0.008,
                    },
                }
            )
        return fake_raw

    export_path = tmp_path / "adaptive.csv"
    with patch(
        "pteval.tools.runtimes.build_runtime_variants",
        return_value={"eager": model, "compile": model},
    ), patch(
        "pteval.integrated_evaluation.evaluate_models", side_effect=fake_evaluate
    ):
        out = compare_runtimes(
            model,
            x,
            runtimes=("eager", "compile"),
            device="cpu",
            adaptive=True,
            tol=0.02,
            min_runs=8,
            max_runs=60,
            bootstrap_seed=321,
            include_environment=True,
            export_format="csv",
            export_path=str(export_path),
            fancy_print=False,
        )
    assert captured["adaptive_inference"] is True
    assert captured["adaptive_tol"] == pytest.approx(0.02)
    assert captured["adaptive_min_runs"] == 8
    assert captured["adaptive_max_runs"] == 60
    assert captured["bootstrap_seed"] == 321
    assert out["adaptive"]["compile"]["total_runs"] == 30
    environment = out["environment"]
    assert environment["timed_runs"] is None
    assert environment["skip_first_runs"] is None
    assert environment["skip_last_runs"] is None
    assert export_path.is_file()
    header = export_path.read_text(encoding="utf-8").splitlines()[0]
    assert "adaptive" not in header.lower()


def _load_eval_adaptive_module():
    script = (
        Path(__file__).resolve().parents[1]
        / "benchmarks"
        / "eval_adaptive.py"
    )
    spec = importlib.util.spec_from_file_location(
        "eval_adaptive_test_module", str(script)
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, script


def test_eval_adaptive_model_registry_flags(monkeypatch):
    module, _script = _load_eval_adaptive_module()
    args = module._parse_args(
        ["--models", "resnet18,transformer_encoder_6l", "--strict-models"]
    )
    assert args.models == ["resnet18", "transformer_encoder_6l"]
    assert args.strict_models is True
    relaxed = module._parse_args(["--models", "resnet18", "--no-strict-models"])
    assert relaxed.strict_models is False
    smoke_models = module._select_models(True, None)
    assert [name for name, _spec in smoke_models] == [
        "smoke_cnn",
        "smoke_transformer",
    ]
    selected = module._select_models(False, ["resnet18"])
    assert [name for name, _spec in selected] == ["resnet18"]
    with pytest.raises(ValueError, match="Unknown model"):
        module._select_models(False, ["does_not_exist"])

    records = [
        {
            "method": "adaptive",
            "fixed_runs": None,
            "tol": 0.01,
            "total_runs": 20,
            "wall_time_s": 0.1,
            "relative_error": 0.01,
            "ci_covers_gt": True,
            "converged": True,
            "time_saved_pct": {"10": 10.0},
            "run_reduction_pct": {"10": 20.0},
        },
        {
            "method": "adaptive",
            "fixed_runs": None,
            "tol": 0.01,
            "total_runs": 30,
            "wall_time_s": 0.2,
            "relative_error": 0.02,
            "ci_covers_gt": False,
            "converged": False,
            "time_saved_pct": {"10": 5.0},
            "run_reduction_pct": {"10": 10.0},
        },
        {
            "method": "adaptive",
            "fixed_runs": None,
            "tol": 0.01,
            "total_runs": 25,
            "wall_time_s": 0.15,
            "relative_error": 0.015,
            "ci_covers_gt": None,
            "converged": True,
            "time_saved_pct": {"10": 7.0},
            "run_reduction_pct": {"10": 15.0},
        },
    ]
    summary = module._summarize("m", 1, records, [10])
    assert summary["coverage_rate"] == pytest.approx(0.5)

    monkeypatch.setattr(
        module,
        "_select_models",
        lambda smoke, requested: [("fake_fallback", (None, None, "cnn", True))],
    )
    monkeypatch.setattr(
        module,
        "_build_model_and_inputs",
        lambda *args, **kwargs: (
            nn.Linear(4, 2),
            torch.randn(1, 4),
            "cnn",
            "fallback",
        ),
    )
    fake_args = argparse.Namespace(
        seed=1,
        smoke=False,
        strict_models=None,
        models=None,
        batch_sizes=[1],
    )
    with pytest.raises(module._StrictModelError):
        module._run(fake_args)


def test_eval_adaptive_smoke(tmp_path):
    _module, script = _load_eval_adaptive_module()
    completed = subprocess.run(
        [
            sys.executable,
            str(script),
            "--smoke",
            "--output-dir",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert completed.returncode == 0, completed.stderr
    json_path = tmp_path / "adaptive_eval_results.json"
    md_path = tmp_path / "table_adaptive_vs_fixed.md"
    tex_path = tmp_path / "table_adaptive_vs_fixed.tex"
    assert json_path.is_file()
    assert md_path.is_file()
    assert tex_path.is_file()
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["metadata"]["smoke"] is True
    assert payload["metadata"]["models"] == ["smoke_cnn", "smoke_transformer"]
    assert payload["metadata"]["strict_models"] is False
    assert payload["metadata"]["fixed_runs"] == [10, 25]
    assert payload["metadata"]["tols"] == [0.02, 0.05]
    assert payload["metadata"]["trials"] == 2
    assert len(payload["ground_truth"]) == 2
    assert payload["trials"]
    assert payload["summary"]
    md_text = md_path.read_text(encoding="utf-8")
    tex_text = tex_path.read_text(encoding="utf-8")
    assert "Adaptive" in md_text
    assert r"\toprule" in tex_text
    assert r"\bottomrule" in tex_text
    assert r"% Requires \usepackage{graphicx}" in tex_text
    assert r"\resizebox{\textwidth}{!}{" in tex_text
    assert tex_text.index(r"\resizebox{") < tex_text.index(r"\begin{tabular}")
    assert all(
        math.isfinite(value)
        for row in payload["ground_truth"]
        for value in (row["median_ms"], row["mean_ms"])
    )
