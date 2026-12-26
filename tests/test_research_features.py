from __future__ import annotations

import json
import math
import types
from unittest.mock import mock_open, patch

import pytest
import torch
import torch.nn as nn

from pteval import __version__, evaluate_models, tools
from pteval.utils import (
    _holm_bonferroni,
    effective_gflops,
    holm_bonferroni,
    mean_confidence_interval,
    tail_ratio,
    throughput_per_gb,
    welch_t_test,
)


def test_environment_info_contains_expected_keys_and_is_json_ready():
    info = tools.get_environment_info(
        device="cpu", use_amp=True, amp_dtype=torch.bfloat16,
        frequency=20, skip_first=3, skip_last=2,
    )
    for key in (
        "pteval_version", "python_version", "os", "torch_version",
        "cuda_version", "cudnn_version", "cuda_available",
        "cuda_device_count", "gpu_name", "cpu_count",
        "torch_num_threads", "tf32_matmul", "tf32_cudnn",
        "cudnn_benchmark", "cudnn_deterministic", "device",
        "amp_enabled", "amp_dtype", "timed_runs", "skip_first_runs",
        "skip_last_runs",
    ):
        assert key in info
    assert info["pteval_version"] == __version__
    assert info["amp_enabled"] is True
    assert info["amp_dtype"] == "bfloat16"
    assert info["timed_runs"] == 20
    assert info["skip_first_runs"] == 3
    assert info["skip_last_runs"] == 2
    assert info["device"] == "cpu"
    json.dumps(info)


def test_environment_info_exported_from_utils_and_package():
    import pteval
    from pteval.utils import get_environment_info as utils_get_environment_info

    assert utils_get_environment_info is tools.get_environment_info
    assert pteval.get_environment_info is tools.get_environment_info
    info = utils_get_environment_info(device="cpu")
    assert "torch_version" in info
    assert "tf32_matmul" in info
    assert "tf32_cudnn" in info
    assert "torch_num_threads" in info


def test_environment_info_extra_reproducibility_fields():
    import sys
    import types

    fake_ort = types.ModuleType("onnxruntime")
    fake_ort.__version__ = "9.9.9"
    fake_ort.get_available_providers = lambda: ["CPUExecutionProvider"]
    with patch.dict(sys.modules, {"onnxruntime": fake_ort}), patch(
        "pteval.utils.device.find_spec", return_value=object()
    ), patch("pteval.utils.device.platform.processor", return_value="Fake CPU"):
        info = tools.get_environment_info(device="cpu")
    assert info["cpu_model"] == "Fake CPU"
    assert info["onnxruntime_version"] == "9.9.9"
    assert info["onnxruntime_providers"] == ["CPUExecutionProvider"]
    assert "allow_fp16_reduced_precision_reduction" in info
    assert isinstance(
        info["allow_fp16_reduced_precision_reduction"], (bool, type(None))
    )

    with patch("pteval.utils.device.find_spec", return_value=None):
        info_no_ort = tools.get_environment_info(device="cpu")
    assert info_no_ort["onnxruntime_version"] is None
    assert info_no_ort["onnxruntime_providers"] is None


def test_environment_info_cpu_model_keeps_specific_processor_and_falls_back():
    from pteval.utils import device as device_mod

    with patch("pteval.utils.device.platform.processor", return_value="Fake CPU"):
        info = tools.get_environment_info(device="cpu")
    assert info["cpu_model"] == "Fake CPU"

    for generic in ("", "x86_64", "AMD64", "aarch64", "arm", "arm64", "i386", "i686"):
        with patch(
            "pteval.utils.device.platform.processor", return_value=generic
        ), patch(
            "pteval.utils.device.platform.system", return_value="Linux"
        ), patch(
            "pteval.utils.device.open",
            mock_open(read_data="processor\t: 0\nmodel name\t: Test CPU\n"),
            create=True,
        ):
            info = tools.get_environment_info(device="cpu")
        assert info["cpu_model"] == "Test CPU"

    with patch("pteval.utils.device.platform.processor", return_value="arm64"), patch(
        "pteval.utils.device.platform.system", return_value="Linux"
    ), patch(
        "pteval.utils.device.open",
        mock_open(read_data="processor\t: 0\nHardware\t: ARM Test Board\n"),
        create=True,
    ):
        info = tools.get_environment_info(device="cpu")
    assert info["cpu_model"] == "ARM Test Board"

    with patch("pteval.utils.device.platform.processor", return_value="x86_64"), patch(
        "pteval.utils.device.platform.system", return_value="Darwin"
    ), patch(
        "pteval.utils.device.subprocess.run",
        return_value=types.SimpleNamespace(stdout="Apple M1\n", returncode=0),
    ):
        info = tools.get_environment_info(device="cpu")
    assert info["cpu_model"] == "Apple M1"

    with patch("pteval.utils.device.platform.processor", return_value="x86_64"), patch(
        "pteval.utils.device.platform.system", return_value="Windows"
    ):
        info = tools.get_environment_info(device="cpu")
    assert info["cpu_model"] is None

    with patch(
        "pteval.utils.device.open", side_effect=OSError("missing"), create=True
    ):
        assert device_mod._read_linux_cpu_model() is None
    with patch(
        "pteval.utils.device.subprocess.run", side_effect=OSError("missing")
    ):
        assert device_mod._read_macos_cpu_model() is None


def test_environment_info_reports_gpu_name_for_cuda_device():
    with patch("torch.cuda.is_available", return_value=True), patch(
        "torch.cuda.device_count", return_value=2
    ), patch("torch.cuda.get_device_name", return_value="Fake GPU") as name_mock:
        info = tools.get_environment_info(device="cuda:1")
    assert info["gpu_name"] == "Fake GPU"
    assert info["cuda_device_count"] == 2
    name_mock.assert_called_once_with(1)


def test_json_export_embeds_environment_and_latex_comments_are_optional(tmp_path):
    model = nn.Linear(4, 2)
    x = torch.randn(1, 4)
    out_file = tmp_path / "result.json"
    evaluate_models(
        model,
        inputs=x,
        metrics=["size"],
        devices="cpu",
        export_format="json",
        export_path=str(out_file),
        fancy_print=False,
    )
    payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert "model_1" in payload
    assert payload["_environment"]["pteval_version"] == __version__
    assert payload["_environment"]["timed_runs"] == 32

    out_tex_no_comments = tmp_path / "result_no_comments.tex"
    evaluate_models(
        model,
        inputs=x,
        metrics=["size"],
        devices="cpu",
        export_format="latex",
        export_path=str(out_tex_no_comments),
        fancy_print=False,
    )
    assert "% pteval-environment" not in out_tex_no_comments.read_text(encoding="utf-8")

    out_tex = tmp_path / "result.tex"
    evaluate_models(
        model,
        inputs=x,
        metrics=["size"],
        devices="cpu",
        export_format="latex",
        export_path=str(out_tex),
        include_latex_comments=True,
        fancy_print=False,
    )
    tex_text = out_tex.read_text(encoding="utf-8")
    assert f"% pteval-environment pteval_version: {__version__}" in tex_text
    assert tex_text.index("% pteval-environment") < tex_text.index(r"\begin{tabular}")


def test_public_holm_bonferroni_export_and_alias():
    from pteval import utils as pteval_utils

    assert "holm_bonferroni" in pteval_utils.__all__
    assert holm_bonferroni is _holm_bonferroni
    assert holm_bonferroni([0.01, 0.02, 0.04]) == pytest.approx([0.03, 0.04, 0.04])
    assert _holm_bonferroni([0.5, 0.5]) == pytest.approx([1.0, 1.0])
    mapping = holm_bonferroni({"a": 0.04, "b": 0.01})
    assert mapping["a"] == pytest.approx(0.04)
    assert mapping["b"] == pytest.approx(0.02)


def test_mean_confidence_interval_uses_exact_student_t_for_small_samples():
    cases = (
        (
            [10.0, 11.0, 12.0],
            11.0,
            1.0,
            (
                (0.90, 2.919985580355516, 1.6448536269514722),
                (0.99, 9.924843200683996, 2.5758293035489004),
            ),
        ),
        (
            [10.0, 11.0, 12.0, 13.0, 14.0],
            12.0,
            math.sqrt(2.5),
            (
                (0.90, 2.131846786326649, 1.6448536269514722),
                (0.99, 4.604094871415897, 2.5758293035489004),
            ),
        ),
    )
    for values, mean, std, expected in cases:
        for confidence, t_value, z_value in expected:
            low, high = mean_confidence_interval(values, confidence=confidence)
            half_width = t_value * std / math.sqrt(len(values))
            assert low == pytest.approx(mean - half_width, rel=1e-6)
            assert high == pytest.approx(mean + half_width, rel=1e-6)
            normal_half_width = z_value * std / math.sqrt(len(values))
            assert abs(half_width - normal_half_width) > 1e-3



def test_statistical_helpers_confidence_intervals_and_welch():
    low, high = mean_confidence_interval([10.0, 11.0, 12.0])
    assert low < 11.0 < high
    same_low, same_high = mean_confidence_interval([5.0])
    assert same_low == same_high == 5.0
    with pytest.raises(ValueError, match="without finite values"):
        mean_confidence_interval([float("nan")])
    with pytest.raises(ValueError, match="confidence"):
        mean_confidence_interval([1.0, 2.0], confidence=1.5)

    result = welch_t_test([1.0, 1.1, 0.9, 1.05], [2.0, 2.1, 1.9, 2.05])
    assert result["significant"] is True
    assert 0.0 <= result["p_value"] < 0.05
    assert result["t"] < 0
    assert result["df"] > 0

    same = welch_t_test([1.0, 1.0], [1.0, 1.0])
    assert same["t"] == 0.0
    assert same["p_value"] == 1.0
    assert same["significant"] is False

    with pytest.raises(ValueError, match="alpha"):
        welch_t_test([1.0, 2.0], [1.0, 2.0], alpha=0.0)
    with pytest.raises(ValueError, match="at least two"):
        welch_t_test([1.0], [1.0, 2.0])


def test_efficiency_helpers_and_validation():
    assert effective_gflops(2e9, 1000.0) == pytest.approx(2.0)
    assert effective_gflops(0.0, 0.0) == 0.0
    assert effective_gflops(1.0, 0.0) == float("inf")
    with pytest.raises(ValueError, match=">= 0"):
        effective_gflops(-1.0, 1.0)

    assert throughput_per_gb(1000.0, 2e9) == pytest.approx(500.0)
    with pytest.raises(ValueError, match="> 0"):
        throughput_per_gb(1000.0, 0.0)

    assert tail_ratio(2.0, 1.0) == pytest.approx(2.0)
    assert tail_ratio(1.0, 0.0) == float("inf")
    assert tail_ratio(0.0, 0.0) == 0.0
    with pytest.raises(ValueError, match=">= 0"):
        tail_ratio(-1.0, 1.0)


def test_compare_models_significant_faster_model_and_structure():
    models = {"a": nn.Linear(4, 2), "b": nn.Linear(4, 2)}
    inputs = {"a": torch.randn(2, 4), "b": torch.randn(2, 4)}
    raw = {
        "a": [1.0, 1.02, 0.99, 1.01, 1.0, 0.98],
        "b": [2.0, 2.03, 1.98, 2.01, 2.02, 1.99],
    }
    with patch(
        "pteval.tools.statistics.get_inference_time", return_value=raw
    ) as time_mock:
        out = tools.compare_models(
            models, inputs, device="cpu", frequency=8, skip_first=1,
            skip_last=1, fancy_print=False,
        )
    assert time_mock.call_args.kwargs["z_scores_t"] == float("inf")
    assert time_mock.call_args.kwargs["return_raw_nums"] is True
    assert time_mock.call_args.kwargs["offload_per_iter"] is False
    assert set(out["models"]) == {"a", "b"}
    assert out["models"]["a"]["status"] == "ok"
    assert out["models"]["a"]["runs"] == 6
    assert out["models"]["a"]["ci95_low_ms"] < out["models"]["a"]["mean_ms"]
    assert out["models"]["a"]["ci95_high_ms"] > out["models"]["a"]["mean_ms"]
    pair = out["pairs"]["a vs b"]
    assert pair["status"] == "ok"
    assert pair["significant"] is True
    assert pair["faster"] == "a"
    assert pair["mean_diff_ms"] == pytest.approx(-1.005)
    assert pair["p_value_adj"] == pytest.approx(pair["p_value"])
    assert pair["significant_adj"] is True
    assert 0.0 <= pair["p_value_mann_whitney"] < 0.05
    assert pair["p_value_mann_whitney_adj"] == pytest.approx(
        pair["p_value_mann_whitney"]
    )
    assert pair["significant_mann_whitney"] is True
    assert pair["significant_mann_whitney_adj"] is True
    assert pair["cohens_d"] < 0.0
    assert pair["hedges_g"] == pytest.approx(
        pair["cohens_d"] * (1.0 - 3.0 / (4.0 * 12 - 9.0))
    )
    assert pair["speedup_pct"] == pytest.approx(
        (2.005 - 1.0) / 2.005 * 100.0
    )
    assert out["alpha"] == 0.05
    assert out["confidence"] == 0.95


def test_compare_models_holm_bonferroni_adjustment_across_three_models():
    from pteval.tools.statistics import _holm_bonferroni

    assert _holm_bonferroni([0.01, 0.02, 0.04]) == pytest.approx(
        [0.03, 0.04, 0.04]
    )
    assert _holm_bonferroni([0.5, 0.5]) == pytest.approx([1.0, 1.0])
    assert _holm_bonferroni([]) == []

    models = {
        "a": nn.Linear(4, 2),
        "b": nn.Linear(4, 2),
        "c": nn.Linear(4, 2),
    }
    inputs = {name: torch.randn(2, 4) for name in models}
    raw = {
        "a": [1.0, 1.01, 0.99, 1.0, 1.0],
        "b": [2.0, 2.01, 1.99, 2.0, 2.0],
        "c": [1.05, 1.06, 1.04, 1.05, 1.05],
    }
    with patch("pteval.tools.statistics.get_inference_time", return_value=raw):
        out = tools.compare_models(models, inputs, fancy_print=False)
    ok_pairs = [
        key for key, pair in out["pairs"].items() if pair.get("status") == "ok"
    ]
    assert len(ok_pairs) == 3
    raw_ps = [out["pairs"][key]["p_value"] for key in ok_pairs]
    expected = _holm_bonferroni(raw_ps)
    for key, p_adj in zip(ok_pairs, expected):
        pair = out["pairs"][key]
        assert pair["p_value_adj"] == pytest.approx(p_adj)
        assert pair["p_value_adj"] >= pair["p_value"]
        assert pair["significant_adj"] is (p_adj < out["alpha"])
        assert pair["p_value_mann_whitney_adj"] >= pair["p_value_mann_whitney"]
        assert pair["significant_mann_whitney_adj"] is (
            pair["p_value_mann_whitney_adj"] < out["alpha"]
        )
        assert "cohens_d" in pair and "hedges_g" in pair
        assert pair["speedup_pct"] >= 0.0


def test_compare_models_requires_two_models_and_reports_oom():
    model = nn.Linear(4, 2)
    with pytest.raises(ValueError, match="at least two models"):
        tools.compare_models(model, torch.randn(1, 4), fancy_print=False)

    models = {"a": nn.Linear(4, 2), "b": nn.Linear(4, 2)}
    inputs = {"a": torch.randn(2, 4), "b": torch.randn(2, 4)}
    raw = {"a": [1.0, 1.0, 1.0], "b": "OutOfMem"}
    with patch("pteval.tools.statistics.get_inference_time", return_value=raw):
        out = tools.compare_models(models, inputs, fancy_print=False)
    assert out["models"]["b"]["status"] == "OutOfMem"
    pair = out["pairs"]["a vs b"]
    assert pair["status"] == "OutOfMem"
    assert "faster" not in pair


class BatchLimitModel(nn.Module):
    def __init__(self, limit: int):
        super().__init__()
        self.limit = limit
        self.lin = nn.Linear(4, 2)

    def forward(self, x):
        if x.shape[0] > self.limit:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2 GiB")
        return self.lin(x)


def test_get_max_batch_size_binary_search_and_oom_paths():
    model = BatchLimitModel(limit=8)
    x = torch.randn(4, 4)
    assert tools.get_max_batch_size(
        model, x, device="cpu", min_batch_size=1, max_batch_size=64,
        fancy_print=False,
    ) == {"model_1": 8}

    class AlwaysOOM(nn.Module):
        def forward(self, x):
            raise RuntimeError("CUDA out of memory")

    assert tools.get_max_batch_size(
        AlwaysOOM(), x, device="cpu", fancy_print=False
    ) == {"model_1": "OutOfMem"}

    with pytest.raises(ValueError, match="min_batch_size"):
        tools.get_max_batch_size(model, x, min_batch_size=0, fancy_print=False)
    with pytest.raises(ValueError, match="max_batch_size"):
        tools.get_max_batch_size(
            model, x, min_batch_size=4, max_batch_size=2, fancy_print=False
        )


def test_sweep_batch_sizes_returns_pareto_points_and_stops_on_oom():
    model = nn.Linear(4, 2)
    x = torch.randn(1, 4)
    points = tools.sweep_batch_sizes(
        model, x, batch_sizes=[1, 2, 4], device="cpu",
        frequency=6, skip_first=1, skip_last=1, fancy_print=False,
    )["model_1"]
    assert [p["batch_size"] for p in points] == [1, 2, 4]
    for point in points:
        assert point["status"] == "ok"
        assert point["latency_ms"] > 0
        assert point["ci95_low_ms"] <= point["latency_ms"] + 1e-6
        assert point["ci95_high_ms"] >= point["latency_ms"] - 1e-6
        assert point["throughput_samples_per_s"] == pytest.approx(
            point["batch_size"] * 1000.0 / point["latency_ms"]
        )
        assert point["tail_ratio"] == pytest.approx(
            point["p99_ms"] / point["p50_ms"]
        )

    fake = {
        "model_1": {
            "mean": 1.0, "std": 0.1, "ci95_low": 0.9, "ci95_high": 1.1,
            "p50": 0.95, "p95": 1.2, "p99": 1.3,
        }
    }

    def fake_timing(models, inputs, **kwargs):
        if inputs["model_1"].shape[0] > 2:
            return {"model_1": "OutOfMem"}
        return fake

    with patch("pteval.tools.scaling.get_inference_time", side_effect=fake_timing):
        oom_points = tools.sweep_batch_sizes(
            model, x, batch_sizes=[1, 2, 4, 8], device="cpu",
            frequency=4, skip_first=1, skip_last=1, fancy_print=False,
        )["model_1"]
    assert [p["batch_size"] for p in oom_points] == [1, 2, 4]
    assert oom_points[-1]["status"] == "OutOfMem"
    assert oom_points[-1]["latency_ms"] is None
    assert oom_points[-1]["throughput_samples_per_s"] is None

    with pytest.raises(ValueError, match="positive integer"):
        tools.sweep_batch_sizes(model, x, batch_sizes=[1, 0], fancy_print=False)
    with pytest.raises(ValueError, match="at least one"):
        tools.sweep_batch_sizes(model, x, batch_sizes=[], fancy_print=False)


def test_evaluate_models_derived_efficiency_metrics_and_ci_columns(tmp_path):
    model = nn.Linear(4, 2)
    x = torch.randn(4, 4)
    fake_time = {
        "model_1": {
            "mean": 10.0, "std": 1.0, "ci95_low": 9.0, "ci95_high": 11.0,
            "p50": 9.0, "p95": 12.0, "p99": 13.0,
        }
    }
    with patch(
        "pteval.integrated_evaluation.device_handler",
        return_value=["cpu", "cuda:0"],
    ), patch(
        "pteval.integrated_evaluation.metrics_handler",
        return_value={"inf_gpu": None, "flops": None, "gpu_mem": None},
    ), patch(
        "pteval.integrated_evaluation.get_inference_time", return_value=fake_time
    ), patch(
        "pteval.integrated_evaluation.get_flops",
        return_value={"model_1": 2e9},
    ), patch(
        "pteval.integrated_evaluation.get_gpu_mem_usage",
        return_value={"model_1": 2e9},
    ):
        out = evaluate_models(
            model,
            inputs=x,
            metrics=["inf_gpu", "flops", "gpu_mem"],
            devices="cuda:0",
            include_throughput=True,
            include_percentiles=True,
            smart_units_format=False,
            export_format="csv",
            export_path=str(tmp_path / "derived.csv"),
            fancy_print=False,
        )
    header = (tmp_path / "derived.csv").read_text(encoding="utf-8").splitlines()[0]
    assert "throughput_per_gb_vram(samples/s/GB, SI)" in header
    assert out["effective_gflops"]["model_1"] == pytest.approx(200.0)
    assert out["throughput_per_gb_vram"]["model_1"] == pytest.approx(200.0)
    assert out["inf_gpu_tail_ratio"]["model_1"] == pytest.approx(round(13.0 / 9.0, 3))
    assert out["inf_gpu_ci95_low"]["model_1"] == pytest.approx(9.0)
    assert out["inf_gpu_ci95_high"]["model_1"] == pytest.approx(11.0)
