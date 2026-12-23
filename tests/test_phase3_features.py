from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from pteval import evaluate_models, tools
from pteval.utils import export_table


def test_export_table_formats_and_file(tmp_path):
    result = {"num_par": {"m_1": 55, "m_2": 10}, "inf_cpu(ms)": {"m_1": "0.1±0.01", "m_2": "OutOfMem"}}

    md = export_table(result, export_format="markdown")
    assert "| Model | num_par | inf_cpu(ms) |" in md
    assert "| m_1   | 55      | 0.1±0.01" in md

    csv_text = export_table(result, export_format="csv")
    assert csv_text.splitlines()[0] == "Model,num_par,inf_cpu(ms)"
    assert csv_text.splitlines()[1] == "m_1,55,0.1±0.01"

    tex = export_table(result, export_format="latex")
    assert r"\begin{tabular}{lrr}" in tex
    assert r"m\_1 & 55 & 0.1$\pm$0.01 \\" in tex
    assert r"\end{tabular}" in tex

    booktabs = export_table(result, export_format="latex", booktabs=True)
    assert r"\toprule" in booktabs
    assert r"\midrule" in booktabs
    assert r"\bottomrule" in booktabs
    assert r"\hline" not in booktabs

    out_file = tmp_path / "table.md"
    export_table(result, export_format="md", path=str(out_file))
    assert out_file.read_text(encoding="utf-8") == md

    with pytest.raises(ValueError, match="Unsupported export_format"):
        export_table(result, export_format="xlsx")
    with pytest.raises(ValueError, match="at least one metric"):
        export_table({})


def test_evaluate_models_export_and_amp(tmp_path):
    model = nn.Linear(4, 2)
    x = torch.randn(1, 4)
    out_file = tmp_path / "result.csv"

    out = evaluate_models(
        model,
        inputs=x,
        metrics=["num_par", "inf_cpu"],
        devices="cpu",
        frequency_inference=4,
        skip_first_inference=1,
        skip_last_inference=1,
        use_amp=True,
        amp_dtype=torch.bfloat16,
        export_format="csv",
        export_path=str(out_file),
    )
    assert out_file.exists()
    lines = out_file.read_text(encoding="utf-8").splitlines()
    header = lines[0].split(",")
    assert header[0] == "Model"
    assert header[1] == "num_par"
    assert header[2].startswith("inf_cpu(")
    assert lines[1].startswith("model_1,")
    assert "inf_cpu" in out


def test_get_inference_time_amp_dtype_validation():
    model = nn.Linear(4, 2)
    x = torch.randn(1, 4)
    with pytest.raises(ValueError, match="CPU autocast supports torch.bfloat16 only"):
        tools.get_inference_time(
            model, x, device="cpu", fancy_print=False, frequency=4,
            skip_first=1, skip_last=1, use_amp=True, amp_dtype=torch.float16,
        )
    with pytest.raises(ValueError, match="amp_dtype must be"):
        tools.get_inference_time(
            model, x, device="cpu", fancy_print=False, frequency=4,
            skip_first=1, skip_last=1, use_amp=True, amp_dtype=torch.float32,
        )


def test_get_gpu_mem_usage_peak_uses_max_memory():
    class DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(4, 2)

        def to(self, *args, **kwargs):
            return self

        def cpu(self):
            return self

        def forward(self, x):
            return self.lin(x)

    with patch("torch.cuda.is_available", return_value=True), patch(
        "torch.cuda.synchronize"
    ), patch("torch.cuda.empty_cache"), patch(
        "torch.cuda.memory_allocated", return_value=100
    ), patch("torch.cuda.reset_peak_memory_stats") as reset_mock, patch(
        "torch.cuda.max_memory_allocated", return_value=500
    ) as max_mock, patch(
        "pteval.tools.memory.push_to_device", side_effect=lambda d, dev: d
    ):
        res = tools.get_gpu_mem_usage(
            DummyModel(), torch.randn(1, 4), fancy_print=False, peak=True
        )
    assert res["model_1"] == 400
    reset_mock.assert_called_once()
    max_mock.assert_called_once()


def test_get_throughput_infers_and_overrides_batch_size():
    model = nn.Linear(4, 2)
    x = torch.randn(8, 4)
    fake_times = {"model_1": (10.0, 1.0)}
    with patch("pteval.tools.timing.get_inference_time", return_value=fake_times):
        inferred = tools.get_throughput(model, x, device="cpu", fancy_print=False)
        assert inferred["model_1"] == pytest.approx(800.0)
        override = tools.get_throughput(
            model, x, device="cpu", batch_size=4, fancy_print=False
        )
        assert override["model_1"] == pytest.approx(400.0)
        with pytest.raises(ValueError, match="batch size"):
            tools.get_throughput(model, x, device="cpu", batch_size=0, fancy_print=False)


def test_get_inference_time_include_percentiles():
    model = nn.Linear(4, 2)
    x = torch.randn(2, 4)
    out = tools.get_inference_time(
        model, x, device="cpu", fancy_print=False, frequency=6,
        skip_first=1, skip_last=1, include_percentiles=True,
    )
    stats = out["model_1"]
    assert set(stats) == {
        "mean", "std", "ci95_low", "ci95_high", "p50", "p95", "p99"
    }
    assert stats["p50"] <= stats["p95"] <= stats["p99"]
    assert stats["ci95_low"] <= stats["mean"] <= stats["ci95_high"]


def test_benchmark_function_reports_percentiles():
    counter = iter([0.0, 1.0, 10.0, 13.0, 20.0, 24.0, 30.0, 36.0, 40.0, 50.0])
    with patch("pteval.tools.timing.perf_counter", side_effect=lambda: next(counter)):
        stats = tools.ExecutionTimer.benchmark_function(
            lambda: None, runs=5, print_result=False, outlier_threshold=float("inf")
        )
    assert stats["p50"] == pytest.approx(4.0)
    assert stats["p95"] == pytest.approx(9.2)
    assert stats["p99"] == pytest.approx(9.84)


def test_export_table_json(tmp_path):
    result = {"num_par": {"m_1": 55, "m_2": 10}, "inf_cpu": {"m_1": "0.1±0.01", "m_2": "OutOfMem"}}
    text = export_table(result, export_format="json")
    payload = __import__("json").loads(text)
    assert payload == {
        "m_1": {"num_par": 55, "inf_cpu": "0.1±0.01"},
        "m_2": {"num_par": 10, "inf_cpu": "OutOfMem"},
    }
    out_file = tmp_path / "table.json"
    export_table(result, export_format="json", path=str(out_file))
    assert out_file.read_text(encoding="utf-8") == text


def test_execution_timer_device_sync():
    with patch("pteval.tools.timing.sync_device") as sync_mock:
        with tools.ExecutionTimer(device="mps"):
            pass
        tools.ExecutionTimer.measure_function(lambda: None, device="xpu")
        tools.ExecutionTimer.benchmark_function(
            lambda: None, runs=2, print_result=False, device="mps"
        )
        tools.ExecutionTimer.start(device="mps")
        tools.ExecutionTimer.end(print_result=False)
    devices_called = [call.args[0] for call in sync_mock.call_args_list]
    assert devices_called.count("mps") >= 4
    assert "xpu" in devices_called


def test_evaluate_models_lazy_defaults_no_warning_and_tool_kwargs():
    import inspect

    from pteval import tools_cfg

    sig = inspect.signature(evaluate_models)
    assert sig.parameters["metrics"].default is None
    assert sig.parameters["devices"].default is None

    model = nn.Linear(4, 2)
    x = torch.randn(1, 4)
    prev_handle = tools_cfg.handle_args
    prev_unpack = tools_cfg.auto_unpacking
    seen = {}

    def fake_par(*args, **kwargs):
        seen["handle_args"] = kwargs.get("handle_args")
        seen["auto_unpacking"] = kwargs.get("auto_unpacking")
        seen["cfg"] = (tools_cfg.handle_args, tools_cfg.auto_unpacking)
        return {"model_1": 10}

    with patch("pteval.integrated_evaluation.get_count_par", side_effect=fake_par):
        out = evaluate_models(
            model,
            inputs=None,
            metrics=["num_par"],
            devices="cpu",
            inputs_auto_unpacking=False,
        )
    assert out["num_par"]["model_1"] == 10
    assert seen == {
        "handle_args": False,
        "auto_unpacking": False,
        "cfg": (prev_handle, prev_unpack),
    }
    assert tools_cfg.handle_args is prev_handle
    assert tools_cfg.auto_unpacking is prev_unpack

    with patch("pteval.integrated_evaluation.export_table") as export_mock:
        export_mock.return_value = ""
        out = evaluate_models(model, inputs=x, devices="cpu", metrics=["inf_cpu"])
    assert "inf_cpu" in out


def test_evaluate_models_export_headers_with_units(tmp_path):
    model = nn.Linear(4, 2)
    x = torch.randn(1, 4)
    out_file = tmp_path / "result.csv"
    out = evaluate_models(
        model,
        inputs=x,
        metrics=["size", "inf_cpu"],
        devices="cpu",
        frequency_inference=4,
        skip_first_inference=1,
        skip_last_inference=1,
        export_format="csv",
        export_path=str(out_file),
    )
    assert list(out.keys()) == ["size", "inf_cpu"]
    import csv

    with out_file.open(encoding="utf-8", newline="") as handle:
        header = next(csv.reader(handle))
    assert header == ["Model", "Size(B, IEC)", header[2]]
    assert header[2].startswith("inf_cpu(")

    json_text = export_table(
        {"size": {"m": 1.5}}, headers={"size": "Size(KB)"}, export_format="json"
    )
    assert __import__("json").loads(json_text) == {"m": {"Size(KB)": 1.5}}


def test_evaluate_models_multi_backend_keys_and_amp_forwarding():
    model = nn.Linear(4, 2)
    x = torch.randn(1, 4)
    with patch(
        "pteval.integrated_evaluation.device_handler",
        return_value=["cuda:0", "xpu:0"],
    ), patch(
        "pteval.integrated_evaluation.metrics_handler",
        return_value={"inf_gpu": None},
    ), patch(
        "pteval.integrated_evaluation.get_inference_time",
        side_effect=lambda *a, **k: {"model_1": (1.0, 0.1)},
    ):
        out = evaluate_models(
            model, inputs=x, metrics="inf_gpu", devices=["cuda:0", "xpu:0"]
        )
    assert set(out) == {"inf_gpu[cuda:0]", "inf_gpu[xpu:0]"}

    with patch(
        "pteval.integrated_evaluation.device_handler",
        return_value=["cuda:0", "cuda:1"],
    ), patch(
        "pteval.integrated_evaluation.metrics_handler",
        return_value={"gpu_mem": None},
    ), patch(
        "pteval.integrated_evaluation.get_gpu_mem_usage",
        side_effect=lambda *a, **k: {"model_1": 1024},
    ) as mem_mock:
        out = evaluate_models(
            model,
            inputs=x,
            metrics="gpu_mem",
            devices=["cuda:0", "cuda:1"],
            use_amp=True,
            amp_dtype=torch.bfloat16,
        )
    assert set(out) == {"gpu_mem[cuda:0]", "gpu_mem[cuda:1]"}
    assert mem_mock.call_args.kwargs["use_amp"] is True
    assert mem_mock.call_args.kwargs["amp_dtype"] is torch.bfloat16


def test_get_throughput_per_model_batch_mapping_and_zero_latency():
    from collections import UserDict

    class FakeEncoding(UserDict):
        pass

    m1, m2 = nn.Linear(4, 2), nn.Linear(4, 2)
    models = {"m1": m1, "m2": m2}
    inputs = {"m1": torch.randn(4, 4), "m2": torch.randn(16, 4)}
    fake = {"m1": (10.0, 1.0), "m2": (20.0, 1.0)}
    with patch("pteval.tools.timing.get_inference_time", return_value=fake):
        out = tools.get_throughput(models, inputs, fancy_print=False)
    assert out["m1"] == pytest.approx(400.0)
    assert out["m2"] == pytest.approx(800.0)

    enc = FakeEncoding({"input_ids": torch.randn(4, 4)})
    with patch(
        "pteval.tools.timing.get_inference_time",
        side_effect=lambda *a, **k: {"model_1": (10.0, 1.0)},
    ) as time_mock:
        enc_out = tools.get_throughput(m1, enc, fancy_print=False)
    assert enc_out["model_1"] == pytest.approx(400.0)
    assert time_mock.call_args.kwargs["handle_args"] is False

    with patch(
        "pteval.tools.timing.get_inference_time",
        return_value={"model_1": (0.0, 0.0)},
    ):
        zero = tools.get_throughput(m1, torch.randn(2, 4), fancy_print=False)
    assert zero["model_1"] == float("inf")

    for bad in (True, 2.5, -1):
        with pytest.raises(ValueError, match="batch size"):
            tools.get_throughput(
                m1, torch.randn(2, 4), batch_size=bad, fancy_print=False
            )


def test_get_inference_time_flag_validation_and_torch_device():
    model = nn.Linear(4, 2)
    x = torch.randn(1, 4)
    with pytest.raises(ValueError, match="cannot be used together"):
        tools.get_inference_time(
            model,
            x,
            device="cpu",
            fancy_print=False,
            frequency=4,
            skip_first=1,
            skip_last=1,
            include_percentiles=True,
            return_raw_nums=True,
        )
    with pytest.raises(ValueError, match="z_scores_t"):
        tools.get_inference_time(
            model,
            x,
            device="cpu",
            fancy_print=False,
            frequency=4,
            skip_first=1,
            skip_last=1,
            z_scores_t=-1,
        )
    out = tools.get_inference_time(
        model,
        x,
        device=torch.device("cpu"),
        fancy_print=False,
        frequency=4,
        skip_first=1,
        skip_last=1,
    )
    assert isinstance(out["model_1"], tuple)


def test_tools_cfg_reset_and_override():
    from pteval import tools_cfg

    prev = {
        "precision": tools_cfg.precision,
        "fancy_print": tools_cfg.fancy_print,
        "handle_args": tools_cfg.handle_args,
    }
    try:
        with tools_cfg.override(precision=7, fancy_print=False):
            assert tools_cfg.precision == 7
            assert tools_cfg.fancy_print is False
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert tools_cfg.precision == prev["precision"]
    assert tools_cfg.fancy_print == prev["fancy_print"]

    with pytest.raises(TypeError, match="Unknown tools_cfg"):
        with tools_cfg.override(not_a_setting=True):
            pass

    tools_cfg.precision = 9
    tools_cfg.fancy_print = False
    tools_cfg.reset()
    assert tools_cfg.precision == 3
    assert tools_cfg.fancy_print is True
    assert tools_cfg.auto_unit is True
    assert tools_cfg.ignore_oom is True
    assert tools_cfg.auto_unpacking is True
    assert tools_cfg.handle_args is True


def test_model_wrapper_kwargs_collision_generate_warning_and_invalid_input():
    from pteval import model_wrapper

    class AddModel(nn.Module):
        def forward(self, a, b=0):
            return a + b

    wrapped = model_wrapper(AddModel(), unpack_inputs=True, model_args={"b": 5})
    out = wrapped({"a": torch.tensor(2.0), "b": 1.0})
    assert out.item() == 7.0

    with pytest.raises(TypeError, match="expects a mapping input"):
        wrapped([torch.tensor(1.0)])

    lin = model_wrapper(nn.Linear(4, 2), unpack_inputs=False, call_generate_attr=True)
    with pytest.warns(UserWarning, match="has no 'generate' method"):
        assert lin(torch.randn(1, 4)).shape == (1, 2)


def test_model_wrapper_unpack_positional_and_multi_input_tools():
    from pteval import model_wrapper

    class TwoInput(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Linear(4, 4, bias=False)
            self.b = nn.Linear(4, 2, bias=False)

        def forward(self, x1, x2):
            return self.b(self.a(x1) + x2)

    x1 = torch.randn(2, 4)
    x2 = torch.randn(2, 4)
    model = TwoInput()
    wrapped = model_wrapper(model, unpack_positional=True)
    assert torch.allclose(wrapped((x1, x2)), model(x1, x2))

    inf = tools.get_inference_time(
        TwoInput(), (x1, x2), device="cpu", fancy_print=False,
        frequency=4, skip_first=1, skip_last=1,
    )
    assert isinstance(inf["model_1"], tuple)

    out = evaluate_models(
        TwoInput(), inputs=(x1, x2), metrics=["num_par", "inf_cpu"],
        devices="cpu", frequency_inference=4,
        skip_first_inference=1, skip_last_inference=1,
    )
    assert out["num_par"]["model_1"] == 24
    assert "inf_cpu" in out


def test_input_handler_none_custom_mapping_and_device_handler_edges(caplog):
    from pteval import model_wrapper
    from pteval.utils import device_handler, input_handler

    with pytest.raises(TypeError, match="inputs must not be None"):
        input_handler({"m": nn.Linear(4, 2)}, None, auto_unpacking=False)

    class CustomModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(4, 2)

        def forward(self, custom_key):
            return self.lin(custom_key)

    wrapped = model_wrapper(CustomModel(), unpack_inputs=True)
    models = {"m": wrapped}
    with caplog.at_level("INFO", logger="pteval"):
        handled = input_handler(models, {"custom_key": torch.randn(1, 4)})
    assert set(handled["m"]) == {"custom_key"}

    class TFModel(CustomModel):
        def forward(self, input_ids):
            return self.lin(input_ids)

    models2 = {"m": TFModel()}
    with caplog.at_level("INFO", logger="pteval"):
        input_handler(models2, {"input_ids": torch.randn(1, 4)})
    assert isinstance(models2["m"], model_wrapper)
    assert "has been reconstructed" in caplog.text

    assert device_handler(torch.device("cpu")) == ["cpu"]
    with pytest.raises(ValueError, match="At least one device"):
        device_handler([])

    with patch("pteval.utils.handlers.get_available_devices", return_value=["cpu", "mps"]):
        assert device_handler("mps:0") == ["mps"]
    with patch("pteval.utils.handlers.get_available_devices", return_value=["cpu", "xpu"]):
        assert device_handler("xpu:0") == ["xpu"]
    with patch(
        "pteval.utils.handlers.get_available_devices",
        return_value=["cpu", "xpu:0", "xpu:1"],
    ):
        assert device_handler("xpu") == ["xpu:0"]
        assert device_handler("xpu:1") == ["xpu:1"]


def test_dynamic_metrics_devices_and_xpu_enumeration():
    from types import SimpleNamespace

    import pteval.utils.device as device_mod
    from pteval.utils import devices, metrics

    with patch("pteval.utils.device.get_available_metrics", return_value=["num_par"]):
        assert metrics._all_available_metrics == ["num_par"]
    with patch("pteval.utils.device.get_available_metrics", return_value=["size"]):
        assert metrics._all_available_metrics == ["size"]

    with patch("pteval.utils.device.get_available_devices", return_value=["cpu"]):
        assert devices._default_devices == ["cpu"]
        assert devices._all_available_devices == ["cpu"]
    with patch("torch.cuda.device_count", return_value=3):
        assert devices._all_cuda_exist_devices == ["cuda:0", "cuda:1", "cuda:2"]

    fake_xpu = SimpleNamespace(is_available=lambda: True, device_count=lambda: 2)
    with patch.object(torch, "xpu", fake_xpu, create=True), patch(
        "torch.cuda.is_available", return_value=False
    ), patch("pteval.utils.device.mps_available", return_value=False):
        assert device_mod.get_available_devices(True) == ["cpu", "xpu:0", "xpu:1"]
        assert device_mod.get_available_devices(False) == ["cpu", "xpu"]
    assert "flops" in metrics._all_xpu_metrics
    assert "macs" in metrics._all_xpu_metrics


def test_unit_roundtrip_latex_escaping_and_markdown_newlines():
    from pteval.utils import (
        export_table,
        get_numerical_unit,
        numerical_unit_to_num,
        time_unit_to_millisecond,
    )
    from pteval.utils.formatting import _latex_escape

    div, symbol = get_numerical_unit([1e12])
    assert (div, symbol) == (1e12, "T")
    assert numerical_unit_to_num(symbol) == 1e12
    for unit in ("us", "μs", "µs"):
        assert time_unit_to_millisecond(unit) == pytest.approx(1e-3)

    escaped = _latex_escape("a\\b^c~d&%$#_{}e±f")
    assert r"\textbackslash{}" in escaped
    assert r"\textasciicircum{}" in escaped
    assert r"\textasciitilde{}" in escaped
    assert r"$\pm$" in escaped
    assert r"\\" not in escaped.replace(r"\textbackslash{}", "")

    md = export_table({"m": {"n": "line1\nline2|pipe"}}, export_format="markdown")
    assert "line1<br>line2\\|pipe" in md


def test_amp_fallback_and_bf16_guard():
    from pteval.tools.timing import _make_amp_ctx

    sentinel = object()
    fake_cuda_amp = type("FakeAmp", (), {"autocast": staticmethod(lambda: sentinel)})()
    with patch("torch.autocast", None), patch.object(
        torch.cuda, "amp", fake_cuda_amp, create=True
    ):
        factory = _make_amp_ctx("cuda", True, None)
        assert factory() is sentinel
        factory_fp16 = _make_amp_ctx("cuda", True, torch.float16)
        assert factory_fp16() is sentinel

    with patch.object(torch.cuda, "is_bf16_supported", return_value=False, create=True):
        with pytest.raises(RuntimeError, match="bfloat16"):
            _make_amp_ctx("cuda", True, torch.bfloat16)

    with patch("torch.autocast", side_effect=RuntimeError("unsupported")):
        factory = _make_amp_ctx("cuda", True, None)
        with pytest.raises(RuntimeError, match="not supported for device_type"):
            factory()


def test_evaluate_models_new_options_throughput_percentiles_raw():
    from pteval import metrics

    model = nn.Linear(4, 2)
    x = torch.randn(8, 4)
    fake_time = {"model_1": (10.0, 1.0)}
    with patch(
        "pteval.integrated_evaluation.get_inference_time", return_value=fake_time
    ) as time_mock:
        out = evaluate_models(
            model,
            inputs=x,
            metrics=["inf_cpu"],
            devices="cpu",
            include_throughput=True,
        )
    assert time_mock.call_count == 1
    assert out["throughput_cpu"]["model_1"] == pytest.approx(800.0)

    with patch(
        "pteval.integrated_evaluation.get_inference_time", return_value=fake_time
    ) as time_mock:
        out2 = evaluate_models(
            model,
            inputs=x,
            metrics=["num_par", metrics.throughput_cpu],
            devices="cpu",
            z_scores_t=1.5,
        )
    assert time_mock.call_count == 1
    assert time_mock.call_args.kwargs["z_scores_t"] == 1.5
    assert out2["throughput_cpu"]["model_1"] == pytest.approx(800.0)

    fake_pct = {
        "model_1": {"mean": 10.0, "std": 1.0, "p50": 9.0, "p95": 12.0, "p99": 13.0}
    }
    with patch(
        "pteval.integrated_evaluation.get_inference_time", return_value=fake_pct
    ):
        pct_out = evaluate_models(
            model,
            inputs=x,
            metrics=["inf_cpu"],
            devices="cpu",
            include_percentiles=True,
            smart_units_format=False,
        )
    assert pct_out["inf_cpu_p50"]["model_1"] == pytest.approx(9.0)
    assert pct_out["inf_cpu_p95"]["model_1"] == pytest.approx(12.0)
    assert pct_out["inf_cpu_p99"]["model_1"] == pytest.approx(13.0)
    assert "±" in pct_out["inf_cpu"]["model_1"]

    model.bias.requires_grad_(False)
    raw = evaluate_models(
        model,
        inputs=x,
        metrics=["num_par", "size", "inf_cpu"],
        devices="cpu",
        frequency_inference=4,
        skip_first_inference=1,
        skip_last_inference=1,
        trainable_only=False,
        return_raw=True,
    )
    assert raw["num_par"]["model_1"] == 10
    assert raw["size"]["model_1"] == 40
    assert isinstance(raw["inf_cpu"]["model_1"], tuple)
    only_trainable = evaluate_models(
        model, inputs=None, metrics=["num_par"], devices="cpu", trainable_only=True
    )
    assert only_trainable["num_par"]["model_1"] == 8

    with patch(
        "pteval.integrated_evaluation.device_handler", return_value=["cuda:0"]
    ), patch(
        "pteval.integrated_evaluation.metrics_handler", return_value={"gpu_mem": None}
    ), patch(
        "pteval.integrated_evaluation.get_gpu_mem_usage",
        side_effect=lambda *a, **k: {"model_1": 256},
    ) as mem_mock:
        evaluate_models(
            model,
            inputs=x,
            metrics="gpu_mem",
            devices=["cuda:0"],
            peak_gpu_mem=True,
        )
    assert mem_mock.call_args.kwargs["peak"] is True


def test_execution_timer_timed_decorator_and_no_grad():
    from pteval import ExecutionTimer

    @ExecutionTimer.timed(no_grad=True, print_result=False)
    def double_sum(x):
        assert not torch.is_grad_enabled()
        return (x * 2).sum().item()

    assert double_sum(torch.tensor([1.0, 2.0])) == 6.0
    assert isinstance(double_sum.last_elapsed, float)

    @ExecutionTimer.profile(print_result=False)
    def plain():
        return torch.is_grad_enabled()

    assert plain() is True

    def strict_no_grad():
        if torch.is_grad_enabled():
            raise RuntimeError("grad enabled")

    stats = ExecutionTimer.benchmark_function(
        strict_no_grad, runs=2, print_result=False, no_grad=True
    )
    assert stats["runs"] >= 1
    _, result = ExecutionTimer.measure_function(
        lambda: torch.is_grad_enabled(), no_grad=True, print_result=False
    )
    assert result is False


def test_get_byte_unit_iec_prefixes(tmp_path):
    from pteval.utils import get_byte_unit

    assert get_byte_unit([]) == (1, "")
    assert get_byte_unit([0, -1, "bad"]) == (1, "")
    assert get_byte_unit([512]) == (1, "")
    assert get_byte_unit([1024]) == (1024, "Ki")
    assert get_byte_unit([1024 ** 2]) == (1024 ** 2, "Mi")
    assert get_byte_unit([1024 ** 3]) == (1024 ** 3, "Gi")
    assert get_byte_unit([1024 ** 4]) == (1024 ** 4, "Ti")


def test_evaluate_models_iec_units_and_include_buffers_forwarding(tmp_path):
    class SizedModel(nn.Module):
        _pteval_size_bytes = 1024 ** 2

        def forward(self, x):
            return x

    sized = SizedModel()
    x = torch.randn(1, 4)
    out_file = tmp_path / "iec.csv"
    out = evaluate_models(
        sized,
        inputs=x,
        metrics=["size"],
        devices="cpu",
        export_format="csv",
        export_path=str(out_file),
        fancy_print=False,
    )
    assert out["size"]["model_1"] == pytest.approx(1.0)
    import csv

    with out_file.open(encoding="utf-8", newline="") as handle:
        header = next(csv.reader(handle))
    assert header == ["Model", "Size(MiB, IEC)"]

    raw_size = evaluate_models(
        sized,
        inputs=x,
        metrics=["size"],
        devices="cpu",
        return_raw=True,
        fancy_print=False,
    )
    assert raw_size["size"]["model_1"] == 1024 ** 2

    batch_norm = nn.BatchNorm2d(4)
    inp = torch.randn(1, 4, 2, 2)
    with_buffers = evaluate_models(
        batch_norm,
        inputs=inp,
        metrics=["size"],
        devices="cpu",
        return_raw=True,
        fancy_print=False,
    )
    without_buffers = evaluate_models(
        batch_norm,
        inputs=inp,
        metrics=["size"],
        devices="cpu",
        include_buffers=False,
        return_raw=True,
        fancy_print=False,
    )
    assert with_buffers["size"]["model_1"] == 72
    assert without_buffers["size"]["model_1"] == 32


def test_get_size_include_buffers():
    model = nn.BatchNorm1d(4)
    with_buffers = tools.get_size(model, fancy_print=False)["model_1"]
    params_only = tools.get_size(
        model, fancy_print=False, include_buffers=False
    )["model_1"]
    assert params_only == 32
    assert with_buffers == 72


def test_evaluate_models_invalid_export_format_fails_before_metrics():
    model = nn.Linear(4, 2)
    with patch("pteval.integrated_evaluation.get_count_par") as par_mock:
        with pytest.raises(ValueError, match="Unsupported export_format"):
            evaluate_models(
                model,
                inputs=None,
                metrics=["num_par"],
                devices="cpu",
                export_format="xlsx",
            )
    par_mock.assert_not_called()
