from __future__ import annotations

import threading
import time
import weakref
from collections import UserDict
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from pteval import ExecutionTimer, tools


class NoOpDeviceModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 2)
        self.to_calls = []
        self.cpu_calls = 0

    def forward(self, x):
        return self.lin(x)

    def to(self, *args, **kwargs):
        target = str(args[0]) if args else str(kwargs.get("device", ""))
        self.to_calls.append(target)
        return self

    def cpu(self):
        self.cpu_calls += 1
        return self


class FakeCudaEvent:
    def __init__(self, *args, **kwargs):
        pass

    def record(self):
        return None

    def elapsed_time(self, other):
        return 2.0


def test_get_gpu_mem_usage_multi_gpu_cuda_index():
    model = NoOpDeviceModel()
    x = torch.randn(1, 4)
    with patch("torch.cuda.is_available", return_value=True), patch(
        "torch.cuda.device_count", return_value=2
    ), patch("torch.cuda.synchronize"), patch("torch.cuda.empty_cache"), patch(
        "pteval.tools.memory.push_to_device", side_effect=lambda data, dev: data
    ), patch(
        "torch.cuda.memory_allocated", side_effect=[100, 356]
    ) as mem_mock, patch(
        "torch.cuda.device", return_value=nullcontext()
    ) as device_ctx:
        result = tools.get_gpu_mem_usage(
            model, x, device="cuda:1", fancy_print=False
        )

    assert result == {"model_1": 256}
    device_ctx.assert_called_once_with(1)
    assert all(call.args == (1,) for call in mem_mock.call_args_list)


def test_get_gpu_mem_usage_invalid_cuda_index_raises_value_error():
    model = NoOpDeviceModel()
    with patch("torch.cuda.is_available", return_value=True), patch(
        "torch.cuda.device_count", return_value=2
    ):
        with pytest.raises(ValueError, match="out of range"):
            tools.get_gpu_mem_usage(
                model, torch.randn(1, 4), device="cuda:99", fancy_print=False
            )


def test_get_gpu_mem_usage_keeps_output_until_after_memory_sample():
    class OutputToken:
        pass

    class OutputModel(NoOpDeviceModel):
        def __init__(self):
            super().__init__()
            self.output_ref = None

        def forward(self, x):
            token = OutputToken()
            self.output_ref = weakref.ref(token)
            return token

    model = OutputModel()
    memory_calls = []

    def fake_memory_allocated(cuda_device_idx):
        memory_calls.append(cuda_device_idx)
        if len(memory_calls) == 1:
            return 100
        assert model.output_ref() is not None
        return 356

    with patch("torch.cuda.is_available", return_value=True), patch(
        "torch.cuda.device_count", return_value=1
    ), patch("torch.cuda.synchronize"), patch(
        "torch.cuda.empty_cache"
    ), patch(
        "torch.cuda.memory_allocated", side_effect=fake_memory_allocated
    ), patch("pteval.tools.memory.push_to_device", side_effect=lambda data, dev: data):
        result = tools.get_gpu_mem_usage(
            model, torch.randn(1, 4), device="cuda:0", fancy_print=False
        )

    assert result == {"model_1": 256}
    assert len(memory_calls) == 2
    assert model.output_ref() is None


def test_evaluate_models_percentiles_with_cuda_oom_model():
    from pteval import evaluate_models

    class OOMModel(NoOpDeviceModel):
        def forward(self, x):
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")

    models = {"good": NoOpDeviceModel(), "oom": OOMModel()}
    x = torch.randn(1, 4)
    with patch(
        "pteval.integrated_evaluation.device_handler", return_value=["cuda:0"]
    ), patch(
        "pteval.integrated_evaluation.metrics_handler",
        return_value={"inf_gpu": None},
    ), patch("torch.cuda.is_available", return_value=True), patch(
        "torch.cuda.device_count", return_value=1
    ), patch("torch.cuda.synchronize"), patch(
        "torch.cuda.empty_cache"
    ), patch("torch.cuda.Event", FakeCudaEvent), patch(
        "pteval.tools.timing.push_to_device", side_effect=lambda data, dev: data
    ):
        with pytest.warns(RuntimeWarning, match="CUDA OOM"):
            out = evaluate_models(
                models,
                inputs={"good": x, "oom": x},
                metrics=["inf_gpu"],
                devices=["cuda:0"],
                frequency_inference=4,
                skip_first_inference=1,
                skip_last_inference=1,
                include_percentiles=True,
                smart_units_format=False,
            )

    assert out["inf_gpu"]["oom"] == "OutOfMem"
    for percentile in ("p50", "p95", "p99"):
        key = "inf_gpu_" + percentile
        assert out[key]["oom"] == "OutOfMem"
        assert isinstance(out[key]["good"], (int, float))


def test_evaluate_models_throughput_rounding_and_raw_values():
    from pteval import evaluate_models

    models = {
        "m1": nn.Linear(4, 2),
        "m2": nn.Linear(4, 2),
        "m3": nn.Linear(4, 2),
    }
    inputs = {
        "m1": torch.randn(8, 4),
        "m2": torch.randn(4, 4),
        "m3": torch.randn(4, 4),
    }
    fake_time = {"m1": (30.0, 1.0), "m2": "OutOfMem", "m3": (0.0, 0.0)}
    with patch(
        "pteval.integrated_evaluation.get_inference_time", return_value=fake_time
    ):
        out = evaluate_models(
            models,
            inputs=inputs,
            metrics=["inf_cpu"],
            devices="cpu",
            precision=3,
            include_throughput=True,
            smart_units_format=False,
        )
    assert out["throughput_cpu"]["m1"] == 266.667
    assert out["throughput_cpu"]["m2"] == "OutOfMem"
    assert out["throughput_cpu"]["m3"] == float("inf")

    with patch(
        "pteval.integrated_evaluation.get_inference_time", return_value=fake_time
    ):
        raw = evaluate_models(
            models,
            inputs=inputs,
            metrics=["inf_cpu"],
            devices="cpu",
            precision=3,
            include_throughput=True,
            smart_units_format=False,
            return_raw=True,
        )
    assert raw["throughput_cpu"]["m1"] == pytest.approx(8000.0 / 30.0)
    assert raw["throughput_cpu"]["m2"] == "OutOfMem"
    assert raw["throughput_cpu"]["m3"] == float("inf")


def test_get_gpu_mem_usage_torch_device_and_inputs_none():
    model = NoOpDeviceModel()
    with patch("torch.cuda.is_available", return_value=True), patch(
        "torch.cuda.device_count", return_value=1
    ), patch("torch.cuda.synchronize"), patch(
        "torch.cuda.empty_cache"
    ), patch("torch.cuda.memory_allocated", return_value=100):
        result = tools.get_gpu_mem_usage(
            model, inputs=None, device=torch.device("cuda:0"), fancy_print=False
        )

    assert result == {"model_1": 0}
    assert model.cpu_calls >= 2


def test_get_gpu_mem_usage_reserved_baseline_uses_memory_reserved():
    model = NoOpDeviceModel()
    x = torch.randn(1, 4)
    with patch("torch.cuda.is_available", return_value=True), patch(
        "torch.cuda.device_count", return_value=1
    ), patch("torch.cuda.synchronize"), patch(
        "torch.cuda.empty_cache"
    ), patch(
        "torch.cuda.memory_reserved", side_effect=[100, 356]
    ) as reserved_mock, patch(
        "torch.cuda.memory_allocated",
        side_effect=AssertionError("memory_allocated should not be called"),
    ), patch("pteval.tools.memory.push_to_device", side_effect=lambda data, dev: data):
        result = tools.get_gpu_mem_usage(
            model,
            x,
            device="cuda:0",
            fancy_print=False,
            reserved=True,
        )

    assert result == {"model_1": 256}
    assert reserved_mock.call_count == 2


def test_get_gpu_mem_usage_forwards_use_amp_and_amp_dtype():
    model = NoOpDeviceModel()
    x = torch.randn(1, 4)
    amp_args = {}

    def fake_amp_ctx(device_type, use_amp, amp_dtype):
        amp_args["value"] = (device_type, use_amp, amp_dtype)
        return nullcontext

    with patch("torch.cuda.is_available", return_value=True), patch(
        "torch.cuda.device_count", return_value=1
    ), patch("torch.cuda.synchronize"), patch(
        "torch.cuda.empty_cache"
    ), patch("torch.cuda.memory_allocated", return_value=100), patch(
        "pteval.tools.memory.push_to_device", side_effect=lambda data, dev: data
    ), patch(
        "pteval.utils.device._make_amp_ctx", side_effect=fake_amp_ctx
    ):
        tools.get_gpu_mem_usage(
            model,
            x,
            device="cuda:0",
            fancy_print=False,
            use_amp=True,
            amp_dtype=torch.bfloat16,
        )

    assert amp_args["value"] == ("cuda", True, torch.bfloat16)


def test_get_gpu_mem_usage_handles_oom_during_device_restore():
    class RestoreOOMModel(NoOpDeviceModel):
        def __init__(self):
            super().__init__()
            self.cuda_to_calls = 0

        def to(self, *args, **kwargs):
            target = str(args[0]) if args else str(kwargs.get("device", ""))
            if target.startswith("cuda"):
                if self.cuda_to_calls >= 1:
                    raise RuntimeError("CUDA out of memory during restore")
                self.cuda_to_calls += 1
            return self

    model = RestoreOOMModel().train()
    with patch("torch.cuda.is_available", return_value=True), patch(
        "torch.cuda.device_count", return_value=1
    ), patch("torch.cuda.synchronize"), patch(
        "torch.cuda.empty_cache"
    ), patch(
        "torch.cuda.memory_allocated", side_effect=[100, 356]
    ), patch(
        "pteval.tools.memory.push_to_device", side_effect=lambda data, dev: data
    ), patch(
        "pteval.tools.memory.get_model_device",
        return_value=torch.device("cuda:0"),
    ):
        with pytest.warns(RuntimeWarning, match="Could not restore model"):
            result = tools.get_gpu_mem_usage(
                model, torch.randn(1, 4), device="cuda:0", fancy_print=False
            )

    assert result == {"model_1": 256}
    assert model.training is True
    assert model.cpu_calls >= 2


@pytest.mark.parametrize("backend", ["mps", "xpu"])
def test_get_inference_time_mocked_mps_and_xpu(backend):
    model = NoOpDeviceModel()
    x = torch.randn(1, 4)
    patches = [patch("pteval.tools.timing.push_to_device", side_effect=lambda data, dev: data)]
    if backend == "mps":
        patches.append(patch("pteval.tools.timing.mps_available", return_value=True))
    else:
        patches.append(
            patch.object(
                torch,
                "xpu",
                SimpleNamespace(is_available=lambda: True),
                create=True,
            )
        )
    patches.append(patch("pteval.tools.timing.sync_device"))

    with patches[0], patches[1], patches[2] as sync_mock:
        result = tools.get_inference_time(
            model,
            x,
            device=backend,
            fancy_print=False,
            frequency=3,
            skip_first=1,
            skip_last=1,
        )

    stats = result["model_1"]
    assert isinstance(stats, tuple)
    assert stats[0] >= 0
    called_types = [call.args[0].type for call in sync_mock.call_args_list]
    assert backend in called_types


def test_get_inference_time_multi_model_cuda_offload_per_iteration():
    m1, m2 = NoOpDeviceModel(), NoOpDeviceModel()
    x = torch.randn(1, 4)
    with patch("torch.cuda.is_available", return_value=True), patch(
        "torch.cuda.device_count", return_value=1
    ), patch("torch.cuda.synchronize"), patch(
        "torch.cuda.empty_cache"
    ), patch("torch.cuda.Event", FakeCudaEvent), patch(
        "pteval.tools.timing.push_to_device", side_effect=lambda data, dev: data
    ):
        result = tools.get_inference_time(
            {"m1": m1, "m2": m2},
            {"m1": x, "m2": x},
            device="cuda:0",
            fancy_print=False,
            frequency=3,
            skip_first=1,
            skip_last=1,
            offload_per_iter=True,
        )

    assert result["m1"] == pytest.approx((2.0, 0.0))
    assert result["m2"] == pytest.approx((2.0, 0.0))
    for model in (m1, m2):
        cuda_calls = [call for call in model.to_calls if call.startswith("cuda")]
        cpu_calls = [call for call in model.to_calls if call == "cpu"]
        assert len(cuda_calls) == 3
        assert len(cpu_calls) >= 3


def test_get_inference_time_multi_model_cuda_offload_per_iter_false_keeps_models_resident():
    m1, m2 = NoOpDeviceModel(), NoOpDeviceModel()
    x = torch.randn(1, 4)
    with patch("torch.cuda.is_available", return_value=True), patch(
        "torch.cuda.device_count", return_value=1
    ), patch("torch.cuda.synchronize"), patch(
        "torch.cuda.empty_cache"
    ), patch("torch.cuda.Event", FakeCudaEvent), patch(
        "pteval.tools.timing.push_to_device", side_effect=lambda data, dev: data
    ):
        result = tools.get_inference_time(
            {"m1": m1, "m2": m2},
            {"m1": x, "m2": x},
            device="cuda:0",
            fancy_print=False,
            frequency=3,
            skip_first=1,
            skip_last=1,
            offload_per_iter=False,
        )

    assert result["m1"] == pytest.approx((2.0, 0.0))
    assert result["m2"] == pytest.approx((2.0, 0.0))
    for model in (m1, m2):
        cuda_calls = [call for call in model.to_calls if call.startswith("cuda")]
        cpu_calls = [call for call in model.to_calls if call == "cpu"]
        assert len(cuda_calls) == 1
        assert len(cpu_calls) == 1  # restore to the original CPU device only


def test_get_inference_time_multi_model_cuda_default_offloads_per_iteration():
    m1, m2 = NoOpDeviceModel(), NoOpDeviceModel()
    x = torch.randn(1, 4)
    with patch("torch.cuda.is_available", return_value=True), patch(
        "torch.cuda.device_count", return_value=1
    ), patch("torch.cuda.synchronize"), patch(
        "torch.cuda.empty_cache"
    ), patch("torch.cuda.Event", FakeCudaEvent), patch(
        "pteval.tools.timing.push_to_device", side_effect=lambda data, dev: data
    ):
        result = tools.get_inference_time(
            {"m1": m1, "m2": m2},
            {"m1": x, "m2": x},
            device="cuda:0",
            fancy_print=False,
            frequency=3,
            skip_first=1,
            skip_last=1,
        )

    assert result["m1"] == pytest.approx((2.0, 0.0))
    assert result["m2"] == pytest.approx((2.0, 0.0))
    for model in (m1, m2):
        cuda_calls = [call for call in model.to_calls if call.startswith("cuda")]
        cpu_calls = [call for call in model.to_calls if call == "cpu"]
        assert len(cuda_calls) == 3
        assert len(cpu_calls) >= 3


def test_get_inference_time_handles_oom_during_finally_restore():
    class RestoreOOMModel(NoOpDeviceModel):
        def __init__(self):
            super().__init__()
            self.cuda_to_calls = 0

        def to(self, *args, **kwargs):
            target = str(args[0]) if args else str(kwargs.get("device", ""))
            if target.startswith("cuda"):
                if self.cuda_to_calls >= 1:
                    raise RuntimeError("CUDA out of memory during restore")
                self.cuda_to_calls += 1
            return self

    model = RestoreOOMModel().train()
    with patch("torch.cuda.is_available", return_value=True), patch(
        "torch.cuda.device_count", return_value=1
    ), patch("torch.cuda.synchronize"), patch(
        "torch.cuda.empty_cache"
    ), patch("torch.cuda.Event", FakeCudaEvent), patch(
        "pteval.tools.timing.push_to_device", side_effect=lambda data, dev: data
    ), patch(
        "pteval.tools.timing.get_model_device",
        return_value=torch.device("cuda:0"),
    ):
        with pytest.warns(RuntimeWarning, match="Could not restore model"):
            result = tools.get_inference_time(
                model,
                torch.randn(1, 4),
                device="cuda:0",
                fancy_print=False,
                frequency=3,
                skip_first=1,
                skip_last=1,
            )

    assert result["model_1"] == pytest.approx((2.0, 0.0))
    assert model.training is True
    assert model.cpu_calls >= 1


def test_get_inference_time_percentiles_before_outlier_filter_and_sample_std():
    model = nn.Linear(4, 2)
    x = torch.randn(1, 4)
    durations_ms = [
        500.0, 8.0, 12.0, 8.0, 12.0, 8.0, 12.0, 8.0, 12.0, 8.0, 12.0, 1000.0,
        500.0,
    ]
    ticks = []
    current = 0.0
    for duration in durations_ms:
        ticks.append(current)
        current += duration / 1000.0
        ticks.append(current)
    with patch(
        "pteval.tools.timing.perf_counter", side_effect=ticks
    ), patch("pteval.tools.timing.sync_device"):
        stats = tools.get_inference_time(
            model,
            x,
            device="cpu",
            fancy_print=False,
            frequency=13,
            skip_first=1,
            skip_last=1,
            z_scores_t=2.5,
            include_percentiles=True,
        )["model_1"]
    assert stats["mean"] == pytest.approx(10.0)
    assert stats["std"] == pytest.approx((40.0 / 9.0) ** 0.5)
    assert stats["p50"] == pytest.approx(12.0)
    assert stats["p95"] > 500.0
    assert stats["p99"] > stats["p95"]


def test_get_inference_time_validation_errors():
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
    with pytest.raises(ValueError, match="z_scores_t must be >= 0"):
        tools.get_inference_time(
            model,
            x,
            device="cpu",
            fancy_print=False,
            frequency=4,
            skip_first=1,
            skip_last=1,
            z_scores_t=-0.5,
        )


def test_get_throughput_per_model_batches_encoding_and_invalid_batch_sizes():
    class Encoding(UserDict):
        pass

    m1, m2 = nn.Linear(4, 2), nn.Linear(4, 2)
    models = {"m1": m1, "m2": m2}
    inputs = {"m1": torch.randn(2, 4), "m2": torch.randn(6, 4)}
    fake = {"m1": (10.0, 1.0), "m2": (20.0, 1.0)}
    with patch("pteval.tools.timing.get_inference_time", return_value=fake):
        result = tools.get_throughput(models, inputs, fancy_print=False)
    assert result["m1"] == pytest.approx(200.0)
    assert result["m2"] == pytest.approx(300.0)

    encoding = Encoding({"input_ids": torch.randn(4, 4)})
    with patch(
        "pteval.tools.timing.get_inference_time",
        return_value={"model_1": (10.0, 1.0)},
    ):
        result = tools.get_throughput(m1, encoding, fancy_print=False)
    assert result["model_1"] == pytest.approx(400.0)

    for bad in (True, False, 1.5, 0, -2):
        with pytest.raises(ValueError, match="batch size"):
            tools.get_throughput(
                m1, torch.randn(2, 4), batch_size=bad, fancy_print=False
            )

    with patch(
        "pteval.tools.timing.get_inference_time",
        return_value={"model_1": (0.0, 0.0)},
    ):
        result = tools.get_throughput(m1, torch.randn(2, 4), fancy_print=False)
    assert result["model_1"] == float("inf")


def test_execution_timer_context_manager_and_exception(capsys):
    timer = ExecutionTimer(name="work", print_result=True)
    with timer:
        time.sleep(0.01)
    assert timer.elapsed is not None and timer.elapsed > 0
    assert timer.elapsed_ms == pytest.approx(timer.elapsed * 1000.0)
    assert "work" in capsys.readouterr().out

    timer2 = ExecutionTimer(print_result=False)
    with pytest.raises(RuntimeError, match="boom"):
        with timer2:
            raise RuntimeError("boom")
    assert timer2.elapsed is not None and timer2.elapsed >= 0
    assert timer2.elapsed_ms is not None


def test_execution_timer_api_validation():
    with pytest.raises(RuntimeError, match="start\\(\\) must be called before end"):
        ExecutionTimer.end(print_result=False)

    with pytest.raises(TypeError, match="Expected a callable"):
        ExecutionTimer.measure_function(123)
    with pytest.raises(TypeError, match="Expected a callable"):
        ExecutionTimer.benchmark_function(123, runs=1, print_result=False)
    with pytest.raises(TypeError, match="Expected a callable"):
        ExecutionTimer.timed(123)

    with pytest.raises(ValueError, match="runs must be >= 1"):
        ExecutionTimer.benchmark_function(lambda: None, runs=0, print_result=False)
    with pytest.raises(ValueError, match="warmup must be >= 0"):
        ExecutionTimer.benchmark_function(
            lambda: None, runs=1, warmup=-1, print_result=False
        )
    with pytest.raises(ValueError, match="outlier_threshold must be >= 0"):
        ExecutionTimer.benchmark_function(
            lambda: None, runs=1, outlier_threshold=-0.1, print_result=False
        )


def test_execution_timer_syncs_cuda_device_only_once():
    with patch("torch.cuda.is_available", return_value=True), patch(
        "pteval.tools.timing.sync_device"
    ) as sync_mock, patch("torch.cuda.synchronize") as cuda_sync_mock:
        ExecutionTimer._sync_cuda(True, "cuda:0")
        ExecutionTimer._sync_cuda(True, torch.device("cuda:1"))
        ExecutionTimer._sync_cuda(True, None)

    assert [call.args[0] for call in sync_mock.call_args_list] == [
        "cuda:0",
        torch.device("cuda:1"),
    ]
    assert cuda_sync_mock.call_count == 1


def test_execution_timer_accepts_torch_device_everywhere():
    with patch("pteval.tools.timing.sync_device") as sync_mock:
        with ExecutionTimer(device=torch.device("cpu")):
            pass
        ExecutionTimer.start(device=torch.device("cpu"))
        ExecutionTimer.end(print_result=False)
        ExecutionTimer.measure_function(
            lambda: 1, device=torch.device("cpu"), print_result=False
        )
        ExecutionTimer.benchmark_function(
            lambda: 1, runs=1, device=torch.device("cpu"), print_result=False
        )

    assert all(
        isinstance(call.args[0], torch.device) for call in sync_mock.call_args_list
    )
    assert sync_mock.call_count >= 5


def test_execution_timer_start_end_isolated_between_threads():
    results = {}
    errors = []
    started = threading.Event()
    second_done = threading.Event()

    def first_thread():
        try:
            ExecutionTimer.start()
            started.set()
            second_done.wait(timeout=3)
            time.sleep(0.02)
            results["first"] = ExecutionTimer.end(print_result=False)
        except Exception as exc:  # pragma: no cover - failure path
            errors.append(exc)

    def second_thread():
        try:
            started.wait(timeout=3)
            time.sleep(0.01)
            ExecutionTimer.start()
            time.sleep(0.01)
            results["second"] = ExecutionTimer.end(print_result=False)
            second_done.set()
        except Exception as exc:  # pragma: no cover - failure path
            errors.append(exc)

    t1 = threading.Thread(target=first_thread)
    t2 = threading.Thread(target=second_thread)
    t1.start()
    t2.start()
    t1.join(timeout=5)
    t2.join(timeout=5)

    assert errors == []
    assert set(results) == {"first", "second"}
    assert results["first"] > results["second"]
    assert results["first"] >= 0.02
