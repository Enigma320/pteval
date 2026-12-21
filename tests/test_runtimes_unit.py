from __future__ import annotations

import contextlib
import copy
import json
import math
import os
import sys
import time
import types
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from pteval.tools.runtimes import (
    ONNXRuntimeWrapper,
    compare_runtimes,
    get_output_drift,
)


class _FakeSession:
    instances = []

    def __init__(self, path, providers=None):
        self.path = path
        self.providers = list(providers or [])
        self.run_inputs = []
        _FakeSession.instances.append(self)

    def get_inputs(self):
        return [types.SimpleNamespace(name="input_0")]

    def get_outputs(self):
        return [
            types.SimpleNamespace(
                name="output_0", shape=["batch", "features"], type="tensor(float)"
            )
        ]

    def run(self, output_names, ort_inputs):
        self.run_inputs.append(ort_inputs)
        return [ort_inputs["input_0"] * 2.0]


@contextlib.contextmanager
def _fake_onnxruntime(providers=("CPUExecutionProvider",), session_cls=_FakeSession):
    ort_module = types.ModuleType("onnxruntime")
    ort_module.get_available_providers = lambda: list(providers)
    ort_module.InferenceSession = session_cls
    onnx_module = types.ModuleType("onnx")
    if hasattr(session_cls, "instances"):
        session_cls.instances = []

    def fake_find_spec(name):
        return object() if name in {"onnx", "onnxruntime"} else None

    with patch.dict(sys.modules, {"onnxruntime": ort_module, "onnx": onnx_module}):
        with patch("pteval.tools.runtimes.find_spec", side_effect=fake_find_spec):
            yield ort_module


def test_onnxruntime_wrapper_size_forward_and_missing_dependency(tmp_path):
    onnx_file = tmp_path / "model.onnx"
    onnx_file.write_bytes(b"x" * 321)
    with _fake_onnxruntime():
        wrapper = ONNXRuntimeWrapper(str(onnx_file), device="cpu")
        assert wrapper._pteval_size_bytes == 321
        x = torch.ones(2, 3)
        out = wrapper(x)
        assert torch.allclose(out, torch.full((2, 3), 2.0))
        assert wrapper.to("cpu") is wrapper
        wrapper.eval()
        with torch.no_grad():
            assert torch.allclose(wrapper(x=x), out)

    with _fake_onnxruntime(("CPUExecutionProvider",)):
        with pytest.raises(RuntimeError, match="CUDAExecutionProvider"):
            ONNXRuntimeWrapper(str(onnx_file), device="cuda:0")

    with patch("pteval.tools.runtimes.find_spec", return_value=None):
        with pytest.raises(ImportError, match="onnxruntime"):
            ONNXRuntimeWrapper(str(onnx_file))


def test_forward_io_binding_binds_static_cuda_output_without_cpu_copy(tmp_path):
    class _RecordingIOBinding:
        def __init__(self):
            self.inputs = []
            self.output = None
            self.copied = False

        def bind_input(self, **kwargs):
            self.inputs.append(kwargs)

        def bind_output(self, **kwargs):
            self.output = kwargs

        def copy_outputs_to_cpu(self):
            self.copied = True
            raise AssertionError("copy_outputs_to_cpu must not be called")

    class _StaticSession:
        last = None

        def __init__(self, path, providers=None):
            self.binding = _RecordingIOBinding()
            self.ran = False
            _StaticSession.last = self

        def get_inputs(self):
            return [types.SimpleNamespace(name="input_0")]

        def get_outputs(self):
            return [
                types.SimpleNamespace(
                    name="output_0", shape=[2, 3], type="tensor(float)"
                )
            ]

        def io_binding(self):
            return self.binding

        def run_with_iobinding(self, binding):
            self.ran = True

    onnx_file = tmp_path / "model.onnx"
    onnx_file.write_bytes(b"onnx")
    with _fake_onnxruntime(
        ("CPUExecutionProvider", "CUDAExecutionProvider"),
        session_cls=_StaticSession,
    ):
        wrapper = ONNXRuntimeWrapper(str(onnx_file), device="cuda:0")
        wrapper._device = torch.device("cpu")
        x = torch.ones(2, 3)
        out = wrapper._forward_io_binding({"input_0": x})
    session = _StaticSession.last
    binding = session.binding
    assert session.ran is True
    assert binding.copied is False
    assert binding.inputs[0]["device_type"] == "cuda"
    assert binding.inputs[0]["buffer_ptr"] == x.data_ptr()
    assert binding.output["device_type"] == "cuda"
    assert binding.output["buffer_ptr"] == out.data_ptr()
    assert out.shape == (2, 3)
    assert out.dtype == torch.float32


def test_onnxruntime_wrapper_export_owns_and_cleans_tempdir(tmp_path):
    def fake_export(model, inputs, path, opset=None):
        with open(path, "wb") as handle:
            handle.write(b"onnx")

    model = nn.Linear(4, 2)
    x = torch.randn(2, 4)
    with _fake_onnxruntime(), patch(
        "pteval.tools.runtimes._export_onnx", side_effect=fake_export
    ):
        wrapper = ONNXRuntimeWrapper(model, x)
        tempdir = wrapper._tmpdir
        assert tempdir is not None and os.path.isdir(tempdir)
        assert wrapper._pteval_size_bytes == 4
        wrapper.close()
        assert not os.path.exists(tempdir)

        explicit = tmp_path / "explicit.onnx"
        with ONNXRuntimeWrapper(model, x, onnx_path=str(explicit)) as ctx:
            assert ctx._tmpdir is None
            assert explicit.is_file()


def test_get_output_drift_identical_perturbed_and_containers():
    torch.manual_seed(0)
    ref = nn.Linear(4, 3)
    x = torch.randn(5, 4)

    zero = get_output_drift(ref, {"copy": copy.deepcopy(ref)}, x)
    assert zero["copy"]["max_abs_err"] == pytest.approx(0.0, abs=1e-6)
    assert zero["copy"]["mean_abs_err"] == pytest.approx(0.0, abs=1e-6)
    assert zero["copy"]["cosine_sim"] == pytest.approx(1.0, abs=1e-6)
    assert zero["copy"]["top1_match"] == 1.0

    class OffsetModel(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, x):
            return self.inner(x) + 0.5

    perturbed = get_output_drift(ref, {"shifted": OffsetModel(copy.deepcopy(ref))}, x)
    assert perturbed["shifted"]["max_abs_err"] == pytest.approx(0.5, abs=1e-5)
    assert perturbed["shifted"]["mean_abs_err"] == pytest.approx(0.5, abs=1e-5)
    assert perturbed["shifted"]["cosine_sim"] < 1.0

    class TupleModel(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, x):
            return (self.inner(x),)

    tuple_drift = get_output_drift(
        TupleModel(ref), {"copy": TupleModel(copy.deepcopy(ref))}, x
    )
    assert tuple_drift["copy"]["max_abs_err"] == pytest.approx(0.0, abs=1e-6)

    class DictModel(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, x):
            return {"logits": self.inner(x)}

    dict_drift = get_output_drift(
        DictModel(ref), {"copy": DictModel(copy.deepcopy(ref))}, x
    )
    assert dict_drift["copy"]["cosine_sim"] == pytest.approx(1.0, abs=1e-6)

    class LogitsModel(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, x):
            return types.SimpleNamespace(logits=self.inner(x))

    obj_drift = get_output_drift(
        LogitsModel(ref), {"copy": LogitsModel(copy.deepcopy(ref))}, x
    )
    assert obj_drift["copy"]["top1_match"] == 1.0


class _SlowFirstCompiled(nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.calls = 0

    def forward(self, *args, **kwargs):
        self.calls += 1
        if self.calls == 1:
            time.sleep(0.03)
        return self.inner(*args, **kwargs)


def _fake_compile_factory():
    def compile_fn(mod, mode="default", backend="inductor"):
        return _SlowFirstCompiled(mod)

    return compile_fn


def _fake_raw_results():
    return {
        "inf_cpu": {
            "eager": {
                "mean": 10.0, "std": 0.1, "p50": 10.0, "p95": 11.0, "p99": 12.0
            },
            "compile": {
                "mean": 4.0, "std": 0.1, "p50": 4.0, "p95": 4.5, "p99": 5.0
            },
        },
        "inf_cpu_p50": {"eager": 10.0, "compile": 4.0},
        "size": {"eager": 256, "compile": 256},
    }


def test_compare_runtimes_overhead_breakeven_and_offload_forwarding():
    model = nn.Linear(4, 2)
    x = torch.randn(3, 4)
    with patch("torch.compile", side_effect=_fake_compile_factory()), patch(
        "pteval.integrated_evaluation.evaluate_models",
        return_value=_fake_raw_results(),
    ) as eval_mock:
        out = compare_runtimes(
            model,
            x,
            runtimes=("eager", "compile"),
            device="cpu",
            frequency=5,
            skip_first=1,
            skip_last=1,
            fancy_print=False,
        )

    kwargs = eval_mock.call_args.kwargs
    assert kwargs["offload_per_iter"] is False
    assert kwargs["include_percentiles"] is True
    overhead = out["compile_overhead_ms"]["compile"]
    assert overhead > 0.0
    assert out["breakeven_runs"]["eager"] is None
    assert out["breakeven_runs"]["compile"] == math.ceil(overhead / (10.0 - 4.0))
    assert out["speedup"]["eager"] == pytest.approx(1.0)
    assert out["speedup"]["compile"] == pytest.approx(2.5)
    assert out["max_abs_err"]["eager"] == pytest.approx(0.0, abs=1e-6)
    assert out["cosine_sim"]["compile"] == pytest.approx(1.0, abs=1e-6)


def test_compare_runtimes_significance_and_z_scores_forwarding():
    model = nn.Linear(4, 2)
    x = torch.randn(3, 4)
    raw_runs = {
        "eager": [10.0, 10.1, 9.9, 10.0, 10.05],
        "compile": [4.0, 4.1, 3.9, 4.0, 4.05],
    }
    with patch("torch.compile", side_effect=_fake_compile_factory()), patch(
        "pteval.integrated_evaluation.evaluate_models",
        return_value=_fake_raw_results(),
    ) as eval_mock, patch(
        "pteval.tools.runtimes.get_inference_time", return_value=raw_runs
    ) as time_mock:
        out = compare_runtimes(
            model,
            x,
            runtimes=("eager", "compile"),
            frequency=5,
            skip_first=1,
            skip_last=1,
            z_scores_t=4.0,
            compute_significance=True,
            fancy_print=False,
        )
    assert eval_mock.call_args.kwargs["z_scores_t"] == 4.0
    assert time_mock.call_args.kwargs["z_scores_t"] == float("inf")
    assert time_mock.call_args.kwargs["return_raw_nums"] is True
    assert out["p_value"]["eager"] == 1.0
    assert out["significant"]["eager"] is False
    assert 0.0 <= out["p_value"]["compile"] < 0.05
    assert out["significant"]["compile"] is True


@pytest.mark.parametrize(
    ("fmt", "suffix", "marker"),
    [
        ("json", ".json", "_environment"),
        ("csv", ".csv", "Model"),
        ("markdown", ".md", "| Model"),
        ("latex", ".tex", r"\begin{tabular}"),
    ],
)
def test_compare_runtimes_exports(tmp_path, fmt, suffix, marker):
    model = nn.Linear(4, 2)
    x = torch.randn(2, 4)
    raw = {
        "inf_cpu": {
            "eager": {
                "mean": 2.0, "std": 0.1, "p50": 2.0, "p95": 2.1, "p99": 2.2
            }
        },
        "size": {"eager": 64},
    }
    path = tmp_path / ("out" + suffix)
    with patch("pteval.integrated_evaluation.evaluate_models", return_value=raw):
        out = compare_runtimes(
            model,
            x,
            runtimes=("eager",),
            frequency=4,
            skip_first=1,
            skip_last=1,
            export_format=fmt,
            export_path=str(path),
            include_latex_comments=(fmt == "latex"),
            fancy_print=False,
        )
    text = path.read_text(encoding="utf-8")
    assert marker in text
    assert "speedup" in out
    if fmt == "json":
        payload = json.loads(text)
        assert payload["_environment"]["device"] == "cpu"
        assert "environment" not in payload["eager"]
        assert payload["eager"]["speedup (x)"] == pytest.approx(1.0)
        assert payload["eager"]["size (B)"] == 64
        assert payload["eager"]["inf_cpu (ms)"] == pytest.approx(2.0)
    if fmt == "csv":
        header = text.splitlines()[0]
        assert "environment" not in header
        assert "inf_cpu (ms)" in header
        assert "size (B)" in header
        assert "speedup (x)" in header
        assert "p_value (vs eager)" in header
        assert "significant (vs eager)" in header
    if fmt == "latex":
        assert "% pteval-environment pteval_version:" in text


def test_compare_runtimes_missing_onnx_dependency_raises_importerror():
    model = nn.Linear(4, 2)
    x = torch.randn(1, 4)

    def fake_find_spec(name):
        return None if name == "onnx" else object()

    with patch("pteval.tools.runtimes.find_spec", side_effect=fake_find_spec):
        with pytest.raises(ImportError, match="'onnx' package"):
            compare_runtimes(
                model,
                x,
                runtimes=("eager", "onnx"),
                frequency=4,
                skip_first=1,
                skip_last=1,
                fancy_print=False,
            )
