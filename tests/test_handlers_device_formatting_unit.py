from __future__ import annotations

import math
import sys
import warnings
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from pteval import evaluate_models, model_wrapper
from pteval.utils import (
    cprint,
    device_handler,
    export_table,
    forward_errors,
    get_numerical_unit,
    get_time_unit,
    metrics_handler,
    numerical_unit_to_num,
    remove_outliers,
    time_unit_to_millisecond,
)
from pteval.utils.formatting import _latex_escape


class SumModel(nn.Module):
    def forward(self, x):
        return x.sum()


def test_model_wrapper_callable_tokenizer_and_tokenizer_args():
    class CallableTokenizer:
        def __init__(self):
            self.calls = []

        def __call__(self, text, scale=1.0):
            self.calls.append((text, scale))
            return {"x": torch.ones(1, 2) * scale}

    tokenizer = CallableTokenizer()
    wrapped = model_wrapper(
        SumModel(), tokenizer=tokenizer, tokenizer_args={"scale": 2.0}
    )
    result = wrapped("hello")
    assert result.item() == pytest.approx(4.0)
    assert tokenizer.calls == [("hello", 2.0)]


def test_model_wrapper_encode_only_tokenizer():
    class EncodeTokenizer:
        def __init__(self):
            self.calls = []

        def encode(self, text, max_length=1):
            self.calls.append((text, max_length))
            return {"x": torch.ones(1, max_length)}

    tokenizer = EncodeTokenizer()
    wrapped = model_wrapper(
        SumModel(), tokenizer=tokenizer, tokenizer_args={"max_length": 3}
    )
    result = wrapped("hello")
    assert result.item() == pytest.approx(3.0)
    assert tokenizer.calls == [("hello", 3)]


def test_model_wrapper_invalid_tokenizer_raises_type_error():
    wrapped = model_wrapper(SumModel(), tokenizer=object())
    with pytest.raises(TypeError, match="tokenizer must be callable or define"):
        wrapped("hello")


def test_model_wrapper_overlapping_input_and_model_args():
    class AddModel(nn.Module):
        def forward(self, a, b=0):
            return a + b

    wrapped = model_wrapper(AddModel(), unpack_inputs=True, model_args={"b": 5})
    result = wrapped({"a": torch.tensor(2.0), "b": 10.0})
    assert result.item() == pytest.approx(7.0)


def test_model_wrapper_non_mapping_input_and_missing_generate_warning():
    wrapped = model_wrapper(nn.Linear(4, 2), unpack_inputs=True)
    with pytest.raises(TypeError, match="expects a mapping input"):
        wrapped([torch.randn(1, 4)])

    no_generate = model_wrapper(
        nn.Linear(4, 2), unpack_inputs=False, call_generate_attr=True
    )
    with pytest.warns(UserWarning, match="has no 'generate' method"):
        output = no_generate(torch.randn(1, 4))
    assert output.shape == (1, 2)


def test_model_wrapper_positional_tuple_unpacking():
    class TwoInput(nn.Module):
        def forward(self, x1, x2):
            return x1 + x2 * 2

    model = TwoInput()
    wrapped = model_wrapper(model, unpack_positional=True)
    x1 = torch.randn(2, 4)
    x2 = torch.randn(2, 4)
    assert torch.allclose(wrapped((x1, x2)), model(x1, x2))


def test_device_handler_none_device_aliases_empty_and_deduplication():
    with patch(
        "pteval.utils.handlers.get_available_devices", return_value=["cpu", "cuda:0"]
    ) as avail:
        assert device_handler(None) == ["cpu", "cuda:0"]
        avail.assert_called_with(False)

    with patch(
        "pteval.utils.handlers.get_available_devices",
        return_value=["cpu", "cuda:0", "cuda:1"],
    ):
        assert device_handler(torch.device("cpu")) == ["cpu"]
        assert device_handler("cuda") == ["cuda:0"]
        assert device_handler(["cpu", "CPU", torch.device("cpu"), "cuda:0", "CUDA:0"]) == [
            "cpu",
            "cuda:0",
        ]
        with pytest.raises(ValueError, match="At least one device"):
            device_handler([])

    with patch(
        "pteval.utils.handlers.get_available_devices",
        return_value=["cpu", "xpu:0", "xpu:1"],
    ):
        assert device_handler("xpu:0") == ["xpu:0"]
        assert device_handler("xpu") == ["xpu:0"]


def test_metrics_handler_unknown_unavailable_and_incompatible_metrics():
    with patch(
        "pteval.utils.handlers.get_available_metrics",
        return_value=["num_par", "inf_cpu", "size"],
    ):
        with pytest.warns(UserWarning, match="not a recognized metric"):
            with pytest.raises(ValueError, match="No valid or available metrics"):
                metrics_handler("bogus", ["cpu"])

        with pytest.warns(UserWarning, match="not a recognized metric"):
            assert metrics_handler(["bogus", "num_par"], ["cpu"]) == {"num_par": None}

        with pytest.warns(UserWarning, match="not available in the current environment"):
            with pytest.raises(ValueError, match="No valid or available metrics"):
                metrics_handler("flops", ["cpu"])

    with patch(
        "pteval.utils.handlers.get_available_metrics",
        return_value=["num_par", "inf_cpu", "gpu_mem", "size"],
    ):
        with pytest.warns(UserWarning, match="skipped due to device configuration"):
            with pytest.raises(ValueError, match="No valid or available metrics"):
                metrics_handler("gpu_mem", ["cpu"])

    with patch(
        "pteval.utils.handlers.get_available_metrics",
        return_value=["num_par", "inf_cpu", "inf_gpu", "gpu_mem", "size"],
    ):
        with pytest.warns(UserWarning, match="skipped due to device configuration"):
            result = metrics_handler(["inf_gpu", "gpu_mem", "num_par"], ["cpu"])
        assert result == {"num_par": None}


def test_evaluate_models_default_metrics_cpu_emits_no_spurious_warnings():
    model = nn.Linear(4, 2)
    x = torch.randn(1, 4)
    with patch(
        "pteval.utils.handlers.get_available_metrics",
        return_value=["num_par", "inf_cpu", "size"],
    ):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = evaluate_models(
                model,
                x,
                devices="cpu",
                frequency_inference=4,
                skip_first_inference=1,
                skip_last_inference=1,
            )
    assert caught == []
    assert set(result) == {"num_par", "inf_cpu", "size"}


def test_time_and_numerical_unit_selection():
    assert get_time_unit([1e-4]) == (1e-6, "ns")
    assert get_time_unit([0.01]) == (1e-3, "µs")
    assert get_time_unit([10.0]) == (1, "ms")
    assert get_time_unit([2000.0]) == (1000, "s")
    assert get_time_unit([120000.0]) == (60000, "m")
    assert get_time_unit([4_000_000.0]) == (3600000, "h")
    assert get_time_unit([]) == (1, "ms")
    assert get_time_unit(["ERROR", None, True]) == (1, "ms")

    assert get_numerical_unit([]) == (1, "")
    assert get_numerical_unit([100]) == (1, "")
    assert get_numerical_unit(["bad"]) == (1, "")
    assert get_numerical_unit([1e3]) == (1e3, "K")
    assert get_numerical_unit([1e6]) == (1e6, "M")
    assert get_numerical_unit([1e9]) == (1e9, "G")
    assert get_numerical_unit([1e9], is_common_num=True) == (1e9, "B")
    assert get_numerical_unit([1e12]) == (1e12, "T")
    assert numerical_unit_to_num("T") == 1e12
    assert time_unit_to_millisecond("us") == pytest.approx(1e-3)


def test_export_table_latex_escapes_special_characters_and_headers(tmp_path):
    escaped = _latex_escape("\\_%&$#^~±")
    assert r"\textbackslash{}" in escaped
    assert r"\_" in escaped
    assert r"\%" in escaped
    assert r"\&" in escaped
    assert r"\$" in escaped
    assert r"\#" in escaped
    assert r"\textasciicircum{}" in escaped
    assert r"\textasciitilde{}" in escaped
    assert r"$\pm$" in escaped

    result = {"col_%&$#^~±": {"m_1": 1}}
    table = export_table(result, export_format="latex")
    for token in (
        r"col\_",
        r"\%",
        r"\&",
        r"\$",
        r"\#",
        r"\textasciicircum{}",
        r"\textasciitilde{}",
        r"$\pm$",
        r"m\_1",
    ):
        assert token in table

    model = nn.Linear(4, 2)
    out_file = tmp_path / "report.md"
    evaluate_models(
        model,
        inputs=torch.randn(1, 4),
        metrics=["size", "inf_cpu"],
        devices="cpu",
        frequency_inference=4,
        skip_first_inference=1,
        skip_last_inference=1,
        export_format="markdown",
        export_path=str(out_file),
    )
    header = out_file.read_text(encoding="utf-8").splitlines()[0]
    assert "Size(" in header
    assert "inf_cpu(" in header


def test_cprint_respects_no_color_and_non_tty(monkeypatch):
    class FakeStream:
        def __init__(self, tty):
            self.tty = tty
            self.parts = []

        def write(self, text):
            self.parts.append(text)

        def flush(self):
            pass

        def isatty(self):
            return self.tty

        def getvalue(self):
            return "".join(self.parts)

    stream = FakeStream(tty=True)
    monkeypatch.setattr(sys, "stdout", stream)
    monkeypatch.setenv("NO_COLOR", "1")
    cprint.warning("no color here")
    assert "no color here" in stream.getvalue()
    assert "\033[" not in stream.getvalue()

    stream2 = FakeStream(tty=False)
    monkeypatch.setattr(sys, "stdout", stream2)
    monkeypatch.delenv("NO_COLOR", raising=False)
    cprint.error("plain error")
    assert "plain error" in stream2.getvalue()
    assert "\033[" not in stream2.getvalue()


def test_forward_errors_preserves_model_training_mode():
    model = nn.Linear(4, 2)
    model.train()
    assert forward_errors(model, torch.randn(1, 4)) is False
    assert model.training is True

    model.eval()
    assert forward_errors(model, torch.randn(1, 8)) == "BadShape"
    assert model.training is False


def test_remove_outliers_with_nan_and_inf_values():
    assert remove_outliers([1.0, float("nan"), 2.0]) == [1.0, 2.0]
    assert remove_outliers([1.0, float("inf"), 2.0, float("-inf")]) == [1.0, 2.0]
    assert remove_outliers([1.0, 2.0, 3.0, 100.0], threshold=1.4) == [1.0, 2.0, 3.0]
    assert remove_outliers([]) == []
    assert remove_outliers([1.0, 1.0, 1.0]) == [1.0, 1.0, 1.0]

    all_nonfinite = remove_outliers([float("nan"), float("inf")])
    assert len(all_nonfinite) == 2
    assert all(not math.isfinite(value) for value in all_nonfinite)
    assert remove_outliers([float("inf")]) == [float("inf")]


def test_forward_errors_uses_eval_mode_batchnorm_and_verbose_default(capsys):
    from pteval.utils import get_error_types_of_models

    model = nn.BatchNorm1d(4).train()
    assert forward_errors(model, torch.randn(1, 4)) is False
    assert model.training is True
    assert capsys.readouterr().out == ""

    model.eval()
    assert forward_errors(model, torch.randn(1, 4)) is False
    assert model.training is False

    class OutOfMemModel(nn.Module):
        def forward(self, x):
            raise RuntimeError("CUDA out of memory. Tried to allocate 2 GiB")

    models = {"oom": OutOfMemModel()}
    inputs = {"oom": torch.randn(1, 4)}
    assert get_error_types_of_models(models, inputs) == ["oom"]
    assert capsys.readouterr().out == ""
    assert get_error_types_of_models(models, inputs, verbose=True) == ["oom"]
    assert "pteval->[ERROR]" in capsys.readouterr().out


def test_export_table_supports_non_string_model_keys():
    result = {"num_par": {0: 55, 1: 10}}
    csv_text = export_table(result, [0, 1], export_format="csv")
    assert csv_text.splitlines() == ["Model,num_par", "0,55", "1,10"]

    md = export_table(result, export_format="markdown")
    assert "| 0" in md and "| 1" in md
    assert "55" in md and "10" in md

    payload = __import__("json").loads(export_table(result, export_format="json"))
    assert payload == {"0": {"num_par": 55}, "1": {"num_par": 10}}

    latex = export_table(result, [0, 1], export_format="latex")
    assert "0 & 55" in latex and "1 & 10" in latex


def test_evaluate_models_fancy_print_false_suppresses_stdout(tmp_path, capsys):
    model = nn.Linear(4, 2)
    out = evaluate_models(
        model,
        inputs=torch.randn(1, 4),
        metrics=["size"],
        devices="cpu",
        fancy_print=False,
    )
    assert out["size"]["model_1"] > 0
    assert capsys.readouterr().out == ""

    out_file = tmp_path / "table.csv"
    evaluate_models(
        model,
        inputs=torch.randn(1, 4),
        metrics=["size"],
        devices="cpu",
        export_format="csv",
        export_path=str(out_file),
        fancy_print=False,
    )
    assert out_file.exists()
    assert capsys.readouterr().out == ""

    with pytest.warns(UserWarning, match="discarded"):
        evaluate_models(
            model,
            inputs=torch.randn(1, 4),
            metrics=["size"],
            devices="cpu",
            export_format="csv",
            fancy_print=False,
        )
    assert capsys.readouterr().out == ""
