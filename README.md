
[![PyPI version](https://img.shields.io/pypi/v/pteval.svg)](https://pypi.org/project/pteval/)
[![Python 3.8+](https://img.shields.io/badge/python-3.8%2B-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![PyTorch 1.6+](https://img.shields.io/badge/PyTorch-1.6%2B-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Devices](https://img.shields.io/badge/devices-CPU%20%7C%20CUDA%20%7C%20MPS%20%7C%20XPU-6f42c1.svg)](#devices)
[![Documentation](https://readthedocs.org/projects/pteval/badge/?version=latest)](https://pteval.readthedocs.io/en/latest/?badge=latest)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/Enigma320/pteval/blob/main/LICENSE)
[![Downloads](https://img.shields.io/pypi/dm/pteval.svg)](https://pypi.org/project/pteval/)
[![GitHub stars](https://img.shields.io/github/stars/Enigma320/pteval.svg?logo=github)](https://github.com/Enigma320/pteval/stargazers)

# pteval

*Fair, reproducible, one-call benchmarking for PyTorch models—from legacy research environments to modern hardware.*

## Introduction

**pteval** is a unified benchmarking and evaluation toolkit designed to measure **Parameters**, **FLOPs** (Floating-Point Operations), **MACs** (Multiply-Accumulate Operations), **storage size**, **resident & peak GPU memory**, **inference latency**, and **throughput** across virtually any PyTorch architecture—including MLPs, CNNs, RNNs, **Transformers (BERT, GPT, LLaMA, and Hugging Face models)**, multi-input networks, and **custom `nn.Module` implementations**.

## Features

- **One-call comparison (`evaluate_models`):** Benchmark one or many models across all metrics in a single auto-scaled table.
- **Fair, low-variance latency:** Interleaved execution, warm-up/tail skipping, z-score outlier removal, hardware-synced timing, AMP, and percentiles (`p50`, `p95`, `p99`).
- **Throughput (`get_throughput`, `include_throughput`):** Samples per second with automatic per-model batch-size inference.
- **Parameters & storage size:** Learnable or full counts (`trainable_only`), per-layer breakdown (`get_count_par_details`), and exact byte size (`include_buffers`).
- **Clean FLOPs & MACs:** Single-pass estimation via optional `calflops` or `thop` with automatic hook and buffer cleanup.
- **Resident & peak GPU memory:** CUDA inference or peak memory (`peak=True`) with graceful OOM recovery (`ignore_oom=True`).
- **Non-destructive profiling:** Automatically restores each model's original `train`/`eval` mode and device after evaluation.
- **Hugging Face & multi-input ready:** Supports `**inputs` / `BatchEncoding` (`model_wrapper`, tokenizers, `.generate()`) and multi-input tuples/lists out of the box.
- **Paper-ready exports:** Export tables directly to LaTeX, Markdown, CSV, and JSON with units preserved in headers.
- **Broad hardware & legacy support:** Runs on CPU, CUDA, Apple MPS, and Intel XPU with **Python >= 3.8** and **PyTorch >= 1.6** (`torch` is the only core dependency).
- **Scoped config & timers:** Control defaults via `tools_cfg.override(...)` / `tools_cfg.reset()` and time custom blocks with `ExecutionTimer`.


## Install

Install from PyPI:

```bash
pip install pteval
```

Install a specific version:

```bash
pip install pteval==1.0.3
```

PyPI page: https://pypi.org/project/pteval/

Optional libraries:

```bash
pip install pteval[flops]   # calflops: FLOPs and MACs
pip install pteval[macs]    # thop: MACs only
pip install pteval[all]     # both
```

## Quick start

```python
import torch
import torch.nn as nn
from pteval import evaluate_models

model = nn.Sequential(
    nn.Conv2d(3, 16, 3),
    nn.BatchNorm2d(16),
    nn.ReLU(),
)
x = torch.randn(1, 3, 32, 32)

results = evaluate_models(model, inputs=x)
```

`evaluate_models` prints a table and returns a dictionary:

```python
{'num_par': {'model_1': 480}, 'inf_cpu': {'model_1': '0.123±0.004'}, ...}
```

Select metrics and devices:

```python
from pteval import devices, metrics

evaluate_models(
    model,
    inputs=x,
    metrics=[metrics.num_par, metrics.inf_cpu],
    devices=devices.cpu,
    frequency_inference=25,
)
```

## Tools

Each metric is also a function. Use it alone when you do not need the table.

```python
from pteval import tools

tools.get_count_par(model)                 # {'model_1': 480}
tools.get_count_par(model, trainable_only=False)
tools.get_count_par_details(model)         # per-layer table
tools.get_size(model, include_buffers=True)
tools.get_macs(model, x)                   # needs calflops or thop
tools.get_flops(model, x)                  # needs calflops
tools.get_gpu_mem_usage(model, x, peak=True)          # needs CUDA
tools.get_inference_time(model, x)         # (mean, std) in ms
tools.get_throughput(model, x)             # samples/second
```

| Function | Metric | Needs |
| --- | --- | --- |
| `get_count_par` | Learnable parameters | - |
| `get_count_par_details` | Parameters per layer | - |
| `get_size` | Storage size in bytes | - |
| `get_macs` | Multiply-accumulate operations | `calflops` or `thop` |
| `get_flops` | Floating-point operations | `calflops` |
| `get_gpu_mem_usage` | GPU memory during inference | CUDA |
| `get_inference_time` | Inference time in ms | - |
| `get_throughput` | Throughput in samples/second | - |

Models can be one `nn.Module`, a list, or a dictionary of named models. Inputs
follow the same rule. A list of models uses the same input for each model.
Multi-input models such as `forward(self, x1, x2)` can take a tuple or list of
tensors.

## Timing, AMP, and percentiles

`get_inference_time` runs the model many times, skips the first and last runs,
then removes outliers by z-score. It restores the model training mode and device
when it finishes.

```python
mean, std = tools.get_inference_time(
    model, x, device="cpu", frequency=25, skip_first=5, skip_last=2
)["model_1"]
```

Use `use_amp=True` to run inference under `torch.autocast`. On CUDA, MPS, and
XPU the default dtype is `torch.float16`. On CPU the default is
`torch.bfloat16`; CPU autocast does not support `float16`.

```python
result = evaluate_models(
    model,
    inputs=x,
    metrics=["num_par", "inf_cpu"],
    devices="cpu",
    frequency_inference=16,
    use_amp=True,
    amp_dtype=torch.bfloat16,
)
```

Get latency percentiles with `include_percentiles=True` or call the tool
directly. Percentile output includes `mean`, `std`, `p50`, `p95`, and `p99`.

```python
latency = tools.get_inference_time(
    model, x, frequency=20, include_percentiles=True, fancy_print=False
)
print(latency["model_1"]["p95"])
```

## Throughput

Throughput is `batch_size * 1000 / mean_latency_ms`. The batch size is inferred
from the input batch dimension unless you pass `batch_size`.

```python
throughput = tools.get_throughput(
    model,
    torch.randn(8, 3, 32, 32),
    device="cpu",
    fancy_print=False,
)
print(throughput)

result = evaluate_models(
    model,
    inputs=torch.randn(8, 3, 32, 32),
    metrics=["num_par", "inf_cpu", "throughput_cpu"],
    devices="cpu",
    include_throughput=True,
    include_percentiles=True,
)
```

## Export tables

Set `export_format` to `csv`, `markdown`, `latex`, or `json`. With
`export_path` the table is written to a file; without it, it is printed. You
can also call `export_table` on a result dictionary.

```python
result = evaluate_models(
    model,
    inputs=x,
    metrics=["num_par", "size"],
    devices="cpu",
    export_format="latex",
    export_path="pteval_results.tex",
)

from pteval.utils import export_table

print(export_table(result, export_format="markdown"))
print(export_table(result, export_format="json"))
print(export_table(result, export_format="csv"))
```

## Global settings

`tools_cfg` sets the default values of the tool functions. Use `override` for a
temporary change and `reset` to restore all defaults.

```python
from pteval import tools_cfg

tools_cfg.fancy_print = False   # do not print tables
tools_cfg.precision = 4         # decimal places
tools_cfg.auto_unit = True      # use K, M, B units
tools_cfg.ignore_oom = True     # report CUDA OOM instead of raising
tools_cfg.auto_unpacking = True # wrap models that take **inputs

with tools_cfg.override(precision=6, fancy_print=False):
    ...  # settings apply only inside this block

tools_cfg.reset()
```

## Devices

Use `devices.cpu`, `devices.cuda`, `devices.mps`, or `devices.xpu` as hints.
`evaluate_models` accepts a device name or a list of names.

```python
from pteval import devices

print(devices._all_available_devices)
print(devices._default_devices)

evaluate_models(model, x, devices=devices.cpu)
```

`ExecutionTimer` is a small helper for your own code. Pass `device` to
synchronize MPS, XPU, or a specific CUDA device before and after timing.

```python
from pteval import ExecutionTimer

with ExecutionTimer(name="forward", cuda_sync=True) as t:
    y = model(x)
print(t.elapsed_ms)

with ExecutionTimer(name="mps_forward", device="mps") as t:
    y = model(x)
```

## Hugging Face models

If a model takes a dictionary input, `pteval` wraps it with `model_wrapper` so
the tools can call it. This is on by default (`tools_cfg.auto_unpacking`).

```python
from pteval import model_wrapper

wrapped = model_wrapper(model, unpack_inputs=True, call_generate_attr=False)

# Extra generation options and a tokenizer:
wrapped = model_wrapper(
    model,
    tokenizer=tokenizer,
    tokenizer_args={"max_length": 16},
    model_args={"max_new_tokens": 20},
    call_generate_attr=True,
)
```

See `examples/4_transformers_and_wrappers.py` for a runnable walkthrough.

## Examples

- `examples/1_basic_usage.py`: basic `evaluate_models` usage.
- `examples/2_work_with_tools.py`: individual tool functions.
- `examples/3_advanced_features.py`: AMP, export, peak memory, and timers.
- `examples/4_transformers_and_wrappers.py`: tokenizers, wrappers, and
  Hugging Face-style inputs.
- `examples/5_throughput_percentiles_and_export.py`: throughput, percentiles,
  AMP comparison, and LaTeX/Markdown/JSON export.
- `examples/evaluate_famous_vision_models.py`: evaluate torchvision models.

## License

MIT. See `LICENSE`.

Source code: https://github.com/Enigma320/pteval

## TODO

- **Unified cross-runtime benchmarking (PyTorch vs. `torch.compile`, ONNX Runtime, TensorRT, and INT8/FP16 quantization):** Bridge the gap between research and MLOps by comparing eager PyTorch models against compiled, exported, and quantized runtimes side by side in a single command—reporting latency

## Citation

If you use `pteval` in your research or engineering benchmarks, please cite it:

```bibtex
@software{amjadi_kolour_pteval,
  author  = {Amjadi Kolour, Mahdi},
  title   = {pteval: A PyTorch Model Evaluation Toolkit},
  url     = {[https://github.com/Enigma320/pteval](https://github.com/Enigma320/pteval)},
  version = {1.0.3},
  year    = {2026}
}
