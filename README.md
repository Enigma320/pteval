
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

## What's new in 1.3.3

- `get_inference_time` and `sweep_batch_sizes` now honor `ignore_oom=True` on
  non-CUDA devices (MPS, XPU, CPU).
- `get_output_drift` now uses inference mode and raises a clear `ValueError`
  for a per-model input mapping that misses candidate names.
- `sweep_batch_sizes` frees each resized batch input before the next batch.
- `benchmarks/run_matrix.py` now writes raw result files atomically.

See [CHANGELOG.md](CHANGELOG.md) and the
[1.3.3 release notes](https://github.com/Enigma320/pteval/releases/tag/v1.3.3).

## What's new in 1.3.2

- Added `examples/quickstart.py` and a four-step quickstart walkthrough in
  `docs/quickstart.rst`.
- README and docstrings now match current tool behavior: native PyTorch
  FLOPs support, `compare_models` statistics, adaptive timing keys,
  batch-size probing, and runtime drift and adjusted significance keys.

See [CHANGELOG.md](CHANGELOG.md) and the
[1.3.2 release notes](https://github.com/Enigma320/pteval/releases/tag/v1.3.2).

## Introduction

**pteval** is a unified benchmarking and evaluation toolkit designed to measure **Parameters**, **FLOPs** (Floating-Point Operations), **MACs** (Multiply-Accumulate Operations), **storage size**, **resident & peak GPU memory**, **inference latency**, and **throughput** across virtually any PyTorch architecture—including MLPs, CNNs, RNNs, **Transformers (BERT, GPT, LLaMA, and Hugging Face models)**, multi-input networks, and **custom `nn.Module` implementations**.

## Features

- **One-call comparison (`evaluate_models`):** Benchmark one or many models across all metrics in a single auto-scaled table.
- **Fair, low-variance latency:** Interleaved execution, warm-up/tail skipping, z-score outlier removal, hardware-synced timing, AMP, and percentiles (`p50`, `p95`, `p99`).
- **Adaptive statistical benchmarking:** `get_inference_time(adaptive=True)` and `evaluate_models(adaptive_inference=True)` detect warmup stability and stop steady-state timing when the bootstrap confidence interval is narrow enough. `calibrate_inf_param` converts an adaptive run into fixed `skip_first` and `frequency` settings. The `bootstrap_ci` and `is_warmup_stable` helpers are also exported from `pteval.utils`.
- **Throughput (`get_throughput`, `include_throughput`):** Samples per second with automatic per-model batch-size inference.
- **Parameters & storage size:** Learnable or full counts (`trainable_only`), per-layer breakdown (`get_count_par_details`), and exact byte size (`include_buffers`).
- **Clean FLOPs & MACs:** Single-pass estimation via optional `calflops` or `thop` with automatic hook and buffer cleanup.
- **Resident & peak GPU memory:** CUDA inference or peak memory (`peak=True`) with graceful OOM recovery (`ignore_oom=True`).
- **Non-destructive profiling:** Automatically restores each model's original `train`/`eval` mode and device after evaluation.
- **Hugging Face & multi-input ready:** Supports `**inputs` / `BatchEncoding` (`model_wrapper`, tokenizers, `.generate()`) and multi-input tuples/lists out of the box.
- **Paper-ready exports:** Export tables directly to LaTeX, Markdown, CSV, and JSON with units preserved in headers.
- **Reproducibility metadata (`get_environment_info`):** Capture Python, PyTorch, CUDA, cuDNN, GPU, CPU, thread, TF32/cuDNN flags, AMP dtype, and warmup/run counts. JSON exports embed this block, and LaTeX exports can add it as comments.
- **Derived efficiency metrics:** `effective_gflops` (GFLOP/s), `throughput_per_gb_vram` (samples/s/GB), and tail ratio (`p99 / p50`) are computed from measured values at no extra runtime cost.
- **Statistical comparison (`compare_models`):** 95% confidence intervals on latency, pairwise Welch t-tests and Mann-Whitney U tests with Holm-Bonferroni adjusted p-values, effect sizes (Cohen's `d`, Hedges' `g`), and relative speedup percent show whether model A is statistically and practically faster than model B.
- **Runtime comparison (`compare_runtimes`, `build_runtime_variants`):** Compare eager PyTorch against `torch.compile`, TorchScript, AMP, FP16, BF16, INT8, ONNX Runtime, and INT8 ONNX in one table. Reports latency percentiles, speedup, compile overhead, break-even runs, optional significance tests, environment metadata, and output drift (`max_abs_err`, `mean_abs_err`, `cosine_sim`, `rel_l2_err`, `nonfinite_count`, `top1_match`).
- **Batch-size scaling (`get_max_batch_size`, `sweep_batch_sizes`):** Exponential probing followed by binary search for the largest OOM-free batch size, or sweep `[1, 2, 4, 8, ...]` for latency-throughput Pareto curves.
- **Broad hardware & legacy support:** Runs on CPU, CUDA, Apple MPS, and Intel XPU with **Python >= 3.8** and **PyTorch >= 1.6** (`torch` is the only core dependency).
- **Scoped config & timers:** Control defaults via `tools_cfg.override(...)` / `tools_cfg.reset()` and time custom blocks with `ExecutionTimer`.


## Install

Install from PyPI:

```bash
pip install pteval
```

Install a specific version:

```bash
pip install pteval==1.3.3
```

PyPI page: https://pypi.org/project/pteval/

Documentation: https://pteval.readthedocs.io/en/latest/

Release history: [CHANGELOG.md](CHANGELOG.md)

Optional libraries:

```bash
pip install pteval[flops]    # calflops: FLOPs and MACs
pip install pteval[macs]     # thop: MACs only
pip install pteval[runtimes] # onnx + onnxruntime: ONNX and INT8 ONNX variants
pip install pteval[all]      # calflops, thop, onnx, and onnxruntime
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

Run the complete end-to-end script with one model, selected metrics, and
result printing:

```bash
python examples/quickstart.py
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
tools.get_flops(model, x)                  # calflops or native PyTorch >= 2.1
tools.get_gpu_mem_usage(model, x, peak=True)          # needs CUDA
tools.get_inference_time(model, x)         # (mean, std) in ms
tools.get_inference_time(model, x, adaptive=True)  # adaptive warmup + CI stop
tools.calibrate_inf_param(model, x)        # recommend fixed skip/frequency settings
tools.get_throughput(model, x)             # samples/second
tools.get_environment_info()               # reproducibility metadata
tools.compare_models(models, inputs)       # CI, Welch/Mann-Whitney, effect sizes
tools.get_max_batch_size(model, x)         # largest OOM-free batch size
tools.sweep_batch_sizes(model, x)          # latency/throughput per batch
tools.compare_runtimes(model, x)           # eager vs compile, AMP, INT8, ONNX
```

| Function | Metric | Needs |
| --- | --- | --- |
| `get_count_par` | Learnable parameters | - |
| `get_count_par_details` | Parameters per layer | - |
| `get_size` | Storage size in bytes | - |
| `get_macs` | Multiply-accumulate operations | `calflops` or `thop` |
| `get_flops` | Floating-point operations | `calflops` or PyTorch >= 2.1 |
| `get_gpu_mem_usage` | GPU memory during inference | CUDA |
| `get_inference_time` | Inference time in ms, with optional `adaptive=True` mode | - |
| `calibrate_inf_param` | Adaptive timing run that recommends fixed skip/frequency settings | - |
| `get_throughput` | Throughput in samples/second | - |
| `get_environment_info` | Software, hardware, and timing metadata | - |
| `compare_models` | 95% confidence intervals, Welch/Mann-Whitney tests, Holm-Bonferroni adjustment, and effect sizes | - |
| `get_max_batch_size` | Largest OOM-free batch size | - |
| `sweep_batch_sizes` | Latency and throughput per batch size | - |
| `build_runtime_variants` | Eager, compile, AMP, FP16, BF16, INT8, ONNX variants | `onnx` + `onnxruntime` for ONNX |
| `compare_runtimes` | Latency, speedup, overhead, and output drift per runtime | `onnx` + `onnxruntime` for ONNX |
| `get_output_drift` | Error and similarity vs. reference, rel. L2 error, nonfinite count | - |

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

### Adaptive statistical benchmarking

Set `adaptive=True` to detect warmup stationarity and stop steady-state timing
when the bootstrap confidence interval is narrow enough. This replaces the
fixed `frequency`, `skip_first`, and `skip_last` schedule. Warmup can end early
only after at least `min_warmup + 2 * warmup_window` runs, unless `max_warmup`
is reached first.

```python
meta = {}
latency = tools.get_inference_time(
    model,
    x,
    device="cpu",
    adaptive=True,
    tol=0.01,
    confidence=0.95,
    include_percentiles=True,
    adaptive_meta_out=meta,
    fancy_print=False,
)
print(meta["model_1"]["total_runs"], meta["model_1"]["converged"])

calibrated = tools.calibrate_inf_param(
    model, x, device="cpu", tol=0.01, fancy_print=False
)
print(
    calibrated["model_1"]["recommended_skip_first"],
    calibrated["model_1"]["recommended_frequency"],
)
```

The adaptive metadata includes `warmup_runs`, `steady_runs`, `total_runs`,
`converged`, `stopped_reason`, `estimate_ms`, the bootstrap CI bounds, and
`relative_half_width`. `evaluate_models` accepts `adaptive_inference=True`,
`adaptive_tol`, `adaptive_min_runs`, `adaptive_max_runs`, and
`adaptive_meta_out`. `compare_runtimes` accepts `adaptive=True`, `tol`,
`min_runs`, and `max_runs` and returns per-runtime adaptive metadata under
`adaptive`.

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
print(export_table(result, export_format="latex", booktabs=True))
```

## Reproducibility and statistics

Capture environment metadata for papers and benchmark logs:

```python
info = tools.get_environment_info(
    device="cuda:0", use_amp=True, amp_dtype=torch.float16,
    frequency=25, skip_first=3, skip_last=2,
)
```

JSON exports from `evaluate_models` include this block under `_environment`. Add
`include_latex_comments=True` to put it in LaTeX comments.

`get_inference_time(..., include_percentiles=True)` also returns `ci95_low` and
`ci95_high` for the mean latency. With `adaptive=True`, it also returns
`ci_low_ms`, `ci_high_ms`, `bootstrap_ci_low`, and `bootstrap_ci_high`.
`compare_models` tests pairs of models with Welch's t-test and the
Mann-Whitney U test on raw runs. It also reports Holm-Bonferroni adjusted
p-values (`p_value_adj`, `significant_adj`, `p_value_mann_whitney_adj`,
`significant_mann_whitney_adj`) and effect sizes (`cohens_d`, `hedges_g`,
`cliffs_delta`):

```python
comparison = tools.compare_models(
    {"small": small_model, "large": large_model},
    inputs={"small": x, "large": x},
    device="cpu",
    frequency=25,
    fancy_print=False,
)
print(comparison["pairs"]["small vs large"]["p_value"])
```

`evaluate_models` also adds derived columns when the source metrics are
available: `effective_gflops` (FLOPs / latency in GFLOP/s),
`throughput_per_gb_vram` (samples/s per decimal GB, SI, of GPU memory), and
`<latency>_tail_ratio` (`p99 / p50`). `size` and `gpu_mem` columns use IEC
binary units (KiB, MiB, GiB); `throughput_per_gb_vram` uses decimal GB (SI)
and is labeled `GB, SI`.

## Batch-size scaling

Find the largest OOM-free batch size with exponential probing followed by
binary search:

```python
best = tools.get_max_batch_size(model, x, device="cpu", max_batch_size=256)
```

Sweep batch sizes for latency-throughput Pareto curves:

```python
curve = tools.sweep_batch_sizes(
    model, x, device="cpu", max_batch_size=64,
    frequency=20, skip_first=3, skip_last=2, fancy_print=False,
)
for point in curve["model_1"]:
    print(point["batch_size"], point["latency_ms"], point["throughput_samples_per_s"])
```

## Runtime comparison

Compare eager PyTorch with compiled, quantized, and ONNX Runtime variants of
one model:

```bash
pip install pteval[runtimes]  # needed for ONNX and INT8 ONNX variants
```

```python
import torch
import torch.nn as nn
from pteval import compare_runtimes

model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))
x = torch.randn(4, 8)

result = compare_runtimes(
    model,
    x,
    runtimes=("eager", "compile", "amp", "int8", "onnx"),
    device="cpu",
    frequency=30,
    skip_first=5,
    skip_last=2,
    compute_significance=True,
    include_environment=True,
    fancy_print=False,
)
```

`runtimes` must include `eager` as the baseline. Supported names are `eager`,
`compile`, `torchscript`, `amp`, `fp16`, `bf16`, `int8`, `onnx`, and
`onnx_int8`. The `int8` variant runs on CPU only; `onnx_int8` works with ONNX
Runtime on CPU and CUDA. TorchScript needs a sample input and is timed in the
same interleaved loop as eager.

One-time setup is timed for `compile`, `torchscript`, `int8`, `onnx`, and
`onnx_int8`. The cold first forward pass is included for `compile`, `onnx`,
and `onnx_int8`; the steady-state latency is subtracted from it.

The result includes latency statistics and percentiles, `size`, optional
throughput, `speedup`, `compile_overhead_ms` (setup time; `None` for runtimes
whose setup is not timed), `breakeven_runs` (how many steady-state runs repay
that overhead, computed with the same location estimator as `speedup`),
`n_total` and `n_retained` sample counts, and output drift against
eager: `max_abs_err`, `mean_abs_err`, `cosine_sim`, `rel_l2_err`,
`nonfinite_count`, and `top1_match` when it applies. With
`compute_significance=True`, `p_value` and `significant` compare each runtime
against eager with a Welch t-test, and `p_value_mann_whitney` and
`significant_mann_whitney` use a Mann-Whitney U test. The result also includes
`p_value_adj`, `significant_adj`, `p_value_mann_whitney_adj`, and
`significant_mann_whitney_adj`, which apply a Holm-Bonferroni correction
across the compared non-baseline runtimes. Use `z_scores_t` to set the outlier
threshold. With `include_environment=True`, the result includes the
`environment` dictionary. Set `export_format` to `csv`, `markdown`, `latex`,
or `json`, and `export_path` to write a table. The `environment` key is never
rendered as a table column.

You can also build variants directly and compare outputs:

```python
from pteval import ONNXRuntimeWrapper, build_runtime_variants, get_output_drift

variants = build_runtime_variants(
    model, x, runtimes=("eager", "compile", "onnx"), device="cpu"
)
drift = get_output_drift(variants["eager"], {"onnx": variants["onnx"]}, x)
print(drift["onnx"]["max_abs_err"])

with ONNXRuntimeWrapper(model, x, device="cpu") as wrapper:
    y = wrapper(x)
```

`torch.compile` needs PyTorch >= 2.0. ONNX export and ONNX Runtime need the
optional `onnx` and `onnxruntime` packages from `pteval[runtimes]`.

Pass `adaptive=True`, `tol`, `min_runs`, and `max_runs` to `compare_runtimes`
to use adaptive timing for each runtime. The result includes an `adaptive`
dictionary with warmup, steady-state, convergence, and CI metadata per runtime.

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

- `examples/quickstart.py`: end-to-end quickstart with one model.
- `examples/1_basic_usage.py`: basic `evaluate_models` usage.
- `examples/2_work_with_tools.py`: individual tool functions.
- `examples/3_advanced_features.py`: AMP, export, peak memory, timers, and
  adaptive timing.
- `examples/4_transformers_and_wrappers.py`: tokenizers, wrappers, and
  Hugging Face-style inputs.
- `examples/5_throughput_percentiles_and_export.py`: throughput, percentiles,
  AMP comparison, and LaTeX/Markdown/JSON export.
- `examples/6_runtimes_statistics_and_scaling.py`: runtime variants, statistical
  comparison, output drift, and batch-size scaling.
- `examples/evaluate_famous_vision_models.py`: evaluate torchvision models.

## Release notes

- [CHANGELOG.md](CHANGELOG.md) lists every release.
- GitHub releases: https://github.com/Enigma320/pteval/releases

## License

MIT. See `LICENSE`.

Source code: https://github.com/Enigma320/pteval

## Citation

If you use `pteval` in your research or engineering benchmarks, please cite it:

```bibtex
@software{amjadi_kolour_pteval,
  author  = {Amjadi Kolour, Mahdi},
  title   = {pteval: A PyTorch Model Evaluation Toolkit},
  url     = {https://github.com/Enigma320/pteval},
  version = {1.3.3},
  year    = {2026}
}
```
