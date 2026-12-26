# Changelog

All notable changes to pteval are recorded here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.3.3] - 2026-12-26

### Fixed

- `get_inference_time` now honors `ignore_oom=True` on non-CUDA devices
  (MPS, XPU, CPU). It calls `torch.cuda.empty_cache()` only on CUDA, and
  `sweep_batch_sizes` now records `status='OutOfMem'` there.
- `sweep_batch_sizes` releases each resized batch input before the next batch
  size, so two resized batches do not coexist in memory.
- `get_output_drift` now runs forward passes under inference mode, matching
  the timing passes in `compare_runtimes`.
- `get_output_drift` now raises a clear `ValueError` when a per-model input
  mapping is missing candidate names, instead of a raw `KeyError`.
- `benchmarks/run_matrix.py` now writes `raw_results.json` and per-cell
  `raw_*.json` files atomically, like `checkpoint.json`.

## [1.3.2] - 2026-12-26

### Added

- `examples/quickstart.py`, an end-to-end script that benchmarks one model
  with `evaluate_models` and prints the results.
- A four-step quickstart walkthrough in `docs/quickstart.rst`.

### Changed

- `README.md` tool list and docstrings now match the code: `get_flops` uses
  `calflops` or native PyTorch >= 2.1 `FlopCounterMode`, `compare_models`
  reports Mann-Whitney U, Holm-Bonferroni adjusted p-values, and effect sizes,
  `get_max_batch_size` uses exponential probing then binary search, and
  `compare_runtimes` lists adjusted significance keys and drift keys.
- `get_inference_time` docstring now states the L2 flush buffer size as
  `max(32 MiB, 2 * L2_cache_size)` and notes the adaptive percentile keys.

## [1.3.1] - 2026-12-24

### Fixed

- Adaptive summaries now store wall-clock speedup per fixed-run schedule, so
  merged Table 4 rows match their reference fixed N.
- The paper suite now uses `fp32` matrix precision, device-specific runtime
  profiles, and the correct MPS availability field.
- The matrix runner measures MACs and FLOPs on FP32 before precision casting,
  prescreens CPU FP16 and unsupported CUDA BF16, and remembers host-level
  runtime failures across cells.
- Scaling merges now show `>=cap` search limits plus peak VRAM and
  throughput-per-GB columns. Significant wins require speedup above 1.0.
- The scaling runner validates `--device` before running.
- ONNX setup timing is charged only to variants that use ONNX Runtime, and
  output drift checks stage reference and candidate models one at a time.

## [1.3.0] - 2026-12-23

### Added

- Adaptive benchmarking: `get_inference_time(adaptive=True)` detects warmup
  stability and stops steady-state timing when the bootstrap CI is narrow
  enough. `calibrate_inf_param` converts an adaptive run into fixed
  `skip_first` and `frequency` settings.
- `bootstrap_ci` with percentile and bias-corrected accelerated (BCa)
  intervals, plus `is_warmup_stable`, `mann_whitney_u_test`,
  `welch_t_test`, `holm_bonferroni`, and derived metrics such as
  `effective_gflops`, `throughput_per_gb`, and `tail_ratio`.
- `compare_models` reports confidence intervals, Welch and Mann-Whitney tests,
  Holm-Bonferroni adjusted p-values, effect sizes, and a `faster` flag.
- Runtime comparison for `eager`, `compile`, `torchscript`, `amp`, `fp16`,
  `bf16`, `int8`, `onnx`, and `onnx_int8`, with cold-run overhead,
  break-even runs, optional significance tests, and output drift.
- ONNX Runtime CUDA support through `io_binding` with static-shape output
  buffer reuse, dynamic-shape fallback, and CUDA OOM recovery.
- `get_max_batch_size` exponential probing and `sweep_batch_sizes` batch
  curves with optional peak GPU memory and throughput per GB.
- Single-machine paper benchmark suite in `benchmarks/`: matrix runner,
  adaptive evaluation, scaling, turnkey suite, archive merge, and release
  checks.
- Regression tests for statistics, adaptive timing, runtimes, scaling, and
  the benchmark suite.

### Changed

- `get_available_metrics()` reports `flops` when calflops is installed or
  PyTorch >= 2.1 provides `FlopCounterMode`. `macs` still needs calflops or
  thop.
- `get_inference_time` always reports `ci95_low` and `ci95_high` from the mean
  confidence interval. Adaptive bootstrap bounds remain in `ci_low_ms`,
  `ci_high_ms`, `bootstrap_ci_low`, and `bootstrap_ci_high`.
- The packaging and publish workflows build with `python -m build`, validate
  with `twine check`, and run on the `main` branch.
- Documentation now covers adaptive benchmarking, statistics, runtimes, and
  batch scaling.

### Fixed

- BCa acceleration now uses Efron's `jackknife_mean - replicate` sign, so
  right-skewed latency intervals widen in the correct direction.
- Cold-run measurement for `compile`, `onnx`, and `onnx_int8` now uses
  `torch.inference_mode()` through `ExecutionTimer.measure_function`, matching
  the timed loop and avoiding a second TorchDynamo compilation.
- ONNX Runtime CUDA no longer clones the cached output tensor on every timed
  pass. It allocates a fresh unaliased buffer with `torch.empty` and keeps the
  input signature cache for validation.
- `get_max_batch_size` drops the oversized input and partial output before
  `torch.cuda.empty_cache()`, so later probes do not see stale allocations.
  Non-CUDA OOM handling no longer depends on the device type.
- Benchmark runners no longer charge ONNX export time to one runtime based on
  order, retain cold-run CUDA memory, skip remaining models silently, or merge
  slow results as wins.

## [1.2.0] - 2026-12-21

### Added

- Runtime comparison with ONNX, INT8, AMP, and TorchScript variants.
- Statistical comparison tools and output drift metrics.
- Reproducibility metadata, export formats, and batch-size scaling helpers.

### Fixed

- Rigor fixes for model state restoration, OOM handling, and packaging.

## [1.1.0]

### Added

- Throughput, percentiles, GPU peak memory, and Hugging Face wrapper support.

## [1.0.0]

### Added

- First public release: parameters, FLOPs, MACs, size, GPU memory, latency,
  and evaluation tables.

[1.3.3]: https://github.com/Enigma320/pteval/compare/v1.3.2...v1.3.3
[1.3.2]: https://github.com/Enigma320/pteval/compare/v1.3.1...v1.3.2
[1.3.1]: https://github.com/Enigma320/pteval/compare/v1.3.0...v1.3.1
[1.3.0]: https://github.com/Enigma320/pteval/compare/v1.2.0...v1.3.0
[1.2.0]: https://github.com/Enigma320/pteval/compare/v1.1.0...v1.2.0
