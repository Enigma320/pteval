# pteval empirical benchmark suite

This folder runs a reproducible benchmark suite. It
measures ten vision and Transformer models across runtimes, batch sizes, and
precisions. It writes raw JSON and publication-ready LaTeX and Markdown tables.

## Install

Run these commands from the repository root:

```bash
pip install -e ".[runtimes]"
# Optional: exact torchvision architectures. Without torchvision, pure-PyTorch
# fallbacks with the same model names are used.
pip install torchvision
# Optional: timm fallback for ViT and Swin when torchvision does not provide them.
pip install timm
# Optional: benchmark-only plotting dependencies. Not needed to run benchmarks.
pip install -r benchmarks/requirements-bench.txt
```

The plotting dependencies in `benchmarks/requirements-bench.txt` are only for
post-processing and figures. The benchmark runners, table builders, and
`merge_results.py` do not need them, so a clean measurement machine can skip
this step.

`torch` is the only core dependency. `pteval[runtimes]` installs `onnx` and
`onnxruntime` for the ONNX Runtime benchmark. `torch.compile` needs PyTorch
2.0 or newer. If a runtime is missing or fails to start on the current
hardware, the runner logs the reason and skips that runtime.

Full runs use strict model checks by default. `--strict-models` is a preflight
check before timing each model: it refuses to run a pure-PyTorch fallback under
a real architecture name, such as ResNet-50, and logs the refusal reason. Each
record stores `model_source` (`torchvision`, `timm`, `torch_nn`, or
`fallback`) and `num_params`. Install a torchvision or timm version that has
the requested models before a paper run. Use `--no-strict-models` only for a
clearly marked fallback run. `--smoke` turns strict mode off.

## Turnkey paper workflow (single machine at a time)

This workflow uses plain local Python. Do not use Docker, virtual machines,
SSH, or concurrent benchmark processes.

1. Pre-run checklist on the machine you are measuring:
   - Plug in AC power and disable sleep or hibernate.
   - Close heavy applications and background jobs.
   - Run one benchmark process at a time and leave the machine idle.
2. Do a sub-minute dry run with the smoke profile:

   ```bash
   python benchmarks/run_paper_suite.py --machine-id <id> --profile smoke --output-dir benchmarks/results
   ```

3. Run the per-machine 15-minute paper profile. Repeat with `--resume` if the
   run is interrupted:

   ```bash
   python benchmarks/run_paper_suite.py --machine-id <id> --profile paper_fast --time-budget-min 15 --resume
   ```

   `paper_fast` fixes these settings:
   - Five models: `resnet18`, `resnet50`, `mobilenet_v3_large`, `vit_b_16`,
     and `transformer_encoder_6l`.
   - Matrix: `--precisions fp32`, batch sizes `1,16`, warmup 10, 30 timed
     runs. The runtime list follows the primary device:
     - CUDA: `eager,compile,torchscript,onnx,onnx_int8,fp16,bf16`.
     - MPS: `eager,torchscript,fp16`.
     - CPU: `eager,torchscript,onnx,onnx_int8,int8`.
   - Adaptive stage: `resnet18`, `mobilenet_v3_large`, and
     `transformer_encoder_6l` at batch size 1, tolerances `0.01,0.02`,
     fixed schedules `10,25,50,100`, 10 trials.
   - Scaling stage: the same five models over batch sizes `1,2,4,8,16,32`,
     frequency 20, warmup 5. When the primary device is CPU, the stage adds
     `--max-batch-size 32` so an 8-16 GB laptop does not thrash RAM.

   The time budget keeps a validation reserve of 10%, capped at 30 s, and
   splits the rest into 55% matrix, 25% adaptive, and 20% scaling. Time that a
   stage does not use rolls over to the next stage, and the last stage also
   gets the unused matrix time.

   This writes `benchmarks/results/<machine_id>/` and packages
   `benchmarks/results/<machine_id>.zip`. Inside the archive,
   `manifest.json` records SHA-256 checksums and byte sizes for every result
   file, the machine id, profile, completion status, per-stage exit codes,
   the budget plan, and budget skips.

   After packaging, the runner opens the new archive in a temporary folder
   and runs the same checksum verification that `merge_results.py` uses. If
   the archive is corrupt, the run exits with code 1 now instead of failing
   later at merge time.

4. Repeat step 3 on each of the 2-3 machines. Copy all `.zip` archives to one
   machine and merge them offline:

   ```bash
   python benchmarks/merge_results.py benchmarks/results/machine1.zip benchmarks/results/machine2.zip benchmarks/results/machine3.zip --output-dir benchmarks/results/merged
   ```

   `merge_results.py` verifies the SHA-256 checksums, rejects corrupted or
   duplicate `machine_id` archives, and writes the 5 `.tex`/`.md` table pairs
   (`table1_hardware_software`, `table2_core_evaluation`,
   `table3_runtime_backends`, `table4_adaptive_vs_fixed`,
   `table5_batch_scaling`) plus `paper_summary.json` and
   `paper_summary.md`.

The scripts are tracked in the repository so a paper run is reproducible.
Generated data is not: `.gitignore` excludes `benchmarks/results/`,
`benchmarks/results_*/`, and the `*.json` and `*.zip` result files. The folder
is also excluded from the PyPI source distribution and wheel builds
(`MANIFEST.in` prunes `benchmarks`, and setuptools packages only `pteval*`
from `src`).

## Quick smoke check

Run two tiny CPU models with batch sizes 1 and 2, warmup 2, and 5 timed runs:

```bash
python benchmarks/run_matrix.py --smoke --output-dir benchmarks/results_smoke
python benchmarks/aggregate.py --input benchmarks/results_smoke/raw_results.json --output-dir benchmarks/results_smoke/tables
```

On Windows Git Bash, use a Windows path or let Git Bash translate `/tmp`:

```bash
python benchmarks/run_matrix.py --smoke --output-dir /tmp/pteval_smoke
python benchmarks/aggregate.py --input /tmp/pteval_smoke/raw_results.json --output-dir /tmp/pteval_smoke/tables
```

## Full CPU and GPU reproduction

Default devices are `cpu`, plus `cuda` when CUDA is available. Default
precisions are `fp32` on CPU and `fp32,fp16,bf16` on CUDA. Default batch sizes
are `1,4,16,32`, with warmup 20, 100 timed runs, and seed 42.

Run both CPU and CUDA in one matrix:

```bash
python benchmarks/run_matrix.py --devices cpu,cuda --output-dir benchmarks/results
python benchmarks/aggregate.py --input benchmarks/results/raw_results.json --output-dir benchmarks/results/tables
```

Run CPU and CUDA separately, with explicit flags:

```bash
python benchmarks/run_matrix.py \
  --devices cpu \
  --runtimes eager,torchscript,onnx \
  --batch-sizes 1,4,16,32 \
  --precisions fp32 \
  --warmup 20 --runs 100 --seed 42 \
  --output-dir benchmarks/results_cpu

python benchmarks/run_matrix.py \
  --devices cuda \
  --runtimes eager,torch_compile,torchscript,onnx \
  --batch-sizes 1,4,16,32 \
  --precisions fp32,fp16,bf16 \
  --warmup 20 --runs 100 --seed 42 \
  --output-dir benchmarks/results_cuda

python benchmarks/aggregate.py \
  --input benchmarks/results_cuda/raw_results.json \
  --output-dir benchmarks/results_cuda/tables
```

`aggregate.py` selects `cuda` with `fp32` by default when those records exist.
Use `--device` and `--precision` to select another group, for example
`--device cpu --precision fp32`.

## Models

The full registry contains ten models:

- CNNs: ResNet-18, ResNet-50, MobileNetV3-Small, MobileNetV3-Large,
  ConvNeXt-Tiny, and EfficientNet-B0.
- Vision Transformers: ViT-B/16 and Swin-T.
- Sequence Transformers built with `torch.nn`: a 6-layer Transformer encoder
  classifier and a GPT-2-style causal Transformer language model.

`--smoke` uses a tiny CNN and a tiny Transformer classifier. It does not use
the fallback flag, because both smoke models are built with `torch.nn`.

`--smoke` forces CPU, batch sizes 1 and 2, warmup 2, and 5 timed runs. Full
runs use strict model mode unless you pass `--no-strict-models`.

## Adaptive benchmarking

Pass `--adaptive` to `run_matrix.py` to use adaptive warmup detection and
bootstrap CI early stopping for every runtime. `--tol` sets the target relative
CI half-width and defaults to `0.01`. The environment metadata leaves
`timed_runs`, `skip_first_runs`, and `skip_last_runs` as `null` in adaptive
mode, because the actual counts are stored per runtime in each record's
`adaptive` block (`warmup_runs`, `steady_runs`, `total_runs`, `converged`, and
`relative_half_width`).

```bash
python benchmarks/run_matrix.py \
  --devices cpu \
  --runtimes eager,torchscript \
  --batch-sizes 1,16 \
  --adaptive --tol 0.01 \
  --output-dir benchmarks/results_adaptive_matrix
```

`eval_adaptive.py` runs a reproducibility experiment that compares adaptive
timing against fixed `(warmup, runs)` schedules. It measures a high-budget
ground-truth latency, runs repeated trials, and reports relative error, 95% CI
coverage, wall-clock time saved, and run reduction. It loads models from
`benchmarks/models.py`, uses the same `--models`, `--strict-models`, and
`--no-strict-models` flags as `run_matrix.py`, and accepts `--device`,
`--batch-sizes`, `--tols`, `--fixed-runs`, `--fixed-warmup`,
`--ground-truth-runs`, `--ground-truth-warmup`, `--trials`, `--seed`, and
`--output-dir`.

```bash
python benchmarks/eval_adaptive.py \
  --device cpu \
  --models resnet18 \
  --batch-sizes 1,16 \
  --tols 0.005,0.01,0.02 \
  --fixed-runs 10,25,50,100,200 \
  --fixed-warmup 20 \
  --ground-truth-runs 1000 \
  --ground-truth-warmup 50 \
  --trials 5 \
  --seed 42 \
  --output-dir benchmarks/results_adaptive
```

Run the fast smoke experiment with two tiny CPU models, batch size 1, 80
ground-truth runs, fixed schedules 10 and 25, tolerances 0.02 and 0.05, and 2
trials:

```bash
python benchmarks/eval_adaptive.py --smoke --output-dir /tmp/pteval_adaptive_smoke
```

`eval_adaptive.py` writes `adaptive_eval_results.json` with metadata,
ground-truth rows, trial rows, and summary rows, plus
`table_adaptive_vs_fixed.md` and `table_adaptive_vs_fixed.tex` (booktabs). The
JSON file records `model_source` and `family` for each model.

## Stage 3 scaling benchmark

`run_scaling.py` is the Stage 3 batch-size scaling benchmark. It uses
`get_max_batch_size` to find the largest OOM-free batch size for each model and
`sweep_batch_sizes` to measure latency and throughput over a batch sweep. It
writes `scaling_results.json` under `scaling/` in the machine result folder so
`merge_results.py` can fill Table 5 (`table5_batch_scaling.tex` and
`table5_batch_scaling.md`).

Flags:

- `--device`: device to test. Defaults to `cpu`.
- `--models`: comma-separated model names. Defaults to the full registry.
- `--batch-sizes`: sweep points. Defaults to `1,2,4,8,16,32`.
- `--max-batch-size`: upper bound for `get_max_batch_size`. Defaults to 64.
  A model that stays OOM-free up to this cap is recorded as `>=<cap>` in
  Table 5.
- `--frequency`: timed runs per batch point. Defaults to 25.
- `--warmup`: warmup runs per batch point. Defaults to 5.
- `--seed`: random seed. Defaults to 42.
- `--smoke`: tiny CPU setup, batch sizes 1 and 2, `--max-batch-size 4`,
  frequency 3, and warmup 1.
- `--strict-models` / `--no-strict-models`: refuse or allow fallback
  architectures under real model names.
- `--resume`: load completed models from `scaling_results.json` and skip them.
- `--time-budget-s`: soft wall-clock budget in seconds. When the budget runs
  out, the remaining models are listed in `skipped_models`.
- `--output-dir`: output folder.

```bash
python benchmarks/run_scaling.py \
  --device cuda \
  --models resnet18,transformer_encoder_6l \
  --batch-sizes 1,2,4,8,16,32 \
  --max-batch-size 64 --seed 42 \
  --frequency 25 --warmup 5 \
  --time-budget-s 600 --resume \
  --output-dir benchmarks/results_scaling
```

On CUDA, every sweep point also records peak VRAM (`peak_gpu_mem_bytes`) and
peak throughput per GB (`throughput_per_gb`), which fill the last two columns
of Table 5. The scaling runner is separate from `run_matrix.py`. A scaling
sweep can be long on CUDA, so use a small batch list or a reduced frequency
for a quick check.

## Offline merge workflow

Copy the per-machine result `.zip` archives and the `merge_results.py` script
to one machine. The merge step does not use the network or the original
benchmark hardware. It verifies every archive against the `manifest.json`
SHA-256 checksums, rejects corrupted archives and duplicate `machine_id`
values, and writes the five LaTeX/Markdown table pairs together with
`paper_summary.json` and `paper_summary.md`:

```bash
python benchmarks/merge_results.py \
  benchmarks/results/machine1.zip \
  benchmarks/results/machine2.zip \
  --output-dir benchmarks/results/merged
```

The five table pairs are:

- `table1_hardware_software`: one row per machine, with CPU, GPU, RAM, OS,
  PyTorch, CUDA, MPS, ONNX Runtime, profile, and completion status.
- `table2_core_evaluation`: the eager-baseline matrix per machine, device,
  precision, model, and batch size. Columns include mean latency, CI95, P50,
  P95, P99, throughput, peak memory, params, MACs, and FLOPs. P50 is the
  median latency and fills the median column of the paper; FLOPs comes from
  the record and is `n/a` when the model count failed.
- `table3_runtime_backends`: speedup against eager, build overhead, output
  error, Holm-Bonferroni adjusted p-values, and breakeven runs.
- `table4_adaptive_vs_fixed`: adaptive and fixed schedules per tolerance.
- `table5_batch_scaling`: max feasible or tested batch size, throughput
  scaling, peak VRAM, and peak throughput per GB. A model that stays OOM-free
  to the cap shows `>=<cap>`. Rows with `no scaling data` or `N/A` show
  machines and devices where a sweep was skipped.

`paper_summary.json` contains the machine status, runtime speedup statistics,
Holm-Bonferroni adjusted significant runtime wins and
`significant_slowdowns` (cells where a runtime is significantly slower than
eager, with counts by runtime), adaptive-stopping statistics with a `by_tol`
block (`relative_error_mean`, `time_saved_pct`, `wall_clock_speedup`, and
`coverage_rate` per tolerance), and OOM, unsupported-backend, or budget-skip
notes. It also has `provenance_warnings`, which lists fallback models,
fallback scaling entries, isolated runtime fallbacks, budget-limited records,
and non-finite outputs. `paper_summary.md` is a compact manuscript summary
generated from the same JSON data.

## Precision notes

FP16 and BF16 cells cast the model and input tensors to the selected dtype
(`pure_cast` mode). ONNX Runtime is skipped for these cells with a logged
reason, because ONNX export and CUDA `io_binding` need the FP32 path. Results
and cell metadata record `precision_mode`, and the environment table records
the benchmark precision and mode so the selected cell is clear.

## Output files

For each `(device, precision, batch_size)` cell, `run_matrix.py` writes one
file such as `raw_cpu_fp32_bs1.json` and `raw_cuda_fp32_bs16.json`. It also
writes the combined file `raw_results.json`. These files contain latency mean,
standard deviation, median, p95, p99, and 95% confidence interval;
throughput; peak GPU memory (on CUDA); compile overhead; break-even runs;
model size; model source; parameter count; Welch and Mann-Whitney p-values;
`n_total` and `n_retained` sample counts; output drift; runtime skip reasons;
adaptive per-runtime counts when `--adaptive` is used, and
`get_environment_info()` hardware and software metadata. TorchScript runs
inside the same `compare_runtimes` timing loop and shares the eager baseline.
Seeds are deterministic per cell and model. The runner calls garbage collection
after each model and flushes the CUDA cache when CUDA is used.

`aggregate.py` writes these files in the table directory:

- `table1_runtime_speedup.tex` and `.md`: cross-runtime p50 speedup, p95 and
  p99 latency, and Holm-Bonferroni adjusted significance for batch size 1 and
  the largest batch size. Significance uses Mann-Whitney U when available,
  with the Welch t-test as fallback.
- `table2_batch_scaling.tex` and `.md`: batch-scaling throughput and peak VRAM
  efficiency (`throughput_per_gb_vram`) by model family.
- `table3_compile_overhead.tex` and `.md`: compile overhead and break-even runs
  for `torch.compile`, TorchScript, ONNX Runtime, and ONNX Runtime INT8. Setup
  overhead is `n/a` when `compare_runtimes` does not time that runtime's setup
  (for example, a cold OOM under `ignore_oom=True`).
- `environment_summary.tex` and `.md`: hardware and software metadata table for
  the selected device and precision.

Holm-Bonferroni correction is applied across the runtimes inside each
`(model, device, precision, batch_size)` cell. `aggregate.py` adds the
adjusted p-values and significance marks to the tables.

## Publication cleanliness checklist

Run these checks on the merged `paper_summary.json` before you use the tables.

- Every machine has `completion_status == "complete"` in its manifest status
  entry. A value of `failed` or `budget_reached` means a stage stopped early.
- Every machine has an empty `budget_skipped` list. A non-empty list means a
  cell, trial, or model did not run.
- `provenance_warnings.count` is 0. Warnings cover fallback models, isolated
  fallback runtime comparisons, budget-limited records, and non-finite
  outputs. Fix the cause, then rerun that machine.
- Each machine's `machine_info.json` has `git_dirty: false`, so the recorded
  commit matches the measured code. A dirty tree makes the run
  irreproducible.
- The archive self-check passed at packaging time and again at merge time.

Check with one command after a merge:

```bash
python - <<'EOF'
import json
from pathlib import Path

summary = json.loads(Path("benchmarks/results/merged/paper_summary.json").read_text())
for machine in summary["machines"]:
    print(machine["machine_id"], machine["completion_status"], machine["budget_skipped_count"])
print("provenance_warnings:", summary["provenance_warnings"]["count"])
EOF
```
