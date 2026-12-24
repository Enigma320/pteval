"""
Advanced pteval features: AMP, table export, peak GPU memory, timers, and
adaptive timing.

Run this file on any machine. CUDA and MPS parts are skipped when unavailable.
"""
import os
import tempfile

import torch
import torch.nn as nn

from pteval import (
    ExecutionTimer,
    devices,
    evaluate_models,
    get_environment_info,
    metrics,
    tools,
)
from pteval.utils import export_table


def main() -> None:
    model = nn.Sequential(
        nn.Conv2d(3, 8, 3),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(8 * 30 * 30, 10),
    )
    x = torch.randn(1, 3, 32, 32)

    # -----------------------------------------------------------------------
    print("\n[EXAMPLE 1] Inference time with AMP (autocast)")
    # On CPU, use bfloat16. On CUDA or MPS, float16 is the default.
    result = evaluate_models(
        model,
        inputs=x,
        metrics=[metrics.num_par, metrics.inf_cpu],
        devices=devices.cpu,
        frequency_inference=8,
        skip_first_inference=2,
        skip_last_inference=1,
        use_amp=True,
        amp_dtype=torch.bfloat16,
    )
    print("Result dict:", result)

    # You can also call the tool directly. return_raw_nums=True gives all runs.
    raw = tools.get_inference_time(
        model,
        x,
        device="cpu",
        fancy_print=False,
        frequency=8,
        skip_first=2,
        skip_last=1,
        return_raw_nums=True,
        use_amp=True,
        amp_dtype=torch.bfloat16,
    )
    print("Raw times (ms):", raw)

    # -----------------------------------------------------------------------
    print("\n[EXAMPLE 2] Export the table as Markdown (printed), CSV, and LaTeX")
    result = evaluate_models(
        model,
        inputs=x,
        metrics=[metrics.num_par, metrics.inf_cpu, metrics.size],
        devices=devices.cpu,
        frequency_inference=8,
        skip_first_inference=2,
        skip_last_inference=1,
        export_format="markdown",
    )

    print("\nCSV export:")
    print(export_table(result, export_format="csv"), end="")

    print("\nLaTeX export:")
    print(export_table(result, export_format="latex"), end="")

    with tempfile.TemporaryDirectory() as tmp_dir:
        csv_path = os.path.join(tmp_dir, "pteval_results.csv")
        export_table(result, list(result[next(iter(result))].keys()), "csv", csv_path)
        with open(csv_path, encoding="utf-8") as file:
            print("\nFile written to CSV:")
            print(file.read(), end="")

    # export_format and export_path also work in evaluate_models.
    with tempfile.TemporaryDirectory() as tmp_dir:
        md_path = os.path.join(tmp_dir, "pteval_results.md")
        evaluate_models(
            model,
            inputs=x,
            metrics=[metrics.num_par, metrics.size],
            devices=devices.cpu,
            export_format="markdown",
            export_path=md_path,
        )
        print("evaluate_models wrote:", os.path.basename(md_path))

    # -----------------------------------------------------------------------
    print("\n[EXAMPLE 3] Peak GPU memory (CUDA only)")
    if torch.cuda.is_available():
        resident = tools.get_gpu_mem_usage(model, x, device="cuda:0", fancy_print=False)
        peak = tools.get_gpu_mem_usage(
            model, x, device="cuda:0", peak=True, fancy_print=False
        )
        print("Resident bytes:", resident)
        print("Peak bytes:    ", peak)
    else:
        print("CUDA is not available; skipping.")

    # -----------------------------------------------------------------------
    print("\n[EXAMPLE 4] Detect available devices (CPU, CUDA, MPS, XPU)")
    env = get_environment_info()
    available = ["cpu"]
    if env["cuda_available"]:
        available.append(
            f"cuda ({env['cuda_device_count']} device(s): {env['gpu_name']})"
        )
    if env["mps_available"]:
        available.append("mps")
    print("Available devices:", available)
    print("CUDA available:", env["cuda_available"])
    print("CUDA device count:", env["cuda_device_count"])
    print("GPU name:", env["gpu_name"])
    print("MPS available:", env["mps_available"])
    if env["mps_available"]:
        print(
            "MPS is available. Use devices='mps' with "
            "metrics=['num_par', 'inf_gpu']."
        )
    else:
        print("MPS is not available on this machine.")

    # -----------------------------------------------------------------------
    print("\n[EXAMPLE 5] Time your own code with ExecutionTimer")
    with ExecutionTimer(name="forward", cuda_sync=True) as timer:
        with torch.no_grad():
            _ = model(x)
    print(f"Forward took {timer.elapsed_ms:.3f} ms")

    elapsed, _ = ExecutionTimer.measure_function(model, x, cuda_sync=True)
    print(f"measure_function returned {elapsed * 1000:.3f} ms")

    stats = ExecutionTimer.benchmark_function(
        model, x, runs=5, warmup=1, cuda_sync=True, print_result=False
    )
    print(f"benchmark_function avg: {stats['avg'] * 1000:.3f} ms")

    # -----------------------------------------------------------------------
    print("\n[EXAMPLE 6] Adaptive timing and fixed-schedule calibration")
    adaptive_meta = {}
    adaptive_result = tools.get_inference_time(
        model,
        x,
        device="cpu",
        adaptive=True,
        tol=0.05,
        min_warmup=2,
        max_warmup=10,
        warmup_window=2,
        min_runs=6,
        max_runs=20,
        check_every=2,
        bootstrap_resamples=100,
        adaptive_meta_out=adaptive_meta,
        fancy_print=False,
    )
    print("Adaptive latency (ms):", adaptive_result)
    print("Adaptive metadata:", adaptive_meta["model_1"])

    calibrated = tools.calibrate_inf_param(
        model,
        x,
        device="cpu",
        tol=0.05,
        min_warmup=2,
        max_warmup=10,
        warmup_window=2,
        min_runs=6,
        max_runs=20,
        check_every=2,
        bootstrap_resamples=100,
        fancy_print=False,
    )
    print(
        "Recommended fixed schedule: skip_first="
        f"{calibrated['model_1']['recommended_skip_first']} "
        f"frequency={calibrated['model_1']['recommended_frequency']}"
    )


if __name__ == "__main__":
    main()
