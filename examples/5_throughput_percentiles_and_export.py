"""
Compare throughput, latency percentiles, and AMP, then export reports.

Run this file on any machine. CUDA and MPS AMP dtypes are selected automatically.
"""
import os
import tempfile

import torch
import torch.nn as nn

from pteval import evaluate_models, metrics, tools


def main() -> None:
    model = nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(16, 32, 3, padding=1),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(32 * 32 * 32, 10),
    )
    x = torch.randn(8, 3, 32, 32)

    # -----------------------------------------------------------------------
    print("\n[EXAMPLE 1] Throughput with get_throughput")
    throughput = tools.get_throughput(
        model,
        x,
        device="cpu",
        fancy_print=False,
        frequency=10,
        skip_first=2,
        skip_last=1,
    )
    print("Throughput (samples/second):", throughput)
    print("Using batch_size=4:", tools.get_throughput(
        model, x, device="cpu", batch_size=4, fancy_print=False,
        frequency=8, skip_first=2, skip_last=1,
    ))

    # -----------------------------------------------------------------------
    print("\n[EXAMPLE 2] Latency percentiles (p50, p95, p99)")
    percentiles = tools.get_inference_time(
        model,
        x,
        device="cpu",
        frequency=12,
        skip_first=2,
        skip_last=1,
        include_percentiles=True,
        fancy_print=False,
    )
    print("Percentile result:", percentiles["model_1"])

    base_result = evaluate_models(
        model,
        inputs=x,
        metrics=[metrics.num_par, metrics.inf_cpu, metrics.throughput_cpu],
        devices="cpu",
        frequency_inference=12,
        skip_first_inference=2,
        skip_last_inference=1,
        include_throughput=True,
        include_percentiles=True,
    )
    print("evaluate_models result:", base_result)

    # -----------------------------------------------------------------------
    print("\n[EXAMPLE 3] FP32 vs AMP timing")
    amp_dtype = torch.bfloat16
    fp32_result = evaluate_models(
        model,
        inputs=x,
        metrics=[metrics.inf_cpu],
        devices="cpu",
        frequency_inference=12,
        skip_first_inference=2,
        skip_last_inference=1,
        include_percentiles=True,
    )
    amp_result = evaluate_models(
        model,
        inputs=x,
        metrics=[metrics.inf_cpu],
        devices="cpu",
        frequency_inference=12,
        skip_first_inference=2,
        skip_last_inference=1,
        include_percentiles=True,
        use_amp=True,
        amp_dtype=torch.bfloat16,
    )
    print("FP32 latency:", fp32_result)
    print(f"AMP ({amp_dtype}) latency:", amp_result)

    # -----------------------------------------------------------------------
    print("\n[EXAMPLE 4] Export LaTeX, Markdown, and JSON reports")
    evaluate_models(
        model,
        inputs=x,
        metrics=[metrics.num_par, metrics.size, metrics.inf_cpu],
        devices="cpu",
        frequency_inference=10,
        skip_first_inference=2,
        skip_last_inference=1,
        export_format="markdown",
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
        latex_path = os.path.join(tmp_dir, "pteval_report.tex")
        markdown_path = os.path.join(tmp_dir, "pteval_report.md")
        json_path = os.path.join(tmp_dir, "pteval_report.json")

        evaluate_models(
            model,
            inputs=x,
            metrics=[metrics.num_par, metrics.size, metrics.inf_cpu],
            devices="cpu",
            frequency_inference=10,
            skip_first_inference=2,
            skip_last_inference=1,
            export_format="latex",
            export_path=latex_path,
            booktabs=True,
        )
        evaluate_models(
            model,
            inputs=x,
            metrics=[metrics.num_par, metrics.size, metrics.inf_cpu],
            devices="cpu",
            frequency_inference=10,
            skip_first_inference=2,
            skip_last_inference=1,
            export_format="markdown",
            export_path=markdown_path,
        )
        evaluate_models(
            model,
            inputs=x,
            metrics=[metrics.num_par, metrics.size, metrics.inf_cpu],
            devices="cpu",
            frequency_inference=10,
            skip_first_inference=2,
            skip_last_inference=1,
            export_format="json",
            export_path=json_path,
        )

        for path in (latex_path, markdown_path, json_path):
            print(f"\n--- {os.path.basename(path)} ---")
            with open(path, encoding="utf-8") as file:
                print(file.read(), end="")


if __name__ == "__main__":
    main()
