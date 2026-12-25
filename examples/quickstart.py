"""End-to-end quickstart: benchmark one model on CPU and read the results.

Run it from the repository root:

    python examples/quickstart.py

It needs only PyTorch and takes a few seconds.
"""
import torch
import torch.nn as nn

from pteval import evaluate_models


def main() -> None:
    # 1. Define a small model and a dummy input.
    model = nn.Sequential(
        nn.Conv2d(3, 16, 3),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(16, 10),
    )
    x = torch.randn(8, 3, 32, 32)

    # 2. Benchmark it with one call. This prints a table.
    results = evaluate_models(
        model,
        inputs=x,
        metrics=["num_par", "size", "inf_cpu"],
        devices="cpu",
        frequency_inference=15,
        skip_first_inference=3,
        skip_last_inference=2,
        smart_units_format=False,
    )

    # 3. Read the values from the returned dictionary.
    print("Parameters:", results["num_par"]["model_1"])
    print("Latency (ms):", results["inf_cpu"]["model_1"])
    print("Size (bytes):", results["size"]["model_1"])


if __name__ == "__main__":
    main()
