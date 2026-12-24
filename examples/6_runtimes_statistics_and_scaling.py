"""Runtime variants, statistical comparisons, and batch scaling on CPU.

This example runs with PyTorch alone. Optional runtimes (``torch.compile`` and
ONNX Runtime) are added only when their packages are available.
"""
import copy
import importlib.util
import json
import os
import tempfile

import torch
import torch.nn as nn

from pteval import (
    build_runtime_variants,
    compare_models,
    compare_runtimes,
    get_environment_info,
    get_flops,
    get_max_batch_size,
    get_output_drift,
    sweep_batch_sizes,
)


class TinyNet(nn.Module):
    """Small fully connected classifier used to keep timings short."""

    def __init__(self, hidden: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(16, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 4),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _optional_runtimes():
    runtimes = ["eager", "torchscript", "int8"]
    if callable(getattr(torch, "compile", None)):
        runtimes.append("compile")
    has_onnx = importlib.util.find_spec("onnx") is not None
    has_ort = importlib.util.find_spec("onnxruntime") is not None
    if has_onnx and has_ort:
        runtimes.append("onnx")
    return runtimes


def _close_variants(variants):
    for variant in variants.values():
        close = getattr(variant, "close", None)
        if callable(close):
            close()


def main() -> None:
    torch.manual_seed(0)
    model = TinyNet()
    x = torch.randn(4, 16)

    print("[1] get_environment_info")
    info = get_environment_info(
        device="cpu", frequency=8, skip_first=2, skip_last=1
    )
    subset = {
        key: info.get(key)
        for key in (
            "pteval_version",
            "python_version",
            "torch_version",
            "cpu_count",
            "cpu_model",
            "onnxruntime_version",
            "torch_num_threads",
        )
    }
    print(json.dumps(subset, indent=2))

    runtimes = _optional_runtimes()
    try:
        variants = build_runtime_variants(
            model,
            x,
            runtimes=runtimes,
            device="cpu",
            compile_backend="eager",
        )
    except Exception as exc:
        print(
            "Optional runtime build failed; falling back to eager, "
            f"torchscript, int8: {type(exc).__name__}: {exc}"
        )
        runtimes = ["eager", "torchscript", "int8"]
        variants = build_runtime_variants(
            model,
            x,
            runtimes=runtimes,
            device="cpu",
            compile_backend="eager",
        )
    print("\n[2] build_runtime_variants")
    print({name: type(variant).__name__ for name, variant in variants.items()})
    _close_variants(variants)

    print("\n[3] compare_runtimes with compute_significance=True")
    try:
        runtime_result = compare_runtimes(
            model,
            x,
            runtimes=runtimes,
            device="cpu",
            frequency=8,
            skip_first=2,
            skip_last=1,
            compute_significance=True,
            include_percentiles=True,
            include_throughput=True,
            compile_backend="eager",
            fancy_print=False,
        )
    except Exception as exc:
        print(
            "Optional runtime comparison failed; retrying with eager and "
            f"torchscript: {type(exc).__name__}: {exc}"
        )
        runtimes = ["eager", "torchscript"]
        runtime_result = compare_runtimes(
            model,
            x,
            runtimes=runtimes,
            device="cpu",
            frequency=8,
            skip_first=2,
            skip_last=1,
            compute_significance=True,
            include_percentiles=True,
            include_throughput=True,
            fancy_print=False,
        )
    latency_map = runtime_result.get("inf_cpu", {})
    for name in runtimes:
        latency = latency_map.get(name)
        if not isinstance(latency, (int, float)) or isinstance(latency, bool):
            print(f"  {name}: unavailable ({latency})")
            continue
        print(
            f"  {name:10s} latency={latency:.4f} ms "
            f"speedup={runtime_result['speedup'].get(name)} "
            f"p_adj={runtime_result['p_value_adj'].get(name)} "
            f"significant_adj={runtime_result['significant_adj'].get(name)} "
            "p_mw_adj="
            f"{runtime_result['p_value_mann_whitney_adj'].get(name)} "
            "significant_mw_adj="
            f"{runtime_result['significant_mann_whitney_adj'].get(name)}"
        )

    print("\n[4] get_output_drift")
    reference = TinyNet()
    perturbed = copy.deepcopy(reference)
    with torch.no_grad():
        perturbed.net[2].bias.add_(0.01)
    drift = get_output_drift(
        reference,
        {"copy": copy.deepcopy(reference), "perturbed": perturbed},
        x,
        device="cpu",
    )
    for name, values in drift.items():
        print(f"  {name}: {values}")

    print("\n[5] compare_models")
    model_comparison = compare_models(
        {"tiny": TinyNet(hidden=16), "wide": TinyNet(hidden=64)},
        {"tiny": x, "wide": x},
        device="cpu",
        frequency=10,
        skip_first=2,
        skip_last=1,
        fancy_print=False,
    )
    for name, stats in model_comparison["models"].items():
        print(
            f"  {name}: mean_ms={stats.get('mean_ms')} "
            f"ci95=({stats.get('ci95_low_ms')}, {stats.get('ci95_high_ms')}) "
            f"status={stats.get('status')}"
        )
    for pair_name, pair in model_comparison["pairs"].items():
        print(
            f"  {pair_name}: faster={pair.get('faster')} "
            f"speedup_pct={pair.get('speedup_pct')} "
            f"p_adj={pair.get('p_value_adj')} "
            f"significant_adj={pair.get('significant_adj')} "
            f"p_mw_adj={pair.get('p_value_mann_whitney_adj')} "
            "significant_mw_adj="
            f"{pair.get('significant_mann_whitney_adj')}"
        )

    print("\n[6] get_max_batch_size")
    max_batch = get_max_batch_size(
        model,
        x,
        device="cpu",
        min_batch_size=1,
        max_batch_size=8,
        fancy_print=False,
    )
    print(f"  {max_batch}")

    print("\n[7] sweep_batch_sizes")
    sweep = sweep_batch_sizes(
        model,
        x,
        batch_sizes=[1, 2, 4],
        device="cpu",
        frequency=8,
        skip_first=2,
        skip_last=1,
        fancy_print=False,
    )
    for point in sweep["model_1"]:
        print(
            f"  batch={point.get('batch_size')} status={point.get('status')} "
            f"latency_ms={point.get('latency_ms')} "
            f"throughput={point.get('throughput_samples_per_s')} "
            f"tail_ratio={point.get('tail_ratio')}"
        )

    print("\n[8] get_flops with the native PyTorch backend")
    # backend="torch" needs PyTorch >= 2.1.
    if importlib.util.find_spec("torch.utils.flop_counter") is not None:
        try:
            flops = get_flops(model, x, backend="torch", fancy_print=False)
        except Exception as exc:
            print(f"  Native FLOPs unavailable: {type(exc).__name__}: {exc}")
        else:
            print(f"  {flops}")
    else:
        print("  Skipped: native FLOPs need PyTorch >= 2.1.")

    print("\n[9] Adaptive compare_runtimes with booktabs LaTeX export")
    with tempfile.TemporaryDirectory() as tmp_dir:
        latex_path = os.path.join(tmp_dir, "runtime_comparison.tex")
        adaptive_result = compare_runtimes(
            model,
            x,
            runtimes=("eager", "torchscript"),
            device="cpu",
            adaptive=True,
            tol=0.05,
            min_warmup=2,
            max_warmup=10,
            warmup_window=2,
            min_runs=6,
            max_runs=20,
            bootstrap_seed=42,
            compute_significance=True,
            export_format="latex",
            export_path=latex_path,
            booktabs=True,
            fancy_print=False,
        )
        print("  adaptive:", adaptive_result.get("adaptive"))
        print("  p_value_adj:", adaptive_result.get("p_value_adj"))
        with open(latex_path, encoding="utf-8") as file:
            excerpt = "".join(file.readlines()[:12])
        print("  LaTeX excerpt:\n" + excerpt, end="")


if __name__ == "__main__":
    main()
