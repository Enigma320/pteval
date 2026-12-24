"""Work with individual tool functions.

The tools module contains the basic metrics used by evaluate_models, plus
get_count_par_details for per-layer parameter details. This example also shows
AMP timing, raw runs, adaptive timing, and calibration. It needs torchvision.
"""
import torch

from pteval import devices, tools

try:
    from torchvision import models as tvModels
except ImportError as exc:
    raise ImportError(
        "This example needs torchvision. Install it with: "
        "pip install torchvision"
    ) from exc


def main():
    inp = torch.randn(1, 3, 224, 224)

    models = {
        "alexnet": tvModels.alexnet(),
        "resnet18": tvModels.resnet18(),
    }

    par_details = tools.get_count_par_details(
        models, auto_unit=True, max_depth=5, fancy_print=False
    )
    print("\nParameter details excerpt:")
    for name, details in par_details.items():
        print(f"  {name}:")
        for layer, count in list(details.items())[:5]:
            print(f"    {layer}: {count}")

    print(tools.get_size(models, fancy_print=False))
    print(tools.get_count_par(models, fancy_print=False))

    result = tools.get_inference_time(
        models,
        inputs=inp,
        device="cpu",
        fancy_print=False,
        frequency=5,
        skip_first=1,
        skip_last=0,
    )
    print(result)
    # {'alexnet': (avg inf_time(ms), std inf_time(ms)), ...}

    print("\nInference time with AMP on CPU (bfloat16):")
    amp_result = tools.get_inference_time(
        models,
        inputs=inp,
        device="cpu",
        fancy_print=False,
        frequency=5,
        skip_first=1,
        skip_last=0,
        use_amp=True,
        amp_dtype=torch.bfloat16,
    )
    print(amp_result)

    print("\nRaw inference times:")
    raw_times = tools.get_inference_time(
        models,
        inputs=inp,
        device="cpu",
        fancy_print=False,
        frequency=5,
        skip_first=1,
        skip_last=0,
        return_raw_nums=True,
    )
    print(raw_times)

    # You can also change the global tool settings in tools_cfg.
    # See the tools.tools_cfg docstring:
    #     print(tools.tools_cfg.__doc__)
    with tools.tools_cfg.override(precision=7):
        mean_std_times = tools.get_inference_time(
            models,
            inputs=inp,
            device="cpu",
            frequency=5,
            skip_first=1,
            skip_last=0,
            return_raw_nums=False,
            z_scores_t=999,  # large threshold keeps all post-warmup runs
        )
        print(mean_std_times)

    print("\nPeak GPU memory (CUDA only):")
    if torch.cuda.is_available():
        peak_mem = tools.get_gpu_mem_usage(
            models, inputs=inp, device=devices.cuda, peak=True, fancy_print=False
        )
        print(peak_mem)
    else:
        print("CUDA is not available; skipping.")

    print("\nAdaptive inference timing and fixed-schedule calibration:")
    adaptive_meta = {}
    adaptive_result = tools.get_inference_time(
        models,
        inputs=inp,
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
        bootstrap_seed=42,
        adaptive_meta_out=adaptive_meta,
        fancy_print=False,
    )
    print(adaptive_result)
    print("Adaptive metadata:", adaptive_meta)

    calibrated = tools.calibrate_inf_param(
        models,
        inp,
        device="cpu",
        tol=0.05,
        min_warmup=2,
        max_warmup=10,
        warmup_window=2,
        min_runs=6,
        max_runs=20,
        check_every=2,
        bootstrap_resamples=100,
        bootstrap_seed=42,
        fancy_print=False,
    )
    print(
        "Recommended fixed settings (skip_first, frequency):",
        {
            name: (
                info["recommended_skip_first"],
                info["recommended_frequency"],
            )
            for name, info in calibrated.items()
        },
    )

    # Read the docstrings for more information and the full list of tools in
    # pteval.tools.__all__.


if __name__ == "__main__":
    main()
