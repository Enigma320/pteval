import torch
from torchvision import models as tvModels
from pteval import tools, metrics, devices


"""
The tools module contains the basic metrics used by evaluate_models, plus
get_count_par_details for per-layer parameter details.
This example needs torchvision.
"""


inp = torch.randn(1, 3, 224, 224)

models = {
    "alexnet": tvModels.alexnet(),
    "resnet18": tvModels.resnet18(),
}

tools.get_count_par_details(models, auto_unit=True, max_depth=5, fancy_print=False)

print(tools.get_size(models, fancy_print=False))
print(tools.get_count_par(models, fancy_print=False))


result = tools.get_inference_time(models, inputs=inp, device="cpu", fancy_print=False,
                                  frequency=5, skip_first=1, skip_last=0)
print(result)
#{'alexnet': (avg inf_time(ms), std inf_time(ms)), ...}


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


"""
You can also change the global tool settings in tools_cfg.
See the tools.tools_cfg docstring:
    print(tools.tools_cfg.__doc__)
"""

tools.tools_cfg.precision = 7

list_of_inf_times = tools.get_inference_time(models, inputs=inp, device="cpu",
                                  frequency=5, skip_first=1, skip_last=0, return_raw_nums=False, z_scores_t=999) #big z_scores_t prevents outlier removal
print(list_of_inf_times)

tools.tools_cfg.precision = 3


print("\nPeak GPU memory (CUDA only):")
if torch.cuda.is_available():
    peak_mem = tools.get_gpu_mem_usage(
        models, inputs=inp, device=devices.cuda, peak=True, fancy_print=False
    )
    print(peak_mem)
else:
    print("CUDA is not available; skipping.")


"""
Read the docstrings for more information.

Here is the list of tools in pteval.tools:

    "get_count_par",
    "get_count_par_details",
    "get_inference_time",
    "get_gpu_mem_usage",
    "get_size",
    "get_macs",
    "get_flops",

"""
