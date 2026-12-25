Quick start
===========

Run the end-to-end example
--------------------------

This walkthrough benchmarks one model in a few lines. The complete runnable
script is ``examples/quickstart.py``.

1. Install pteval:

.. code-block:: bash

   pip install pteval

2. Save this script as ``quickstart.py`` and run it with
   ``python quickstart.py``:

.. code-block:: python

   import torch
   import torch.nn as nn

   from pteval import evaluate_models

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

3. :func:`~pteval.integrated_evaluation.evaluate_models` prints a table:

.. code-block:: text

   ********************************************************************
   Model           |num_par         |Size(B, IEC)    |inf_cpu(ms)     |
   --------------------------------------------------------------------
   model_1         |618             |2472            |0.273±0.014     |
   ********************************************************************

   Timing values vary by machine.

4. The call also returns a dictionary keyed by metric name:

.. code-block:: python

   {
       'num_par': {'model_1': 618},
       'size': {'model_1': 2472},
       'inf_cpu': {'model_1': '0.273±0.014'},
   }

Each inner dictionary is keyed by model name. A latency value is a string
with the mean and standard deviation in milliseconds. The script prints the
three values at the end.

Select metrics and devices
--------------------------

Use :class:`~pteval.utils.device.metrics` and
:class:`~pteval.utils.device.devices` to limit the work:

.. code-block:: python

   from pteval import devices, metrics

   evaluate_models(
       model,
       inputs=x,
       metrics=[metrics.num_par, metrics.inf_cpu],
       devices=devices.cpu,
       frequency_inference=25,
   )

Use a tool directly
-------------------

Each metric is also a standalone function in :mod:`~pteval.tools`.

.. code-block:: python

   from pteval import tools

   tools.get_count_par(model)                    # {'model_1': 480}
   tools.get_count_par(model, trainable_only=False)
   tools.get_count_par_details(model)            # per-layer table
   tools.get_size(model, include_buffers=True)
   tools.get_macs(model, x)                      # needs calflops or thop
   tools.get_flops(model, x)                     # needs calflops
   tools.get_gpu_mem_usage(model, x, peak=True)  # needs CUDA
   tools.get_inference_time(model, x)            # (mean, std) in ms
   tools.get_inference_time(model, x, adaptive=True)  # adaptive warmup + CI stop
   tools.calibrate_inf_param(model, x)           # recommend fixed timing settings
   tools.get_throughput(model, x)                # samples/second
   tools.get_environment_info()                  # reproducibility metadata
   tools.compare_models(models, inputs)          # 95% CI and Welch t-test
   tools.get_max_batch_size(model, x)            # largest OOM-free batch
   tools.sweep_batch_sizes(model, x)             # Pareto curve points
   tools.compare_runtimes(model, x)              # eager vs compile, AMP, INT8, ONNX
   tools.build_runtime_variants(model, x)        # build runtime variants
   tools.get_output_drift(ref, candidates, x)    # compare outputs

.. list-table::
   :header-rows: 1
   :widths: 30 45 25

   * - Function
     - Metric
     - Needs
   * - ``get_count_par``
     - Learnable parameters
     - --
   * - ``get_count_par_details``
     - Parameters per layer
     - --
   * - ``get_size``
     - Storage size in bytes
     - --
   * - ``get_macs``
     - Multiply-accumulate operations
     - ``calflops`` or ``thop``
   * - ``get_flops``
     - Floating-point operations
     - ``calflops``
   * - ``get_gpu_mem_usage``
     - GPU memory during inference
     - CUDA
   * - ``get_inference_time``
     - Inference time in ms, with optional adaptive mode
     - --
   * - ``calibrate_inf_param``
     - Adaptive run that recommends fixed timing settings
     - --
   * - ``get_throughput``
     - Throughput in samples/second
     - --
   * - ``get_environment_info``
     - Software, hardware, and timing metadata
     - --
   * - ``compare_models``
     - 95% confidence intervals, Welch t-test, and Mann-Whitney U test
     - --
   * - ``get_max_batch_size``
     - Largest OOM-free batch size
     - --
   * - ``sweep_batch_sizes``
     - Latency and throughput per batch size
     - --
   * - ``compare_runtimes``
     - Latency, speedup, overhead, and output drift per runtime
     - ``onnx`` + ``onnxruntime`` for ONNX
   * - ``build_runtime_variants``
     - Eager, compile, AMP, FP16, BF16, INT8, and ONNX variants
     - ``onnx`` + ``onnxruntime`` for ONNX
   * - ``get_output_drift``
     - Output difference against a reference model
     - --

Models and inputs
-----------------

Models can be one ``nn.Module``, a list of models, or a dictionary of named
models. Inputs follow the same rule. A list of models uses the same input for
each model.

Multi-input models such as ``forward(self, x1, x2)`` can take a tuple or list
of tensors. Models with dictionary inputs, such as Hugging Face transformer
models, are wrapped automatically by ``model_wrapper``.

Next steps
----------

See the :doc:`guide` for timing, AMP, percentiles, throughput, export formats,
global settings, devices, and Hugging Face wrappers. See the :doc:`api` for
the full function reference.
