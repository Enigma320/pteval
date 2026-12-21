Quick start
===========

Evaluate a model
----------------

Use :func:`~pteval.integrated_evaluation.evaluate_models` to measure metrics
for one or many models.
It prints a table and returns a dictionary keyed by metric name.

.. code-block:: python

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

The result has one inner dictionary per metric:

.. code-block:: python

   {
       'num_par': {'model_1': 480},
       'inf_cpu': {'model_1': '0.123±0.004'},
       ...
   }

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
   tools.get_throughput(model, x)                # samples/second
   tools.get_environment_info()                  # reproducibility metadata
   tools.compare_models(models, inputs)          # 95% CI and Welch t-test
   tools.get_max_batch_size(model, x)            # largest OOM-free batch
   tools.sweep_batch_sizes(model, x)             # Pareto curve points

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
     - Inference time in ms
     - --
   * - ``get_throughput``
     - Throughput in samples/second
     - --
   * - ``get_environment_info``
     - Software, hardware, and timing metadata
     - --
   * - ``compare_models``
     - 95% confidence intervals and Welch t-test
     - --
   * - ``get_max_batch_size``
     - Largest OOM-free batch size
     - --
   * - ``sweep_batch_sizes``
     - Latency and throughput per batch size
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
