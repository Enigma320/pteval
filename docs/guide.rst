User guide
==========

The examples below assume ``model`` and ``x`` are defined as in
:doc:`quickstart`.

Timing, AMP, and percentiles
----------------------------

:func:`~pteval.tools.timing.get_inference_time` runs the model many times, skips the
first and last runs, then removes outliers by z-score. It restores the model
training mode and device when it finishes.

.. code-block:: python

   from pteval import tools

   mean, std = tools.get_inference_time(
       model, x, device="cpu", frequency=25, skip_first=5, skip_last=2
   )["model_1"]

Set ``use_amp=True`` to run inference under ``torch.autocast``. On CUDA, MPS,
and XPU the default dtype is ``torch.float16``. On CPU the default is
``torch.bfloat16`` because CPU autocast does not support ``float16``.

.. code-block:: python

   result = evaluate_models(
       model,
       inputs=x,
       metrics=["num_par", "inf_cpu"],
       devices="cpu",
       frequency_inference=16,
       use_amp=True,
       amp_dtype=torch.bfloat16,
   )

Get latency percentiles with ``include_percentiles=True`` or call the tool
directly. Percentile output includes ``mean``, ``std``, ``p50``, ``p95``, and
``p99``.

.. code-block:: python

   latency = tools.get_inference_time(
       model, x, frequency=20, include_percentiles=True, fancy_print=False
   )
   print(latency["model_1"]["p95"])

Adaptive timing
---------------

Set ``adaptive=True`` to detect warmup stability and stop steady-state timing
when the bootstrap confidence interval is narrow enough. This replaces the
fixed ``frequency``, ``skip_first``, and ``skip_last`` schedule. Warmup can end
early only after at least ``min_warmup + 2 * warmup_window`` runs, unless
``max_warmup`` is reached first.

.. code-block:: python

   meta = {}
   latency = tools.get_inference_time(
       model,
       x,
       device="cpu",
       adaptive=True,
       tol=0.01,
       confidence=0.95,
       include_percentiles=True,
       adaptive_meta_out=meta,
       fancy_print=False,
   )
   print(meta["model_1"]["total_runs"], meta["model_1"]["converged"])

   calibrated = tools.calibrate_inf_param(
       model, x, device="cpu", tol=0.01, fancy_print=False
   )
   print(
       calibrated["model_1"]["recommended_skip_first"],
       calibrated["model_1"]["recommended_frequency"],
   )

``evaluate_models`` accepts ``adaptive_inference=True``, ``adaptive_tol``,
``adaptive_min_runs``, ``adaptive_max_runs``, and ``adaptive_meta_out``.
``compare_runtimes`` accepts ``adaptive=True``, ``tol``, ``min_runs``, and
``max_runs``.

Throughput
----------

Throughput is ``batch_size * 1000 / mean_latency_ms``. The batch size comes
from the input batch dimension unless you pass ``batch_size``.

.. code-block:: python

   throughput = tools.get_throughput(
       model,
       torch.randn(8, 3, 32, 32),
       device="cpu",
       fancy_print=False,
   )
   print(throughput)

   result = evaluate_models(
       model,
       inputs=torch.randn(8, 3, 32, 32),
       metrics=["num_par", "inf_cpu", "throughput_cpu"],
       devices="cpu",
       include_throughput=True,
       include_percentiles=True,
   )

Export tables
-------------

Set ``export_format`` to ``csv``, ``markdown``, ``latex``, or ``json``. With
``export_path`` the table is written to a file. Without it, the table is
printed. You can also call
:func:`~pteval.utils.formatting.export_table` on a result dictionary.

.. code-block:: python

   from pteval.utils import export_table

   result = evaluate_models(
       model,
       inputs=x,
       metrics=["num_par", "size"],
       devices="cpu",
       export_format="latex",
       export_path="pteval_results.tex",
   )

   print(export_table(result, export_format="markdown"))
   print(export_table(result, export_format="json"))
   print(export_table(result, export_format="csv"))

Global settings
---------------

:class:`~pteval.tools.config.tools_cfg` sets the default values of the tool
functions. Use
``override`` for a temporary change and ``reset`` to restore all defaults.

.. code-block:: python

   from pteval import tools_cfg

   tools_cfg.fancy_print = False    # do not print tables
   tools_cfg.precision = 4          # decimal places
   tools_cfg.auto_unit = True       # use K, M, B units
   tools_cfg.ignore_oom = True      # report CUDA OOM instead of raising
   tools_cfg.auto_unpacking = True  # wrap models that take **inputs

   with tools_cfg.override(precision=6, fancy_print=False):
       ...  # settings apply only inside this block

   tools_cfg.reset()

Devices
-------

Use ``devices.cpu``, ``devices.cuda``, ``devices.mps``, or ``devices.xpu`` as
hints. :func:`~pteval.integrated_evaluation.evaluate_models` accepts a device
name or a list of names.

.. code-block:: python

   from pteval import devices

   print(devices._all_available_devices)
   print(devices._default_devices)

   evaluate_models(model, x, devices=devices.cpu)

:class:`~pteval.tools.timing.ExecutionTimer` is a small helper for your own
code. Pass
``device`` to synchronize MPS, XPU, or a specific CUDA device before and
after timing.

.. code-block:: python

   from pteval import ExecutionTimer

   with ExecutionTimer(name="forward", cuda_sync=True) as t:
       y = model(x)
   print(t.elapsed_ms)

   with ExecutionTimer(name="mps_forward", device="mps") as t:
       y = model(x)

Hugging Face models
-------------------

If a model takes a dictionary input, pteval wraps it with
:class:`~pteval.utils.handlers.model_wrapper` so the tools can call it. This is
on by default through ``tools_cfg.auto_unpacking``.

.. code-block:: python

   from pteval import model_wrapper

   wrapped = model_wrapper(model, unpack_inputs=True, call_generate_attr=False)

   # Extra generation options and a tokenizer:
   wrapped = model_wrapper(
       model,
       tokenizer=tokenizer,
       tokenizer_args={"max_length": 16},
       model_args={"max_new_tokens": 20},
       call_generate_attr=True,
   )

See ``examples/4_transformers_and_wrappers.py`` for a runnable walkthrough.

Examples
--------

- ``examples/quickstart.py``: end-to-end quickstart with one model.
- ``examples/1_basic_usage.py``: basic ``evaluate_models`` usage.
- ``examples/2_work_with_tools.py``: individual tool functions.
- ``examples/3_advanced_features.py``: AMP, export, peak memory, timers, and
  adaptive timing.
- ``examples/4_transformers_and_wrappers.py``: tokenizers, wrappers, and
  Hugging Face-style inputs.
- ``examples/5_throughput_percentiles_and_export.py``: throughput,
  percentiles, AMP comparison, and LaTeX/Markdown/JSON export.
- ``examples/6_runtimes_statistics_and_scaling.py``: runtime variants,
  statistical comparison, output drift, and batch-size scaling.
- ``examples/evaluate_famous_vision_models.py``: evaluate torchvision models.
