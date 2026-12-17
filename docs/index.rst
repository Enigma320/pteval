pteval documentation
====================

**pteval** is a unified benchmarking and evaluation toolkit for PyTorch models.
It measures parameters, FLOPs, MACs, storage size, resident and peak GPU
memory, inference latency, and throughput across CPUs, CUDA, MPS, and XPU.

.. code-block:: python

   import torch
   import torch.nn as nn
   from pteval import evaluate_models

   model = nn.Sequential(nn.Conv2d(3, 16, 3), nn.BatchNorm2d(16), nn.ReLU())
   inputs = torch.randn(1, 3, 32, 32)

   results = evaluate_models(model, inputs=inputs)

Features
--------

- **One-call evaluation** with
  :func:`~pteval.integrated_evaluation.evaluate_models`: compare one or many
  models in a single auto-scaled table.
- **Fair latency measurement**: interleaved runs, warm-up and tail skipping,
  z-score outlier removal, device synchronization, AMP, and percentiles.
- **Throughput**: samples per second with automatic batch-size inference.
- **Complexity metrics**: parameters, per-layer parameter breakdown, storage
  size, FLOPs, and MACs.
- **GPU memory**: resident or peak CUDA memory with optional OOM recovery.
- **Non-destructive profiling**: restores each model's training mode and
  device after evaluation.
- **Hugging Face and multi-input support**: works with dictionary inputs,
  tokenizers, ``.generate()``, and tuple or list inputs.
- **Report exports**: LaTeX, Markdown, CSV, and JSON tables with units.
- **Wide compatibility**: Python >= 3.8, PyTorch >= 1.6, and ``torch`` as the
  only core dependency.

.. toctree::
   :maxdepth: 2
   :caption: Getting started

   install
   quickstart
   guide

.. toctree::
   :maxdepth: 2
   :caption: API reference

   api

Project links
-------------

- Source code: https://github.com/Enigma320/pteval
- Package: https://pypi.org/project/pteval/
- Issues: https://github.com/Enigma320/pteval/issues

Indices and tables
------------------

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
