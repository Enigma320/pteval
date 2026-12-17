Installation
============

Requirements
------------

- Python >= 3.8
- PyTorch >= 1.6
- Optional: ``calflops`` for FLOPs and MACs, or ``thop`` for MACs only

Install from PyPI
-----------------

.. code-block:: bash

   pip install pteval

Install optional complexity backends
------------------------------------

.. code-block:: bash

   # calflops: FLOPs and MACs
   pip install pteval[flops]

   # thop: MACs only
   pip install pteval[macs]

   # both backends
   pip install pteval[all]

Install a development or documentation environment
--------------------------------------------------

.. code-block:: bash

   pip install -e ".[dev,docs]"

Use this command to run the test suite, build the documentation, or check the
package metadata.

Verify the installation
-----------------------

.. code-block:: python

   import pteval

   print(pteval.__version__)
   print(pteval.devices._all_available_devices)
