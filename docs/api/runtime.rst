Runtime
=======

.. currentmodule:: mlx_sparse.runtime

``mlx_sparse.runtime`` exposes enum-backed CPU runtime controls for code that
needs reproducible performance settings without spelling raw configuration
strings. It is the preferred public interface for thread counts and
operation-family parallel gates.

.. code-block:: python

   import mlx_sparse as ms

   print(ms.config.CPU_THREADS)   # "auto" on a fresh import without overrides
   print(ms.runtime.N_THREADS)    # resolved CPU worker budget

   ms.runtime.SPGEMM_PARALLEL = True
   ms.runtime.SPGEMM_THREADS = "inherit"
   ms.runtime.SOLVER_PARALLEL = False
   ms.runtime.SOLVER_THREADS = 2

   with ms.runtime.context(n_threads=1):
       C = A @ B

   report_metadata = ms.runtime.info()

Direct controls
---------------

The common runtime controls are module attributes. Reading a thread control
returns its resolved worker budget. Assignment validates the setting and
updates the underlying package configuration and synchronized
``MLX_SPARSE_*`` environment variable.

For native CPU sparse-dense products, the default ``N_THREADS = "auto"``
uses the resolved count as a ceiling. A call can use fewer workers based on
the number of stored entries, output rows, dense RHS columns, batch size and
the available independent output ranges. Reading ``N_THREADS`` gives the
ceiling. Use ``with ms.runtime.context(n_threads=1):`` and evaluate the result
inside the context to measure serial execution. A positive integer requests
a fixed worker budget. Memory-bound scatter paths can cap the number of
partitions, and small or unsuitable coordinate layouts can run serially.

Native CPU same-format CSR, COO and CSC sparse-sparse products use
``SPGEMM_THREADS``. An integer fixes the requested worker count. When the
right operand is a stored sparse column vector and the budget is automatic,
CSR and COO choose a count from the estimated contributing entries per output
row. CSC has one output column to assemble and uses one worker. General
matrix products partition the independent output rows or columns using the
configured count. Use ``SPGEMM_THREADS = 1`` or ``SPGEMM_PARALLEL = False``
to force serial assembly.

.. list-table::
   :header-rows: 1

   * - Attribute
     - Read value
     - Accepted writes
   * - ``N_THREADS``
     - Resolved package-wide CPU worker budget.
     - ``"auto"`` (default) or a positive integer.
   * - ``SPGEMM_PARALLEL``
     - Whether CPU SpGEMM parallelism is enabled.
     - Boolean-like value.
   * - ``SPGEMM_THREADS``
     - Effective CPU worker count for sparse-sparse products.
     - Positive integer, ``"auto"``, or ``"inherit"``.
   * - ``SOLVER_PARALLEL``
     - Whether CPU solver parallelism is enabled.
     - Boolean-like value.
   * - ``SOLVER_THREADS``
     - Effective CPU worker count for solver routines.
     - Positive integer, ``"auto"``, or ``"inherit"``.

Enum keys
---------

The enum remains available for structured helper calls such as
``context(RuntimeOption.N_THREADS, 1)`` and for code that wants stable option
identifiers without relying on strings.

.. autoclass:: RuntimeOption
   :members:

Scoped overrides
----------------

Use the context manager when a benchmark or experiment needs temporary runtime
settings without permanently changing the process configuration.

.. autofunction:: context

.. autofunction:: patch

Thread resolution
-----------------

.. autofunction:: resolve_n_threads

.. autofunction:: resolve_spgemm_threads

.. autofunction:: resolve_solver_threads

Diagnostics
-----------

.. autofunction:: info
