Contributing
============

Contributions to B-ASIC are welcome, whether in the form of bug reports,
feature requests, documentation improvements, or code.

The development of B-ASIC happens at
`https://github.com/b-asic-eda/b-asic <https://github.com/b-asic-eda/b-asic>`__.
If you find a bug or have a feature request, please open an
`issue <https://github.com/b-asic-eda/b-asic/issues>`__. If you want to
contribute code or documentation, please open a
`pull request <https://github.com/b-asic-eda/b-asic/pulls>`__.

Development install
-------------------

To set up B-ASIC for development, clone the repository and install it in
editable mode together with the additional dependencies::

   git clone https://github.com/b-asic-eda/b-asic.git
   cd b-asic
   pip install meson-python ninja setuptools_scm
   pip install --no-build-isolation --editable ".[test,test_optional,doc,dev,hdl]"

Pre-commit hooks
----------------

B-ASIC uses `pre-commit <https://pre-commit.com/>`_ to run linting and
formatting checks before each commit. After installing the development
dependencies, enable the hooks with::

   pre-commit install

Updating the scheduler GUI
--------------------------

After editing ``lib/b_asic/scheduler_gui/main_window.ui`` in Qt Designer,
regenerate the Python form with PySide6 or PyQt6 installed. Run this command
from the repository root:

.. code-block:: shell

   python lib/b_asic/scheduler_gui/compile.py --ui lib/b_asic/scheduler_gui/main_window.ui

The development helper rewrites the Qt imports to use QtPy. Review and commit
the generated ``ui_main_window.py`` alongside the form. The scheduler imports
this Python module at runtime, so users do not need to run the compiler.

Running the tests
-----------------

The test suite can be run using `pytest <https://docs.pytest.org/>`_::

   pytest

On Ubuntu, if pytest reports that ``libEGL.so.1`` is missing while loading
Qt, install the EGL runtime and rerun pytest::

   sudo apt-get install libegl1

VHDL simulator tests
~~~~~~~~~~~~~~~~~~~~

Tests that require a VHDL compiler or simulator are marked ``vhdl``. Run only
these tests with::

   pytest -m vhdl -rs

The shared VHDL simulation checks honor ``SIM=ghdl``, ``SIM=nvc`` or
``SIM=yavs``. Without ``SIM``, they use the first available simulator in that
order. Tests requiring an unavailable simulator are skipped.

To run with `YAVS <https://github.com/ru551n/yavs>`_, install YAVS 0.22.1 or
later on ``PATH`` and install its cocotb and VUnit integrations::

   pip install cocotbext-yavs vunit-yavs
   SIM=yavs pytest -m vhdl -rs
   VUNIT_SIMULATOR=yavs python lib/b_asic/code_printer/testbench/test.py

``vunit-yavs`` installs the VUnit prerelease needed for simulator packages.
The generated cocotb testbench smoke tests support GHDL, NVC and YAVS. They prefer
the supported simulator selected by ``SIM`` and fall back to whichever is
available; an unsupported ``SIM`` is reported as a skip.

Code-generation golden models
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The tests in ``test/codegen/golden`` compare generated VHDL against readable,
version-controlled files in ``test/codegen/golden/models``. The comparison tests
run as part of the normal test suite and need only the development/test
installation, not cocotb, VUnit, an HDL simulator, a vendor IP tool, or an
optional solver::

   pytest test/codegen/golden

The operator tests cover signed fixed-point formats, real and
complex arithmetic, several word lengths, and floating-point generation
(including AMD IP instantiations and VHDL-2008 complex types). They also cover
the implemented quantization modes, wrapping and saturation, shared arithmetic
controls, scaling, and pipeline placement. Unsupported quantization modes are
tested as explicit errors rather than approved as incomplete code.

The operator timing tests in ``test_pipelines.py`` include combinational and
multi-cycle pipelines, input-only/output-only/balanced register placement,
and the symmetric two-port adaptor's internal arithmetic stages at latencies
zero through five. Shared add/subtract units exercise per-control availability
cycles and registered control, including wraparound at the schedule boundary.
Floating-point MADS cases vary port latency offsets and output latency to cover
both fused and chained multiplier/add-subtract backends in FP16 and FP32.

The complete-example tests reuse the simple arithmetic, first-order IIR filter,
and radix-2 butterfly architecture fixtures. Each is generated with real and
complex data, centralized and distributed RAM control, and pipelined centralized
control with register storage and registered I/O. Every generated file is
compared, including the top level, processing elements, memories, complex types
package when needed, and VHDL language-server configuration. The compile order
is saved separately as ``compile_order.txt`` and compared too.

Analyzing the golden VHDL
^^^^^^^^^^^^^^^^^^^^^^^^^

``test_vhdl_analysis.py`` discovers every checked-in VHDL model and analyzes
each design independently with NVC, GHDL and YAVS when available on ``PATH``.
Every installed analyzer runs; an unavailable analyzer is reported as a skip. Run
just these checks with::

   pytest test/codegen/golden/test_vhdl_analysis.py -rs

Analysis uses VHDL-2008, follows ``compile_order.txt`` for complete examples,
and loads ``types.vhdl`` before standalone complex operators. Each case and
analyzer gets a fresh temporary work library, leaving the golden files
untouched. A compilation failure is a test failure, with the analyzer's stdout
and stderr included in the report. These checks do not elaborate or simulate
the design, so floating-point vendor IP implementations are not required.
New golden-model directories are discovered automatically.

Reviewing and approving changes
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A normal run never creates or updates golden files. A missing model, an added
or removed generated file, or any changed text causes a failure. The failure
shows unified diffs and the temporary directory containing the actual output.
Inspect those files to decide whether the change is intended.

Use ordinary pytest node IDs or ``-k`` expressions to select affected cases.
For example, check and then approve only the real fixed-point adder::

   pytest test/codegen/golden/test_operators.py -k addition-q1_7
   pytest test/codegen/golden/test_operators.py -k addition-q1_7 --update-golden
   git diff -- test/codegen/golden/models
   pytest test/codegen/golden

To regenerate all models intentionally::

   pytest test/codegen/golden --update-golden

The update option writes only the selected cases and removes obsolete files
within those cases. Review the diff before committing the models together with
the code change. New models are untracked files, so also check ``git status``
and inspect/add those files; they do not appear in an ordinary ``git diff`` yet.
Do not pass ``--update-golden`` in CI.

Only timestamp and package-version inputs to the VHDL preamble are fixed by a
test-scoped fixture. The rest of the generated text, including whitespace and
the final newline, is compared unchanged. CRLF and LF line endings are treated
equally so models work on Windows as well as Unix. Example resources are ordered
before generation to avoid differences caused by fixture sets; the emitted
statements are not sorted or filtered.

Adding cases
^^^^^^^^^^^^

* In ``test_operators.py``, extend ``FIXED_FORMATS`` or ``FLOAT_FORMATS`` for a
  numeric format, and ``FIXED_OPERATORS`` or ``FLOAT_OPERATORS`` for an operator
  factory and its supported format names. Names are used in both pytest IDs and
  golden-model paths. Use a fresh-operation factory, such as a class or
  ``functools.partial``, rather than sharing mutable operation instances.
* Extend ``VHDL_QUANTIZATION_MODES`` when a new cast implementation is added.
* In ``test_pipelines.py``, extend ``PIPELINE_OPERATORS`` and ``PIPELINE_LEVELS``
  for pipeline-depth cases, ``REGISTER_PLACEMENTS`` for input/output splits,
  ``CONTROL_CYCLES`` for per-control offsets, or ``MADS_TIMINGS`` for port
  latency offsets. The shared PE builder applies explicit port offsets after
  setting the base latency, so they are not reset during setup.
* In ``test_examples.py``, add an architecture fixture name to ``EXAMPLES``, a
  data format to ``FORMATS``, or storage/printer options to ``CONFIGURATIONS``.
  The parameterized test takes care of generating and comparing the whole
  design. Keep fixtures deterministic and avoid optional solvers.
* Run the new cases with ``--update-golden``, inspect the files, and commit them.

These are output regression tests, not a substitute for the existing HDL
compilation and numerical simulation tests in ``test/codegen``.

Building the documentation
--------------------------
The documentation can be built using `Sphinx <https://www.sphinx-doc.org/>`_::

   cd docs_sphinx
   make html
