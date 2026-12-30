![tests](https://github.com/b-asic-eda/b-asic/actions/workflows/tests.yml/badge.svg) [![codecov](https://codecov.io/gh/b-asic-eda/b-asic/graph/badge.svg?token=4OETEUSUCM)](https://codecov.io/gh/b-asic-eda/b-asic) ![GitHub License](https://img.shields.io/github/license/b-asic-eda/b-asic) [![GitHub Actions Workflow Status](https://img.shields.io/github/actions/workflow/status/b-asic-eda/b-asic/documentation.yml?label=documentation)](https://b-asic.org/)

<img src="logos/logo.png" alt="B-ASIC" width="278" height="100">

B-ASIC is a Python framework for efficient hardware implementation of static
algorithms. It gives designers fine-grained control over each step from
algorithm to RTL.

Build a signal flow graph (SFG) in Python or import a C, C++, or Rust function
via LLVM. Simulate and optimize the graph, schedule operations, assign hardware
resources, and generate VHDL.

## Documentation

[Documentation](https://b-asic.org/) · [Tutorial](https://b-asic.org/tutorial/index.html) · [Examples](https://b-asic.org/examples/index.html)

## Installation

Use Python 3.12–3.14 and a C++17 compiler to install from source. For Python 3.15,
see the [CI job](.github/workflows/tests-python315.yml) for instructions on
building OR-Tools 9.15 from source.

```bash
python -m pip install git+https://github.com/b-asic-eda/b-asic.git
```

Pip installs NumPy, SciPy, Matplotlib, NetworkX, APyTypes, PuLP with HiGHS,
and the constraint-programming tools for scheduling and resource assignment
(CPMpy, OR-Tools, and compatible HiGHS bindings) as core dependencies.
Pip also installs the Python build requirements automatically. The native
simulation extension requires a C++17 compiler such as GCC, Clang, or MSVC.

Choose optional extras for the features you use. They can be combined in one
installation; for example, this enables the PySide6 GUIs, LLVM import, and symbolic analysis:

```bash
python -m pip install "b-asic[pyside6,llvm,symbolic] @ git+https://github.com/b-asic-eda/b-asic.git"
```

| Extra           | Features and Python dependencies                                                                                           |
| --------------- | -------------------------------------------------------------------------------------------------------------------------- |
| `pyqt6`         | GUI support using PyQt6.                                                                                                   |
| `pyside6`       | GUI support using PySide6. Choose either this or `pyqt6`.                                                                  |
| `llvm`          | LLVM IR import and C, C++, and Rust frontends using llvmlite.                                                              |
| `symbolic`      | Symbolic SFG equations, state-space models, and transfer matrices using SymPy.                                             |
| `hdl`           | HDL testbench and simulation tools: cocotb and VUnit.                                                                      |
| `test`          | pytest, coverage, Qt testing, timeout, virtual-display, and parallel-test plugins. Add a Qt binding to run the full suite. |
| `test_optional` | Additional HDL test dependencies; currently the same packages as `hdl`.                                                    |
| `doc`           | Sphinx, the documentation theme, Sphinx-Gallery, and other documentation extensions.                                       |
| `dev`           | Meson-Python, Ninja, and pre-commit for development builds and checks.                                                     |

Some features also require system tools that pip does not install:

| System tool                                                                                                                                   | When it is needed                                                                                                                                                                                                       |
| --------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [Graphviz](https://graphviz.org/download/) (`dot`)                                                                                            | Rendering SFGs and other graphs, including the FIR filter below. The Python `graphviz` package alone does not provide it.                                                                                               |
| [Clang](https://releases.llvm.org/) (`clang`)                                                                                                 | Compiling C/C++ to LLVM IR. Reading an existing LLVM IR file only needs the `llvm` extra. Clang's output must be compatible with llvmlite's LLVM reader.                                                                |
| [Rust compiler](https://www.rust-lang.org/tools/install) (`rustc`)                                                                            | Compiling Rust directly to LLVM IR without Cargo. Check `rustc -vV` for the LLVM version, which must be compatible with llvmlite.                                                                                       |
| An HDL simulator, such as [GHDL](https://github.com/ghdl/ghdl), [NVC](https://github.com/nickg/nvc) or [YAVS](https://github.com/ru551n/yavs) | Executing HDL simulations and the corresponding tests. Installing `hdl` does not install a simulator. YAVS requires [`cocotbext-yavs`](https://pypi.org/project/cocotbext-yavs/) for cocotb and `vunit-yavs` for VUnit. |

Put the required executables on `PATH`. QtPy and QtAwesome are installed with
the core package, but a Qt binding is optional and must be selected through
`pyqt6` or `pyside6` to use the GUIs. B-ASIC prefers Qt 6 even when Qt 5 is
installed. If both Qt 6 bindings are installed, it prefers one with a matching
scheduler docking library, choosing PyQt6 when both pairs are available.
To choose explicitly, set `QT_API=pyqt6` or `QT_API=pyside6` before importing
Qt. If another package has already loaded Qt 5, restart Python first.
Interactive Qt applications also need a desktop display; Linux CI can use Xvfb
for GUI tests.

## Examples

### Seven-tap FIR filter

Build and display a seven-tap FIR filter. Rendering requires
[Graphviz](https://graphviz.org/download/) (`dot` on your `PATH`).

```python
from b_asic import fir

graph = fir([0.5, 0.25, 0.25, 0.5, 0.25, 0.25, 0.5])
graph.show()
```

You can also build the same filter explicitly using inputs, delays, and outputs:

```python
from b_asic import SFG, Delay, Input, Output

# Build the signal flow graph of a 7-tap FIR filter
x = Input(name="x")

d0 = Delay(x)
d1 = Delay(d0)
d2 = Delay(d1)
d3 = Delay(d2)
d4 = Delay(d3)
d5 = Delay(d4)

y = Output(
    0.5 * x + 0.25 * d0 + 0.25 * d1 + 0.5 * d2 + 0.25 * d3 + 0.25 * d4 + 0.5 * d5,
    name="y",
)

graph = SFG(x, y, name="7-tap FIR")
graph.show()
```

### Importing C, C++, and Rust via LLVM

With the `llvm` extra, you can import a function from C, C++, or Rust as an SFG.
Pass the source file and function name to the corresponding helper in `b_asic`.
It compiles the file to LLVM IR and returns the graph.

| Language | Compiler | Python call                                                     | Walkthrough                                                                             |
| -------- | -------- | --------------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| C        | Clang    | `c_to_sfg("llvm_kernel.c", "kernel")`                           | [Fixed-length loop](galleries/examples/creating_and_transforming_sfgs/c_to_sfg.py)      |
| C++      | Clang    | `cpp_to_sfg("kernel.cpp", "kernel")`                            | [Templates and `constexpr`](https://b-asic.org/llvm.html#c-and-constexpr)               |
| Rust     | `rustc`  | `rust_to_sfg("rust_arrays.rs", "butterfly", infer_arrays=True)` | [Butterfly](https://b-asic.org/llvm.html#rust-arrays-memory-ports-and-persistent-state) |

See the [LLVM import guide](docs_sphinx/llvm.rst) for supported operations,
source restrictions, and parameter specialization. The
[array-interface example](galleries/examples/creating_and_transforming_sfgs/c_arrays_to_sfg.py)
shows how to use memory ports, streaming ports, and persistent state.

## Contributing

Bug reports, feature requests, and pull requests are welcome. See the
[contributing guide](https://b-asic.org/contributing.html) for development setup,
tests, and documentation builds, or learn how to [add custom operations](docs_sphinx/custom_operations.rst).

### Development setup

For a development checkout with GUI, test, and documentation dependencies:

```bash
git clone https://github.com/b-asic-eda/b-asic.git
cd b-asic
python -m pip install meson-python ninja setuptools_scm
python -m pip install --no-build-isolation --editable ".[dev,test,doc,pyqt6,llvm,symbolic]"
pre-commit install
pytest
python -m sphinx -b html docs_sphinx public
```

Add `hdl` to the extras for HDL simulation tests. The documentation executes gallery
examples, so install Graphviz and Clang to render the LLVM example fully.
The [contributing guide](docs_sphinx/contributing.rst) includes simulator setup
and platform-specific troubleshooting.

### Code-generation regression tests

Code-generation regression tests compare generated VHDL with checked-in golden
models, without requiring an HDL simulator:

```bash
pytest test/codegen/golden
```

For intentional output changes, rerun the affected tests with `--update-golden`,
review the golden-file diff, and commit the updated models with the change.
See the [golden-test workflow](docs_sphinx/contributing.rst#code-generation-golden-models)
for selecting cases and extending the parameter tables.

## License

B-ASIC is distributed under the [MIT license](LICENSE).
