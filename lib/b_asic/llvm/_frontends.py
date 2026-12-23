"""Source compiler drivers for the shared LLVM importer."""

import os
import subprocess
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

from b_asic.llvm._diagnostics import LLVMSourceLocation
from b_asic.llvm._importer import (
    LLVMImportWarning,
    _binding,
    llvm_to_sfg,
)
from b_asic.llvm._memory import LLVMArray
from b_asic.llvm._specialization import _Bindings
from b_asic.sfg import SFG


def _run_compiler(command: list[str], compiler: str) -> str:
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode:
        raise RuntimeError(
            f"{compiler} failed (exit {result.returncode}):\n{result.stderr or result.stdout}"
        )
    if result.stderr.strip():
        warnings.warn(result.stderr.strip(), LLVMImportWarning, stacklevel=3)
    return result.stdout


def _save_ir(ir, destination, source):
    if destination is None:
        return
    path = Path(destination)
    if path.resolve() == source or (path.exists() and path.samefile(source)):
        raise ValueError("save_ir must not overwrite the source file.")
    path.write_text(ir, encoding="utf-8", newline="")


def c_to_sfg(
    path: str | os.PathLike[str],
    function_name: str | None = None,
    *,
    clang: str | os.PathLike[str] = "clang",
    language: str | None = None,
    extra_args: Sequence[str] = (),
    specialize: _Bindings | None = None,
    arrays: Mapping[str, LLVMArray] | None = None,
    infer_arrays: bool = False,
    save_ir: str | os.PathLike[str] | None = None,
    source_map: dict[str, LLVMSourceLocation] | None = None,
) -> SFG:
    """
    Compile a C or C++ file to optimized LLVM IR, then attempt SFG import.

    Parameters
    ----------
    path : path-like
        Source file. ``.c`` selects C; other suffixes select C++.
    function_name : str, optional
        Exact LLVM function symbol; C++ entry points should use ``extern "C"``.
    clang : path-like, default: "clang"
        Clang executable compatible with llvmlite's LLVM reader.
    language : {"c", "c++"}, optional
        Override language detection. Defaults to C11 or C++17 respectively.
    extra_args : sequence of str
        Additional compiler arguments, for example ``["-Iinclude", "-DCOUNT=4"]``
        or ``["-std=c++20"]``. Paths are relative to the current working directory.
        Passed as individual arguments without a shell.
    specialize : mapping of str to bool, int or float, optional
        Bind scalar parameters by LLVM argument name before importer optimization.
        Bound arguments do not become graph inputs. Use argN for an unnamed
        argument at zero-based position N.
    arrays : mapping of str to LLVMArray, optional
        Array roles and interfaces, as for :func:`llvm_to_sfg`.
    infer_arrays : bool, default: False
        Infer unconfigured array I/O and global/static state, as for :func:`llvm_to_sfg`.

    save_ir : path-like, optional
        Save the compiler's textual LLVM IR before validation, even if import fails.
    source_map : dict, optional
        Fill with SFG operation IDs and available source locations.

    Returns
    -------
    SFG
        The translated function. Compilation occurs in a temporary directory.

    Raises
    ------
    RuntimeError
        If Clang fails; includes the compiler diagnostics.
    UnsupportedLLVMError
        If optimization leaves unsupported constructs in the selected function.
    FileNotFoundError
        If the source file or compiler cannot be found.

    Notes
    -----
    Requests O3 optimization, aggressive full loop unrolling and inlining, and
    disables vectorization and floating-point contraction. These are requests,
    not guarantees: the importer checks the resulting IR. Compiler diagnostics
    are surfaced as :class:`LLVMImportWarning`. No fast-math flags are enabled.
    """
    _binding()  # Fail before invoking a compiler if the extra is missing.
    path = Path(path).resolve(strict=True)
    if language is None:
        language = "c" if path.suffix == ".c" else "c++"
    if language not in {"c", "c++"}:
        raise ValueError("language must be 'c' or 'c++'.")
    with TemporaryDirectory(prefix="b-asic-llvm-") as directory:
        output = Path(directory) / "module.ll"
        command = [
            os.fspath(clang),
            "-x",
            language,
            "-std=c11" if language == "c" else "-std=c++17",
            "-gline-tables-only",
            *extra_args,
            "-O3",
            "-S",
            "-emit-llvm",
            "-fno-vectorize",
            "-fno-slp-vectorize",
            "-ffp-contract=off",
            "-fno-math-errno",
            "-funroll-loops",
            # Leave runtime bounds intact until the importer binds them.
            # Otherwise Clang can emit a non-unrollable remainder loop.
            *(["-mllvm", "-unroll-runtime=false"] if specialize else []),
            "-mllvm",
            "-unroll-threshold=1000000",
            "-mllvm",
            "-inline-threshold=1000000",
            "-fno-discard-value-names",
            "-o",
            str(output),
            str(path),
        ]
        _run_compiler(command, "Clang")
        ir = output.read_bytes().decode("utf-8")
    _save_ir(ir, save_ir, path)
    return llvm_to_sfg(
        ir,
        function_name,
        specialize=specialize,
        arrays=arrays,
        infer_arrays=infer_arrays,
        source_map=source_map,
    )


def cpp_to_sfg(
    path: str | os.PathLike[str],
    function_name: str | None = None,
    *,
    clang: str | os.PathLike[str] = "clang",
    extra_args: Sequence[str] = (),
    specialize: _Bindings | None = None,
    arrays: Mapping[str, LLVMArray] | None = None,
    infer_arrays: bool = False,
    save_ir: str | os.PathLike[str] | None = None,
    source_map: dict[str, LLVMSourceLocation] | None = None,
) -> SFG:
    """Compile C++ (including constexpr) using :func:`c_to_sfg` in C++ mode."""
    return c_to_sfg(
        path,
        function_name,
        clang=clang,
        language="c++",
        extra_args=extra_args,
        specialize=specialize,
        arrays=arrays,
        infer_arrays=infer_arrays,
        save_ir=save_ir,
        source_map=source_map,
    )


def rust_to_sfg(
    path: str | os.PathLike[str],
    function_name: str | None = None,
    *,
    rustc: str | os.PathLike[str] = "rustc",
    extra_args: Sequence[str] = (),
    specialize: _Bindings | None = None,
    arrays: Mapping[str, LLVMArray] | None = None,
    infer_arrays: bool = False,
    save_ir: str | os.PathLike[str] | None = None,
    source_map: dict[str, LLVMSourceLocation] | None = None,
) -> SFG:
    """
    Compile a Rust library source file to optimized LLVM IR and import an SFG.

    Pass the crate root as ``path``; no Cargo build or main function is needed.
    Select a function by its exact LLVM symbol, or omit ``function_name`` if
    there is just one definition. Export a ``pub extern "C" fn`` with
    ``#[unsafe(no_mangle)]`` to keep its source name.

    The ``rustc`` executable must emit IR compatible with llvmlite. Additional
    compiler arguments, such as ``["--edition=2024"]``, are passed individually.
    Compiler warnings become :class:`LLVMImportWarning`; compilation errors
    raise :class:`RuntimeError` with the diagnostics. The supported operations
    and the ``specialize``, ``arrays`` and ``infer_arrays`` options are the same as for
    :func:`llvm_to_sfg`. See :ref:`rust-array-state` for fixed-size Rust array
    arguments, memory or stream ports, and persistent state. As with
    :func:`c_to_sfg`, ``save_ir`` retains the emitted IR even on import failure,
    and ``source_map`` collects available operation source positions.
    """
    _binding()
    path = Path(path).resolve(strict=True)
    command = [
        os.fspath(rustc),
        "--crate-name",
        "b_asic_kernel",
        "--crate-type=lib",
        "-Cdebuginfo=line-tables-only",
        *extra_args,
        "--emit=llvm-ir",
        "-Copt-level=3",
        "-Ccodegen-units=1",
        "-Cpanic=abort",
        "-Cno-vectorize-loops",
        "-Cno-vectorize-slp",
        *(["-Cllvm-args=-unroll-runtime=false"] if specialize else []),
        "-o",
        "-",
        str(path),
    ]
    ir = _run_compiler(command, "rustc")
    _save_ir(ir, save_ir, path)
    return llvm_to_sfg(
        ir,
        function_name,
        specialize=specialize,
        arrays=arrays,
        infer_arrays=infer_arrays,
        source_map=source_map,
    )
