"""
Import static LLVM functions as signal flow graphs.

The optional ``llvm`` extra supplies llvmlite. Compiling source additionally
requires Clang (C/C++) or rustc (Rust) with LLVM IR compatible with llvmlite.
See :doc:`/llvm` for the supported subset and source-writing guidance.
"""

from b_asic.llvm._diagnostics import (
    LLVMAnalysis,
    LLVMDiagnostic,
    LLVMPort,
    LLVMSourceLocation,
)
from b_asic.llvm._frontends import c_to_sfg, cpp_to_sfg, rust_to_sfg
from b_asic.llvm._importer import (
    LLVMImportWarning,
    UnsupportedLLVMError,
    analyze_llvm,
    list_llvm_functions,
    llvm_file_to_sfg,
    llvm_to_sfg,
)
from b_asic.llvm._memory import LLVMArray

__all__ = [
    "LLVMAnalysis",
    "LLVMArray",
    "LLVMDiagnostic",
    "LLVMImportWarning",
    "LLVMPort",
    "LLVMSourceLocation",
    "UnsupportedLLVMError",
    "analyze_llvm",
    "c_to_sfg",
    "cpp_to_sfg",
    "list_llvm_functions",
    "llvm_file_to_sfg",
    "llvm_to_sfg",
    "rust_to_sfg",
]
