"""
B-ASIC Codegen Testing Module.
"""
#!/usr/bin/env python3

import os
from inspect import signature
from pathlib import Path
from sys import argv

from vunit import VUnit

from b_asic.research.interleaver import generate_matrix_transposer


def generate_sources(directory):
    """Generate every DUT instantiated by the matrix-transposition testbench."""
    directory.mkdir(parents=True, exist_ok=True)
    sources = []
    for rows, cols, mux_size, pipe_depth in (
        (2, 2, None, None),
        (3, 3, 1, 0),
        (4, 4, 4, 1),
        (5, 5, 4, 2),
        (7, 7, 4, 3),
        (4, 8, 2, 2),
    ):
        collection = generate_matrix_transposer(rows=rows, cols=cols, min_lifetime=0)
        entity_name = f"streaming_matrix_transposition_memory_{rows}x{cols}"
        filename = directory / f"{entity_name}.vhdl"
        collection.generate_memory_based_storage_vhdl(
            filename=filename,
            entity_name=entity_name,
            assignment=collection.split_on_execution_time(
                strategy="greedy_graph_color"
            ),
            word_length=16,
            adr_mux_size=mux_size,
            adr_pipe_depth=pipe_depth,
        )
        sources.append(filename)
    for rows, cols, min_lifetime in (
        (2, 2, 0),
        (3, 3, 0),
        (4, 4, 0),
        (5, 5, 0),
        (7, 7, 0),
        (4, 8, 2),
    ):
        entity_name = f"streaming_matrix_transposition_register_{rows}x{cols}"
        filename = directory / f"{entity_name}.vhdl"
        generate_matrix_transposer(
            rows=rows, cols=cols, min_lifetime=min_lifetime
        ).generate_register_based_storage_vhdl(
            filename=filename, entity_name=entity_name, word_length=16
        )
        sources.append(filename)
    return sources


# Absolute path of the testbench directory
testbench_path = Path(__file__).resolve().parent

# VUnit 5 adds builtins explicitly and no longer accepts compile_builtins.
vunit_options = {}
if "compile_builtins" in signature(VUnit.from_argv).parameters:
    vunit_options["compile_builtins"] = False
vu = VUnit.from_argv(
    argv=["--output-path", str(testbench_path / "vunit_out"), *argv[1:]],
    vhdl_standard="2008",
    **vunit_options,
)
if os.environ.get("VUNIT_SIMULATOR") == "yavs":
    # Register the simulator before adding any VHDL sources or builtins.
    vu.add_package("vunit-yavs", allow_setup=True)
vu.add_vhdl_builtins()

lib = vu.add_library("lib")
lib.add_source_files(generate_sources(testbench_path / "generated"))
lib.add_source_files(testbench_path / "streaming_matrix_transposition_tb.vhdl")
lib.set_compile_option("modelsim.vcom_flags", ["-2008"])

vu.main()
