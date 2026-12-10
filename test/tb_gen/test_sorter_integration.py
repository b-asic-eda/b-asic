"""Simulate a sorting network through the complete VHDL generation flow."""

import shutil
import subprocess
from itertools import permutations, product

import pytest

from b_asic.architecture import Architecture
from b_asic.code_printer import VhdlPrinter
from b_asic.core_operations import Comparator
from b_asic.data_type import DataType, NumRepresentation
from b_asic.list_schedulers import HybridScheduler
from b_asic.resource_assigner import assign_processing_elements_and_memories
from b_asic.schedule import Schedule
from b_asic.sfg_generators import bubble_sort
from b_asic.simulation import Simulation
from b_asic.special_operations import Input, Output
from b_asic.tb_printer import VhdlTbPrinter


@pytest.mark.vhdl
@pytest.mark.parametrize(
    "data_type",
    [
        pytest.param(DataType((5, 6)), id="fixed-11-bit"),
        pytest.param(
            DataType((4, 6), num_repr=NumRepresentation.FLOATING_POINT),
            id="float-11-bit",
        ),
        pytest.param(
            DataType((8, 23), num_repr=NumRepresentation.FLOATING_POINT),
            id="float-32-bit",
        ),
    ],
)
def test_five_value_sorter_vhdl(tmp_path, data_type):
    ghdl = shutil.which("ghdl")
    if ghdl is None:
        pytest.skip("GHDL simulator not available")

    graph = bubble_sort(5)
    graph.set_latency_of_type(Comparator, 1)
    graph.set_execution_time_of_type(Comparator, 1)
    # Share comparators and serialize I/O to exercise scheduling, storage and
    # routing of both outputs of each comparator across successive vectors.
    schedule = Schedule(
        graph,
        scheduler=HybridScheduler(
            {
                Comparator.type_name(): 2,
                Input.type_name(): 1,
                Output.type_name(): 1,
            }
        ),
    )
    pes, memories, direct = assign_processing_elements_and_memories(
        schedule, strategy="left_edge"
    )
    arch = Architecture(pes, memories, "sorter", direct)

    vectors = list(permutations((-7.5, -0.25, 0, 0.5, 6.25)))
    vectors.extend(product((0, 1), repeat=5))
    vectors.extend(
        [
            (-0.25, -0.25, -7.5, 6.25, 0.5),
            (6.25, 0.5, 0, -0.25, -7.5),
            (0.5, 0.5, 0.5, 0.5, 0.5),
        ]
    )
    sim = Simulation(
        schedule.sfg,
        [[vector[index] for vector in vectors] for index in range(5)],
        data_type,
    )
    sim.run_for(len(vectors))
    # All stimuli are exactly representable in every tested format. Check the
    # reference independently before using it for the generated HDL assertions.
    results = sim.results
    for index, vector in enumerate(vectors):
        assert [
            float(results[output.graph_id][index])
            for output in schedule.sfg.output_operations
        ] == sorted(vector)

    printer = VhdlPrinter(data_type)
    printer.print(arch, path=tmp_path)
    VhdlTbPrinter(results).print(arch, data_type, path=tmp_path)

    for arguments in (
        ["-a", "--std=08", *printer.get_compile_order(arch), "tb.vhdl"],
        ["-e", "--std=08", "tb"],
        ["-r", "--std=08", "tb", "--assert-level=error"],
    ):
        result = subprocess.run(
            [ghdl, *arguments],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        assert result.returncode == 0, result.stdout + result.stderr
    assert "SUCCESS: All assertions passed" in result.stdout + result.stderr
