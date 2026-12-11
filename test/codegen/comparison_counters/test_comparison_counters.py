"""Two bounded feedback counters sharing one comparator and one adder."""

import pytest

from b_asic import (
    SFG,
    Addition,
    Comparison,
    Constant,
    Delay,
    Input,
    Output,
    Schedule,
    Select,
    SignalType,
)
from b_asic.architecture import Architecture, Memory, ProcessingElement
from b_asic.code_printer import VhdlPrinter
from b_asic.code_printer.test import get_runner
from b_asic.data_type import DataType
from b_asic.resources import ProcessCollection

LIMIT = 1023
THRESHOLDS = (0.25, 0.5)
PERIOD = 16


def counter_architecture():
    """Schedule both thresholds and both limit checks on the same comparator."""
    source = Input(name="sample", signal_type=SignalType.ALGORITHM)
    limit = Constant(LIMIT, name="limit", signal_type=SignalType.INTEGER)
    outputs = []
    for index, threshold in enumerate(THRESHOLDS):
        state = Delay(initial_value=0, signal_type=SignalType.INTEGER)
        hit = Comparison(
            ">=",
            source,
            Constant(threshold, name=f"threshold{index}"),
            name=f"hit{index}",
            latency=1,
            execution_time=1,
        )
        room = Comparison(
            "<", state, limit, name=f"room{index}", latency=1, execution_time=1
        )
        increment = Addition(
            state, hit, name=f"increment{index}", latency=1, execution_time=1
        )
        count = Select(
            room, increment, state, name=f"count{index}", latency=1, execution_time=1
        )
        state <<= count
        outputs.append(Output(count, name=f"result{index}"))
    graph = SFG([source], outputs)
    times = {
        "sample": 0,
        "threshold0": 0,
        "threshold1": 2,
        "limit": 4,
        "hit0": 1,
        "hit1": 3,
        "room0": 5,
        "room1": 6,
        "increment0": 7,
        "increment1": 8,
        "count0": 9,
        "count1": 10,
        "result0": 11,
        "result1": 12,
    }
    laps = {
        signal.graph_id: 1
        for delay in graph.find_by_type(Delay)
        for signal in delay.output(0).signals
    }
    schedule = Schedule(
        graph,
        schedule_time=PERIOD,
        cyclic=True,
        start_times={
            op.graph_id: times[op.name]
            for op in graph.operations
            if not isinstance(op, Delay)
        },
        laps=laps,
    )
    operations = schedule.get_operations()
    pes = [
        ProcessingElement(operations.get_by_type(cls), entity_name=name)
        for cls, name in [
            (Input, "sample"),
            (Comparison, "comparator"),
            (Addition, "adder"),
            (Select, "selector"),
        ]
    ]
    constants = operations.get_by_type(Constant)
    for kind, name in [
        (SignalType.ALGORITHM, "thresholds"),
        (SignalType.INTEGER, "limit"),
    ]:
        pes.append(
            ProcessingElement(
                ProcessCollection(
                    [p for p in constants if p.operation.output(0).signal_type == kind],
                    PERIOD,
                    cyclic=True,
                ),
                entity_name=name,
            )
        )
    for process in operations.get_by_type(Output):
        pes.append(
            ProcessingElement(
                ProcessCollection([process], PERIOD, cyclic=True),
                entity_name=process.operation.name,
            )
        )
    direct, variables = schedule.get_memory_variables().split_on_length()
    memories = [
        Memory(
            group,
            entity_name=f"storage{index}",
            read_ports=2,
            write_ports=1,
            total_ports=3,
            assign=True,
        )
        for index, group in enumerate(
            variables.split_on_ports(
                read_ports=2, write_ports=1, total_ports=3, strategy="left_edge"
            )
        )
    ]
    return Architecture(
        pes, memories, "comparison_counters", direct_interconnects=direct
    )


@pytest.mark.vhdl
@pytest.mark.parametrize("pipeline_control", [False, True])
@pytest.mark.parametrize("integer_signed", [False, True])
def test_comparison_counters(tmp_path, pipeline_control, integer_signed):
    arch = counter_architecture()
    assert sum(pe.operation_type is Comparison for pe in arch.processing_elements) == 1
    assert sum(pe.operation_type is Addition for pe in arch.processing_elements) == 1
    printer = VhdlPrinter(
        dt=DataType((1, 8)),
        integer_bits=11 if integer_signed else 10,
        integer_signed=integer_signed,
    )
    printer.print(
        arch=arch,
        path=tmp_path,
        centralize_control=True,
        pipeline_control=pipeline_control,
    )
    code = (tmp_path / "comparison_counters.vhdl").read_text()
    kind = "signed" if integer_signed else "unsigned"
    assert f"{kind}(resize(unsigned'(0 => " in code
    assert "sample_0_in : in std_logic_vector(8 downto 0)" in code
    runner = get_runner()
    runner.build(
        sources=[tmp_path / name for name in printer.get_compile_order(arch)],
        hdl_toplevel=arch.entity_name,
        build_dir=tmp_path,
    )
    runner.test(
        hdl_toplevel=arch.entity_name,
        test_module="comparison_counters_tb",
        testcase="comparison_counters_test",
    )
