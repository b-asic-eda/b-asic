import math
import re
from itertools import chain

import pytest

from b_asic.architecture import (
    Architecture,
    Memory,
    ProcessingElement,
    _fixed_point_bits,
)
from b_asic.code_printer.vhdl.vhdl_printer import VhdlPrinter
from b_asic.core_operations import (
    Absolute,
    Addition,
    ConstantMultiplication,
    Division,
    Reciprocal,
    ReciprocalSquareRoot,
    SquareRoot,
)
from b_asic.data_type import DataType
from b_asic.fft_operations import R2Butterfly
from b_asic.process import (
    MemoryOutputPort,
    MemoryProcess,
    MemoryVariable,
    OperatorProcess,
    PlainMemoryVariable,
)
from b_asic.resources import ProcessCollection
from b_asic.schedule import Schedule
from b_asic.scheduler import ASAPScheduler
from b_asic.special_operations import Input, Output
from b_asic.utility_operations import Sink


@pytest.mark.parametrize("gains", [(0.5, 0.5), (0.5, -0.25, 0.5)])
def test_control_table_used_values(gains):
    processes = [
        OperatorProcess(t, ConstantMultiplication(gain, latency=1, execution_time=1))
        for t, gain in enumerate(gains)
    ]
    pe = ProcessingElement(ProcessCollection(processes, schedule_time=8))
    entry = pe.control_table["value"]
    used = entry.get_used_values()
    assert used == set(gains)
    assert entry.number_of_different_values == len(used)
    assert entry.is_static == (len(used) == 1)
    used.clear()
    assert entry.get_used_values() == set(gains)


@pytest.mark.parametrize(
    "operation_type", [Reciprocal, ReciprocalSquareRoot, SquareRoot, Absolute, Division]
)
@pytest.mark.parametrize("real_valued", [None, False, True])
def test_real_valued_metadata_is_not_a_control(operation_type, real_valued):
    operation = operation_type(real_valued=real_valued, latency=1, execution_time=1)
    copied = operation.copy()
    assert copied.real_valued is real_valued
    assert "real_valued" not in operation.params
    assert "real_valued" not in copied.params
    pe = ProcessingElement(ProcessCollection([OperatorProcess(0, copied)], 2))
    assert pe.control_table == {}


@pytest.mark.parametrize("orientation", ["horizontal", "vertical"])
@pytest.mark.parametrize("used_outputs", [(0, 1), (1,)])
def test_multiport_memory_and_multioutput_pe_connections(orientation, used_outputs):
    sources = [Input(), Input()]
    butterfly = R2Butterfly(*sources, latency=1, execution_time=1)
    outputs = [Output(butterfly.output(port)) for port in used_outputs]
    if 0 not in used_outputs:
        Sink(butterfly.output(0))
    input_pe = ProcessingElement(
        ProcessCollection([OperatorProcess(t, op) for t, op in enumerate(sources)], 8),
        "inputs",
    )
    pe = ProcessingElement(ProcessCollection([OperatorProcess(2, butterfly)], 8), "bf")
    output_pe = ProcessingElement(
        ProcessCollection(
            [OperatorProcess(5 + t, op) for t, op in enumerate(outputs)], 8
        ),
        "outputs",
    )
    variables = [
        MemoryVariable(t, source.output(0), {butterfly.input(t): 2 - t}, f"in{t}")
        for t, source in enumerate(sources)
    ]
    variables.extend(
        MemoryVariable(
            3, butterfly.output(port), {output.input(0): 2 + t}, f"out{port}"
        )
        for t, (port, output) in enumerate(zip(used_outputs, outputs, strict=True))
    )
    memory = Memory(
        ProcessCollection(variables, 8), entity_name="mem", read_ports=2, write_ports=2
    )
    architecture = Architecture([input_pe, pe, output_pe], [memory])
    inputs, outputs_by_port = architecture.get_interconnects_for_memory("mem")
    assert inputs[0] == {(input_pe, 0): 2, (pe, used_outputs[0]): 1}
    assert inputs[1] == ({(pe, 1): 1} if len(used_outputs) == 2 else {})
    assert outputs_by_port == [
        {(pe, 0): 1, (output_pe, 0): len(used_outputs)},
        {(pe, 1): 1},
    ]
    pe_inputs, pe_outputs = architecture.get_interconnects_for_pe(pe)
    assert pe_inputs == [{(memory, 0): 1}, {(memory, 1): 1}]
    for port in used_outputs:
        assert pe_outputs[port] == {(memory, used_outputs.index(port)): 1}
    graph = architecture._digraph(orientation=orientation, wire_labels=True).source
    assert "mem_0" in graph
    assert "mem_1" in graph
    assert "bf_1" in graph
    assert ("bf_0" in graph) == (0 in used_outputs)


def test_memory_broadcast_uses_one_read_port():
    source = Input()
    outputs = [Output(source), Output(source)]
    input_pe = ProcessingElement(
        ProcessCollection([OperatorProcess(0, source)], 8), "src"
    )
    output_pes = [
        ProcessingElement(
            ProcessCollection([OperatorProcess(4, output)], 8), f"dst{index}"
        )
        for index, output in enumerate(outputs)
    ]
    variable = MemoryVariable(
        0, source.output(0), {output.input(0): 4 for output in outputs}
    )
    memory = Memory(
        ProcessCollection([variable], 8), entity_name="mem", read_ports=2, write_ports=1
    )
    architecture = Architecture([input_pe, *output_pes], [memory])
    assert architecture.get_interconnects_for_memory(memory) == (
        [{(input_pe, 0): 1}],
        [{(pe, 0): 1 for pe in output_pes}, {}],
    )
    graph = architecture._digraph(wire_labels=True).source
    assert "mem_0" in graph
    assert "mem_1" not in graph
    code = VhdlPrinter(dt=DataType(8)).print_Architecture(architecture)
    assert "dst0_0_in <= mem_0_out;" in code
    assert "dst1_0_in <= mem_0_out;" in code


def test_memory_relay_uses_nonzero_read_and_write_ports():
    sources = [Input() for _ in range(3)]
    outputs = [Output(source) for source in sources]
    pes = [
        ProcessingElement(
            ProcessCollection([OperatorProcess(time, op)], 8), f"pe{index}"
        )
        for index, (time, op) in enumerate(
            zip((0, 1, 4, 4, 6, 6), [*sources, *outputs], strict=True)
        )
    ]
    chained = ProcessCollection(
        [MemoryVariable(1, sources[1].output(0), {outputs[1].input(0): 5}, "long")], 8
    ).split_into_chains(max_length=3)
    root = next(
        var for var in chained if not isinstance(var.write_port, MemoryOutputPort)
    )
    tail = next(var for var in chained if isinstance(var.write_port, MemoryOutputPort))
    memory_a = Memory(
        ProcessCollection(
            [
                MemoryVariable(
                    0, sources[0].output(0), {outputs[0].input(0): 4}, "early"
                ),
                root,
            ],
            8,
        ),
        entity_name="a",
    )
    memory_b = Memory(
        ProcessCollection(
            [
                MemoryVariable(
                    4, sources[2].output(0), {outputs[2].input(0): 2}, "a_stub"
                ),
                tail,
            ],
            8,
        ),
        entity_name="b",
    )
    architecture = Architecture(pes, [memory_a, memory_b])
    assert architecture.get_interconnects_for_memory(memory_a)[1][1] == {
        (memory_b, 1): 1
    }
    assert architecture.get_interconnects_for_memory(memory_b)[0][1] == {
        (memory_a, 1): 1
    }
    edges, _ = architecture._build_interconnect_edges()
    assert edges["a:out1"] == {("b:in1", "1")}
    code = VhdlPrinter(dt=DataType(8)).print_Architecture(architecture)
    assert "b_1_in <= a_1_out;" in code
    assert "pe4_0_in <= b_1_out;" in code


@pytest.mark.parametrize(
    ("input_val", "expected"),
    [
        (0.0, (1, 0)),
        (1.0, (2, 0)),
        (1.125, (2, 3)),
        (2.5, (3, 1)),
        (3.75, (3, 2)),
        (0.1, (1, 55)),
        (-4.625, (4, 3)),
        (1023.0, (11, 0)),
        (0.0009765625, (1, 10)),
        (0.3333333333333333, (1, 54)),
        (2.0**-100, (1, 100)),
        (math.sqrt(3) / 2, (1, 52)),
        (math.pi, (3, 48)),
    ],
)
def test_fixed_point_bits_signed(input_val, expected):
    assert _fixed_point_bits(input_val, is_signed=True) == expected


@pytest.mark.parametrize(
    ("input_val", "expected"),
    [
        (0.0, (1, 0)),
        (1.0, (1, 0)),
        (1.125, (1, 3)),
        (2.5, (2, 1)),
        (3.75, (2, 2)),
        (0.1, (0, 55)),
        (-4.625, (3, 3)),
        (1023.0, (10, 0)),
        (0.0009765625, (0, 10)),
        (0.3333333333333333, (0, 54)),
        (2.0**-100, (0, 100)),
        (math.sqrt(3) / 2, (0, 52)),
        (math.pi, (2, 48)),
    ],
)
def test_fixed_point_bits_unsigned(input_val, expected):
    assert _fixed_point_bits(input_val, is_signed=False) == expected


def test_processing_element_exceptions(schedule_direct_form_iir_lp_filter: Schedule):
    mvs = schedule_direct_form_iir_lp_filter.get_memory_variables()
    with pytest.raises(
        TypeError,
        match=r"Can only have OperatorProcesses in ProcessCollection when creating",
    ):
        ProcessingElement(mvs)
    empty_collection = ProcessCollection(collection=set(), schedule_time=5)
    with pytest.raises(
        ValueError, match=r"Do not create Resource with empty ProcessCollection"
    ):
        ProcessingElement(empty_collection)


def test_add_remove_process_from_resource(schedule_direct_form_iir_lp_filter: Schedule):
    mvs = schedule_direct_form_iir_lp_filter.get_memory_variables()
    operations = schedule_direct_form_iir_lp_filter.get_operations()
    memory = Memory(mvs)
    pe = ProcessingElement(
        operations.get_by_type_name(ConstantMultiplication.type_name())
    )
    for process in operations:
        with pytest.raises(TypeError, match=f"{process} not of type"):
            memory.add_process(process)
    for process in mvs:
        with pytest.raises(TypeError, match=f"{process} not of type"):
            pe.add_process(process)

    with pytest.raises(TypeError, match=r"PlainMV not of type"):
        memory.add_process(PlainMemoryVariable(0, 0, {0: 2}, "PlainMV"))


def test_memory_exceptions(schedule_direct_form_iir_lp_filter: Schedule):
    mvs = schedule_direct_form_iir_lp_filter.get_memory_variables()
    operations = schedule_direct_form_iir_lp_filter.get_operations()
    empty_collection = ProcessCollection(collection=set(), schedule_time=5)
    with pytest.raises(
        ValueError, match=r"Do not create Resource with empty ProcessCollection"
    ):
        Memory(empty_collection)
    with pytest.raises(TypeError, match=r"Can only have MemoryProcess"):
        Memory(operations)
    # No exception
    Memory(mvs)


def test_unassigned_memory_cells(schedule_direct_form_iir_lp_filter: Schedule):
    _, variables = (
        schedule_direct_form_iir_lp_filter.get_memory_variables().split_on_length()
    )
    variables = ProcessCollection(variables, variables.schedule_time, cyclic=True)
    memory = Memory(variables)

    assert not memory.is_assigned
    cells = memory.assignment
    assert cells is not None
    assert [cell.collection for cell in cells] == [[variable] for variable in variables]
    assert all(cell.schedule_time == variables.schedule_time for cell in cells)
    assert all(cell._cyclic for cell in cells)
    assert f"(RAM, {len(cells)} cells)" in memory._digraph().source

    memory.assign()
    assert memory.is_assigned
    assert memory.assignment is memory._assignment
    assert len(memory.assignment) == 4

    variable = next(iter(variables))
    memory.remove_process(variable)
    assert not memory.is_assigned
    assert memory.assignment is not None
    assert len(memory.assignment) == len(variables)
    memory.add_process(variable)
    assert memory.assignment is not None
    assert len(memory.assignment) == len(variables)

    single_variable = ProcessCollection([variable], variables.schedule_time)
    assert "(RAM, 1 cell)" in Memory(single_variable)._digraph().source
    register = Memory(single_variable, memory_type="register")
    assert register.assignment is not None
    assert [cell.collection for cell in register.assignment] == [[variable]]
    assert not register.is_assigned
    assert "(register, 1 cell)" in register._digraph().source


def test_register_memory_default_and_allocated_cells():
    variables = ProcessCollection(
        [
            PlainMemoryVariable(0, 0, {0: 2}, "first"),
            PlainMemoryVariable(2, 0, {0: 2}, "second"),
        ],
        schedule_time=6,
    )
    memory = Memory(variables, memory_type="register", entity_name="memory")
    assert [cell.collection for cell in memory.assignment] == [
        [var] for var in variables
    ]
    assert "(register, 2 cells)" in memory._digraph().source
    with pytest.raises(ValueError, match="Memory assignment must be performed"):
        VhdlPrinter(dt=DataType(8)).print_Memory(memory)

    memory.assign()
    assert memory.is_assigned
    assert "(register, 1 cell)" in memory._digraph().source
    assert VhdlPrinter(dt=DataType(8)).print_Memory(memory) is not None

    memory.remove_process(variables.collection[0])
    assert not memory.is_assigned
    assert len(memory.assignment) == 1
    assert "(register, 1 cell)" in memory._digraph().source
    with pytest.raises(ValueError, match="Memory assignment must be performed"):
        VhdlPrinter(dt=DataType(8)).print_Memory(memory)


def test_unassigned_memory_vhdl(schedule_direct_form_iir_lp_filter: Schedule):
    _, variables = (
        schedule_direct_form_iir_lp_filter.get_memory_variables().split_on_length()
    )
    memory = Memory(variables, entity_name="memory")

    vhdl = VhdlPrinter(dt=DataType(8)).print_Memory(memory)

    assert vhdl is not None
    assert f"array(0 to {len(variables) - 1})" in vhdl
    assert not memory.is_assigned


@pytest.mark.parametrize("assign", [False, True])
def test_memory_vhdl_cell_addresses(assign):
    variables = ProcessCollection(
        [
            PlainMemoryVariable(0, 0, {0: 2}, "first"),
            PlainMemoryVariable(2, 0, {0: 2}, "second"),
        ],
        schedule_time=6,
    )
    memory = Memory(variables, entity_name="memory", assign=assign)
    vhdl = VhdlPrinter(dt=DataType(8)).print_Memory(
        memory, output_sync=False, compress_control_columns=False
    )

    assert vhdl is not None
    assert f"array(0 to {0 if assign else 1})" in vhdl
    if assign:
        assert 'constant ctrl_write_adr_0 : unsigned(0 downto 0) := "0";' in vhdl
        assert 'constant ctrl_read_adr_0 : unsigned(0 downto 0) := "0";' in vhdl
    else:
        # ROM bits 0, 1, 2 are write address, write enable, and read address.
        assert '0 => "010"' in vhdl  # write first to cell 0
        assert '2 => "011"' in vhdl  # write second to cell 1 and read first
        assert '4 => "10-"' in vhdl  # read second


@pytest.mark.parametrize("fontname", [None, "DejaVu Sans"])
def test_architecture_show_font(monkeypatch, fontname):
    interconnects = ProcessCollection(collection=set(), schedule_time=5)
    architecture = Architecture([], [], direct_interconnects=interconnects)
    graphs = []

    def capture_graph(graph):
        graphs.append(graph)

    monkeypatch.setattr("graphviz.Digraph.view", capture_graph)
    kwargs = {} if fontname is None else {"fontname": fontname}
    architecture.show(**kwargs)
    expected = fontname or "DejaVu Serif"
    assert f'fontname="{expected}"' in graphs[0].source
    assert 'fontname="DejaVu Serif"' in architecture._digraph().source


def test_architecture(schedule_direct_form_iir_lp_filter: Schedule):
    # Extract memory variables and operations
    mvs = schedule_direct_form_iir_lp_filter.get_memory_variables()
    operations = schedule_direct_form_iir_lp_filter.get_operations()

    with pytest.raises(
        TypeError, match=r"Different Operation types in ProcessCollection"
    ):
        ProcessingElement(operations)

    # Split operations further into chunks
    adders = operations.get_by_type_name(Addition.type_name()).split_on_execution_time()
    assert len(adders) == 1
    const_mults = operations.get_by_type_name(
        ConstantMultiplication.type_name()
    ).split_on_execution_time()
    assert len(const_mults) == 1
    inputs = operations.get_by_type_name(Input.type_name()).split_on_execution_time()
    assert len(inputs) == 1
    outputs = operations.get_by_type_name(Output.type_name()).split_on_execution_time()
    assert len(outputs) == 1

    # Create necessary processing elements
    adder = ProcessingElement(adders[0], entity_name="adder")
    multiplier = ProcessingElement(const_mults[0])
    assert multiplier.entity_name == "Undefined entity name"
    multiplier.set_entity_name("multiplier")
    assert multiplier.entity_name == "multiplier"
    input_pe = ProcessingElement(inputs[0], entity_name="input")
    output_pe = ProcessingElement(outputs[0], entity_name="output")
    processing_elements: list[ProcessingElement] = [
        adder,
        multiplier,
        input_pe,
        output_pe,
    ]
    s = (
        "digraph {\n\tnode [shape=box]\n\t"
        + "adder"
        + ' [label=<<TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">'
        + '<TR><TD PORT="in0">0</TD>'
        + '<TD ROWSPAN="2"><B>adder</B></TD>'
        + '<TD ROWSPAN="2" PORT="out0">0</TD></TR>'
        + '<TR><TD PORT="in1">1</TD></TR>'
        + '</TABLE>> fillcolor="#00B9E7" fontname="DejaVu Serif" style=filled]\n}'
    )
    assert adder._digraph().source in (s, s + "\n")

    # Extract zero-length memory variables
    direct_conn, mvs = mvs.split_on_length()

    # Create Memories from the memory variables
    memories: list[Memory] = [
        Memory(pc) for pc in mvs.split_on_ports(read_ports=1, write_ports=1)
    ]
    assert len(memories) == 1

    for i, memory in enumerate(memories):
        memory.set_entity_name(f"MEM{i}")
        s = (
            "digraph {\n\tnode [shape=box]\n\tMEM0"
            + ' [label=<<TABLE BORDER="0" CELLBORDER="1"'
            + ' CELLSPACING="0" CELLPADDING="4">'
            + '<TR><TD PORT="in0">0</TD>'
            + f"<TD><B>MEM0</B><BR/>: (RAM, {len(mvs)} cells)</TD>"
            + '<TD PORT="out0">0</TD></TR>'
            + '</TABLE>> fillcolor="#00CFB5" fontname="DejaVu Serif" '
            + "style=filled]\n}"
        )
        assert memory._digraph().source in (s, s + "\n")
        assert memory.schedule_time == 18
        unassigned_architecture = Architecture(
            processing_elements, memories, direct_interconnects=direct_conn
        )
        assert f": (RAM, {len(mvs)} cells)" in unassigned_architecture._digraph().source
        # Smoke test
        memory.show_content()
        assert not memory.is_assigned
        memory.assign()
        assert memory.is_assigned
        assert len(memory._assignment) == 4
        assert ": (RAM, 4 cells)" in memory._digraph().source

        # Smoke test
        memory.show_content()

    # Set invalid name
    with pytest.raises(ValueError, match=r"32 is not a valid VHDL identifier"):
        adder.set_entity_name("32")
    assert adder.entity_name == "adder"
    assert repr(adder) == "adder"

    # Smoke test
    adder.show_content()

    # Create architecture from
    architecture = Architecture(
        processing_elements, memories, direct_interconnects=direct_conn
    )

    assert architecture.direct_interconnects == direct_conn

    # Graph representation
    # Parts are non-deterministic, but this first part seems OK
    s = "digraph {\n\tnode [shape=box]\n\t"
    assert architecture._digraph().source.startswith(s)
    assert architecture._digraph(cluster=False).source.startswith(s)
    assert ": (RAM, 4 cells)" in architecture._digraph().source
    assert architecture.schedule_time == 18

    for pe in processing_elements:
        assert pe.schedule_time == 18

    assert architecture.resource_from_name("adder") == adder

    assert architecture.get_interconnects_for_memory("MEM0") == (
        [{(adder, 0): 2, (multiplier, 0): 2, (input_pe, 0): 1}],
        [{(adder, 0): 1, (adder, 1): 3, (multiplier, 0): 4}],
    )
    assert architecture.get_interconnects_for_pe("adder") == (
        [
            {(multiplier, 0): 2, (memory, 0): 1, (adder, 0): 1},
            {(memory, 0): 3, (multiplier, 0): 1},
        ],
        [{(adder, 0): 1, (output_pe, 0): 1, (memory, 0): 2, (multiplier, 0): 1}],
    )

    edge_set: set[tuple[str, int, str, int]] = set()
    for pe in architecture.processing_elements:
        inputs, outputs = architecture.get_interconnects_for_pe(pe)

        for input_port, sources in enumerate(inputs):
            for source, source_port in sources:
                edge_set.add(
                    (source.entity_name, source_port, pe.entity_name, input_port)
                )

        for output_port, destinations in enumerate(outputs):
            for destination, destination_port in destinations:
                edge_set.add(
                    (
                        pe.entity_name,
                        output_port,
                        destination.entity_name,
                        destination_port,
                    )
                )

    expected_total_connections = len(edge_set)

    destination_fan_in: dict[tuple[str, int], int] = {}
    for _, _, destination_name, destination_port in edge_set:
        destination_key = (destination_name, destination_port)
        destination_fan_in[destination_key] = (
            destination_fan_in.get(destination_key, 0) + 1
        )

    expected_multiplexed_connections = sum(
        fan_in for fan_in in destination_fan_in.values() if fan_in > 1
    )

    assert architecture.get_multiplexer_input_count() == expected_total_connections
    assert (
        architecture.get_multiplexer_input_count(multiplexed_only=True)
        == expected_multiplexed_connections
    )


def test_architecture_not_unique_entity_names():
    pe_1 = ProcessingElement(
        ProcessCollection(
            [OperatorProcess(0, Addition(execution_time=1, latency=1))], 1
        ),
        entity_name="foo",
    )
    pe_2 = ProcessingElement(
        ProcessCollection(
            [OperatorProcess(0, Addition(execution_time=1, latency=1))], 1
        ),
        entity_name="foo",
    )
    with pytest.raises(
        ValueError, match=r"Entity names of processing elements needs to be unique."
    ):
        Architecture([pe_1, pe_2], [])

    mem_1 = Memory(
        ProcessCollection([MemoryProcess(0, [1])], 1),
        memory_type="RAM",
        entity_name="bar",
    )
    mem_2 = Memory(
        ProcessCollection([MemoryProcess(0, [1])], 1),
        memory_type="RAM",
        entity_name="bar",
    )
    with pytest.raises(
        ValueError, match=r"Entity names of memories needs to be unique."
    ):
        Architecture([], [mem_1, mem_2])


def test_move_process(schedule_direct_form_iir_lp_filter: Schedule):
    # Resources
    mvs = schedule_direct_form_iir_lp_filter.get_memory_variables()
    operations = schedule_direct_form_iir_lp_filter.get_operations()
    adders1, adders2 = operations.get_by_type_name(Addition.type_name()).split_on_ports(
        strategy="left_edge", total_ports=1
    )
    adders1 = [adders1]  # Fake two PEs needed for the adders
    adders2 = [adders2]  # Fake two PEs needed for the adders
    const_mults = operations.get_by_type_name(
        ConstantMultiplication.type_name()
    ).split_on_execution_time()
    inputs = operations.get_by_type_name(Input.type_name()).split_on_execution_time()
    outputs = operations.get_by_type_name(Output.type_name()).split_on_execution_time()

    # Create necessary processing elements
    processing_elements: list[ProcessingElement] = [
        ProcessingElement(operation, entity_name=f"pe{i}")
        for i, operation in enumerate(chain(adders1, adders2, const_mults))
    ]
    for i, pc in enumerate(inputs):
        processing_elements.append(ProcessingElement(pc, entity_name=f"input{i}"))
    for i, pc in enumerate(outputs):
        processing_elements.append(ProcessingElement(pc, entity_name=f"output{i}"))

    # Extract zero-length memory variables
    direct_conn, mvs = mvs.split_on_length()

    # Create Memories from the memory variables (split on length to get two memories)
    memories: list[Memory] = [
        Memory(pc, entity_name=f"mem{i}") for i, pc in enumerate(mvs.split_on_length(6))
    ]

    # Create architecture
    architecture = Architecture(
        processing_elements, memories, direct_interconnects=direct_conn
    )

    # Some movement that must work
    assert memories[1].collection.from_name("cmul3.0")
    architecture.move_process("cmul3.0", memories[1], memories[0])
    assert memories[0].collection.from_name("cmul3.0")

    assert memories[1].collection.from_name("in0.0")
    architecture.move_process("in0.0", memories[1], memories[0])
    assert memories[0].collection.from_name("in0.0")

    assert processing_elements[0].collection.from_name("add0")
    architecture.move_process("add0", processing_elements[0], processing_elements[1])
    assert processing_elements[1].collection.from_name("add0")

    # Processes leave the resources they have moved from
    with pytest.raises(KeyError):
        memories[1].collection.from_name("cmul3.0")
    with pytest.raises(KeyError):
        memories[1].collection.from_name("in0.0")
    with pytest.raises(KeyError):
        processing_elements[0].collection.from_name("add0")

    # Processes can only be moved when the source and destination process-types match
    with pytest.raises(TypeError, match=r"cmul3.0 not of type"):
        architecture.move_process("cmul3.0", memories[0], processing_elements[0])
    with pytest.raises(KeyError, match=r"invalid_name not in"):
        architecture.move_process("invalid_name", memories[0], processing_elements[1])


@pytest.mark.parametrize(
    ("read_conflict", "write_conflict"), [(True, False), (False, True), (True, True)]
)
def test_move_memory_process_with_temporary_port_conflicts(
    read_conflict, write_conflict
):
    sources = [Input() for _ in range(3)]
    outputs = [Output(source) for source in sources]
    starts = [0, 1, 0 if write_conflict else 2]
    reads = [4, 5, 4 if read_conflict else 6]
    input_pes = [
        ProcessingElement(ProcessCollection([OperatorProcess(t, op)], 8), f"in{i}")
        for i, (t, op) in enumerate(zip(starts, sources, strict=True))
    ]
    output_pes = [
        ProcessingElement(ProcessCollection([OperatorProcess(t, op)], 8), f"out{i}")
        for i, (t, op) in enumerate(zip(reads, outputs, strict=True))
    ]
    variables = [
        MemoryVariable(
            start, source.output(0), {output.input(0): read - start}, f"v{i}"
        )
        for i, (start, read, source, output) in enumerate(
            zip(starts, reads, sources, outputs, strict=True)
        )
    ]
    destination = Memory(
        ProcessCollection(variables[:2], 8), entity_name="destination", assign=True
    )
    source = Memory(
        ProcessCollection(variables[2:], 8), entity_name="source", assign=True
    )
    architecture = Architecture([*input_pes, *output_pes], [source, destination])

    architecture.move_process("v2", source, destination)

    assert not source.is_assigned
    assert not destination.is_assigned
    assert destination.input_count == destination.output_count == 1
    assert set(destination.port_assignment.values()) == {0}
    assert architecture.get_interconnects_for_memory(destination) == (
        [{(pe, 0): 1 for pe in input_pes}],
        [{(pe, 0): 1 for pe in output_pes}],
    )
    with pytest.raises(ValueError, match=r"concurrent .* declared"):
        destination.assign()

    architecture.move_process("v0", destination, source, assign=True)

    assert source.is_assigned
    assert destination.is_assigned
    assert architecture.get_interconnects_for_memory(destination) == (
        [{(pe, 0): 1 for pe in input_pes[1:]}],
        [{(pe, 0): 1 for pe in output_pes[1:]}],
    )
    assert architecture.get_interconnects_for_memory(source) == (
        [{(input_pes[0], 0): 1}],
        [{(output_pes[0], 0): 1}],
    )


def test_resource_errors(precedence_sfg_delays):
    precedence_sfg_delays.set_latency_of_type_name(Addition.type_name(), 1)
    precedence_sfg_delays.set_latency_of_type_name(
        ConstantMultiplication.type_name(), 3
    )
    precedence_sfg_delays.set_execution_time_of_type_name(Addition.type_name(), 1)
    precedence_sfg_delays.set_execution_time_of_type_name(
        ConstantMultiplication.type_name(), 1
    )

    schedule = Schedule(precedence_sfg_delays, scheduler=ASAPScheduler())
    operations = schedule.get_operations()
    additions = operations.get_by_type_name(Addition.type_name())
    with pytest.raises(
        ValueError, match=r"Cannot map ProcessCollection to single ProcessingElement"
    ):
        ProcessingElement(additions)

    mv = schedule.get_memory_variables()
    with pytest.raises(
        ValueError,
        match=(
            r"If total_ports is unset, both read_ports and write_ports must be provided."
        ),
    ):
        Memory(mv, read_ports=1)
    with pytest.raises(
        ValueError, match=re.escape("Total ports (2) less then read ports (6)")
    ):
        Memory(mv, read_ports=6, total_ports=2)
    with pytest.raises(
        ValueError, match=re.escape("Total ports (6) less then write ports (7)")
    ):
        Memory(mv, read_ports=6, write_ports=7, total_ports=6)
    with pytest.raises(ValueError, match=r"At least 4 read ports required"):
        Memory(mv, read_ports=1, write_ports=1)
    with pytest.raises(ValueError, match=r"At least 5 write ports required"):
        Memory(mv, read_ports=6, write_ports=1)
    with pytest.raises(ValueError, match=r"At least 9 total ports required"):
        Memory(mv, read_ports=6, write_ports=5, total_ports=6)
    with pytest.raises(
        ValueError, match=r"memory_type must be 'RAM' or 'register', not 'foo'"
    ):
        Memory(mv, read_ports=6, write_ports=5, total_ports=6, memory_type="foo")
