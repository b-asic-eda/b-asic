"""Integer arithmetic, boolean widening, and existing VHDL pipelines."""

import pytest

from b_asic import Addition, AddSub, Constant, Input, Output, SignalType, Subtraction
from b_asic.architecture import Architecture, Memory, ProcessingElement
from b_asic.code_printer import VhdlPrinter
from b_asic.data_type import DataType, NumRepresentation
from b_asic.process import MemoryVariable, OperatorProcess
from b_asic.quantization import OverflowMode
from b_asic.resources import ProcessCollection
from test.unit.test_multiport_codegen import simulate


def integer_architecture(cls, latency=0, storage="RAM", **scales):
    """Share arithmetic across boolean and integer operands, including RAM reads."""
    period = 8 + latency
    flag = Input(signal_type=SignalType.BOOLEAN)
    a = Input(signal_type=SignalType.INTEGER)
    b = Input(signal_type=SignalType.INTEGER)
    kwargs = {"latency": latency, "execution_time": 1, **scales}
    if cls is AddSub:
        first = cls(True, flag, a, **kwargs)
        second = cls(False, a, b, **kwargs)
    else:
        first = cls(flag, a, **kwargs)
        second = cls(a, b, **kwargs)
    outputs = [Output(first), Output(second)]
    operations = [flag, a, b, first, second, *outputs]
    for index, operation in enumerate(operations):
        operation.graph_id = f"op{index}"

    def collection(items):
        return ProcessCollection(items, period, cyclic=True)

    pes = [
        ProcessingElement(collection([OperatorProcess(time, op)]), entity_name=name)
        for op, time, name in [
            (flag, 0, "flag"),
            (a, 0, "source_a"),
            (b, 1, "source_b"),
            (outputs[0], 2 + latency, "first_output"),
            (outputs[1], 3 + latency, "second_output"),
        ]
    ]
    pes.append(
        ProcessingElement(
            collection([OperatorProcess(2, first), OperatorProcess(3, second)]),
            entity_name="arithmetic",
        )
    )
    memories = [
        Memory(
            collection([MemoryVariable(0, flag.output(0), {first.input(0): 2})]),
            memory_type=storage,
            entity_name="flags",
            assign=True,
        ),
        Memory(
            collection(
                [
                    MemoryVariable(
                        0, a.output(0), {first.input(1): 2, second.input(0): 3}
                    ),
                    MemoryVariable(1, b.output(0), {second.input(1): 2}),
                ]
            ),
            entity_name="integers",
            read_ports=2,
            write_ports=1,
            assign=True,
        ),
    ]
    direct = collection(
        [
            MemoryVariable(2 + latency, first.output(0), {outputs[0].input(0): 0}),
            MemoryVariable(3 + latency, second.output(0), {outputs[1].input(0): 0}),
        ]
    )
    return Architecture(pes, memories, "integer_design", direct_interconnects=direct)


@pytest.mark.parametrize("bits", [0, -1, True, 2.5, None])
def test_invalid_integer_width(bits):
    with pytest.raises(ValueError, match="integer_bits"):
        VhdlPrinter(dt=DataType(12), integer_bits=bits)


@pytest.mark.vhdl
@pytest.mark.parametrize("cls", [Addition, Subtraction, AddSub])
@pytest.mark.parametrize("latency", [0, 1, 3])
@pytest.mark.parametrize(
    ("centralized", "registered"), [(False, False), (True, False), (True, True)]
)
@pytest.mark.parametrize("storage", ["RAM", "register"])
def test_integer_arithmetic_roundtrip(
    tmp_path, cls, latency, centralized, registered, storage
):
    _integer_roundtrip(
        tmp_path, cls, latency, centralized, storage, registered=registered
    )


def _integer_roundtrip(
    tmp_path,
    cls,
    latency=0,
    centralized=True,
    storage="RAM",
    *,
    registered=False,
    split=None,
    a=-3,
    b=2,
    overflow=OverflowMode.WRAPPING,
    integer_signed=True,
    **scales,
):
    arch = integer_architecture(cls, latency, storage, **scales)
    printer = VhdlPrinter(
        dt=DataType((2, 10), overflow_mode=overflow),
        integer_bits=7,
        integer_signed=integer_signed,
    )
    printer.print(
        arch=arch,
        path=tmp_path,
        centralize_control=centralized,
        pipeline_control=registered,
        pe_registers={} if split is None else {"arithmetic": split},
    )
    code = (tmp_path / "integer_design.vhdl").read_text()
    vhdl_type = "signed" if integer_signed else "unsigned"
    assert f"{vhdl_type}(resize(unsigned'(0 => flags_0_out), 7))" in code
    assert "source_a_0_in : in std_logic_vector(6 downto 0)" in code
    assert "flag_0_in : in std_logic" in code
    assert printer.bits == 12
    assert printer.integer_bits == 7
    assert printer.integer_signed is integer_signed

    def expected(x, y, subtract):
        x >>= scales.get("in0_scale", 0)
        y >>= scales.get("in1_scale", 0)
        result = ((x - y) if subtract else (x + y)) % 128
        if integer_signed and result >= 64:
            result -= 128
        return result >> scales.get("out0_scale", 0)

    first_result = expected(1, a, cls is Subtraction)
    second_result = expected(a, b, cls is not Addition)
    tb = f"""
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
entity tb is end;
architecture sim of tb is
signal clk : std_logic := '0';
signal rst : std_logic := '1';
signal en : std_logic := '0';
signal first_result, second_result : std_logic_vector(6 downto 0);
begin
dut: entity work.integer_design port map (
    clk => clk, rst => rst, en => en,
    flag_0_in => '1',
    source_a_0_in => std_logic_vector(to_{vhdl_type}({a}, 7)),
    source_b_0_in => std_logic_vector(to_{vhdl_type}({b}, 7)),
    first_output_0_out => first_result,
    second_output_0_out => second_result);
process begin
    wait for 5 ns; clk <= '1'; wait for 5 ns; clk <= '0';
    rst <= '0'; en <= '1';
    for frame in 0 to 2 loop
        for cycle in 0 to {arch.schedule_time - 1} loop
            wait for 5 ns;
            if frame > 0 then
                if cycle = {2 + latency} then
                    assert {vhdl_type}(first_result) = {first_result}
                        report "Boolean operand or first pipeline result incorrect" severity failure;
                end if;
                if cycle = {3 + latency} then
                    assert {vhdl_type}(second_result) = {second_result}
                        report "Integer arithmetic or control pipeline incorrect" severity failure;
                end if;
            end if;
            if cycle = 3 then
                en <= '0'; clk <= '1'; wait for 5 ns; clk <= '0';
                wait for 5 ns; en <= '1'; wait for 5 ns;
            end if;
            clk <= '1'; wait for 5 ns; clk <= '0';
        end loop;
    end loop;
    report "PASS"; std.env.stop; wait;
end process;
end;
"""
    simulate(tmp_path, printer.get_compile_order(arch), tb)


@pytest.mark.vhdl
@pytest.mark.parametrize("cls", [Addition, Subtraction, AddSub])
@pytest.mark.parametrize("split", [(0, 3), (1, 2), (3, 0)])
def test_integer_register_splits(tmp_path, cls, split):
    _integer_roundtrip(tmp_path, cls, latency=3, split=split, registered=True)


@pytest.mark.vhdl
@pytest.mark.parametrize("cls", [Addition, Subtraction, AddSub])
@pytest.mark.parametrize("overflow", [OverflowMode.WRAPPING, OverflowMode.SATURATION])
def test_integer_modulo_ignores_algorithm_overflow(tmp_path, cls, overflow):
    a, b = (60, 20) if cls is Addition else (-64, 1)
    _integer_roundtrip(tmp_path, cls, latency=1, a=a, b=b, overflow=overflow)


@pytest.mark.vhdl
@pytest.mark.parametrize("cls", [Addition, Subtraction, AddSub])
@pytest.mark.parametrize(("a", "b"), [(100, 70), (0, 127)])
def test_unsigned_integer_modulo(tmp_path, cls, a, b):
    _integer_roundtrip(
        tmp_path,
        cls,
        latency=3,
        a=a,
        b=b,
        integer_signed=False,
        registered=True,
        overflow=OverflowMode.SATURATION,
    )


@pytest.mark.vhdl
@pytest.mark.parametrize("cls", [Addition, Subtraction, AddSub])
@pytest.mark.parametrize("integer_signed", [False, True])
def test_integer_wraps_before_output_shift(tmp_path, cls, integer_signed):
    a, b = (100, 70) if not integer_signed else (63, -1)
    _integer_roundtrip(
        tmp_path,
        cls,
        latency=1,
        a=a,
        b=b,
        integer_signed=integer_signed,
        out0_scale=1,
    )


@pytest.mark.vhdl
@pytest.mark.parametrize("integer_signed", [False, True])
@pytest.mark.parametrize("value", [-100, 100, True])
def test_integer_constants_wrap(tmp_path, integer_signed, value):
    source = Constant(value, signal_type=SignalType.INTEGER)
    source.graph_id = "constant0"
    sink = Output(source)
    sink.graph_id = "out0"
    pes = [
        ProcessingElement(
            ProcessCollection([OperatorProcess(0, operation)], 2), entity_name=name
        )
        for operation, name in [(source, "constant_value"), (sink, "result_value")]
    ]
    direct = ProcessCollection(
        [MemoryVariable(0, source.output(0), {sink.input(0): 0})], 2
    )
    arch = Architecture(pes, [], "constant_design", direct_interconnects=direct)
    printer = VhdlPrinter(
        dt=DataType((2, 10), overflow_mode=OverflowMode.SATURATION),
        integer_bits=7,
        integer_signed=integer_signed,
    )
    printer.print(arch=arch, path=tmp_path)
    expected = int(value) % 128
    if integer_signed and expected >= 64:
        expected -= 128
    kind = "signed" if integer_signed else "unsigned"
    simulate(
        tmp_path,
        printer.get_compile_order(arch),
        f"""
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
entity tb is end;
architecture sim of tb is
signal clk : std_logic := '0';
signal result_value : std_logic_vector(6 downto 0);
begin
dut: entity work.constant_design port map (
    clk => clk, rst => '1', en => '1', result_value_0_out => result_value);
process begin
    wait for 5 ns; clk <= '1'; wait for 5 ns;
    assert {kind}(result_value) = {expected} report "Integer constant did not wrap" severity failure;
    report "PASS"; std.env.stop; wait;
end process;
end;
""",
    )


@pytest.mark.vhdl
@pytest.mark.parametrize("cls", [Addition, Subtraction, AddSub])
@pytest.mark.parametrize("scale", ["in0_scale", "in1_scale", "out0_scale"])
def test_integer_scaling(tmp_path, cls, scale):
    _integer_roundtrip(tmp_path, cls, latency=1, **{scale: 1})


@pytest.mark.parametrize(
    "dt",
    [
        DataType((3, 9), is_complex=True),
        DataType((8, 23), num_repr=NumRepresentation.FLOATING_POINT),
    ],
)
def test_integer_format_independent_of_algorithm(dt):
    arch = integer_architecture(Addition)
    code = VhdlPrinter(
        dt=dt, vhdl_2008=True, integer_bits=11
    ).print_ProcessingElement_integer(
        next(pe for pe in arch.processing_elements if pe.entity_name == "arithmetic")
    )
    assert "p_0_in : in signed(10 downto 0)" in code
    assert "op_0.re" not in code
    assert "sfixed" not in code
