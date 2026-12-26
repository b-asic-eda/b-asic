"""Sign operations and compare-and-exchange across numeric formats."""

from itertools import product

import pytest

from b_asic import (
    AbsNeg,
    AbsNegMode,
    Absolute,
    AddSubMinMax,
    AddSubMinMaxMode,
    Comparator,
    ComplexConjugate,
    CopySign,
    ImaginaryMultiplication,
    Input,
    Max,
    Min,
    Negation,
    SignalType,
)
from b_asic.architecture import ProcessingElement
from b_asic.code_printer import VhdlPrinter
from b_asic.data_type import DataType, NumRepresentation
from b_asic.process import OperatorProcess
from b_asic.quantization import OverflowMode
from b_asic.resources import ProcessCollection
from test.unit.test_multiport_codegen import simulate
from test.unit.test_vhdl_floating_point_comparisons import floating_value

OPERATIONS = [Negation, ComplexConjugate, CopySign, Absolute, Min, Max, Comparator]
BINARY = {CopySign, Min, Max, Comparator}


def addsubminmax_pe(latency):
    processes = []
    for i, mode in enumerate(AddSubMinMaxMode):
        op = AddSubMinMax(
            mode,
            latency=latency,
            execution_time=1,
            in0_scale=int(latency and mode == AddSubMinMaxMode.MIN),
            in1_scale=int(latency and mode == AddSubMinMaxMode.MAX),
            out0_scale=int(
                latency and mode in (AddSubMinMaxMode.SUB, AddSubMinMaxMode.MIN)
            ),
        )
        op.graph_id = f"addsubminmax{i}"
        processes.append(OperatorProcess(i, op))
    return ProcessingElement(ProcessCollection(processes, 4), entity_name="dut")


def test_addsubminmax_unsupported_formats():
    pe = addsubminmax_pe(0)
    with pytest.raises(ValueError, match="complex"):
        VhdlPrinter(dt=DataType((2, 2), is_complex=True)).print_ProcessingElement(pe)
    with pytest.raises(NotImplementedError, match="fixed-point"):
        VhdlPrinter(
            dt=DataType((5, 10), num_repr=NumRepresentation.FLOATING_POINT)
        ).print_ProcessingElement(pe)


@pytest.mark.vhdl
@pytest.mark.parametrize("latency", [0, 1])
@pytest.mark.parametrize("package", [False, True])
def test_shared_addsubminmax(tmp_path, latency, package):
    """Exhaust all signed four-bit pairs, including overflowing differences."""
    dt = DataType((2, 2), overflow_mode=OverflowMode.SATURATION)
    printer = VhdlPrinter(dt=dt, vhdl_2008=package)
    code = printer.print_ProcessingElement(addsubminmax_pe(latency))
    assert code.count(" + ") == 1
    (tmp_path / "dut.vhdl").write_text(code)
    result_bits = "to_slv(y)" if package else "std_logic_vector(y)"
    checks = []
    for a, b in product(range(-8, 8), repeat=2):
        results = (
            (a + b, (a - b) >> 1, min(a >> 1, b) >> 1, max(a, b >> 1))
            if latency
            else (a + b, a - b, min(a, b), max(a, b))
        )
        for i, value in enumerate(results):
            checks.append(
                f'a <= b"{a & 15:04b}"; b <= b"{b & 15:04b}"; '
                f'cnt <= b"{i:02b}"; wait for 1 ns;'
            )
            if latency:
                # The output shift is controlled one cycle after the operands.
                checks.append(
                    f"""clk <= '1'; cnt <= b"{(i + 1) % 4:02b}"; wait for 1 ns; clk <= '0';"""
                )
            expected = max(-8, min(7, value))
            checks.append(
                f'assert {result_bits} = b"{expected & 15:04b}" report "mode {i}, inputs {a}, {b}" severity failure;'
            )
    simulate(
        tmp_path,
        ["dut.vhdl"],
        f"""library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use ieee.fixed_pkg.all;
entity tb is end;
architecture sim of tb is
    signal clk : std_logic := '0';
    signal cnt : unsigned(1 downto 0);
    signal a, b, y : {"sfixed(1 downto -2)" if package else "signed(3 downto 0)"};
begin
    dut : entity work.dut port map (clk, '1', cnt, a, b, y);
    process begin
        {chr(10).join(checks)}
        report "PASS";
        wait;
    end process;
end;
""",
    )


@pytest.mark.vhdl
@pytest.mark.parametrize("kind", ["fixed", "float", "integer"])
def test_shared_absneg(tmp_path, kind):
    floating = kind == "float"
    integer = kind == "integer"
    dt = (
        DataType((4, 3), num_repr=NumRepresentation.FLOATING_POINT)
        if floating
        else DataType((4, 4))
    )
    printer = VhdlPrinter(dt=dt, integer_bits=8)
    x = Input(signal_type=SignalType.INTEGER if integer else SignalType.ALGORITHM)
    processes = []
    for i, mode in enumerate(AbsNegMode):
        op = AbsNeg(mode, x, latency=0, execution_time=1)
        op.graph_id = f"absneg{i}"
        processes.append(OperatorProcess(i, op))
    pe = ProcessingElement(ProcessCollection(processes, 4), entity_name="dut")
    code = (
        printer.print_ProcessingElement_integer(pe)
        if integer
        else printer.print_ProcessingElement(pe)
    )
    (tmp_path / "dut.vhdl").write_text(code)
    checks = []
    for raw in (0, 3, 128, 253):
        magnitude = raw & 127 if floating else abs(raw if raw < 128 else raw - 256)
        negative = raw ^ 128 if floating else -raw
        negabs = magnitude | 128 if floating else -magnitude
        for i, expected in enumerate((negative, magnitude, negabs)):
            checks.append(
                f'a <= b"{raw:08b}"; cnt <= b"{i:02b}"; wait for 1 ns; '
                f'assert y = b"{expected & 255:08b}" severity failure;'
            )
    simulate(
        tmp_path,
        ["dut.vhdl"],
        f"""library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
entity tb is end;
architecture sim of tb is
    signal cnt : unsigned(1 downto 0);
    signal a, y : {"std_logic_vector" if floating else "signed"}(7 downto 0);
begin
    dut : entity work.dut port map ('0', '1', cnt, a, y);
    process begin
        {chr(10).join(checks)}
        report "PASS";
        wait;
    end process;
end;
""",
    )


def fixed_result(cls, a, b):
    if cls is Negation:
        return [-a]
    if cls is ComplexConjugate:
        return [a]
    if cls is CopySign:
        return [-abs(a) if b < 0 else abs(a)]
    if cls is Absolute:
        return [abs(a)]
    if cls is Min:
        return [min(a, b)]
    if cls is Max:
        return [max(a, b)]
    return [min(a, b), max(a, b)]


@pytest.mark.vhdl
@pytest.mark.parametrize("cls", OPERATIONS)
@pytest.mark.parametrize("signed", [False, True])
@pytest.mark.parametrize("package", [False, True])
@pytest.mark.parametrize("overflow", [OverflowMode.WRAPPING, OverflowMode.SATURATION])
def test_real_fixed_sign_and_order(tmp_path, cls, signed, package, overflow):
    dt = DataType((2, 2), is_signed=signed, overflow_mode=overflow)
    low, high = (-8, 7) if signed else (0, 15)
    values = range(low, high + 1)
    pairs = product(values, values) if cls in BINARY else ((a, 0) for a in values)
    cases = []
    for a, b in pairs:
        expected = fixed_result(cls, a, b)
        if overflow == OverflowMode.SATURATION:
            expected = [max(low, min(high, value)) for value in expected]
        cases.append(([a, b] if cls in BINARY else [a], expected))
    check_operation(tmp_path, cls, dt, package, cases)


@pytest.mark.vhdl
@pytest.mark.parametrize("cls", [Negation, ComplexConjugate, ImaginaryMultiplication])
@pytest.mark.parametrize("signed", [False, True])
@pytest.mark.parametrize("package", [False, True])
@pytest.mark.parametrize("overflow", [OverflowMode.WRAPPING, OverflowMode.SATURATION])
def test_complex_fixed_signs(tmp_path, cls, signed, package, overflow):
    dt = DataType((2, 2), is_signed=signed, is_complex=True, overflow_mode=overflow)
    low, high = (-8, 7) if signed else (0, 15)
    cases = []
    for a, b in product(range(low, high + 1), repeat=2):
        result = (-a if cls is Negation else a, -b)
        if cls is ImaginaryMultiplication:
            result = (-b, a)
        if overflow == OverflowMode.SATURATION:
            result = tuple(max(low, min(high, value)) for value in result)
        cases.append(([(a, b)], [result]))
    check_operation(tmp_path, cls, dt, package, cases)


@pytest.mark.vhdl
@pytest.mark.parametrize("cls", OPERATIONS)
def test_pipelined_sign_and_order(tmp_path, cls):
    dt = DataType((2, 2), overflow_mode=OverflowMode.SATURATION)
    pairs = (
        product([-8, -1, 0, 7], repeat=2)
        if cls in BINARY
        else ((a, 0) for a in [-8, -1, 0, 7])
    )
    cases = [
        (
            [a, b] if cls in BINARY else [a],
            [max(-8, min(7, value)) for value in fixed_result(cls, a, b)],
        )
        for a, b in pairs
    ]
    check_operation(tmp_path, cls, dt, True, cases, latency=3)


@pytest.mark.vhdl
@pytest.mark.parametrize("signed", [False, True])
@pytest.mark.parametrize("bits", [1, 5, 11])
def test_integer_negation_wraps(tmp_path, signed, bits):
    low = -(1 << (bits - 1)) if signed else 0
    high = (1 << (bits - int(signed))) - 1
    values = [low, high, 0, 1 if high else low]
    # Algorithm saturation and floating-point format must not affect integer wrap.
    dt = DataType(
        (5, 10),
        num_repr=NumRepresentation.FLOATING_POINT,
        overflow_mode=OverflowMode.SATURATION,
    )
    cases = [([a], [-a]) for a in values]
    check_operation(tmp_path, Negation, dt, False, cases, integer=(bits, signed))


@pytest.mark.vhdl
@pytest.mark.parametrize("cls", OPERATIONS)
@pytest.mark.parametrize("package", [False, True])
@pytest.mark.parametrize("wl", [(4, 6), (8, 23)])
def test_real_float_sign_and_order(tmp_path, cls, package, wl):
    dt = DataType(wl, num_repr=NumRepresentation.FLOATING_POINT)
    sign = 1 << (dt.bits - 1)
    infinity = ((1 << wl[0]) - 1) << wl[1]
    one = ((1 << (wl[0] - 1)) - 1) << wl[1]
    positives = [0, 1, (1 << wl[1]) - 1, one - 1, one, one + 1, infinity - 1, infinity]
    if cls not in {Min, Max, Comparator}:
        positives.append(infinity | 7)  # Sign operations preserve NaN payload bits.
    values = positives + [value | sign for value in positives]
    pairs = product(values, values) if cls in BINARY else ((a, 0) for a in values)
    cases = []
    for a, b in pairs:
        if cls is Negation:
            expected = [a ^ sign]
        elif cls is ComplexConjugate:
            expected = [a]
        elif cls is CopySign:
            expected = [(a & (sign - 1)) | (b & sign)]
        elif cls is Absolute:
            expected = [a & (sign - 1)]
        else:
            a_value, b_value = floating_value(a, wl), floating_value(b, wl)
            if cls is Min:
                expected = [a if a_value <= b_value else b]
            elif cls is Max:
                expected = [a if a_value >= b_value else b]
            else:
                expected = [a, b] if a_value <= b_value else [b, a]
        cases.append(([a, b] if cls in BINARY else [a], expected))
    check_operation(tmp_path, cls, dt, package, cases)


@pytest.mark.vhdl
@pytest.mark.parametrize("cls", [Negation, ComplexConjugate, ImaginaryMultiplication])
@pytest.mark.parametrize("package", [False, True])
def test_complex_float_package_signs(tmp_path, cls, package):
    dt = DataType((4, 6), num_repr=NumRepresentation.FLOATING_POINT, is_complex=True)
    sign = 1 << (dt.bits - 1)
    values = [0, sign, 1, 960, 967, 1984, 1991]
    cases = []
    for a, b in product(values, repeat=2):
        result = (a ^ sign if cls is Negation else a, b ^ sign)
        if cls is ImaginaryMultiplication:
            result = (b ^ sign, a)
        cases.append(([(a, b)], [result]))
    check_operation(tmp_path, cls, dt, package, cases)


@pytest.mark.vhdl
@pytest.mark.parametrize("package", [False, True])
def test_wide_fixed_saturation(tmp_path, package):
    dt = DataType((8, 60), overflow_mode=OverflowMode.SATURATION)
    minimum = -(1 << (dt.bits - 1))
    check_operation(
        tmp_path, Absolute, dt, package, [([minimum], [-minimum - 1]), ([-1], [1])]
    )


def check_operation(
    tmp_path, cls, dt, package, cases, latency=0, integer=None, **options
):
    printer = VhdlPrinter(
        dt=dt,
        vhdl_2008=package,
        integer_bits=integer[0] if integer else 32,
        integer_signed=integer[1] if integer else True,
    )
    kind = SignalType.INTEGER if integer else SignalType.ALGORITHM
    inputs = [Input(signal_type=kind) for _ in cases[0][0]]
    operation = cls(*inputs, latency=latency, execution_time=1, **options)
    operation.graph_id = "operation0"
    pe = ProcessingElement(
        ProcessCollection([OperatorProcess(0, operation)], 8), entity_name="dut"
    )
    code = (
        printer.print_ProcessingElement_integer(pe)
        if integer
        else printer.print_ProcessingElement(pe)
    )
    (tmp_path / "dut.vhdl").write_text(code)
    sources = []
    if dt.is_complex:
        (tmp_path / "types.vhdl").write_text(printer.print_types())
        sources.append("types.vhdl")
    sources.append("dut.vhdl")
    dtype = printer._dt.for_signal_type(kind)
    bits = dtype.bits
    mask = (1 << bits) - 1

    def scalar(value):
        word = f'std_logic_vector\'(b"{value & mask:0{bits}b}")'
        if not package:
            return f"{dtype.scalar_type_str.split('(')[0]}({word})"
        if dt.num_repr == NumRepresentation.FLOATING_POINT:
            return f"to_float({word}, {dt.exp_bits}, {dt.man_bits})"
        function = "to_sfixed" if dt.is_signed else "to_ufixed"
        return f"{function}({word}, {dt.int_bits - 1}, {-dt.frac_bits})"

    def value(raw):
        return (
            f"(re => {scalar(raw[0])}, im => {scalar(raw[1])})"
            if dt.is_complex
            else scalar(raw)
        )

    checks = []
    for arguments, expected in cases:
        checks.extend(f"a{i} <= {value(raw)};" for i, raw in enumerate(arguments))
        if latency:
            checks.extend(
                ["clk <= '0'; wait for 1 ns; clk <= '1'; wait for 1 ns;"] * latency
            )
        else:
            checks.append("wait for 1 ns;")
        for port, raw in enumerate(expected):
            components = (
                [(".re", raw[0]), (".im", raw[1])] if dt.is_complex else [("", raw)]
            )
            for field, component in components:
                expression = (
                    f"to_slv(result{port}{field})"
                    if package
                    else f"std_logic_vector(result{port}{field})"
                )
                checks.append(
                    f'assert {expression} = b"{component & mask:0{bits}b}" report "{type(operation).__name__} output {port}{field}" severity failure;'
                )
    declarations = [f"signal a{i} : {dtype.type_str};" for i in range(len(inputs))]
    declarations += [
        f"signal result{i} : {dtype.type_str};" for i in range(operation.output_count)
    ]
    mapping = [f"p_{i}_in => a{i}" for i in range(len(inputs))] + [
        f"p_{i}_out => result{i}" for i in range(operation.output_count)
    ]
    simulate(
        tmp_path,
        sources,
        f"""library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use ieee.fixed_pkg.all;
use ieee.float_pkg.all;
{"use work.types.all;" if dt.is_complex else ""}
entity tb is end;
architecture sim of tb is
    {chr(10).join(declarations)}
    signal clk : std_logic := '0';
begin
    dut : entity work.dut port map (
        clk => clk, en => '1', schedule_cnt => "000", {", ".join(mapping)});
    process begin
        {chr(10).join(checks)}
        report "PASS";
        wait;
    end process;
end;
""",
    )
