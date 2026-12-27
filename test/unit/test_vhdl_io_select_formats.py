"""Bit-preserving I/O, external memory access, and selection across formats."""

import pytest

from b_asic import (
    ConditionalSwap,
    ConstantSelect,
    ConstantSemiSelect,
    Input,
    MemoryRead,
    MemoryWrite,
    Output,
    Select,
    SignalType,
)
from b_asic.architecture import ProcessingElement
from b_asic.code_printer import VhdlPrinter
from b_asic.data_type import DataType, NumRepresentation
from b_asic.process import OperatorProcess
from b_asic.quantization import OverflowMode, QuantizationMode
from b_asic.resources import ProcessCollection
from test.unit.test_multiport_codegen import simulate


def make_pe(operations, name):
    for i, (_, operation) in enumerate(operations):
        operation.graph_id = f"{name}{i}"
    return ProcessingElement(
        ProcessCollection([OperatorProcess(time, op) for time, op in operations], 8),
        entity_name=name,
    )


def write_pe(tmp_path, printer, pe):
    filename = f"{pe.entity_name}.vhdl"
    (tmp_path / filename).write_text(printer.print_ProcessingElement(pe))
    return filename


@pytest.mark.vhdl
@pytest.mark.parametrize("package", [False, True])
@pytest.mark.parametrize("complex_data", [False, True])
@pytest.mark.parametrize(
    ("input_wl", "wl", "output_wl", "signed", "overflow", "samples"),
    [
        (
            (1, 7),
            (1, 15),
            (1, 15),
            True,
            OverflowMode.WRAPPING,
            [(64, 0x4000), (-64, -0x4000)],
        ),
        (
            (1, 7),
            (2, 8),
            (2, 7),
            False,
            OverflowMode.WRAPPING,
            [(192, 192), (255, 255)],
        ),
        # Drop two fractional bits towards zero, then wrap to four signed bits.
        ((4, 4), (4, 4), (2, 2), True, OverflowMode.WRAPPING, [(-7, -1), (36, -7)]),
        # Exercise both saturation rails beyond the VHDL integer range.
        (
            (42, 0),
            (42, 0),
            (36, 0),
            True,
            OverflowMode.SATURATION,
            [(1 << 40, (1 << 35) - 1), (-(1 << 40), -(1 << 35)), (-3, -3)],
        ),
        (
            (34, 0),
            (34, 0),
            (32, 0),
            False,
            OverflowMode.SATURATION,
            [(1 << 32, (1 << 32) - 1), (5, 5)],
        ),
    ],
)
def test_fixed_point_io_values(
    tmp_path, package, complex_data, input_wl, wl, output_wl, signed, overflow, samples
):
    dt = DataType(
        wl,
        input_wl=input_wl,
        output_wl=output_wl,
        is_signed=signed,
        is_complex=complex_data,
        overflow_mode=overflow,
        quantization_mode=QuantizationMode.UNBIASED_MAGNITUDE_TRUNCATION,
    )
    printer = VhdlPrinter(dt=dt, vhdl_2008=package)
    source = Input()
    files = []
    if complex_data:
        (tmp_path / "types.vhdl").write_text(printer.print_types())
        files.append("types.vhdl")
    files.append(write_pe(tmp_path, printer, make_pe([(0, source)], "reader")))
    files.append(write_pe(tmp_path, printer, make_pe([(0, Output(source))], "writer")))
    parts = ["_re", "_im"] if complex_data else [""]
    declarations, reader_ports, writer_ports, checks = [], [], [], []
    for part in parts:
        declarations.extend(
            [
                f"signal stimulus{part} : std_logic_vector({dt.input_bits - 1} downto 0);",
                f"signal result{part} : std_logic_vector({dt.output_bits - 1} downto 0);",
            ]
        )
        reader_ports.append(f"p_0_in{part} => stimulus{part}")
        writer_ports.append(f"p_0_out{part} => result{part}")
    for i in range(len(samples)):
        assertions = []
        for offset, part in enumerate(parts):
            raw, expected = samples[(i + offset) % len(samples)]
            checks.append(
                f'stimulus{part} <= "{raw % (1 << dt.input_bits):0{dt.input_bits}b}";'
            )
            assertions.append(
                f'assert result{part} = "{expected % (1 << dt.output_bits):0{dt.output_bits}b}" severity failure;'
            )
        checks.extend(["wait for 1 ns;", *assertions])
    simulate(
        tmp_path,
        files,
        f"""
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use ieee.fixed_pkg.all;
{"use work.types.all;" if complex_data else ""}
entity tb is end;
architecture sim of tb is
    signal sample : {printer._dt.type_str};
    {chr(10).join(declarations)}
begin
    reader : entity work.reader port map (clk => '0', en => '1', schedule_cnt => "000",
        p_0_out => sample, {", ".join(reader_ports)});
    writer : entity work.writer port map (clk => '0', en => '1', schedule_cnt => "000",
        p_0_in => sample, {", ".join(writer_ports)});
    process begin
        {chr(10).join(checks)}
        report "PASS"; wait;
    end process;
end;
""",
    )


@pytest.mark.parametrize("operation", [Input, MemoryRead])
@pytest.mark.parametrize("input_wl", [(3, 6), (1, 8), (3, 8)])
def test_fixed_point_input_rejects_narrowing(operation, input_wl):
    printer = VhdlPrinter(dt=DataType((2, 7), input_wl=input_wl))
    reader = operation()
    with pytest.raises(ValueError, match="Fixed-point input word length"):
        printer.print_ProcessingElement(make_pe([(0, reader)], "reader"))


@pytest.mark.parametrize("output_wl", [(2, 9), (4, 7), (1, 8)])
def test_fixed_point_output_rejects_widening(output_wl):
    printer = VhdlPrinter(dt=DataType((2, 7), output_wl=output_wl))
    with pytest.raises(ValueError, match="Fixed-point output word length"):
        printer.print_ProcessingElement(make_pe([(0, Output(Input()))], "writer"))


@pytest.mark.vhdl
@pytest.mark.parametrize("memory", [False, True])
@pytest.mark.parametrize("package", [False, True])
@pytest.mark.parametrize("complex_data", [False, True])
@pytest.mark.parametrize("wl", [(4, 6), (8, 23)])
def test_floating_point_io_roundtrip(tmp_path, memory, package, complex_data, wl):
    printer = VhdlPrinter(
        dt=DataType(
            wl, num_repr=NumRepresentation.FLOATING_POINT, is_complex=complex_data
        ),
        vhdl_2008=package,
    )
    if memory:
        reads = [
            MemoryRead(3, memory_name="A", latency=2),
            MemoryRead(17, memory_name="B", latency=2),
        ]
        writes = [
            MemoryWrite(7, reads[0], memory_name="C"),
            MemoryWrite(8, reads[1], memory_name="C"),
        ]
        reader = make_pe([(0, reads[0]), (3, reads[1])], "reader")
        writer = make_pe([(2, writes[0]), (5, writes[1])], "writer")
    else:
        source = Input()
        reader = make_pe([(0, source)], "reader")
        writer = make_pe([(0, Output(source))], "writer")
    sources = []
    if complex_data:
        (tmp_path / "types.vhdl").write_text(printer.print_types())
        sources.append("types.vhdl")
    sources += [
        write_pe(tmp_path, printer, reader),
        write_pe(tmp_path, printer, writer),
    ]
    bits = printer.bits
    suffixes = ["_re", "_im"] if complex_data else [""]
    declarations = [f"signal sample : {printer._dt.type_str};"]
    declarations.extend(
        f"signal a{suffix}, b{suffix}, result{suffix} : std_logic_vector({bits - 1} downto 0);"
        for suffix in suffixes
    )
    reader_ports = ["p_0_out => sample"]
    writer_ports = ["p_0_in => sample"]
    for suffix in suffixes:
        if memory:
            reader_ports += [
                f"p_memory_0_0_in{suffix} => a{suffix}",
                f"p_memory_1_0_in{suffix} => b{suffix}",
            ]
            writer_ports += [f"p_memory_0_0_out{suffix} => result{suffix}"]
        else:
            reader_ports += [f"p_0_in{suffix} => a{suffix}"]
            writer_ports += [f"p_0_out{suffix} => result{suffix}"]
    if memory:
        declarations += [
            "signal read_a_enable, read_b_enable, write_enable : std_logic;",
            "signal write_address : std_logic_vector(3 downto 0);",
        ]
        reader_ports += [
            "p_memory_0_address => open",
            "p_memory_1_address => open",
            "p_memory_0_enable => read_a_enable",
            "p_memory_1_enable => read_b_enable",
        ]
        writer_ports += [
            "p_memory_0_address => write_address",
            "p_memory_0_enable => write_enable",
        ]
    sign = 1 << (bits - 1)
    infinity = ((1 << wl[0]) - 1) << wl[1]
    patterns = [
        0,
        sign,
        1,
        sign | 1,
        infinity,
        sign | infinity,
        infinity | 7,
        (1 << bits) - 1,
    ]
    checks = []
    for i in range(len(patterns)):
        for component, suffix in enumerate(suffixes):
            a = patterns[(i + component) % len(patterns)]
            b = patterns[(i + component + 3) % len(patterns)]
            checks.append(f'a{suffix} <= "{a:0{bits}b}"; b{suffix} <= "{b:0{bits}b}";')
        for cycle in [2, 5] if memory else [0]:
            checks += [f"schedule_cnt <= to_unsigned({cycle}, 3);", "wait for 1 ns;"]
            for component, suffix in enumerate(suffixes):
                expected = patterns[
                    (i + component + (3 if cycle == 5 else 0)) % len(patterns)
                ]
                checks.append(
                    f'assert result{suffix} = "{expected:0{bits}b}" severity failure;'
                )
            if memory:
                checks += [
                    "assert write_enable = '1' severity failure;",
                    f"assert unsigned(write_address) = {7 if cycle == 2 else 8} severity failure;",
                ]
    if memory:
        checks += [
            'schedule_cnt <= "000"; wait for 1 ns;',
            "assert read_a_enable = '1' and read_b_enable = '0' severity failure;",
            "en <= '0'; wait for 1 ns;",
            "assert read_a_enable = '0' and read_b_enable = '0' and write_enable = '0' severity failure;",
        ]
    simulate(
        tmp_path,
        sources,
        f"""library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use ieee.float_pkg.all;
{"use work.types.all;" if complex_data else ""}
entity tb is end;
architecture sim of tb is
    {chr(10).join(declarations)}
    signal schedule_cnt : unsigned(2 downto 0);
    signal en : std_logic := '1';
begin
    reader : entity work.reader port map (
        clk => '0', en => en, schedule_cnt => schedule_cnt, {", ".join(reader_ports)});
    writer : entity work.writer port map (
        clk => '0', en => en, schedule_cnt => schedule_cnt, {", ".join(writer_ports)});
    process begin
        {chr(10).join(checks)}
        report "PASS";
        wait;
    end process;
end;
""",
    )


@pytest.mark.vhdl
@pytest.mark.parametrize(
    "fmt", ["fixed_complex", "unsigned_complex", "float_real", "float_complex"]
)
@pytest.mark.parametrize("package", [False, True])
@pytest.mark.parametrize("latency", [0, 3])
def test_select_formats(tmp_path, fmt, package, latency):
    floating = fmt.startswith("float")
    complex_data = fmt.endswith("complex")
    wl = (4, 6) if floating else (2, 3)
    printer = VhdlPrinter(
        dt=DataType(
            wl,
            num_repr=NumRepresentation.FLOATING_POINT
            if floating
            else NumRepresentation.FIXED_POINT,
            is_complex=complex_data,
            is_signed=fmt != "unsigned_complex",
        ),
        vhdl_2008=package,
    )
    condition, a, b = Input(signal_type=SignalType.BOOLEAN), Input(), Input()
    pe = make_pe(
        [(0, Select(condition, a, b, latency=latency, execution_time=1))], "selector"
    )
    sources = []
    if complex_data:
        (tmp_path / "types.vhdl").write_text(printer.print_types())
        sources.append("types.vhdl")
    sources.append(write_pe(tmp_path, printer, pe))
    bits = printer.bits

    def word(raw):
        literal = f'"{raw:0{bits}b}"'
        if not package:
            return literal
        if floating:
            return f"to_float(std_logic_vector'({literal}), {wl[0]}, {wl[1]})"
        function = "to_ufixed" if fmt == "unsigned_complex" else "to_sfixed"
        return f"{function}(std_logic_vector'({literal}), {wl[0] - 1}, {-wl[1]})"

    mask = (1 << bits) - 1
    first, second = (1, mask), (mask - 1, 0)

    def value(parts):
        return (
            f"(re => {word(parts[0])}, im => {word(parts[1])})"
            if complex_data
            else word(parts[0])
        )

    checks = [f"a <= {value(first)}; b <= {value(second)};"]
    for cond in [0, 1, 0]:
        checks.append(f"condition <= '{cond}';")
        if latency:
            checks.extend(
                ["clk <= '0'; wait for 1 ns; clk <= '1'; wait for 1 ns;"] * latency
            )
        else:
            checks.append("wait for 1 ns;")
        expected = first if cond else second
        for i, field in enumerate([".re", ".im"] if complex_data else [""]):
            result = (
                f"to_slv(result{field})"
                if package
                else f"std_logic_vector(result{field})"
            )
            checks.append(
                f'assert {result} = "{expected[i]:0{bits}b}" severity failure;'
            )
    simulate(
        tmp_path,
        sources,
        f"""library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use ieee.fixed_pkg.all;
use ieee.float_pkg.all;
{"use work.types.all;" if complex_data else ""}
entity tb is end;
architecture sim of tb is
    signal a, b, result : {printer._dt.type_str};
    signal condition : std_logic;
    signal clk : std_logic := '0';
begin
    dut : entity work.selector port map (
        clk => clk, en => '1', schedule_cnt => "000", p_0_in => condition,
        p_1_in => a, p_2_in => b, p_0_out => result);
    process begin
        {chr(10).join(checks)}
        report "PASS";
        wait;
    end process;
end;
""",
    )


@pytest.mark.vhdl
def test_scheduled_constant_selectors_and_swap(tmp_path):
    printer = VhdlPrinter(dt=DataType((3, 2)))
    p, x = Input(signal_type=SignalType.BOOLEAN), Input()
    options = {"latency": 0, "execution_time": 1}
    constants = make_pe(
        [
            (0, ConstantSelect(1.5, -2, p, **options)),
            (1, ConstantSelect(-1, 0.5, p, **options)),
        ],
        "constants",
    )
    semi = make_pe(
        [
            (0, ConstantSemiSelect(-0.5, p, x, **options)),
            (1, ConstantSemiSelect(2, p, x, constant_on_true=False, **options)),
        ],
        "semi",
    )
    swap = make_pe([(0, ConditionalSwap(p, Input(), Input(), **options))], "exchange")
    sources = [write_pe(tmp_path, printer, pe) for pe in (constants, semi, swap)]
    simulate(
        tmp_path,
        sources,
        """library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
entity tb is end;
architecture sim of tb is
    signal cnt : unsigned(2 downto 0) := "000";
    signal p : std_logic := '0';
    signal a, b, u, v : signed(4 downto 0);
begin
    c : entity work.constants port map ('0', '1', cnt, p, a);
    s : entity work.semi port map ('0', '1', cnt, p, to_signed(3, 5), b);
    x : entity work.exchange port map ('0', '1', cnt, p, a, b, u, v);
    process begin
        wait for 1 ns;
        assert u = -8 and v = 3 severity failure;
        p <= '1'; wait for 1 ns;
        assert u = -2 and v = 6 severity failure;
        cnt <= "001"; wait for 1 ns;
        assert u = 3 and v = -4 severity failure;
        p <= '0'; wait for 1 ns;
        assert u = 2 and v = 8 severity failure;
        report "PASS";
        wait;
    end process;
end;
""",
    )


@pytest.mark.vhdl
@pytest.mark.parametrize("complex_data", [False, True])
def test_floating_point_io_format_conversion(tmp_path, complex_data):
    printer = VhdlPrinter(
        dt=DataType(
            (4, 6),
            input_wl=(5, 10),
            output_wl=(8, 23),
            num_repr=NumRepresentation.FLOATING_POINT,
            is_complex=complex_data,
        ),
        vhdl_2008=True,
    )
    source = Input()
    reader = make_pe([(0, source)], "reader")
    writer = make_pe([(0, Output(source))], "writer")
    sources = []
    if complex_data:
        (tmp_path / "types.vhdl").write_text(printer.print_types())
        sources.append("types.vhdl")
    sources += [
        write_pe(tmp_path, printer, reader),
        write_pe(tmp_path, printer, writer),
    ]
    reader_ports = (
        "p_0_in_re => input_re, p_0_in_im => input_im"
        if complex_data
        else "p_0_in => input_re"
    )
    writer_ports = (
        "p_0_out_re => output_re, p_0_out_im => output_im"
        if complex_data
        else "p_0_out => output_re"
    )
    checks = []
    for in_re, in_im, out_re, out_im in [
        ("3c00", "bd00", "3f800000", "bfa00000"),
        ("4300", "c000", "40600000", "c0000000"),
    ]:
        checks.extend(
            [
                f'input_re <= x"{in_re}"; input_im <= x"{in_im}";',
                "wait for 1 ns;",
                f'assert output_re = x"{out_re}" severity failure;',
            ]
        )
        if complex_data:
            checks.append(f'assert output_im = x"{out_im}" severity failure;')
    simulate(
        tmp_path,
        sources,
        f"""library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use ieee.float_pkg.all;
{"use work.types.all;" if complex_data else ""}
entity tb is end;
architecture sim of tb is
    signal input_re, input_im : std_logic_vector(15 downto 0);
    signal output_re, output_im : std_logic_vector(31 downto 0);
    signal sample : {printer._dt.type_str};
begin
    reader : entity work.reader port map (
        clk => '0', en => '1', schedule_cnt => "000", p_0_out => sample, {reader_ports});
    writer : entity work.writer port map (
        clk => '0', en => '1', schedule_cnt => "000", p_0_in => sample, {writer_ports});
    process begin
        {chr(10).join(checks)}
        report "PASS";
        wait;
    end process;
end;
""",
    )


@pytest.mark.parametrize("output", [False, True])
def test_raw_floating_point_io_requires_matching_formats(output):
    source = Input()
    operation = Output(source) if output else source
    pe = make_pe([(0, operation)], "io_pe")
    printer = VhdlPrinter(
        dt=DataType(
            (4, 6),
            input_wl=(5, 10),
            output_wl=(8, 23),
            num_repr=NumRepresentation.FLOATING_POINT,
            is_complex=True,
        )
    )
    with pytest.raises(NotImplementedError, match="requires vhdl_2008=True"):
        printer.print_ProcessingElement(pe)
