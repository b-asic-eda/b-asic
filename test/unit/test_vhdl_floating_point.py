"""Floating-point PE dispatch and bit-accurate VHDL simulation."""

import struct

import pytest

from b_asic import (
    Addition,
    AddSub,
    ComplexConjugate,
    CopySign,
    Negation,
    ReciprocalSquareRoot,
    Subtraction,
)
from b_asic.architecture import ProcessingElement
from b_asic.code_printer import VhdlPrinter
from b_asic.data_type import DataType, NumRepresentation
from b_asic.process import OperatorProcess
from b_asic.resources import ProcessCollection
from test.unit.test_multiport_codegen import simulate


def make_pe(cls):
    operations = (
        [
            cls(True, latency=0, execution_time=1),
            cls(False, latency=0, execution_time=1),
        ]
        if cls is AddSub
        else [cls(latency=0, execution_time=1)]
    )
    for index, operation in enumerate(operations):
        operation.graph_id = f"operation{index}"
    return ProcessingElement(
        ProcessCollection(
            [OperatorProcess(index, op) for index, op in enumerate(operations)],
            8,
            cyclic=True,
        ),
        entity_name="dut",
    )


def make_printer(is_complex, vhdl_2008=False):
    return VhdlPrinter(
        dt=DataType(
            (8, 23), num_repr=NumRepresentation.FLOATING_POINT, is_complex=is_complex
        ),
        vhdl_2008=vhdl_2008,
    )


@pytest.mark.parametrize("cls", [Addition, AddSub, Subtraction])
def test_amd_backend_required(cls):
    printer = make_printer(False)
    with pytest.warns(UserWarning, match=rf"{cls.__name__} .*'dut'.*empty") as warnings:
        code = printer.print_ProcessingElement(make_pe(cls))
    assert len(warnings) == 1
    assert "port map (" not in code
    assert "res_arith_0 <= " not in code


@pytest.mark.parametrize("vhdl_2008", [False, True])
def test_copy_sign_backend_independent(vhdl_2008):
    printer = make_printer(False, vhdl_2008)
    pe = make_pe(CopySign)
    rtl = printer.print_ProcessingElement(pe)
    assert "fp_sign_word(31) & fp_word(30 downto 0)" in rtl


def test_complex_reciprocal_sqrt_warns_unless_real_valued():
    printer = make_printer(True)
    pe = make_pe(ReciprocalSquareRoot)
    with pytest.warns(UserWarning, match="ReciprocalSquareRoot .*empty"):
        placeholder = printer.print_ProcessingElement(pe, fp_backend="amd")
    assert "component fp_recsqrt" not in placeholder
    pe.processes[0].operation.real_valued = True
    rtl = printer.print_ProcessingElement(pe, fp_backend="amd")
    assert rtl.count("s_axis_a_tdata =>") == 1
    assert "res_arith_0_im <= (others => '0');" in rtl


def hex_float(value):
    return struct.pack(">f", value).hex()


@pytest.mark.vhdl
@pytest.mark.parametrize(
    "cls", [Addition, AddSub, Subtraction, Negation, ComplexConjugate]
)
@pytest.mark.parametrize("is_complex", [False, True])
@pytest.mark.parametrize("vhdl_2008", [False, True])
def test_floating_point_pe(tmp_path, cls, is_complex, vhdl_2008):
    printer = make_printer(is_complex, vhdl_2008)
    pe = make_pe(cls)
    code = printer.print_ProcessingElement(pe, fp_backend="amd")
    sources = []
    if is_complex:
        (tmp_path / "types.vhdl").write_text(printer.print_types())
        sources.append("types.vhdl")
    if cls in (Addition, AddSub, Subtraction):
        component = "floating_point_0" if cls is Addition else "fp_addsub"
        assert code.count(f"component {component}\n") == 1
        assert code.count("s_axis_a_tdata =>") == (2 if is_complex else 1)
        (tmp_path / "ip.vhdl").write_text(amd_model(component))
        sources.append("ip.vhdl")
    (tmp_path / "dut.vhdl").write_text(code)
    sources.append("dut.vhdl")
    kind = printer.type_str
    use_types = "use work.types.all;" if is_complex else ""
    statements = []
    for cycle in range(2 if cls is AddSub else 1):
        statements.append(f"schedule_cnt <= to_unsigned({cycle}, 3);")
        values = [(3.5, -2.0), (-1.25, 4.5), (0.0, -0.0)]
        for a, b in values:
            real = a + b if cls in (Addition, AddSub) and cycle == 0 else a - b
            if cls is Negation:
                real = -a
            elif cls is ComplexConjugate:
                real = a
            # Different component inputs catch accidental cross-wiring.
            imag_a, imag_b = -7.0, 0.5
            imag = (
                imag_a + imag_b
                if cls in (Addition, AddSub) and cycle == 0
                else imag_a - imag_b
            )
            if cls in (Negation, ComplexConjugate):
                imag = -imag_a

            def literal(re, im):
                return (
                    f'(re => x"{hex_float(re)}", im => x"{hex_float(im)}")'
                    if is_complex
                    else f'x"{hex_float(re)}"'
                )

            actual = printer._dt.scalar_to_bits("result.re" if is_complex else "result")
            comparison = f'{actual} = x"{hex_float(real)}"'
            if is_complex:
                comparison += f' and {printer._dt.scalar_to_bits("result.im")} = x"{hex_float(imag)}"'
            statements.extend(
                [
                    f"a <= {literal(a, imag_a)};",
                    f"b <= {literal(b, imag_b)};",
                    "wait for 1 ns;",
                    f'assert {comparison} report "wrong result" severity failure;',
                ]
            )
    second_input = ", p_1_in => b" if pe.input_count == 2 else ""
    simulate(
        tmp_path,
        sources,
        f"""library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
{"use ieee.float_pkg.all;" if vhdl_2008 else ""}
{use_types}
entity tb is end;
architecture sim of tb is
    signal a, b, result : {kind};
    signal schedule_cnt : unsigned(2 downto 0) := (others => '0');
begin
    dut : entity work.dut port map (
        clk => '0', en => '1', schedule_cnt => schedule_cnt,
        p_0_in => a{second_input}, p_0_out => result);
    process begin
        {chr(10).join(statements)}
        report "PASS";
        wait;
    end process;
end;
""",
    )


def amd_model(component, *, registered=False):
    """Behavioral stand-in for the separately supplied AMD IP."""
    operation_ports = (
        "s_axis_operation_tdata : in std_logic_vector(7 downto 0);\n"
        "s_axis_operation_tvalid : in std_logic;"
        if component == "fp_addsub"
        else ""
    )
    expression = (
        "a - b when s_axis_operation_tdata(0) = '1' else a + b"
        if operation_ports
        else "a * b"
        if component == "fp_mul"
        else "a + b"
    )
    return f"""library ieee;
use ieee.std_logic_1164.all;
use ieee.float_pkg.all;
entity {component} is
    port (
        aclk : in std_logic;
        s_axis_a_tdata, s_axis_b_tdata : in std_logic_vector(31 downto 0);
        s_axis_a_tvalid, s_axis_b_tvalid : in std_logic;
        {operation_ports}
        m_axis_result_tdata : out std_logic_vector(31 downto 0);
        m_axis_result_tvalid : out std_logic);
end;
architecture sim of {component} is
    signal a, b, result : float32;
begin
    a <= to_float(s_axis_a_tdata, 8, 23);
    b <= to_float(s_axis_b_tdata, 8, 23);
    result <= {expression};
    m_axis_result_tdata <= to_slv(result){" when rising_edge(aclk)" if registered else ""};
    m_axis_result_tvalid <= s_axis_a_tvalid and s_axis_b_tvalid;
end;
"""


@pytest.mark.vhdl
@pytest.mark.parametrize("cls", [Negation, ComplexConjugate, CopySign])
@pytest.mark.parametrize("wl", [(5, 10), (8, 23), (11, 52)])
def test_sign_bits_preserve_special_values(tmp_path, cls, wl):
    """Preserve zero, subnormal, infinity and NaN payload bits exactly."""
    is_complex = cls is not CopySign
    printer = VhdlPrinter(
        dt=DataType(
            wl, num_repr=NumRepresentation.FLOATING_POINT, is_complex=is_complex
        )
    )
    bits = printer.bits
    sign = 1 << (bits - 1)
    infinity = ((1 << wl[0]) - 1) << wl[1]
    patterns = [0, 1, infinity, infinity | (1 << (wl[1] - 1)) | 3]
    patterns += [value | sign for value in patterns]

    def literal(value):
        return f'"{value:0{bits}b}"'

    statements = []
    for value in patterns:
        if is_complex:
            expected_real = value ^ sign if cls is Negation else value
            statements.extend(
                [
                    f"a <= (re => {literal(value)}, im => {literal(value)});",
                    "wait for 1 ns;",
                    f"assert result.re = {literal(expected_real)} severity failure;",
                    f"assert result.im = {literal(value ^ sign)} severity failure;",
                ]
            )
        else:
            for sign_source in (0, sign):
                expected = (value & (sign - 1)) | sign_source
                statements.extend(
                    [
                        f"a <= {literal(value)}; b <= {literal(sign_source)};",
                        "wait for 1 ns;",
                        f"assert result = {literal(expected)} severity failure;",
                    ]
                )
    sources = []
    if is_complex:
        (tmp_path / "types.vhdl").write_text(printer.print_types())
        sources.append("types.vhdl")
    (tmp_path / "dut.vhdl").write_text(printer.print_ProcessingElement(make_pe(cls)))
    sources.append("dut.vhdl")
    kind = "complex" if is_complex else f"std_logic_vector({bits - 1} downto 0)"
    second_input = ", p_1_in => b" if cls is CopySign else ""
    simulate(
        tmp_path,
        sources,
        f"""library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
{"use work.types.all;" if is_complex else ""}
entity tb is end;
architecture sim of tb is
    signal a, b, result : {kind};
begin
    dut : entity work.dut port map (
        clk => '0', en => '1', schedule_cnt => "000",
        p_0_in => a{second_input}, p_0_out => result);
    process begin
        {chr(10).join(statements)}
        report "PASS";
        wait;
    end process;
end;
""",
    )
