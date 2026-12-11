"""Bit-exact constants in local and centralized PE control words."""

import io

import apytypes as apy
import pytest

from b_asic import Constant, ConstantMultiplication
from b_asic.architecture import ProcessingElement
from b_asic.code_printer import VhdlPrinter
from b_asic.code_printer.vhdl import control, processing_element
from b_asic.data_type import DataType, NumRepresentation
from b_asic.process import OperatorProcess
from b_asic.quantization import OverflowMode, QuantizationMode
from b_asic.resources import ProcessCollection
from test.unit.test_multiport_codegen import simulate


def test_omitted_and_empty_pe_controls():
    coefficient = apy.APyFixed(13, int_bits=2, frac_bits=2)
    op = ConstantMultiplication(coefficient, latency=0, execution_time=1)
    pe = ProcessingElement(
        ProcessCollection([OperatorProcess(0, op)], 4), entity_name="mult"
    )
    dt = VhdlPrinter(dt=DataType(8))._dt
    args = (pe, dt, ("", ""), (0, 0))
    inferred = io.StringIO()
    processing_element.architecture(inferred, *args)
    assert 'constant value : signed(3 downto 0) := "1101";' in inferred.getvalue()

    empty = io.StringIO()
    processing_element.architecture(empty, *args, controls=[])
    assert "constant value" not in empty.getvalue()
    assert "value <=" not in empty.getvalue()


def constant_cases(kind):
    if kind == "fixed_real":
        return DataType((3, 3)), [(0, 0), (1.125, 9), (-1.125, 55)]
    if kind in {"fixed", "fixed_unsigned"}:
        return DataType((3, 3), is_complex=True, is_signed=kind != "fixed_unsigned"), [
            (0, (0, 0)),
            (1, (8, 0)),
            (1 + 2j, (8, 16)),
            (-1.125 + 0.5j, (55, 4)),
            (-2j, (0, 48)),
            (apy.APyCFixed((9, 61), int_bits=3, frac_bits=3), (9, 61)),
        ]
    wl = (7, 60) if kind.startswith("wide") else (4, 6)
    exp, man = wl
    bias = (1 << (exp - 1)) - 1
    sign = 1 << (exp + man)
    infinity = ((1 << exp) - 1) << man
    one = bias << man
    complex_data = kind in {"complex", "wide_complex"}
    dt = DataType(
        wl, num_repr=NumRepresentation.FLOATING_POINT, is_complex=complex_data
    )
    if complex_data:
        return dt, [
            (0, (0, 0)),
            (1 + 0j, (one, 0)),
            (complex(-0.0, -0.0), (sign, sign)),
            (complex(1.0, -2.5), (one, sign | ((bias + 1) << man) | (1 << (man - 2)))),
            (complex(float("inf"), -float("inf")), (infinity, sign | infinity)),
            (
                apy.APyCFloat((0, 1), (bias, bias), (1, 3), exp_bits=exp, man_bits=man),
                (one | 1, sign | one | 3),
            ),
        ]
    return dt, [
        (0.0, 0),
        (-0.0, sign),
        (1.0, one),
        (float("inf"), infinity),
        (-float("inf"), sign | infinity),
        (apy.APyFloat(0, bias, 1, exp_bits=exp, man_bits=man), one | 1),
        (apy.APyFloat(0, (1 << exp) - 1, 7, exp_bits=exp, man_bits=man), infinity | 7),
    ]


@pytest.mark.vhdl
@pytest.mark.parametrize(
    "kind",
    [
        "fixed",
        "fixed_unsigned",
        "fixed_real",
        "real",
        "complex",
        "wide",
        "wide_complex",
    ],
)
@pytest.mark.parametrize("package", [False, True])
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("external", [False, True])
def test_constant_encodings(tmp_path, kind, package, shared, external):
    check_constant_encodings(tmp_path, kind, package, shared, external)


def check_constant_encodings(
    tmp_path, kind, package, shared, external, registered=False
):
    dt, cases = constant_cases(kind)
    if not shared:
        cases = cases[-1:]
    printer = VhdlPrinter(dt=dt, vhdl_2008=package)
    operations = [Constant(value) for value, _ in cases]
    for i, op in enumerate(operations):
        op.graph_id = f"c{i}"
    pe = ProcessingElement(
        ProcessCollection(
            [OperatorProcess(i, op) for i, op in enumerate(operations)], 8
        ),
        entity_name="constants",
    )
    code = printer.print_ProcessingElement(
        pe, _external_control=external, pipeline_pe_control=registered
    )
    (tmp_path / "constants.vhdl").write_text(code)
    sources = []
    if dt.is_complex:
        (tmp_path / "types.vhdl").write_text(printer.print_types())
        sources.append("types.vhdl")
    sources.append("constants.vhdl")
    controls = (
        control.dynamic_controls(
            control.pe_controls(pe, 0, {}, registered, data_type=printer._dt)
        )
        if external
        else []
    )
    declarations = [f"signal {item.port} : {item.vhdl_type};" for item in controls]
    assignments = []
    for item in controls:
        target = f"{item.port}_next" if registered else item.port
        if registered:
            declarations.append(f"signal {target} : {item.vhdl_type};")
        assignments.append(f"with schedule_cnt select {target} <=")
        assignments.extend(
            f'"{value}" when "{index:03b}",' for index, value in enumerate(item.values)
        )
        assignments.append("(others => '-') when others;")
        if registered:
            assignments.append(
                f"process(clk) begin if rising_edge(clk) then {item.port} <= {target}; end if; end process;"
            )
    checks = []
    for index, (_, expected) in enumerate(cases):
        cycle = (index - int(registered)) % 8
        checks.append(f"schedule_cnt <= to_unsigned({cycle}, 3);")
        if registered:
            checks.extend(["clk <= '0'; wait for 1 ns;", "clk <= '1'; wait for 1 ns;"])
        else:
            checks.append("wait for 1 ns;")
        components = (
            [(".re", expected[0]), (".im", expected[1])]
            if dt.is_complex
            else [("", expected)]
        )
        for field, raw in components:
            result = (
                f"to_slv(result{field})"
                if package
                else f"std_logic_vector(result{field})"
            )
            checks.append(
                f'assert {result} = "{raw:0{dt.bits}b}" report "constant {index}{field}" severity failure;'
            )
    mapping = "".join(f", {item.port} => {item.port}" for item in controls)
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
    signal schedule_cnt : unsigned(2 downto 0);
    signal clk : std_logic := '0';
    signal result : {printer._dt.type_str};
    {chr(10).join(declarations)}
begin
    {chr(10).join(assignments)}
    dut : entity work.constants port map (
        clk => clk, en => '1', schedule_cnt => schedule_cnt, p_0_out => result{mapping});
    process begin
        {chr(10).join(checks)}
        report "PASS";
        wait;
    end process;
end;
""",
    )


@pytest.mark.vhdl
@pytest.mark.parametrize("external", [False, True])
@pytest.mark.parametrize("package", [False, True])
def test_registered_constant_controls(tmp_path, external, package):
    check_constant_encodings(
        tmp_path, "complex", package, True, external, registered=True
    )


@pytest.mark.parametrize("signed", [False, True])
@pytest.mark.parametrize("overflow", [OverflowMode.WRAPPING, OverflowMode.SATURATION])
@pytest.mark.parametrize(
    "quantization", [QuantizationMode.TRUNCATION, QuantizationMode.ROUNDING]
)
def test_fixed_constant_quantization(signed, overflow, quantization):
    dt = VhdlPrinter(
        dt=DataType(
            (3, 3),
            is_signed=signed,
            is_complex=True,
            overflow_mode=overflow,
            quantization_mode=quantization,
        )
    )._dt
    values = [
        complex(-1.1875, 9.1875),
        apy.APyCFixed((77, -9), int_bits=5, frac_bits=3),
    ]
    pe = ProcessingElement(
        ProcessCollection(
            [OperatorProcess(i, Constant(value)) for i, value in enumerate(values)], 2
        )
    )
    table = control.pe_control_table(pe, dt)
    first = -10 if quantization == QuantizationMode.TRUNCATION else -9
    second = 73 if quantization == QuantizationMode.TRUNCATION else 74
    low, high = (-32, 31) if signed else (0, 63)
    if overflow == OverflowMode.SATURATION:
        first, second = max(low, min(high, first)), max(low, min(high, second))
    assert table["value_real"].values[0] == first & 63
    assert table["value_imag"].values[0] == second & 63
