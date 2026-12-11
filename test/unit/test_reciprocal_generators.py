"""Numerical and timing contract of replaceable reciprocal cores."""

from decimal import ROUND_FLOOR, ROUND_HALF_EVEN, Decimal, localcontext

import pytest

from b_asic.architecture import ProcessingElement
from b_asic.code_printer import GeneratedCore, VhdlPrinter
from b_asic.core_operations import Reciprocal, ReciprocalSquareRoot
from b_asic.data_type import DataType
from b_asic.process import OperatorProcess
from b_asic.quantization import OverflowMode, QuantizationMode
from b_asic.resources import ProcessCollection
from test.unit.test_multiport_codegen import simulate


def element(cls, latency, name):
    op = cls(latency=latency, execution_time=1)
    return ProcessingElement(
        ProcessCollection([OperatorProcess(0, op)], 8), entity_name=name
    )


def reference(dt, cls, raw):
    if not raw or (cls is ReciprocalSquareRoot and raw < 0):
        return 0
    with localcontext() as ctx:
        ctx.prec = max(80, 3 * dt.bits)
        scale = Decimal(2) ** dt.frac_bits
        x = raw / scale
        y = scale / (x.sqrt() if cls is ReciprocalSquareRoot else x)
        floor = int(y.to_integral_value(rounding=ROUND_FLOOR))
        mode = dt.quantization_mode
        if mode == QuantizationMode.ROUNDING:
            result = int((y + Decimal("0.5")).to_integral_value(rounding=ROUND_FLOOR))
        elif mode == QuantizationMode.UNBIASED_ROUNDING:
            result = int(y.to_integral_value(rounding=ROUND_HALF_EVEN))
        elif mode in (
            QuantizationMode.MAGNITUDE_TRUNCATION,
            QuantizationMode.UNBIASED_MAGNITUDE_TRUNCATION,
        ):
            result = int(y)
        else:
            result = floor
            if mode == QuantizationMode.JAMMING or (
                mode == QuantizationMode.UNBIASED_JAMMING and y != floor
            ):
                result |= 1
    bound = 1 << (dt.bits - int(dt.is_signed))
    if dt.overflow_mode == OverflowMode.SATURATION:
        result = max(-bound if dt.is_signed else 0, min(result, bound - 1))
    return result % (1 << dt.bits)


def test_generator_dispatch():
    dt = DataType(8)
    pe = element(Reciprocal, 2, "special")
    seen = []

    def custom(resource, dtype, pre):
        seen.append((resource, dtype.wl, pre))
        return GeneratedCore("    -- custom declarations", "    -- custom body")

    printer = VhdlPrinter(dt=dt)
    opts = {"reciprocal_method": custom, "reciprocal_sqrt_method": "lut"}
    assert "-- custom body" in printer.print_ProcessingElement(pe, **opts)
    assert seen == [(pe, dt.wl, 1)]
    rsq = element(ReciprocalSquareRoot, 0, "rsq")
    assert "reciprocal_rom" in printer.print_ProcessingElement(rsq, **opts)
    assert len(seen) == 1
    assert "reciprocal_state" in printer.print_ProcessingElement(
        rsq, reciprocal_lut_bits=6
    )
    assert " / denominator" in printer.print_ProcessingElement(pe)


def test_invalid_generator():
    pe = element(Reciprocal, 0, "dut")
    printer = VhdlPrinter(dt=DataType(9))
    with pytest.raises(ValueError, match="register budget"):
        printer.print_ProcessingElement(
            pe, reciprocal_method=lambda *_: GeneratedCore("", "", 1)
        )
    with pytest.raises(ValueError, match="exceeds"):
        printer.print_ProcessingElement(pe, reciprocal_method="lut")
    with pytest.raises(ValueError, match="Unknown reciprocal generator method"):
        printer.print_ProcessingElement(pe, reciprocal_method="typo")


@pytest.mark.vhdl
@pytest.mark.parametrize("mode", list(QuantizationMode))
def test_all_rounding_modes(tmp_path, mode):
    check_cores(tmp_path, DataType((3, 2), quantization_mode=mode), False, 3)


@pytest.mark.vhdl
@pytest.mark.parametrize(
    ("wl", "signed", "package", "latency"),
    [
        ((4, -1), True, True, 0),
        ((4, 0), True, False, 0),
        ((1, 4), False, True, 2),
        ((1, 33), True, True, 4),
    ],
)
def test_formats(tmp_path, wl, signed, package, latency):
    check_cores(
        tmp_path,
        DataType(
            wl,
            is_signed=signed,
            overflow_mode=OverflowMode.SATURATION,
            quantization_mode=QuantizationMode.ROUNDING,
        ),
        package,
        latency,
    )


def check_cores(tmp_path, dt, package, latency):
    signals, instances, sources = [], [], []
    methods = ["lut", "digit_recurrence"] if dt.bits <= 8 else ["auto"]
    printer = VhdlPrinter(dt=dt, vhdl_2008=package)
    dtype = printer._dt
    outputs = []
    for cls in (Reciprocal, ReciprocalSquareRoot):
        for method in methods:
            name = f"{cls.type_name()}_{method}"
            pe = element(cls, latency, name)
            option = (
                "reciprocal_method" if cls is Reciprocal else "reciprocal_sqrt_method"
            )
            rtl = printer.print_ProcessingElement(pe, **{option: method})
            (tmp_path / f"{name}.vhdl").write_text(rtl)
            sources.append(f"{name}.vhdl")
            output = f"result_{name}"
            outputs.append((cls, dtype.scalar_to_bits(output)))
            signals.append(f"signal {output} : {dtype.type_str};")
            instances.append(
                f'u_{name}: entity work.{name} port map (clk => clk, en => en, schedule_cnt => "000", p_0_in => operand, p_0_out => {output});'
            )

    bound = 1 << (dt.bits - int(dt.is_signed))
    low = -bound if dt.is_signed else 0
    values = (
        list(range(low, bound))
        if dt.bits <= 8
        else [low, low + 1, -3, -1, 0, 1, 2, 3, 1 << 20, bound - 1]
    )
    pipe = [0] * latency
    checks = []
    for i, raw in enumerate(values + [0] * latency):
        word = f'std_logic_vector\'("{raw % (1 << dt.bits):0{dt.bits}b}")'
        checks.append(f"operand <= {dtype.scalar_from_bits(word)};")
        # A disabled clock with a new input must not advance any internal stage.
        for enabled in [False, True] if latency and i % 4 == 2 else [True]:
            checks.append(
                f"en <= '{int(enabled)}'; clk <= '0'; wait for 1 ns; clk <= '1'; wait for 1 ns;"
            )
            if latency and enabled:
                pipe = [*pipe[1:], raw]
            expected_raw = pipe[0] if latency else raw
            for cls, output in outputs:
                expected = reference(dt, cls, expected_raw)
                checks.append(
                    f'assert {output} = "{expected:0{dt.bits}b}" report "{output}, input {expected_raw}, expected {expected}" severity failure;'
                )
    simulate(
        tmp_path,
        sources,
        f"""library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use ieee.fixed_pkg.all;
entity tb is end;
architecture sim of tb is
    signal clk, en : std_logic := '0';
    signal operand : {dtype.type_str};
    {chr(10).join(signals)}
begin
    {chr(10).join(instances)}
    process begin
        {chr(10).join(checks)}
        report "PASS"; wait;
    end process;
end;""",
    )
