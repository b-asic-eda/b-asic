"""Structure, arithmetic and cycle timing of complex products."""

import random

import pytest

from b_asic import MAD, MADS, Multiplication
from b_asic.code_printer import VhdlPrinter
from b_asic.data_type import DataType, NumRepresentation
from b_asic.quantization import OverflowMode, QuantizationMode
from test.unit.test_multiport_codegen import simulate
from test.unit.test_vhdl_control_stages import (
    generate_control,
    scheduled_rows,
    shared_pe,
)
from test.unit.test_vhdl_floating_point import amd_model, hex_float

METHODS = ("four", "three", "threealt")


def test_floating_product_backend_required():
    printer = VhdlPrinter(
        dt=DataType((8, 23), num_repr=NumRepresentation.FLOATING_POINT, is_complex=True)
    )
    with pytest.warns(UserWarning, match="Multiplication .*empty"):
        printer.print_ProcessingElement(shared_pe([Multiplication(latency=1)]))


@pytest.mark.vhdl
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("package", [False, True])
@pytest.mark.parametrize(
    ("pre", "post", "ip_latency"), [(0, 0, 0), (3, 1, 0), (1, 1, 1)]
)
def test_amd_complex_product(tmp_path, method, package, pre, post, ip_latency):
    dt = DataType((8, 23), num_repr=NumRepresentation.FLOATING_POINT, is_complex=True)
    printer = VhdlPrinter(dt=dt, vhdl_2008=package)
    depth = {"four": 2, "three": 4, "threealt": 3}[method]
    latency = pre + post + depth * ip_latency
    pe = shared_pe([Multiplication(latency=latency)])
    options = {
        "fp_backend": {pe.entity_name: "amd"},
        "multiplication_method": method,
        "fp_addsub_latency": ip_latency,
        "pe_registers": {pe.entity_name: (pre, post)},
    }
    if ip_latency:
        with pytest.warns(UserWarning, match="less than the operation latency"):
            rtl = printer.print_ProcessingElement(pe, **options)
    else:
        rtl = printer.print_ProcessingElement(pe, **options)
    assert rtl.count(" : fp_mul\n") == (4 if method == "four" else 3)
    assert rtl.count(" : fp_addsub\n") == (2 if method == "four" else 5)
    (tmp_path / "types.vhdl").write_text(printer.print_types())
    (tmp_path / "dut.vhdl").write_text(rtl)
    (tmp_path / "ip.vhdl").write_text(
        "".join(
            amd_model(component, registered=bool(ip_latency))
            for component in ("fp_mul", "fp_addsub")
        )
    )
    samples = [
        (1 + 2j, 3 - 4j),
        (-0.5 + 3j, 2 + 1j),
        (2 - 1j, -4 + 3j),
        (-1 - 2j, -3 - 1j),
        (0.25 + 1.5j, 2 - 0.125j),
        (3 + 2j, 4 + 2j),
        (8 - 4j, -2 - 2j),
    ]
    statements = []
    for cycle in range(len(samples) + latency):
        x, y = samples[cycle % len(samples)]
        for name, value in (("x", x), ("y", y)):
            statements.append(
                f'{name} <= (re => x"{hex_float(value.real)}", im => x"{hex_float(value.imag)}");'
            )
        statements.append("wait for 1 ns;")
        if cycle >= latency:
            a, b = samples[cycle - latency]
            expected = a * b
            for part, value in (("re", expected.real), ("im", expected.imag)):
                source = printer._dt.scalar_to_bits(f"z.{part}")
                statements.append(
                    f'assert {source} = x"{hex_float(value)}" report "cycle {cycle} {part}" severity failure;'
                )
        statements.append("clk <= '1'; wait for 1 ns; clk <= '0';")
    simulate(
        tmp_path,
        ["types.vhdl", "ip.vhdl", "dut.vhdl"],
        f"""
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
{"use ieee.float_pkg.all;" if package else ""}
use work.types.all;
entity tb is end;
architecture sim of tb is
    signal clk : std_logic := '0';
    signal x, y, z : complex;
begin
    dut : entity work.shared_pe port map (clk, '1', "000", x, y, z);
    process begin
        {chr(10).join(statements)}
        report "PASS"; wait;
    end process;
end;
""",
    )


@pytest.mark.parametrize("cls", [Multiplication, MAD, MADS])
def test_product_selection(cls):
    pe = shared_pe([cls(latency=2)])
    printer = VhdlPrinter(dt=DataType(8, is_complex=True))
    for method in (None, *METHODS):
        options = {} if method is None else {"multiplication_method": method}
        rtl = printer.print_ProcessingElement(pe, **options)
        assert rtl.count(" * ") == (4 if method in (None, "four") else 3)
        assert ("cross_product <=" in rtl) == (method == "three")
        assert ("diff_cd <=" in rtl) == (method == "threealt")
        assert "p_0_in_reg" not in rtl
        assert "res_overflow_0_reg_0" in rtl
        assert "                ac <=" in rtl or "                k1 <=" in rtl
    with pytest.raises(ValueError, match="multiplication_method"):
        printer.print_ProcessingElement(pe, multiplication_method="unknown")


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("registered", [False, True])
def test_product_control_alignment(method, registered):
    pe = shared_pe([MADS(is_add=v, do_addsub=v, latency=7) for v in (False, True)])
    printer = VhdlPrinter(dt=DataType(8, is_complex=True))
    rtl = generate_control(
        pe,
        printer,
        multiplication_method={pe.entity_name: method},
        pe_registers={pe.entity_name: (5, 2)},
        pipeline_pe_control=registered,
    )
    # One register after accumulation; all other internal cuts precede it.
    stage = 4 - int(registered)
    # is_add and do_addsub have identical schedules, so both use one ROM bit.
    assert scheduled_rows(rtl) == {stage: "0", stage + 1: "1"}
    word = "local_control_word_reg" if registered else "local_control_word"
    assert f"local_decoded_word <= {word}(0) & {word}(0);" in rtl
    assert rtl.count(" * ") == (4 if method == "four" else 3)


@pytest.mark.vhdl
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("cls", [Multiplication, MAD, MADS])
@pytest.mark.parametrize(
    ("latency", "signed", "package", "saturate", "frac", "acc_offset"),
    [
        (0, True, False, False, 3, 0),
        (1, False, True, True, 3, 0),
        (2, True, True, True, 3, 0),
        (3, False, False, False, 3, 0),
        (4, True, False, True, 0, 0),
        (5, False, True, True, -1, 0),
        (6, True, True, False, 3, 2),
        (3, True, False, False, 3, 3),
        (2, True, False, True, 9, 0),
        (8, True, False, False, 3, 0),
    ],
)
def test_complex_product(
    tmp_path, method, cls, latency, signed, package, saturate, frac, acc_offset
):
    mads = cls is MADS
    mode = (
        QuantizationMode.UNBIASED_MAGNITUDE_TRUNCATION
        if latency in (2, 3)
        else QuantizationMode.TRUNCATION
    )
    dt = DataType(
        (6 - frac, frac),
        is_complex=True,
        is_signed=signed,
        overflow_mode=OverflowMode.SATURATION if saturate else OverflowMode.WRAPPING,
        quantization_mode=mode,
    )
    printer = VhdlPrinter(dt=dt, vhdl_2008=package, multiplication_method=method)
    if cls is MAD:
        offsets = {"in0": 0, "in1": 0, "in2": acc_offset, "out0": latency}
        ops = [MAD(do_add=bool(i & 2), latency_offsets=offsets) for i in range(8)]
    elif mads:
        offsets = {"in0": acc_offset, "in1": 0, "in2": 0, "out0": latency}
        ops = [
            MADS(is_add=not (i & 1), do_addsub=bool(i & 2), latency_offsets=offsets)
            for i in range(8)
        ]
    else:
        ops = [Multiplication(latency=latency)]
    pe = shared_pe(ops)
    (tmp_path / "types.vhdl").write_text(printer.print_types())
    rtl = printer.print_ProcessingElement(pe, pipeline_pe_control=latency >= 2)
    assert rtl.count("-- Quantization of") == rtl.count("-- Overflow handling of") == 1
    (tmp_path / "dut.vhdl").write_text(rtl)

    low, high = (-32, 31) if signed else (0, 63)
    rng = random.Random(42)
    # Each row holds the two factors and the optional accumulator in raw LSBs.
    # At F=3, 3*2 + 3*1 yields 1 after truncation, but 0 if the two
    # partial products are truncated separately. At slot 2, the signed
    # product 40 must cancel with -31 to give 9, not saturate to 31 first.
    samples = [
        ((3, 3), (1, 2), (0, 0)),
        ((low, low), (low, low), (high, high)),
        ((10, 10), (16, -16 if signed else 0), (-31 if signed else 0, 1)),
        ((high, low), (low, high), (low, low)),
        ((high, high), (high, high), (1, 3)),
        ((0, 0), (high, high), (high, high)),
    ]
    samples += [
        tuple((rng.randint(low, high), rng.randint(low, high)) for _ in range(3))
        for _ in range(27)
    ]

    def literal(x):
        return f'"{x & 63:06b}"'

    def quantize(x):
        if frac > 0:
            if mode == QuantizationMode.UNBIASED_MAGNITUDE_TRUNCATION:
                x = (abs(x) >> frac) * (-1 if x < 0 else 1)
            else:
                x >>= frac
        if saturate:
            x = max(low, min(high, x))
        return literal(x)

    statements = []
    for cycle in range(len(samples) + latency):
        statements.append(f"cnt <= to_unsigned({cycle % 8}, 3);")
        for index, name in enumerate(("x", "y", "acc")):
            offset = acc_offset if name == "acc" else 0
            re, im = samples[(cycle - offset) % len(samples)][index]
            statements.append(f"{name} <= (re => {literal(re)}, im => {literal(im)});")
        statements.append("wait for 1 ns;")
        t = cycle - latency
        if t >= 0:
            (a, b), (c, d), accumulator = samples[t]
            u, v = accumulator if cls is not Multiplication and t & 2 else (0, 0)
            sign = -1 if mads and t & 1 else 1
            for part, acc, product in (
                ("re", u, a * c - b * d),
                ("im", v, a * d + b * c),
            ):
                raw = (acc << max(0, frac)) + ((sign * product) << max(0, -frac))
                result = printer._dt.scalar_to_bits(f"z.{part}")
                statements.append(
                    f'assert {result} = {quantize(raw)} report "sample {t} {part}" severity failure;'
                )
        if cycle % 5 == 3:
            statements.append(
                "en <= '0'; clk <= '1' after 1 ns; wait for 2 ns; clk <= '0'; wait for 1 ns;"
            )
        statements.append(
            "en <= '1'; clk <= '1' after 1 ns; wait for 2 ns; clk <= '0';"
        )

    simulate(
        tmp_path,
        ["types.vhdl", "dut.vhdl"],
        f"""
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
{"use ieee.fixed_pkg.all;" if package else ""}
use work.types.all;
entity tb is end;
architecture sim of tb is
    signal clk, en : std_logic := '0';
    signal cnt : unsigned(2 downto 0) := (others => '0');
    signal x, y, acc, z : complex;
begin
    dut : entity work.shared_pe port map (clk, en, cnt, {"acc, " if mads else ""}x, y, {"acc, " if cls is MAD else ""}z);
    process begin
        {chr(10).join(statements)}
        report "PASS"; wait;
    end process;
end;
""",
    )
