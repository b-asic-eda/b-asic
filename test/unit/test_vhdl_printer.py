import warnings

import pytest

from b_asic import Addition, Division, DontCare, SignalType
from b_asic.code_printer import VhdlPrinter
from b_asic.code_printer.vhdl.util import signed_type
from b_asic.data_type import DataType
from test.codegen.golden._operator_support import make_pe
from test.unit.test_multiport_codegen import simulate


def test_signed_type():
    assert signed_type(4) == "signed(3 downto 0)"


@pytest.mark.parametrize("kind", list(SignalType))
def test_missing_custom_generator_warns_once(kind):
    class Custom(DontCare):
        pass

    pe = make_pe([Custom(signal_type=kind)], latency=0)
    with pytest.warns(UserWarning, match="Custom .*'operator'.*empty") as caught:
        rtl = VhdlPrinter(DataType(8)).print_operation(pe)
    assert len(caught) == 1
    assert "res_arith_0 <=" not in rtl[1]


def test_missing_builtin_generator_keeps_editable_pe():
    with pytest.warns(UserWarning, match="Division .*'operator'.*empty"):
        rtl = VhdlPrinter(DataType(8)).print_ProcessingElement(
            make_pe([Division()], latency=0)
        )
    assert "architecture rtl" in rtl
    assert "res_arith_0 <=" not in rtl


@pytest.mark.parametrize("kind", list(SignalType))
def test_custom_generator_dispatch(kind):
    class Custom(DontCare):
        @staticmethod
        def _vhdl(pe, dt):
            return [], ("", "generic implementation")

        @staticmethod
        def _vhdl_fixed_point_real(pe):
            return [], ("", "specialized implementation")

    pe = make_pe([Custom(signal_type=kind)], latency=0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, body = VhdlPrinter(DataType(8)).print_operation(pe, unrelated=True)
    assert body == (
        "specialized implementation"
        if kind == SignalType.ALGORITHM
        else "generic implementation"
    )


@pytest.mark.parametrize("kind", list(SignalType))
def test_custom_operation_receives_print_kwargs(kind):
    class Custom(DontCare):
        @staticmethod
        def _vhdl(pe, dt, **kwargs):
            return [], ("", f"-- {kwargs['custom_option']} {dt.type_str}")

        @staticmethod
        def _vhdl_fixed_point_real(pe, **kwargs):
            return [], ("", f"-- {kwargs['custom_option']} fixed")

    pe = make_pe([Custom(signal_type=kind)], latency=0)
    rtl = VhdlPrinter(DataType(8)).print_ProcessingElement(pe, custom_option="chosen")
    assert "-- chosen " in rtl


def test_operation_helper_receives_print_kwargs():
    class CustomPrinter(VhdlPrinter):
        def _print_quantization_signal(self, *args, **kwargs):
            wl, (decl, code) = super()._print_quantization_signal(*args, **kwargs)
            return wl, (decl, code + f"-- {kwargs['quantization_note']}\n")

    pe = make_pe([Addition()], latency=0)
    rtl = CustomPrinter(DataType(8)).print_ProcessingElement(
        pe, quantization_note="checked"
    )
    assert "-- checked" in rtl


@pytest.mark.vhdl
@pytest.mark.parametrize("complex_data", [False, True])
@pytest.mark.parametrize("signed", [False, True])
def test_fixed_pkg_scaled_addition(tmp_path, complex_data, signed):
    printer = VhdlPrinter(
        DataType((2, 6), is_signed=signed, is_complex=complex_data), vhdl_2008=True
    )
    pe = make_pe(
        [Addition(in0_scale=1, out0_scale=1), Addition()], latency=0, start_times=[0, 1]
    )
    rtl = printer.print_ProcessingElement(pe)
    sources = []
    if complex_data:
        (tmp_path / "types.vhdl").write_text(printer.print_types())
        sources.append("types.vhdl")
    (tmp_path / "operator.vhdl").write_text(rtl)

    def literal(raw):
        return printer._dt.scalar_from_bits(f'std_logic_vector\'(x"{raw:02x}")')

    def value(re, im):
        return (
            f"(re => {literal(re)}, im => {literal(im)})"
            if complex_data
            else literal(re)
        )

    simulate(
        tmp_path,
        [*sources, "operator.vhdl"],
        f"""
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use ieee.fixed_pkg.all;
{"use work.types.all;" if complex_data else ""}
entity tb is end;
architecture sim of tb is
    signal result : {printer._dt.type_str};
    signal cnt : unsigned(2 downto 0) := "000";
begin
    dut : entity work.operator port map (clk => '0', en => '1', schedule_cnt => cnt,
        p_0_in => {value(32, 16)}, p_1_in => {value(8, 4)}, p_0_out => result);
    process begin
        wait for 1 ns; assert result = {value(12, 6)} severity failure;
        cnt <= "001"; wait for 1 ns; assert result = {value(40, 20)} severity failure;
        report "PASS"; wait;
    end process;
end;""",
    )


@pytest.mark.vhdl
def test_complex_dontcare(tmp_path):
    printer = VhdlPrinter(DataType((2, 6), is_complex=True))
    (tmp_path / "types.vhdl").write_text(printer.print_types())
    (tmp_path / "operator.vhdl").write_text(
        printer.print_ProcessingElement(make_pe([DontCare()], latency=0))
    )
    simulate(
        tmp_path,
        ["types.vhdl", "operator.vhdl"],
        """
library ieee;
use ieee.std_logic_1164.all;
use work.types.all;
entity tb is end;
architecture sim of tb is
    signal result : complex;
begin
    dut : entity work.operator port map (clk => '0', en => '1', schedule_cnt => "000", p_0_out => result);
    process begin
        wait for 1 ns;
        assert std_logic_vector(result.re) = "--------" and std_logic_vector(result.im) = "--------" severity failure;
        report "PASS"; wait;
    end process;
end;""",
    )
