import warnings

import pytest

from b_asic import Addition, Division, DontCare, SignalType
from b_asic.code_printer import VhdlPrinter
from b_asic.code_printer.vhdl.util import signed_type
from b_asic.data_type import DataType
from test.codegen.golden._operator_support import make_pe
from test.unit.test_multiport_codegen import simulate
from test.unit.test_vhdl_integer_codegen import integer_architecture


def generated_files(path):
    """Read generated sources without their variable timestamps."""
    return {
        source.name: "\n".join(
            line
            for line in source.read_text().splitlines()
            if not line.startswith("-- Code generation timestamp:")
        )
        for source in path.iterdir()
    }


@pytest.mark.parametrize("init_arch", [False, True])
@pytest.mark.parametrize("init_dt", [False, True])
def test_architecture_and_data_type_in_either_call(
    tmp_path, arch_simple, init_arch, init_dt
):
    settings = {"arch": arch_simple, "dt": DataType(8)}
    constructor_keys = ({"arch"} if init_arch else set()) | (
        {"dt"} if init_dt else set()
    )
    printer = VhdlPrinter(
        path=tmp_path,
        **{key: value for key, value in settings.items() if key in constructor_keys},
    )
    printer.print(
        **{key: value for key, value in settings.items() if key not in constructor_keys}
    )
    assert (tmp_path / f"{arch_simple.entity_name}.vhdl").is_file()


def test_architecture_override_is_temporary(
    tmp_path, arch_simple, arch_first_order_iir
):
    path = tmp_path / "default"
    printer = VhdlPrinter(arch=arch_simple, dt=DataType(8), path=path)
    printer.print()
    original = generated_files(path)

    variant = tmp_path / "variant"
    printer.print(arch=arch_first_order_iir, path=variant)
    assert (variant / f"{arch_first_order_iir.entity_name}.vhdl").is_file()
    assert not (variant / f"{arch_simple.entity_name}.vhdl").exists()

    with pytest.raises(ValueError, match="pipeline_control requires"):
        printer.print(arch=arch_first_order_iir, pipeline_control=True)
    printer.print()
    assert generated_files(path) == original


def test_missing_architecture_and_data_type(arch_simple):
    with pytest.raises(ValueError, match=r"architecture.*arch"):
        VhdlPrinter(dt=DataType(8)).print()
    with pytest.raises(ValueError, match=r"data type.*dt"):
        VhdlPrinter(arch=arch_simple).print()


def test_printer_arguments_are_keyword_only(arch_simple):
    with pytest.raises(TypeError, match="positional"):
        VhdlPrinter(DataType(8))
    with pytest.raises(TypeError, match="positional"):
        VhdlPrinter(dt=DataType(8)).print(arch_simple)


def test_constructor_print_defaults_and_overrides(tmp_path, arch_simple):
    defaults = {
        "vhdl_ls": True,
        "ip_xact": "2014",
        "enable_pin": False,
        "output_sync": False,
        "pipeline_pe_control": True,
    }
    path = tmp_path / "defaults"
    printer = VhdlPrinter(dt=DataType(8), path=path, **defaults)
    printer.print(arch=arch_simple)
    original = generated_files(path)

    reference = tmp_path / "reference"
    VhdlPrinter(dt=DataType(8)).print(arch=arch_simple, path=reference, **defaults)
    assert original == generated_files(reference)
    assert "vhdl_ls.toml" in original
    assert f"{arch_simple.entity_name}.xml" in original

    overrides = {"vhdl_ls": False, "ip_xact": None, "pipeline_pe_control": False}
    variant = tmp_path / "variant"
    printer.print(arch=arch_simple, path=str(variant), **overrides)
    expected_variant = tmp_path / "expected_variant"
    VhdlPrinter(dt=DataType(8)).print(
        arch=arch_simple, path=expected_variant, **(defaults | overrides)
    )
    assert generated_files(variant) == generated_files(expected_variant)
    assert "vhdl_ls.toml" not in generated_files(variant)
    assert f"{arch_simple.entity_name}.xml" not in generated_files(variant)

    printer.print(arch=arch_simple)
    assert generated_files(path) == original


def test_custom_constructor_kwargs(tmp_path, arch_simple):
    class NotedPrinter(VhdlPrinter):
        def print_Architecture(self, arch, **kwargs):
            return super().print_Architecture(arch, **kwargs) + (
                f"-- {kwargs['note']} {kwargs['constant_note']}\n"
            )

    printer = NotedPrinter(
        dt=DataType(8), path=tmp_path, note="default", constant_note="constant"
    )
    source = tmp_path / f"{arch_simple.entity_name}.vhdl"
    for options, note in [({}, "default"), ({"note": None}, "None"), ({}, "default")]:
        printer.print(arch=arch_simple, **options)
        assert source.read_text().endswith(f"-- {note} constant\n")


@pytest.mark.parametrize(
    ("constructor", "overrides"),
    [
        ({}, {"dt": DataType(16, is_complex=True)}),
        ({}, {"vhdl_2008": True}),
        ({"vhdl_2008": True}, {"vhdl_2008": False}),
        ({}, {"integer_bits": 9, "integer_signed": False}),
        ({"integer_signed": False}, {"integer_signed": True}),
    ],
)
def test_print_format_overrides(tmp_path, arch_simple, constructor, overrides):
    arch = (
        integer_architecture(Addition) if "integer_signed" in overrides else arch_simple
    )
    printer = VhdlPrinter(dt=DataType(8), vhdl_ls=True, **constructor)
    original_dt = printer._dt
    original_format = printer.vhdl_2008, printer.integer_bits, printer.integer_signed
    baseline = tmp_path / "baseline"
    printer.print(arch=arch, path=baseline)

    variant = tmp_path / "variant"
    printer.print(arch=arch, path=variant, **overrides)
    reference = tmp_path / "reference"
    VhdlPrinter(**({"dt": DataType(8)} | constructor | overrides)).print(
        arch=arch, path=reference, vhdl_ls=True
    )
    assert generated_files(variant) == generated_files(reference)
    assert generated_files(variant) != generated_files(baseline)
    assert printer._dt is original_dt
    assert (
        printer.vhdl_2008,
        printer.integer_bits,
        printer.integer_signed,
    ) == original_format

    repeated = tmp_path / "repeated"
    printer.print(arch=arch, path=repeated)
    assert generated_files(repeated) == generated_files(baseline)


@pytest.mark.parametrize("fail_during_format_setup", [False, True])
def test_print_failure_restores_defaults(
    tmp_path, arch_simple, fail_during_format_setup
):
    printer = VhdlPrinter(dt=DataType(8), path=tmp_path, vhdl_ls=True)
    original_dt = printer._dt
    message = (
        "integer_bits" if fail_during_format_setup else "pipeline_control requires"
    )
    with pytest.raises(ValueError, match=message):
        printer.print(
            arch=arch_simple,
            dt=DataType(16),
            vhdl_2008=True,
            integer_bits=0 if fail_during_format_setup else 9,
            integer_signed=False,
            pipeline_control=True,
        )
    assert printer._dt is original_dt
    assert (printer.vhdl_2008, printer.integer_bits, printer.integer_signed) == (
        False,
        32,
        True,
    )
    printer.print(arch=arch_simple)
    assert 'standard = "1993"' in (tmp_path / "vhdl_ls.toml").read_text()


def test_signed_type():
    assert signed_type(4) == "signed(3 downto 0)"


@pytest.mark.parametrize("kind", list(SignalType))
def test_missing_custom_generator_warns_once(kind):
    class Custom(DontCare):
        pass

    pe = make_pe([Custom(signal_type=kind)], latency=0)
    with pytest.warns(UserWarning, match="Custom .*'operator'.*empty") as caught:
        rtl = VhdlPrinter(dt=DataType(8)).print_operation(pe)
    assert len(caught) == 1
    assert "res_arith_0 <=" not in rtl[1]


def test_missing_builtin_generator_keeps_editable_pe():
    with pytest.warns(UserWarning, match="Division .*'operator'.*empty"):
        rtl = VhdlPrinter(dt=DataType(8)).print_ProcessingElement(
            make_pe([Division()], latency=0)
        )
    assert "architecture rtl" in rtl
    assert "res_arith_0 <=" not in rtl


@pytest.mark.parametrize("kind", list(SignalType))
def test_custom_generator_dispatch(kind):
    class Custom(DontCare):
        @staticmethod
        def _vhdl(pe, dt, **kwargs):
            return [], ("", "generic implementation")

        @staticmethod
        def _vhdl_fixed_point_real(pe, **kwargs):
            return [], ("", "specialized implementation")

    pe = make_pe([Custom(signal_type=kind)], latency=0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, body = VhdlPrinter(dt=DataType(8)).print_operation(pe, unrelated=True)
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
            return [], ("", f"-- generic {kwargs['custom_option']}")

        @staticmethod
        def _vhdl_fixed_point_real(pe, **kwargs):
            return [], ("", f"-- fixed {kwargs['custom_option']}")

    pe = make_pe([Custom(signal_type=kind)], latency=0)
    rtl = VhdlPrinter(dt=DataType(8)).print_ProcessingElement(
        pe, custom_option="chosen", unrelated=True
    )
    expected = "fixed" if kind == SignalType.ALGORITHM else "generic"
    assert f"-- {expected} chosen" in rtl


def test_operation_helper_receives_print_kwargs():
    class CustomPrinter(VhdlPrinter):
        def _print_quantization_signal(self, *args, **kwargs):
            wl, (decl, code) = super()._print_quantization_signal(*args, **kwargs)
            return wl, (decl, code + f"-- {kwargs['quantization_note']}\n")

    pe = make_pe([Addition()], latency=0)
    rtl = CustomPrinter(dt=DataType(8)).print_ProcessingElement(
        pe, quantization_note="checked"
    )
    assert "-- checked" in rtl


@pytest.mark.vhdl
@pytest.mark.parametrize("complex_data", [False, True])
@pytest.mark.parametrize("signed", [False, True])
def test_fixed_pkg_scaled_addition(tmp_path, complex_data, signed):
    printer = VhdlPrinter(
        dt=DataType((2, 6), is_signed=signed, is_complex=complex_data), vhdl_2008=True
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
    printer = VhdlPrinter(dt=DataType((2, 6), is_complex=True))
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
