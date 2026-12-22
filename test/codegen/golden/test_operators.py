"""Parameterized golden models for standalone VHDL processing elements."""

from functools import partial

import pytest

from b_asic.code_printer import ReciprocalGenerator, VhdlPrinter
from b_asic.core_operations import (
    MADS,
    Absolute,
    Addition,
    AddSub,
    Comparator,
    ComplexConjugate,
    Constant,
    ConstantMultiplication,
    CopySign,
    Max,
    Min,
    Multiplication,
    Negation,
    Reciprocal,
    ReciprocalSquareRoot,
    Subtraction,
)
from b_asic.data_type import DataType, NumRepresentation
from b_asic.quantization import OverflowMode, QuantizationMode
from b_asic.wdf_operations import SymmetricTwoportAdaptor
from test.codegen.golden._operator_support import check_pe, make_pe

pytestmark = pytest.mark.filterwarnings("error:No printing function found:UserWarning")

# Stable names identify the golden directories and allow selection with pytest -k.
# Extend these tables to add a format or an operator without duplicating tests.
FIXED_FORMATS = {
    "q1_7": DataType(8),
    "q4_12_sat": DataType(
        (4, 12),
        quantization_mode=QuantizationMode.MAGNITUDE_TRUNCATION,
        overflow_mode=OverflowMode.SATURATION,
    ),
    "cq2_6": DataType((2, 6), is_complex=True),
}
REAL_FIXED = tuple(name for name, dt in FIXED_FORMATS.items() if not dt.is_complex)
ALL_FIXED = tuple(FIXED_FORMATS)

# Explicit supported combinations: unsupported printers must not be approved as
# empty arithmetic cores, nor silently skipped when more cases are added.
FIXED_OPERATORS = [
    ("addition", Addition, ALL_FIXED),
    ("subtraction", Subtraction, ALL_FIXED),
    ("addsub", AddSub, ALL_FIXED),
    ("constant", partial(Constant, 0.625), ALL_FIXED),
    ("constant_multiplication", partial(ConstantMultiplication, 0.625), ALL_FIXED),
    ("negation", Negation, ALL_FIXED),
    ("conjugate", ComplexConjugate, ("cq2_6",)),
    ("complex_constant", partial(Constant, 0.5 - 0.25j), ("cq2_6",)),
    (
        "complex_coefficient",
        partial(ConstantMultiplication, 0.5 - 0.25j),
        ("cq2_6",),
    ),
    ("multiplication", Multiplication, REAL_FIXED),
    ("absolute", Absolute, REAL_FIXED),
    ("minimum", Min, REAL_FIXED),
    ("maximum", Max, REAL_FIXED),
    ("comparator", Comparator, REAL_FIXED),
    ("copy_sign", CopySign, REAL_FIXED),
    ("reciprocal", Reciprocal, ("q1_7", "q4_12_sat")),
    ("mads", MADS, REAL_FIXED),
    ("symmetric_twoport", partial(SymmetricTwoportAdaptor, -0.5), ("q1_7",)),
]

FLOAT_FORMATS = {
    "fp16": DataType((5, 10), num_repr=NumRepresentation.FLOATING_POINT),
    "fp32": DataType((8, 23), num_repr=NumRepresentation.FLOATING_POINT),
    "cfp32_2008": DataType(
        (8, 23), num_repr=NumRepresentation.FLOATING_POINT, is_complex=True
    ),
}
FLOAT_OPERATORS = [
    ("addition", Addition, ("fp16", "fp32")),
    ("subtraction", Subtraction, ("fp16", "fp32")),
    ("addsub", AddSub, ("fp16", "fp32")),
    ("multiplication", Multiplication, ("fp16", "fp32")),
    ("reciprocal", Reciprocal, ("fp16", "fp32")),
    ("negation", Negation, tuple(FLOAT_FORMATS)),
    ("constant", partial(Constant, 0.625), tuple(FLOAT_FORMATS)),
    ("conjugate", ComplexConjugate, ("cfp32_2008",)),
]


@pytest.mark.parametrize(
    ("operator_name", "factory", "format_name"),
    [
        pytest.param(name, factory, fmt, id=f"{name}-{fmt}")
        for name, factory, formats in FIXED_OPERATORS
        for fmt in formats
    ],
)
def test_fixed_operator(tmp_path, assert_golden, operator_name, factory, format_name):
    check_pe(
        tmp_path,
        assert_golden,
        f"operators/{operator_name}/{format_name}",
        VhdlPrinter(dt=FIXED_FORMATS[format_name]),
        make_pe([factory()]),
    )


@pytest.mark.parametrize(
    ("name", "factory", "option"),
    [
        ("reciprocal", Reciprocal, "reciprocal_method"),
        ("reciprocal_square_root", ReciprocalSquareRoot, "reciprocal_sqrt_method"),
    ],
    ids=["reciprocal", "reciprocal_square_root"],
)
@pytest.mark.parametrize(
    ("method", "dt", "fixed_pkg", "latency", "execution_time", "starts"),
    [
        pytest.param(
            "lut", DataType((2, 3)), False, 0, 1, (0,), id="lut-combinational"
        ),
        pytest.param(
            "lut",
            DataType((2, 3), is_signed=False),
            True,
            4,
            1,
            (0,),
            id="lut-registered",
        ),
        pytest.param(
            "digit_recurrence",
            DataType((2, 4)),
            False,
            0,
            1,
            (0,),
            id="digits-combinational",
        ),
        pytest.param(
            "digit_recurrence",
            FIXED_FORMATS["q4_12_sat"],
            True,
            4,
            1,
            (0,),
            id="digits-pipelined",
        ),
        pytest.param(
            "digit_recurrence", DataType((2, 4)), False, 2, 2, (0,), id="folded-ii2"
        ),
        pytest.param(
            "digit_recurrence",
            FIXED_FORMATS["q4_12_sat"],
            True,
            5,
            3,
            (2, 7),
            id="folded-ii3-shared",
        ),
        pytest.param(
            "digit_recurrence",
            DataType((3, 3)),
            True,
            8,
            8,
            (0,),
            id="folded-ii8-serial",
        ),
    ],
)
def test_reciprocal_generator(
    tmp_path,
    assert_golden,
    name,
    factory,
    option,
    method,
    dt,
    fixed_pkg,
    latency,
    execution_time,
    starts,
):
    pe = make_pe(
        [factory() for _ in starts],
        latency=latency,
        execution_time=execution_time,
        start_times=starts,
    )
    printer = VhdlPrinter(dt=dt, vhdl_2008=fixed_pkg)
    # Widths 5 and 6 straddle this cutoff. Automatic and callable selection
    # should emit the explicit method's RTL, not require duplicate snapshots.
    options = {option: method, "reciprocal_lut_bits": 5}
    expected = printer.print_ProcessingElement(pe, **options)
    for selection in ("auto", ReciprocalGenerator(method, lut_bits=5)):
        assert (
            printer.print_ProcessingElement(pe, **(options | {option: selection}))
            == expected
        )

    variant = f"latency{latency}"
    if execution_time > 1:
        variant = f"folded_ii{execution_time}_{variant}"
    check_pe(
        tmp_path,
        assert_golden,
        f"operators/{name}/{method}/{variant}",
        printer,
        pe,
        **options,
    )


@pytest.mark.parametrize(
    ("operator_name", "factory", "format_name"),
    [
        pytest.param(name, factory, fmt, id=f"{name}-{fmt}")
        for name, factory, formats in FLOAT_OPERATORS
        for fmt in formats
    ],
)
def test_floating_operator(
    tmp_path, assert_golden, operator_name, factory, format_name
):
    # Arithmetic FP printers need a real backend, otherwise they emit placeholders.
    check_pe(
        tmp_path,
        assert_golden,
        f"operators/{operator_name}/{format_name}",
        VhdlPrinter(
            dt=FLOAT_FORMATS[format_name], vhdl_2008=format_name.endswith("2008")
        ),
        make_pe([factory()]),
        fp_backend="amd",
    )


# These are the modes currently implemented when fractional bits are discarded.
VHDL_QUANTIZATION_MODES = (
    QuantizationMode.TRUNCATION,
    QuantizationMode.MAGNITUDE_TRUNCATION,
    QuantizationMode.UNBIASED_MAGNITUDE_TRUNCATION,
)


@pytest.mark.parametrize(
    "quantization", VHDL_QUANTIZATION_MODES, ids=lambda mode: mode.name.lower()
)
@pytest.mark.parametrize(
    "overflow", list(OverflowMode), ids=lambda mode: mode.name.lower()
)
def test_quantization_and_overflow(tmp_path, assert_golden, quantization, overflow):
    # The full product has extra integer AND fractional bits, exercising both
    # casts instead of approving a format whose arithmetic needs no conversion.
    dt = DataType((3, 5), quantization_mode=quantization, overflow_mode=overflow)
    check_pe(
        tmp_path,
        assert_golden,
        f"casts/{quantization.name.lower()}/{overflow.name.lower()}",
        VhdlPrinter(dt=dt),
        make_pe([Multiplication()]),
    )


@pytest.mark.parametrize(
    "quantization",
    [mode for mode in QuantizationMode if mode not in VHDL_QUANTIZATION_MODES],
    ids=lambda mode: mode.name.lower(),
)
def test_unsupported_quantization_is_not_approved(quantization):
    dt = DataType((3, 5), quantization_mode=quantization)
    with pytest.raises(
        NotImplementedError, match=f"{quantization.name} not implemented"
    ):
        VhdlPrinter(dt=dt).print_ProcessingElement(make_pe([Multiplication()]))


@pytest.mark.parametrize("format_name", ["q4_12_sat", "cq2_6"])
@pytest.mark.parametrize(
    ("latency", "options"),
    [
        pytest.param(1, {}, id="latency1"),
        pytest.param(
            3,
            {"pe_registers": {"operator": (1, 2)}, "pipeline_pe_control": True},
            id="latency3-pipelined-control",
        ),
    ],
)
def test_shared_addsub_controls(tmp_path, assert_golden, format_name, latency, options):
    dt = FIXED_FORMATS[format_name]
    pe = make_pe(
        [
            AddSub(True),
            AddSub(False, in0_scale=1, in1_scale=2, out0_scale=1, mul_j=dt.is_complex),
        ],
        latency=latency,
    )
    check_pe(
        tmp_path,
        assert_golden,
        f"shared_addsub/{format_name}/latency{latency}",
        VhdlPrinter(dt=dt),
        pe,
        **options,
    )
