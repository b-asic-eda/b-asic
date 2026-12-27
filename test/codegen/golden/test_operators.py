"""Parameterized golden models for standalone VHDL processing elements."""

from functools import partial

import pytest

from b_asic.boolean_operations import (
    And,
    AndNot,
    Nand,
    Nor,
    Not,
    NotAnd,
    NotOr,
    Or,
    OrNot,
    TwoInputBoolean,
    Xnor,
    Xor,
)
from b_asic.code_printer import ReciprocalGenerator, VhdlPrinter
from b_asic.comparison_operations import (
    Comparison,
    ComparisonType,
    ConditionalSwap,
    ConstantSelect,
    ConstantSemiSelect,
    Equal,
    GreaterThan,
    GreaterThanOrEqual,
    LessThan,
    LessThanOrEqual,
    NotEqual,
    ReplaceZero,
    Select,
)
from b_asic.core_operations import (
    MAD,
    MADS,
    Absolute,
    Addition,
    AddSub,
    Comparator,
    ComplexConjugate,
    Constant,
    ConstantGivensRotation,
    ConstantMultiplication,
    CopySign,
    Division,
    GivensRotation,
    ImaginaryMultiplication,
    Max,
    Min,
    Multiplication,
    Negation,
    Reciprocal,
    ReciprocalSquareRoot,
    SquareRoot,
    Subtraction,
)
from b_asic.data_type import DataType, NumRepresentation
from b_asic.quantization import OverflowMode, QuantizationMode
from b_asic.signal_type import SignalType
from b_asic.special_arithmetic_operations import (
    AbsNeg,
    AbsNegMode,
    AddSubMinMax,
    AddSubMinMaxMode,
    ConditionalNegation,
    JacobiPivot,
    ReplaceZeroWithIndicator,
)
from b_asic.special_operations import Input, MemoryRead, MemoryWrite, Output
from b_asic.utility_operations import DontCare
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
    ("givens_rotation", GivensRotation, ALL_FIXED),
    (
        "constant_givens_rotation",
        partial(ConstantGivensRotation, (0.75, -0.625)),
        ALL_FIXED,
    ),
    ("negation", Negation, ALL_FIXED),
    ("replace_zero_with_indicator", ReplaceZeroWithIndicator, ALL_FIXED),
    ("replace_zero", partial(ReplaceZero, -0.5), REAL_FIXED),
    ("replace_zero", partial(ReplaceZero, 0.5 - 0.25j), ("cq2_6",)),
    ("imaginary_multiplication", ImaginaryMultiplication, ("cq2_6",)),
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
    ("mad", MAD, REAL_FIXED),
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
    ("division", Division, ("fp16", "fp32")),
    ("square_root", SquareRoot, ("fp16", "fp32")),
    ("mad", MAD, ("fp16", "fp32")),
    ("reciprocal", Reciprocal, ("fp16", "fp32")),
    ("absolute", Absolute, ("fp16", "fp32")),
    ("copy_sign", CopySign, ("fp16", "fp32")),
    ("minimum", Min, ("fp16", "fp32")),
    ("maximum", Max, ("fp16", "fp32")),
    ("comparator", Comparator, ("fp16", "fp32")),
    ("negation", Negation, tuple(FLOAT_FORMATS)),
    ("replace_zero_with_indicator", ReplaceZeroWithIndicator, tuple(FLOAT_FORMATS)),
    ("replace_zero", partial(ReplaceZero, -0.5), ("fp16", "fp32")),
    ("replace_zero", partial(ReplaceZero, 0.5 - 0.25j), ("cfp32_2008",)),
    ("imaginary_multiplication", ImaginaryMultiplication, ("cfp32_2008",)),
    ("constant", partial(Constant, 0.625), tuple(FLOAT_FORMATS)),
    ("conjugate", ComplexConjugate, ("cfp32_2008",)),
]

INTEGER_FORMATS = {
    "int12": {"integer_bits": 12, "integer_signed": True},
}
INTEGER_OPERATORS = [
    ("addition", Addition, 2),
    ("subtraction", Subtraction, 2),
    ("addsub", AddSub, 2),
    ("negation", Negation, 2),
    ("constant", partial(Constant, -37), 0),
    ("dont_care", DontCare, 0),
    ("input", Input, 0),
    ("output", Output, 0),
]
COMPARISONS = [
    ("comparison", Comparison),
    ("less_than", LessThan),
    ("less_than_or_equal", LessThanOrEqual),
    ("greater_than", GreaterThan),
    ("greater_than_or_equal", GreaterThanOrEqual),
    ("equal", Equal),
    ("not_equal", NotEqual),
]


def _operand_format(name):
    """Choose the logical operand type independently of the algorithm format."""
    if name in INTEGER_FORMATS:
        return SignalType.INTEGER, VhdlPrinter(
            dt=FIXED_FORMATS["q4_12_sat"], **INTEGER_FORMATS[name]
        )
    if name == "boolean":
        return SignalType.BOOLEAN, VhdlPrinter(dt=FIXED_FORMATS["q1_7"])
    dt = FLOAT_FORMATS[name] if name in FLOAT_FORMATS else FIXED_FORMATS[name]
    return SignalType.ALGORITHM, VhdlPrinter(dt=dt, vhdl_2008=name.endswith("2008"))


@pytest.mark.parametrize("format_name", INTEGER_FORMATS)
@pytest.mark.parametrize(
    ("name", "factory", "latency"),
    INTEGER_OPERATORS,
    ids=[name for name, _, _ in INTEGER_OPERATORS],
)
def test_integer_operator(tmp_path, assert_golden, name, factory, latency, format_name):
    kind, printer = _operand_format(format_name)
    ops = [factory(signal_type=kind)]
    if factory is AddSub:
        ops.append(AddSub(False, signal_type=kind, in1_scale=1))
    pe = make_pe(ops, latency=latency)
    check_pe(tmp_path, assert_golden, f"operators/{name}/{format_name}", printer, pe)


@pytest.mark.parametrize("format_name", [*REAL_FIXED, "fp16", "fp32", *INTEGER_FORMATS])
def test_absneg_operator(tmp_path, assert_golden, format_name):
    kind, printer = _operand_format(format_name)
    ops = [AbsNeg(mode, signal_type=kind) for mode in AbsNegMode]
    pe = make_pe(ops, start_times=range(len(ops)))
    check_pe(tmp_path, assert_golden, f"operators/absneg/{format_name}", printer, pe)


@pytest.mark.parametrize("format_name", [*REAL_FIXED, "fp16", "fp32"])
def test_conditional_negation_operator(tmp_path, assert_golden, format_name):
    _, printer = _operand_format(format_name)
    pe = make_pe([ConditionalNegation(), ConditionalNegation(zero_at_zero=False)])
    check_pe(
        tmp_path,
        assert_golden,
        f"operators/conditional_negation/{format_name}",
        printer,
        pe,
    )


@pytest.mark.parametrize("format_name", [*REAL_FIXED, "fp16", "fp32"])
def test_jacobi_pivot_operator(tmp_path, assert_golden, format_name):
    _, printer = _operand_format(format_name)
    pe = make_pe(
        [
            JacobiPivot(threshold=0.5),
            JacobiPivot(threshold=0.25, retain_small_pivots=False),
        ]
    )
    check_pe(
        tmp_path, assert_golden, f"operators/jacobi_pivot/{format_name}", printer, pe
    )


def test_addsubminmax_operator(tmp_path, assert_golden):
    pe = make_pe(
        [
            AddSubMinMax(AddSubMinMaxMode.ADD),
            AddSubMinMax(AddSubMinMaxMode.SUB, out0_scale=1),
            AddSubMinMax(AddSubMinMaxMode.MIN, in0_scale=1),
            AddSubMinMax(AddSubMinMaxMode.MAX, in1_scale=2),
        ],
        latency=1,
        start_times=range(4),
    )
    printer = VhdlPrinter(dt=FIXED_FORMATS["q1_7"])
    check_pe(tmp_path, assert_golden, "operators/addsubminmax/q1_7", printer, pe)


@pytest.mark.parametrize(
    ("name", "factory", "format_name"),
    [
        pytest.param(name, factory, fmt, id=f"{name}-{fmt}")
        for name, factory in COMPARISONS
        for fmt in ("q1_7", "fp16", *INTEGER_FORMATS, "boolean")
        if fmt != "boolean" or factory in (Comparison, Equal, NotEqual)
    ],
)
def test_comparison_operator(tmp_path, assert_golden, name, factory, format_name):
    kind, printer = _operand_format(format_name)
    a, b = Input(signal_type=kind), Input(signal_type=kind)
    if factory is Comparison:
        # Exercise scheduled predicate selection as well as dedicated comparators.
        predicates = (
            ("==", "!=") if kind == SignalType.BOOLEAN else tuple(ComparisonType)
        )
        ops = [Comparison(predicate, a, b) for predicate in predicates]
    else:
        ops = [factory(a, b)]
    pe = make_pe(ops, start_times=range(len(ops)))
    check_pe(tmp_path, assert_golden, f"operators/{name}/{format_name}", printer, pe)


@pytest.mark.parametrize(
    "gate", [And, Or, Xor, Nand, Nor, Xnor, AndNot, NotAnd, OrNot, NotOr, Not]
)
def test_boolean_gate(tmp_path, assert_golden, gate):
    printer = VhdlPrinter(dt=FIXED_FORMATS["q1_7"])
    check_pe(
        tmp_path,
        assert_golden,
        f"operators/{gate.type_name()}/boolean",
        printer,
        make_pe([gate()]),
    )


@pytest.mark.parametrize(
    "modes", [("not",), ("or", "not"), ("xor", "and_not", "not", "xor")]
)
def test_two_input_boolean(tmp_path, assert_golden, modes):
    printer = VhdlPrinter(dt=FIXED_FORMATS["q1_7"])
    pe = make_pe(
        [TwoInputBoolean(mode) for mode in modes], start_times=range(len(modes))
    )
    check_pe(
        tmp_path,
        assert_golden,
        f"operators/two_input_boolean/{len(set(modes))}_modes",
        printer,
        pe,
    )


@pytest.mark.parametrize(
    "format_name", ["q1_7", "cq2_6", "fp16", "cfp32_2008", *INTEGER_FORMATS, "boolean"]
)
@pytest.mark.parametrize(
    "name", ["select", "constant_select", "constant_semi_select", "conditional_swap"]
)
def test_select_operator(tmp_path, assert_golden, format_name, name):
    kind, printer = _operand_format(format_name)
    condition = Input(signal_type=SignalType.BOOLEAN)
    if kind == SignalType.BOOLEAN:
        x, y = 1, 0
    elif kind == SignalType.INTEGER:
        x, y = -37, 19
    elif printer.is_complex:
        x, y = 0.5 - 0.25j, -0.75
    else:
        x, y = 0.5, -0.75
    if name == "constant_select":
        ops = [
            ConstantSelect(x, y, condition, signal_type=kind),
            ConstantSelect(y, x, condition, signal_type=kind),
        ]
    elif name == "constant_semi_select":
        a = Input(signal_type=kind)
        ops = [
            ConstantSemiSelect(x, condition, a),
            ConstantSemiSelect(y, condition, a, constant_on_true=False),
        ]
    else:
        factory = ConditionalSwap if name == "conditional_swap" else Select
        ops = [factory(condition, Input(signal_type=kind), Input(signal_type=kind))]
    check_pe(
        tmp_path,
        assert_golden,
        f"operators/{name}/{format_name}",
        printer,
        make_pe(ops),
    )


@pytest.mark.parametrize(
    ("name", "factory", "latency"),
    [("memory_read", MemoryRead, 2), ("memory_write", MemoryWrite, 0)],
)
@pytest.mark.parametrize(
    "format_name", ["q1_7", "cfp32_2008", *INTEGER_FORMATS, "boolean"]
)
def test_memory_operator(tmp_path, assert_golden, name, factory, latency, format_name):
    kind, printer = _operand_format(format_name)
    # Vary address widths and wrap the last bank's read return into cycle one.
    ops = [
        factory(0, memory_name="A", signal_type=kind),
        factory(7, memory_name="A", signal_type=kind),
        factory(17, memory_name="B", signal_type=kind),
    ]
    pe = make_pe(ops, latency=latency, start_times=(0, 2, 7))
    check_pe(tmp_path, assert_golden, f"operators/{name}/{format_name}", printer, pe)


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


def test_exact_pe_columns(tmp_path, assert_golden):
    # The output scale is consumed a cycle later than the input scales.
    pe = make_pe(
        [AddSub(True), AddSub(False, in0_scale=1, in1_scale=2, out0_scale=1)],
        latency=3,
    )
    check_pe(
        tmp_path,
        assert_golden,
        "control/exact_pe",
        VhdlPrinter(dt=FIXED_FORMATS["q4_12_sat"]),
        pe,
        pe_registers={"operator": (1, 2)},
        pipeline_pe_control=True,
        compress_control_columns={"*": True, "operator": False},
    )
