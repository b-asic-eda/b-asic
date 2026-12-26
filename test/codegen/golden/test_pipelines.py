"""Golden coverage for operator pipelines, port offsets, and control timing."""

from functools import partial

import pytest

from b_asic.code_printer import VhdlPrinter
from b_asic.core_operations import (
    MAD,
    MADS,
    Addition,
    AddSub,
    ConstantGivensRotation,
    ConstantMultiplication,
    GivensRotation,
    Multiplication,
)
from b_asic.data_type import DataType, NumRepresentation
from b_asic.quantization import OverflowMode, QuantizationMode
from b_asic.wdf_operations import SymmetricTwoportAdaptor
from test.codegen.golden._operator_support import check_pe, make_pe

pytestmark = pytest.mark.filterwarnings("error:No printing function found:UserWarning")

FORMATS = {
    "real": DataType(
        (4, 12),
        quantization_mode=QuantizationMode.MAGNITUDE_TRUNCATION,
        overflow_mode=OverflowMode.SATURATION,
    ),
    "complex": DataType((2, 6), is_complex=True),
}
PIPELINE_LEVELS = (0, 1, 2, 4)
PIPELINE_OPERATORS = [
    ("addition", Addition, ("real", "complex")),
    (
        "constant_multiplication",
        partial(ConstantMultiplication, 0.625),
        ("real", "complex"),
    ),
    ("multiplication", Multiplication, ("real",)),
]
OPERATOR_CASES = [
    pytest.param(name, factory, fmt, id=f"{name}-{fmt}")
    for name, factory, formats in PIPELINE_OPERATORS
    for fmt in formats
]
REGISTER_PLACEMENTS = {
    "input": (4, 0),
    "output": (0, 4),
    "balanced": (2, 2),
}
CONTROL_CYCLES = {
    "default": {},
    "early": {"is_add": 0, "in0_scale": 0, "in1_scale": 0, "out0_scale": 0},
    "staggered": {"is_add": 3, "in0_scale": 0, "in1_scale": 1, "out0_scale": 4},
    "late": {"is_add": 4, "in0_scale": 4, "in1_scale": 4, "out0_scale": 4},
}
# MADS has a genuinely offset-sensitive printer: simultaneous inputs use an
# FMA, while a later accumulator uses a multiplier followed by an add/subtract.
MADS_TIMINGS = {
    "fused_l1": (1, {"in0": 0, "in1": 0, "in2": 0, "out0": 1}),
    "fused_l4": (4, {"in0": 0, "in1": 0, "in2": 0, "out0": 4}),
    "chained_l4": (4, {"in0": 2, "in1": 0, "in2": 0, "out0": 4}),
    "chained_l7": (7, {"in0": 4, "in1": 1, "in2": 0, "out0": 7}),
}


@pytest.mark.parametrize(("operator_name", "factory", "format_name"), OPERATOR_CASES)
@pytest.mark.parametrize(
    "latency", PIPELINE_LEVELS, ids=lambda value: f"latency{value}"
)
def test_pipeline_depth(
    tmp_path, assert_golden, operator_name, factory, format_name, latency
):
    # Default placement spans combinational, output-only, and deeper pipelines.
    check_pe(
        tmp_path,
        assert_golden,
        f"pipelines/depth/{operator_name}/{format_name}/latency{latency}",
        VhdlPrinter(dt=FORMATS[format_name]),
        make_pe([factory()], latency=latency),
    )


@pytest.mark.parametrize(("operator_name", "factory", "format_name"), OPERATOR_CASES)
@pytest.mark.parametrize("placement", list(REGISTER_PLACEMENTS))
def test_register_placement(
    tmp_path, assert_golden, operator_name, factory, format_name, placement
):
    split = REGISTER_PLACEMENTS[placement]
    pe = make_pe([factory()], latency=sum(split))
    # Cover both entity-name and operation-type configuration lookup.
    key = pe.operation_type.type_name() if placement == "balanced" else pe.entity_name
    check_pe(
        tmp_path,
        assert_golden,
        f"pipelines/placement/{operator_name}/{format_name}/{placement}",
        VhdlPrinter(dt=FORMATS[format_name]),
        pe,
        pe_registers={key: split},
    )


@pytest.mark.parametrize("operator", ["multiplication", "mad", "mads", "amd_mul"])
@pytest.mark.parametrize(
    ("method", "latency"),
    [("four", 0), ("four", 2), ("threealt", 4), ("three", 6)],
)
def test_complex_product_pipeline(tmp_path, assert_golden, operator, method, latency):
    # Capture combinational, registered products, pre-adders and the full
    # three-product pipeline. Shared accumulators exercise control alignment.
    floating = operator == "amd_mul"
    dt = (
        DataType((8, 23), num_repr=NumRepresentation.FLOATING_POINT, is_complex=True)
        if floating
        else FORMATS["complex"]
    )
    if operator == "mad":
        ops = [MAD(do_add=True), MAD(do_add=False)]
    elif operator == "mads":
        ops = [MADS(True, do_addsub=False), MADS(False, do_addsub=True)]
    else:
        ops = [Multiplication()]
    check_pe(
        tmp_path,
        assert_golden,
        f"pipelines/complex_product/{operator}/{method}/latency{latency}",
        VhdlPrinter(dt=dt, vhdl_2008=floating),
        make_pe(ops, latency=latency),
        multiplication_method=method,
        fp_backend="amd" if floating else "",
        pipeline_pe_control=latency >= 4,
    )


@pytest.mark.parametrize(
    ("format_name", "latency"), [("real", 0), ("real", 1), ("real", 4), ("complex", 3)]
)
def test_givens_pipeline(tmp_path, assert_golden, format_name, latency):
    # The operator models cover latency two. Capture both sides of that cut.
    check_pe(
        tmp_path,
        assert_golden,
        f"pipelines/givens_rotation/{format_name}/latency{latency}",
        VhdlPrinter(dt=FORMATS[format_name]),
        make_pe([GivensRotation()], latency=latency),
    )


def test_shared_constant_givens_pipeline(tmp_path, assert_golden):
    pe = make_pe(
        [ConstantGivensRotation((1, 0)), ConstantGivensRotation((-0.5, 0.25))],
        latency=4,
        start_times=(0, 7),
    )
    check_pe(
        tmp_path,
        assert_golden,
        "pipelines/constant_givens_rotation/shared/latency4",
        VhdlPrinter(dt=FORMATS["real"]),
        pe,
        pipeline_pe_control=True,
    )


@pytest.mark.parametrize("latency", range(6), ids=lambda value: f"latency{value}")
def test_symmetric_twoport_internal_pipeline(tmp_path, assert_golden, latency):
    # Levels 3, 4, and 5 successively register the internal multiplier, final
    # additions, and initial subtraction, rather than only adding I/O registers.
    pe = make_pe(
        [SymmetricTwoportAdaptor(0.375), SymmetricTwoportAdaptor(-0.5)],
        latency=latency,
    )
    check_pe(
        tmp_path,
        assert_golden,
        f"pipelines/symmetric_twoport/latency{latency}",
        VhdlPrinter(dt=FORMATS["real"]),
        pe,
    )


@pytest.mark.parametrize("format_name", list(FORMATS))
@pytest.mark.parametrize("timing", list(CONTROL_CYCLES))
@pytest.mark.parametrize(
    "registered", [False, True], ids=["combinational", "registered"]
)
def test_control_offsets(tmp_path, assert_golden, format_name, timing, registered):
    dt = FORMATS[format_name]
    pe = make_pe(
        [
            AddSub(True),
            AddSub(False, in0_scale=1, in1_scale=2, out0_scale=1, mul_j=dt.is_complex),
        ],
        latency=4,
        # Decode near both ends of a period, including registered-control
        # lookahead and offset wraparound from the final slot to the next one.
        start_times=(0, 7),
    )
    key = pe.operation_type.type_name() if timing == "staggered" else pe.entity_name
    mode = "registered" if registered else "combinational"
    check_pe(
        tmp_path,
        assert_golden,
        f"pipelines/control/{format_name}/{timing}/{mode}",
        VhdlPrinter(dt=dt),
        pe,
        pe_registers={"operator": (2, 2)},
        pipeline_pe_control=registered,
        control_cycle={key: CONTROL_CYCLES[timing]},
    )


@pytest.mark.parametrize(
    ("format_name", "wl"),
    [
        pytest.param("fp16", (5, 10), id="fp16"),
        pytest.param("fp32", (8, 23), id="fp32"),
    ],
)
@pytest.mark.parametrize("timing", list(MADS_TIMINGS))
def test_mads_latency_offsets(tmp_path, assert_golden, format_name, wl, timing):
    latency, offsets = MADS_TIMINGS[timing]
    pe = make_pe(
        [MADS(True, do_addsub=True), MADS(False, do_addsub=False)],
        latency=latency,
        latency_offsets=offsets,
        start_times=(0, 8),
        schedule_time=16,
    )
    check_pe(
        tmp_path,
        assert_golden,
        f"pipelines/mads/{format_name}/{timing}",
        VhdlPrinter(dt=DataType(wl, num_repr=NumRepresentation.FLOATING_POINT)),
        pe,
        fp_backend="amd",
    )
