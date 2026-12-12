"""Native APyTypes arithmetic, operation boundaries, and exact Python interchange."""

import apytypes as apy
import numpy as np
import pytest

import b_asic as ba

FORMATS = [
    ba.DataType(wl=(4, 8)),
    ba.DataType(wl=(4, 8), is_complex=True),
    ba.DataType(wl=(5, 10), num_repr=ba.NumRepresentation.FLOATING_POINT),
    ba.DataType(
        wl=(5, 10), num_repr=ba.NumRepresentation.FLOATING_POINT, is_complex=True
    ),
]


def assert_same_bits(actual, expected):
    assert type(actual) is type(expected)
    assert actual.is_identical(expected)


@pytest.mark.parametrize("data_type", [None, *FORMATS])
@pytest.mark.parametrize(
    ("is_add", "expected"),
    [
        (True, [-1 + 1j, -1 - 2j, 0.75 + 0.25j]),
        (False, [3 - 1j, -3 + 2j, -0.25 - 0.25j]),
    ],
)
def test_real_to_complex_feeds_addsub_mul_j(data_type, is_add, expected):
    real, imag = ba.Input(), ba.Input()
    joined = ba.RealToComplex(real, imag)
    result = ba.AddSub(in0=real, in1=joined, is_add=is_add, mul_j=True)
    graph = ba.SFG([real, imag], [ba.Output(joined), ba.Output(result)])
    sim = ba.FastSimulation(graph, [[1, -2, 0.25], [2, -1, -0.5]], data_type)
    sim.run()

    traces = sim.results
    for key, values in (("out0", [1 + 2j, -2 - 1j, 0.25 - 0.5j]), ("out1", expected)):
        if data_type is None:
            np.testing.assert_array_equal(traces[key], values)
        else:
            convert = (
                apy.fx
                if data_type.num_repr is ba.NumRepresentation.FIXED_POINT
                else apy.fp
            )
            assert_same_bits(
                traces[key], convert(values, *data_type.wl, force_complex=True)
            )


@pytest.mark.parametrize("data_type", [None, *FORMATS])
def test_absolute_comparison_drives_select(data_type):
    source = ba.Input()
    magnitude = ba.Absolute(source, real_valued=True)
    below_limit = ba.Comparison("<", magnitude, ba.Constant(2))
    selected = ba.Select(below_limit, source, magnitude)
    graph = ba.SFG(
        [source], [ba.Output(magnitude), ba.Output(below_limit), ba.Output(selected)]
    )
    sim = ba.FastSimulation(graph, [[-3, -2, -1, 0, 1.5]], data_type)
    sim.run()

    traces = sim.results
    np.testing.assert_array_equal(traces["out0"], [3, 2, 1, 0, 1.5])
    np.testing.assert_array_equal(traces["out1"], [False, False, True, True, True])
    np.testing.assert_array_equal(traces["out2"], [3, 2, -1, 0, 1.5])
    if data_type is not None:
        assert traces["out1"].dtype == np.bool_


@pytest.mark.parametrize("data_type", FORMATS)
def test_native_traces_keep_literal_format_and_aliases_independent(data_type):
    literal = apy.fx(0.375, 4, 17)
    graph = ba.SFG([], [ba.Output(ba.Expansion(2, ba.Constant(literal), phase=1))])
    sim = ba.FastSimulation(graph, data_type=data_type)
    sim.step()
    sim.run_for(4, save_results=False)
    sim.run_for(3)
    traces = sim.results
    expected = (
        apy.fx if data_type.num_repr is ba.NumRepresentation.FIXED_POINT else apy.fp
    )([0, 0.375] * 4, *data_type.wl, force_complex=data_type.is_complex)
    assert_same_bits(traces["c0"], apy.full((4,), literal))
    assert_same_bits(traces["out0"], expected)
    traces["expand0"][1] = expected[0]
    assert_same_bits(traces["out0"], expected)
    sim.clear_results()
    assert not sim.results
    sim.step()
    assert_same_bits(sim.results["out0"], expected[:2])
    assert_same_bits(traces["out0"], expected)


@pytest.mark.parametrize("complex_values", [False, True])
def test_native_wide_fixed_trace(complex_values):
    source = ba.Input()
    data_type = ba.DataType(wl=(90, 12), is_complex=complex_values)
    bits = (2**95 + 7, 2**101 + 3, 0)
    expected = (
        apy.APyCFixedArray(
            [(v, w) for v, w in zip(bits, reversed(bits), strict=True)],
            int_bits=90,
            frac_bits=12,
        )
        if complex_values
        else apy.APyFixedArray(bits, int_bits=90, frac_bits=12)
    )
    sim = ba.FastSimulation(
        ba.SFG([source], [ba.Output(source)]), [expected], data_type=data_type
    )
    sim.run()
    assert_same_bits(sim.results["out0"], expected)


@pytest.mark.parametrize("data_type", [FORMATS[0], FORMATS[2]])
def test_native_trace_promotes_bool_then_real_to_complex(data_type):
    source = ba.Input()
    samples = [True, -0.5, 0.25j, False]
    sim = ba.FastSimulation(ba.SFG([source], [ba.Output(source)]), [samples], data_type)
    sim.step()
    snapshot = sim.results["out0"]
    assert snapshot.dtype == np.bool_
    sim.run()
    convert = apy.fx if data_type is FORMATS[0] else apy.fp
    assert_same_bits(
        sim.results["out0"],
        convert([1, -0.5, 0.25j, 0], *data_type.wl, force_complex=True),
    )
    np.testing.assert_array_equal(snapshot, [True])


def test_native_boolean_expansion_padding():
    source = ba.Input()
    graph = ba.SFG([source], [ba.Output(ba.Expansion(2, source, phase=1))])
    sim = ba.FastSimulation(graph, [[True, False]], data_type=FORMATS[0])
    sim.run()
    output = sim.results["out0"]
    assert output.dtype == np.bool_
    np.testing.assert_array_equal(output, [False, True, False, False])


@pytest.mark.parametrize("data_type", FORMATS)
@pytest.mark.parametrize(
    ("operation_type", "parameters"),
    [
        (ba.Addition, {}),
        (ba.Subtraction, {}),
        (ba.AddSub, {"is_add": False}),
        (ba.Multiplication, {}),
        (ba.Division, {}),
        (ba.ConstantMultiplication, {"value": 0.5}),
        (ba.MAD, {"do_add": True}),
        (ba.MAD, {"do_add": False}),
        (ba.MADS, {"is_add": False}),
        (ba.MADS, {"is_add": False, "do_addsub": False}),
        (ba.RightShift, {"value": 1}),
        (ba.LeftShift, {"value": 1}),
        (ba.Shift, {"value": -1}),
        (ba.R2Butterfly, {}),
        (ba.ComplexToReal, {}),
        (ba.ReplaceZero, {"value": 0.5}),
        (ba.Select, {}),
    ],
)
def test_native_arithmetic_parity(data_type, operation_type, parameters, monkeypatch):
    operation = operation_type(**parameters)
    inputs = [ba.Input() for _ in operation.inputs]
    for port, source in zip(operation.inputs, inputs, strict=True):
        port.connect(source)
    graph = ba.SFG(inputs, [ba.Output(port) for port in operation.outputs])
    values = [[0.75, -0.5, 0.25] for _ in inputs]
    if data_type.is_complex:
        values = [[v + 0.25j for v in row] for row in values]
    reference = ba.Simulation(graph, values, data_type)
    reference.run()

    def unexpected_python_math(*args, **kwargs):
        pytest.fail("Native APyTypes operation called Python evaluate")

    monkeypatch.setattr(operation_type, "evaluate", unexpected_python_math)
    fast = ba.FastSimulation(graph, values, data_type)
    fast.run()
    for i in range(operation.output_count):
        assert_same_bits(fast.results[f"out{i}"], reference.results[f"out{i}"])


@pytest.mark.parametrize("data_type", FORMATS)
@pytest.mark.parametrize(
    "operation_type", [ba.Negation, ba.ImaginaryMultiplication, ba.ComplexConjugate]
)
def test_native_sign_and_rotation(data_type, operation_type):
    source = ba.Input()
    sample = 0.75 + 0.25j if data_type.is_complex else 0.75
    graph = ba.SFG([source], [ba.Output(operation_type(source))])
    simulation = ba.FastSimulation(graph, [sample], data_type)
    if operation_type is ba.Negation:
        expected = -sample
    elif operation_type is ba.ImaginaryMultiplication:
        expected = complex(-complex(sample).imag, complex(sample).real)
    else:
        expected = complex(sample).conjugate() if data_type.is_complex else sample
    convert = (
        apy.fx if data_type.num_repr is ba.NumRepresentation.FIXED_POINT else apy.fp
    )
    result = convert(
        expected,
        *data_type.wl,
        force_complex=data_type.is_complex
        or operation_type is ba.ImaginaryMultiplication,
    )
    assert_same_bits(simulation.step()[0], result)


@pytest.mark.parametrize("mode", list(ba.QuantizationMode))
@pytest.mark.parametrize("overflow", list(ba.OverflowMode))
def test_fixed_quantization_at_each_operation_output(mode, overflow):
    dtype = ba.DataType(wl=(2, 2), quantization_mode=mode, overflow_mode=overflow)
    source = ba.Input()
    product = ba.ConstantMultiplication(0.5, source)
    graph = ba.SFG([source], [ba.Output(ba.Addition(product, product))])
    samples = [0.75, -0.75, 1.75, -1.75]
    simulation = ba.FastSimulation(graph, [samples], dtype)
    simulation.run()
    expected = []
    for sample in samples:
        value = apy.fx(sample, 2, 2)
        product = (value * apy.fx(0.5, 2, 2)).cast(
            int_bits=2,
            frac_bits=2,
            quantization=mode.to_apytypes(),
            overflow=overflow.to_apytypes(),
        )
        result = (product + product).cast(
            int_bits=2,
            frac_bits=2,
            quantization=mode.to_apytypes(),
            overflow=overflow.to_apytypes(),
        )
        expected.append(result.to_bits())
    assert_same_bits(
        simulation.results["out0"], apy.APyFixedArray(expected, int_bits=2, frac_bits=2)
    )


def test_scaled_fixed_adder_rounds_only_at_output():
    dtype = ba.DataType(wl=(3, 2))
    left, right = ba.Input(), ba.Input()
    graph = ba.SFG(
        [left, right], [ba.Output(ba.Addition(left, right, in0_scale=1, in1_scale=1))]
    )
    simulation = ba.FastSimulation(graph, [0.75, 0.75], dtype)
    assert float(simulation.step()[0]) == 0.75


@pytest.mark.parametrize("complex_values", [False, True])
def test_fixed_values_wider_than_double(complex_values):
    dtype = ba.DataType(wl=(90, 12), is_complex=complex_values)
    integer = 2**80 + 1
    source = ba.Input()
    graph = ba.SFG([source], [ba.Output(ba.Addition(source, ba.Constant(3)))])
    value = (
        apy.APyCFixed((integer << 12, 7 << 12), int_bits=90, frac_bits=12)
        if complex_values
        else integer
    )
    simulation = ba.FastSimulation(graph, [value], dtype)

    result = simulation.step()[0]

    assert result.to_bits() == (
        ((integer + 3) << 12, 7 << 12) if complex_values else (integer + 3) << 12
    )


def test_floating_values_wider_than_double():
    dtype = ba.DataType(wl=(10, 60), num_repr=ba.NumRepresentation.FLOATING_POINT)
    integer = 2**57 + 1
    value = apy.fp(integer, 10, 60)
    source = ba.Input()
    graph = ba.SFG([source], [ba.Output(ba.Addition(source, ba.Constant(1)))])
    simulation = ba.FastSimulation(graph, [value], dtype)

    assert_same_bits(simulation.step()[0], apy.fp(integer + 1, 10, 60))


@pytest.mark.parametrize(
    "mode", [apy.QuantizationMode.TIES_EVEN, apy.QuantizationMode.TO_ZERO]
)
def test_floating_operations_round_automatically(mode):
    dtype = ba.DataType(wl=(5, 3), num_repr=ba.NumRepresentation.FLOATING_POINT)
    source = ba.Input()
    product = ba.ConstantMultiplication(0.75, source)
    graph = ba.SFG([source], [ba.Output(ba.Addition(product, product))])
    with apy.APyFloatQuantizationContext(mode):
        reference = ba.Simulation(graph, [[1.375, -1.375]], dtype)
        reference.run()
        simulation = ba.FastSimulation(graph, [[1.375, -1.375]], dtype)
        simulation.run()
    assert_same_bits(simulation.results["out0"], reference.results["out0"])


@pytest.mark.parametrize("data_type", FORMATS)
def test_multirate_delay_state_and_result_snapshots(data_type):
    source = ba.Input()
    value = ba.Expansion(2, ba.Delay(source, initial_value=0.25), phase=1)
    graph = ba.SFG([source], [ba.Output(value)])
    simulation = ba.FastSimulation(graph, [[0.5, 0.75, -0.25]], data_type)
    reference = ba.Simulation(graph, [[0.5, 0.75, -0.25]], data_type)
    simulation.run()
    reference.run()
    snapshot = simulation.results["out0"]
    assert_same_bits(snapshot, reference.results["out0"])
    simulation.clear_results()
    simulation.clear_state()
    simulation.set_input(0, 0.75)
    assert_same_bits(simulation.step()[0], reference.results["out0"][1])
    assert_same_bits(snapshot, reference.results["out0"])
    assert simulation.input_samples_per_iteration == (1,)
    assert simulation.output_samples_per_iteration == (2,)


@pytest.mark.parametrize("data_type", FORMATS)
def test_python_fallback_receives_apytypes(data_type):
    class Custom(ba.Negation):
        @classmethod
        def type_name(cls):
            return "custom_finite"

        def evaluate(self, a, data_type=None):
            assert isinstance(
                a, (apy.APyFixed, apy.APyCFixed, apy.APyFloat, apy.APyCFloat)
            )
            return a * a

    source = ba.Input()
    simulation = ba.FastSimulation(
        ba.SFG([source], [ba.Output(Custom(source))]), [0.75], data_type
    )
    assert complex(simulation.step()[0]) == 0.5625


@pytest.mark.parametrize("data_type", FORMATS)
@pytest.mark.parametrize("named", [False, True])
@pytest.mark.parametrize(
    ("predicate", "operation_type", "expected"),
    [
        ("<", ba.LessThan, [True, False, False]),
        ("<=", ba.LessThanOrEqual, [True, True, False]),
        (">", ba.GreaterThan, [False, False, True]),
        (">=", ba.GreaterThanOrEqual, [False, True, True]),
        ("==", ba.Equal, [False, True, False]),
        ("!=", ba.NotEqual, [True, False, True]),
    ],
)
def test_comparison_outputs_remain_boolean(
    data_type, named, predicate, operation_type, expected
):
    source = ba.Input()
    zero = ba.Constant(0)
    operation = (
        operation_type(source, zero)
        if named
        else ba.Comparison(predicate, source, zero)
    )
    graph = ba.SFG([source], [ba.Output(operation)])
    simulation = ba.FastSimulation(graph, [[-0.5, 0, 0.5]], data_type)
    simulation.run()
    np.testing.assert_array_equal(simulation.results["out0"], expected)
    assert simulation.results["out0"].dtype == np.dtype(bool)


def test_core_version_and_unsupported_python_version(monkeypatch):
    assert ba.apytypes_cpp_version == "0.5.1"
    source = ba.Input()
    graph = ba.SFG([source], [ba.Output(source)])
    monkeypatch.setattr(apy, "__version__", "0.6.0")
    with pytest.raises(ValueError, match=r"supports Python APyTypes 0\.5\.1"):
        ba.FastSimulation(graph, data_type=ba.DataType(wl=(2, 4)))
    assert ba.FastSimulation(graph, [3]).step() == [3]
