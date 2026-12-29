import gc
import weakref

import numpy as np
import pytest

import b_asic as ba
from b_asic import (
    SFG,
    Addition,
    AddSub,
    Constant,
    Delay,
    FastSimulation,
    Input,
    Negation,
    Output,
    R2Butterfly,
    Subtraction,
)
from b_asic.simulation import Simulation


@pytest.mark.parametrize("multirate", [False, True])
def test_result_arrays_own_their_data(multirate):
    source = Input()
    value = ba.Expansion(2, source, phase=1) if multirate else source
    ba.Probe(value, name="observed")
    graph = SFG([source], [Output(value)])
    simulation = FastSimulation(graph, [[1 + 2j, 3 - 4j, -5 + 6j]])
    reference = weakref.ref(simulation)
    simulation.run_for(2)
    snapshot = simulation.results
    output = snapshot["out0"]
    expected = [0, 1 + 2j, 0, 3 - 4j] if multirate else [1 + 2j, 3 - 4j]
    assert output.dtype == np.dtype("complex128")
    assert output.shape == (len(expected),)
    assert output.flags.writeable

    simulation.clear_results()
    simulation.run()
    np.testing.assert_array_equal(output, expected)
    # Modifying an exported array must not change the stored simulation trace.
    simulation.results["out0"][:] = 99
    expected_latest = [0, -5 + 6j] if multirate else [-5 + 6j]
    np.testing.assert_array_equal(simulation.results["out0"], expected_latest)
    del simulation
    gc.collect()

    assert reference() is None
    np.testing.assert_array_equal(output, expected)
    np.testing.assert_array_equal(snapshot["probe0"], expected)


@pytest.mark.parametrize(
    ("providers", "expected", "after_update"),
    [(None, 0, 4), ([None, None], 0, 4), ([2, None], 2, 6), ([None, 3], 3, 4)],
)
def test_optional_input_providers(providers, expected, after_update):
    in0, in1 = Input(), Input()
    graph = SFG([in0, in1], [Output(Addition(in0, in1))])
    simulation = FastSimulation(graph, providers)

    assert simulation.step() == [expected]
    simulation.set_inputs([None, 4])
    assert simulation.step() == [after_update]


def test_input_callback_lifetime():
    class Provider:
        def __call__(self, index):
            return index + 1j

    source = Input()
    provider = Provider()
    reference = weakref.ref(provider)
    simulation = FastSimulation(SFG([source], [Output(source)]), [provider])
    del provider
    gc.collect()

    assert reference() is not None
    assert simulation.run_for(3) == [2 + 1j]

    del simulation
    gc.collect()
    assert reference() is None


@pytest.mark.parametrize("data_type", [None, ba.DataType(wl=(4, 4))])
def test_result_arrays_only_include_completed_saved_periods(data_type):
    source = Input()
    graph = SFG([source], [Output(ba.Expansion(2, source, phase=1))])
    sim = FastSimulation(graph, [[1, 2, 3]], data_type)
    sim.step(save_results=False)
    with pytest.raises(IndexError):
        sim.run_for(4)
    assert sim.iteration == 3
    expected = [0, 2, 0, 3]
    np.testing.assert_array_equal(np.asarray(sim.results["out0"]), expected)
    sim.set_input(0, 4)
    sim.step()
    np.testing.assert_array_equal(np.asarray(sim.results["out0"]), [*expected, 0, 4])


def test_callback_exceptions_propagate():
    def failing_provider(index):
        raise ValueError("input callback failed")

    source = Input()
    simulation = FastSimulation(SFG([source], [Output(source)]), [failing_provider])
    with pytest.raises(ValueError, match="input callback failed"):
        simulation.step()
    assert simulation.iteration == 0
    assert not simulation.results
    simulation.set_input(0, 3)
    assert simulation.step() == [3]


def test_custom_operation_survives_graph_deletion():
    class CustomNegation(Negation):
        @classmethod
        def type_name(cls):
            return "custom_negation"

    source = Input()
    graph = SFG([source], [Output(CustomNegation(source))])
    simulation = FastSimulation(graph, [[1, -3, 2 + 4j]])
    del graph
    gc.collect()

    assert simulation.run() == [-2 - 4j]
    np.testing.assert_array_equal(simulation.results["out0"], [-1, 3, -2 - 4j])


def test_strided_numpy_input():
    source = Input()
    values = np.array([1 + 2j, 100, -3 + 4j, 100, 5 - 6j])[::2]
    simulation = FastSimulation(SFG([source], [Output(source)]), [values])
    simulation.run()

    np.testing.assert_array_equal(simulation.results["out0"], values)


def _unexpected_python_evaluation(*args, **kwargs):
    pytest.fail("Built-in operation called back into Python")


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("complex_inputs", [False, True])
@pytest.mark.parametrize(
    ("operation_type", "parameters"),
    [
        (ba.Negation, {}),
        (ba.ImaginaryMultiplication, {}),
        (ba.Addition, {"mul_j": True, "in0_scale": 1, "out0_scale": 2}),
        (ba.Subtraction, {"mul_j": True, "in1_scale": 2}),
        (ba.AddSub, {"is_add": True}),
        (ba.AddSub, {"is_add": False, "in0_scale": 2, "out0_scale": 1}),
        (ba.Multiplication, {}),
        (ba.Division, {}),
        (ba.SquareRoot, {}),
        (ba.Absolute, {}),
        (ba.ComplexConjugate, {}),
        (ba.ConstantMultiplication, {"value": 0.25 - 0.5j}),
        (ba.MAD, {"do_add": True}),
        (ba.MAD, {"do_add": False}),
        (ba.MADS, {"is_add": True, "do_addsub": True}),
        (ba.MADS, {"is_add": False, "do_addsub": True}),
        (ba.MADS, {"is_add": True, "do_addsub": False}),
        (ba.MADS, {"is_add": False, "do_addsub": False}),
        (ba.Reciprocal, {}),
        (ba.ReciprocalSquareRoot, {}),
        (ba.RightShift, {"value": 3}),
        (ba.LeftShift, {"value": 2}),
        (ba.Shift, {"value": -2}),
        (ba.Shift, {"value": 3}),
        (ba.ReplaceZero, {"value": 0.25}),
        (ba.ReplaceZeroWithIndicator, {}),
        (ba.SafeReciprocal, {}),
        (ba.SafeReciprocalWithIndicator, {}),
        (ba.ReplaceZeroWithIndicator, {"real_valued": True}),
        (ba.SafeReciprocal, {"real_valued": True}),
        (ba.SafeReciprocalWithIndicator, {"real_valued": True}),
        (ba.ComplexToReal, {}),
        (ba.Select, {}),
        (ba.ConstantSelect, {"value0": 0.5j, "value1": -3}),
        (ba.ConstantSemiSelect, {"value": -1, "constant_on_true": False}),
        (ba.ConditionalSwap, {}),
        (ba.Not, {}),
        (ba.AndNot, {}),
        (ba.TwoInputBoolean, {"mode": "xor"}),
        (ba.R2Butterfly, {}),
        (ba.Rotation, {"resolution": 8, "position": 3}),
        (ba.R2DIFButterfly, {"resolution": 8, "position": 1}),
        (ba.R2DITButterfly, {"resolution": 8, "position": 3}),
        (ba.R2TFButterfly, {"resolution": 8, "position0": 1, "position1": 3}),
        (ba.R4Butterfly, {}),
        (ba.R3Winograd, {}),
        (ba.R5Winograd, {}),
        (ba.R7Winograd, {}),
        (ba.SymmetricTwoportAdaptor, {"value": 0.25}),
        (ba.SeriesTwoportAdaptor, {"value": 0.75}),
        (ba.ParallelTwoportAdaptor, {"value": 1.25}),
        (ba.SeriesThreeportAdaptor, {"value": (0.25, 1.25)}),
        (ba.ParallelThreePortAdaptor, {"value": (0.25, 1.25)}),
        (ba.SeriesFourPortAdaptor, {"value": (0.25, 0.5, 0.875)}),
        (ba.ParallelFourPortAdaptor, {"value": (0.25, 0.5, 0.875)}),
        (ba.ReflectionFreeSeriesThreeportAdaptor, {"value": 0.75}),
        (ba.ReflectionFreeParallelThreePortAdaptor, {"value": 0.75}),
    ],
)
def test_native_operation_parity(
    operation_type, parameters, complex_inputs, nested, monkeypatch
):
    operation = operation_type(**parameters)
    sources = [Input() for _ in operation.inputs]
    for port, source in zip(operation.inputs, sources, strict=True):
        port.connect(source)
    # Request a nonzero output first, and reuse it after the other outputs.
    indices = [*reversed(range(operation.output_count)), 0]
    graph = SFG(sources, [Output(operation.output(i)) for i in indices])
    if nested:
        outer_inputs = [Input() for _ in sources]
        inner = graph(*outer_inputs)
        graph = SFG(outer_inputs, [Output(port) for port in inner.outputs])
    inputs = [
        [2 + i, -3.5 - i, 0.5, 0, (i + 1) * (1 + 2j) if complex_inputs else i + 1]
        for i in range(len(sources))
    ]
    reference = Simulation(graph, inputs)
    reference.run()
    monkeypatch.setattr(operation_type, "evaluate", _unexpected_python_evaluation)
    fast = FastSimulation(graph, inputs)
    fast.run()

    assert reference.results.keys() <= fast.results.keys()
    for key in reference.results:
        np.testing.assert_allclose(
            fast.results[key],
            reference.results[key],
            rtol=1e-13,
            atol=1e-13,
            err_msg=key,
        )


@pytest.mark.parametrize(
    "operation_type",
    [ba.Min, ba.Max, ba.Comparator, ba.CopySign, ba.RealToComplex],
)
def test_native_real_operations(operation_type, monkeypatch):
    in0, in1 = Input(), Input()
    operation = operation_type(in0, in1)
    graph = SFG([in0, in1], [Output(port) for port in operation.outputs])
    inputs = [[3, -4.5, -0.0, 0.0], [-2, 1, 0.0, -0.0]]
    reference = Simulation(graph, inputs)
    reference.run()
    monkeypatch.setattr(operation_type, "evaluate", _unexpected_python_evaluation)
    fast = FastSimulation(graph, inputs)
    fast.run()
    for i in range(operation.output_count):
        np.testing.assert_array_equal(
            fast.results[f"out{i}"], reference.results[f"out{i}"]
        )
        np.testing.assert_array_equal(
            np.signbit(fast.results[f"out{i}"].real),
            np.signbit(np.real(reference.results[f"out{i}"])),
        )


def test_native_hypot(monkeypatch):
    a, b = Input(), Input()
    graph = SFG([a, b], Output(ba.Hypot(a, b)))
    monkeypatch.setattr(ba.Hypot, "evaluate", _unexpected_python_evaluation)
    fast = FastSimulation(graph, [[-3, 3e200, 3e-200], [4, 4e200, 4e-200]])
    fast.run()
    np.testing.assert_allclose(fast.results["out0"], [5, 5e200, 5e-200], rtol=1e-14)


def test_native_reciprocal_hypot(monkeypatch):
    a, b = Input(), Input()
    graph = SFG([a, b], Output(ba.ReciprocalHypot(a, b)))
    largest = np.finfo(float).max
    inputs = [[-3, 0, largest, np.inf, np.nan], [4, -0.0, largest, np.nan, 1]]
    expected = [
        ba.ReciprocalHypot().evaluate(x, y) for x, y in zip(*inputs, strict=True)
    ]
    monkeypatch.setattr(ba.ReciprocalHypot, "evaluate", _unexpected_python_evaluation)
    fast = FastSimulation(graph, inputs)
    fast.run()
    np.testing.assert_allclose(fast.results["out0"], expected, rtol=1e-14, atol=0)


@pytest.mark.parametrize(
    "operation_type",
    [
        ba.Min,
        ba.Max,
        ba.Comparator,
        ba.CopySign,
        ba.Hypot,
        ba.ReciprocalHypot,
        ba.RealToComplex,
        ba.LessThan,
    ],
)
def test_real_operations_reject_complex_inputs(operation_type):
    in0, in1 = Input(), Input()
    operation = operation_type(in0, in1)
    graph = SFG([in0, in1], [Output(operation.output(0))])
    with pytest.raises((ValueError, TypeError), match=r"[Cc]omplex|real"):
        FastSimulation(graph, [1 + 2j, 3]).step()


@pytest.mark.parametrize("predicate", ["<", "<=", ">", ">=", "==", "!="])
@pytest.mark.parametrize("named", [False, True])
def test_native_comparisons(predicate, named, monkeypatch):
    in0, in1 = Input(), Input()
    if named:
        operation_type = {
            "<": ba.LessThan,
            "<=": ba.LessThanOrEqual,
            ">": ba.GreaterThan,
            ">=": ba.GreaterThanOrEqual,
            "==": ba.Equal,
            "!=": ba.NotEqual,
        }[predicate]
        operation = operation_type(in0, in1)
    else:
        operation = ba.Comparison(predicate, in0, in1)
    graph = SFG([in0, in1], [Output(operation)])
    inputs = [[1, 2, 3, float("nan"), float("inf")], [2, 2, 1, 0, float("inf")]]
    if predicate in ("==", "!="):
        inputs[0] += [1 + 2j, 1 + 2j]
        inputs[1] += [1 + 2j, 1 - 2j]
    reference = Simulation(graph, inputs)
    reference.run()
    monkeypatch.setattr(type(operation), "evaluate", _unexpected_python_evaluation)
    fast = FastSimulation(graph, inputs)
    fast.run()
    np.testing.assert_array_equal(fast.results["out0"], reference.results["out0"])


@pytest.mark.parametrize("real_valued", [None, False, True])
@pytest.mark.parametrize(
    "operation_type",
    [
        ba.Division,
        ba.SquareRoot,
        ba.Absolute,
        ba.Reciprocal,
        ba.ReciprocalSquareRoot,
        ba.ReplaceZero,
    ],
)
def test_real_valued_arithmetic(operation_type, real_valued):
    sources = [Input(), Input()] if operation_type is ba.Division else [Input()]
    operation = operation_type(real_valued=real_valued)
    for port, source in zip(operation.inputs, sources, strict=True):
        port.connect(source)
    graph = SFG(sources, [Output(operation)])
    inputs = [[4 + 3j, 0j, -4 + 2j, 2j, 9 + 1j]]
    if len(sources) == 2:
        inputs.append([2 + 1j, 0j, 2j, -3, 0])
    reference = Simulation(graph, inputs)
    fast = FastSimulation(graph, inputs)
    with np.errstate(invalid="ignore", divide="ignore"):
        reference.run()
        fast.run()
    np.testing.assert_allclose(fast.results["out0"], reference.results["out0"])


@pytest.mark.parametrize(
    "adaptor_type",
    [
        ba.ReflectionFreeSeriesThreeportAdaptor,
        ba.ReflectionFreeParallelThreePortAdaptor,
    ],
)
def test_reflection_free_feedback(adaptor_type):
    in0, in1 = Input(), Input()
    adaptor = adaptor_type(0.25, in0=in0, in2=in1)
    adaptor.input(1).connect(adaptor.output(1))
    graph = SFG([in0, in1], [Output(port) for port in adaptor.outputs])
    inputs = [[1, 3, -5], [2, -4, 6]]
    reference = Simulation(graph, inputs)
    reference.run()
    fast = FastSimulation(graph, inputs)
    fast.run()
    for key in ("out0", "out1", "out2"):
        np.testing.assert_array_equal(fast.results[key], reference.results[key])


def test_memory_io_operations():
    source = ba.MemoryRead(address=3, memory_name="data")
    graph = SFG([source], [ba.MemoryWrite(address=4, in0=ba.Negation(source))])
    inputs = [[1, -3, 4 + 2j]]
    reference = Simulation(graph, inputs)
    reference.run()
    fast = FastSimulation(graph, inputs)
    fast.run()
    np.testing.assert_array_equal(fast.results["write0"], reference.results["write0"])


def test_clear_state_restores_delay_initial_value():
    source = Input()
    graph = SFG([source], [Output(Delay(source, initial_value=7 + 2j))])
    simulation = FastSimulation(graph, [3])
    assert simulation.step() == [7 + 2j]
    assert simulation.step() == [3]

    simulation.clear_state()

    assert simulation.iteration == 2
    assert simulation.step() == [7 + 2j]
    np.testing.assert_array_equal(simulation.results["out0"], [7 + 2j, 3, 7 + 2j])


@pytest.mark.parametrize("depth", [2, 17])
def test_nested_custom_operations(depth):
    class CustomNegation(Negation):
        @classmethod
        def type_name(cls):
            return "custom_negation"

    source = Input()
    value = source
    for _ in range(depth):
        value = CustomNegation(AddSub(in0=value, in1=Constant(1), in0_scale=1))
    graph = SFG([source], [Output(value)])
    inputs = [[0, 1, -3, 0.5]]
    fast = FastSimulation(graph, inputs)
    reference = Simulation(graph, inputs)

    fast.run()
    reference.run()

    np.testing.assert_array_equal(fast.results["out0"], reference.results["out0"])


def test_delays_discovered_while_compiling_delay_inputs():
    source = Input()
    value = source
    for initial_value in [1, 2, 3, 4]:
        value = Delay(value, initial_value=initial_value)
    graph = SFG([source], [Output(value)])
    fast = FastSimulation(graph, [[10, 20, 30, 40, 50, 60]])

    fast.run()

    np.testing.assert_array_equal(fast.results["out0"], [4, 3, 2, 1, 10, 20])


@pytest.mark.parametrize("value", [9.25, -3.5, 2 + 3j])
@pytest.mark.parametrize(
    ("method", "args"),
    [("step", ()), ("run", ()), ("run_for", (2,)), ("run_until", (2,))],
)
def test_full_precision_execution(value, method, args):
    source = Input()
    graph = SFG([source], [Output(Addition(source, source))])
    simulation = FastSimulation(graph, [[value, value]])

    assert getattr(simulation, method)(*args) == [2 * value]
    np.testing.assert_array_equal(
        simulation.results["out0"], [2 * value] * simulation.iteration
    )


@pytest.mark.parametrize("keyword", ["bits_override", "quantize"])
@pytest.mark.parametrize(
    ("method", "args"),
    [("step", ()), ("run", ()), ("run_for", (1,)), ("run_until", (1,))],
)
def test_removed_quantization_arguments(keyword, method, args):
    source = Input()
    simulation = FastSimulation(SFG([source], [Output(source)]), [[1]])

    with pytest.raises(TypeError):
        getattr(simulation, method)(
            *args, **{keyword: 3 if keyword == "bits_override" else False}
        )
    assert simulation.iteration == 0
    assert not simulation.results


def test_native_compound_operation_preserves_fractional_result():
    in0, in1 = Input(), Input()
    operation = AddSub(in0=in0, in1=in1, in0_scale=1, in1_scale=1, out0_scale=1)
    simulation = FastSimulation(SFG([in0, in1], [Output(operation)]), [6, 3])

    assert simulation.step() == [2.25]


def test_dontcare_preserves_python_random_generator():
    import random

    state = random.getstate()
    try:
        graph = SFG([], [Output(ba.DontCare())])
        random.seed(1234)
        reference = Simulation(graph)
        reference.run_for(4)
        random.seed(1234)
        fast = FastSimulation(graph)
        fast.run_for(4)
        np.testing.assert_array_equal(fast.results["out0"], reference.results["out0"])
    finally:
        random.setstate(state)


@pytest.mark.parametrize("operation_type", [Addition, Subtraction, AddSub])
@pytest.mark.parametrize("mul_j", [False, True])
@pytest.mark.parametrize(
    ("in0_scale", "in1_scale", "out0_scale"),
    [(0, 0, 0), (1, 0, 0), (0, 2, 0), (0, 0, 1), (1, 2, 1)],
)
def test_scaled_adders(operation_type, mul_j, in0_scale, in1_scale, out0_scale):
    in0, in1 = Input(), Input()
    operation = operation_type(
        in0=in0,
        in1=in1,
        in0_scale=in0_scale,
        in1_scale=in1_scale,
        out0_scale=out0_scale,
        mul_j=mul_j,
    )
    if operation_type is AddSub:
        operation.is_add = False
    sfg = SFG([in0, in1], [Output(operation)])
    inputs = [[9, -5, 3.5, 4 + 8j], [3, 7, -1.5, 2 - 4j]]
    fast = FastSimulation(sfg, inputs)
    reference = Simulation(sfg, inputs)
    fast.run()
    reference.run()
    np.testing.assert_array_equal(fast.results["out0"], reference.results["out0"])


class TestRunFor:
    def test_with_lambdas_as_input(self, sfg_two_inputs_two_outputs):
        simulation = FastSimulation(
            sfg_two_inputs_two_outputs, [lambda n: n + 3, lambda n: 1 + n * 2]
        )

        output = simulation.run_for(101, save_results=True)

        assert output[0] == 304
        assert output[1] == 505

        assert simulation.results["out0"][100] == 304
        assert simulation.results["out1"][100] == 505

        assert simulation.results["in0"][0] == 3
        assert simulation.results["in1"][0] == 1
        assert simulation.results["add0"][0] == 4
        assert simulation.results["add1"][0] == 5
        assert simulation.results["out0"][0] == 4
        assert simulation.results["out1"][0] == 5

        assert simulation.results["in0"][1] == 4
        assert simulation.results["in1"][1] == 3
        assert simulation.results["add0"][1] == 7
        assert simulation.results["add1"][1] == 10
        assert simulation.results["out0"][1] == 7
        assert simulation.results["out1"][1] == 10

        assert simulation.results["in0"][2] == 5
        assert simulation.results["in1"][2] == 5
        assert simulation.results["add0"][2] == 10
        assert simulation.results["add1"][2] == 15
        assert simulation.results["out0"][2] == 10
        assert simulation.results["out1"][2] == 15

        assert simulation.results["in0"][3] == 6
        assert simulation.results["in1"][3] == 7
        assert simulation.results["add0"][3] == 13
        assert simulation.results["add1"][3] == 20
        assert simulation.results["out0"][3] == 13
        assert simulation.results["out1"][3] == 20

    def test_with_numpy_arrays_as_input(self, sfg_two_inputs_two_outputs):
        input0 = np.array([5, 9, 25, -5, 7])
        input1 = np.array([7, 3, 3, 54, 2])
        simulation = FastSimulation(sfg_two_inputs_two_outputs, [input0, input1])

        output = simulation.run_for(5, save_results=True)

        assert output[0] == 9
        assert output[1] == 11

        assert isinstance(simulation.results["in0"], np.ndarray)
        assert isinstance(simulation.results["in1"], np.ndarray)
        assert isinstance(simulation.results["add0"], np.ndarray)
        assert isinstance(simulation.results["add1"], np.ndarray)
        assert isinstance(simulation.results["out0"], np.ndarray)
        assert isinstance(simulation.results["out1"], np.ndarray)

        assert simulation.results["in0"][0] == 5
        assert simulation.results["in1"][0] == 7
        assert simulation.results["add0"][0] == 12
        assert simulation.results["add1"][0] == 19
        assert simulation.results["out0"][0] == 12
        assert simulation.results["out1"][0] == 19

        assert simulation.results["in0"][1] == 9
        assert simulation.results["in1"][1] == 3
        assert simulation.results["add0"][1] == 12
        assert simulation.results["add1"][1] == 15
        assert simulation.results["out0"][1] == 12
        assert simulation.results["out1"][1] == 15

        assert simulation.results["in0"][2] == 25
        assert simulation.results["in1"][2] == 3
        assert simulation.results["add0"][2] == 28
        assert simulation.results["add1"][2] == 31
        assert simulation.results["out0"][2] == 28
        assert simulation.results["out1"][2] == 31

        assert simulation.results["in0"][3] == -5
        assert simulation.results["in1"][3] == 54
        assert simulation.results["add0"][3] == 49
        assert simulation.results["add1"][3] == 103
        assert simulation.results["out0"][3] == 49
        assert simulation.results["out1"][3] == 103

        assert simulation.results["out0"][4] == 9
        assert simulation.results["out1"][4] == 11

    def test_with_numpy_array_overflow(self, sfg_two_inputs_two_outputs):
        input0 = np.array([5, 9, 25, -5, 7])
        input1 = np.array([7, 3, 3, 54, 2])
        simulation = FastSimulation(sfg_two_inputs_two_outputs, [input0, input1])
        simulation.run_for(5)
        with pytest.raises(IndexError):
            simulation.step()

    def test_run_whole_numpy_array(self, sfg_two_inputs_two_outputs):
        input0 = np.array([5, 9, 25, -5, 7])
        input1 = np.array([7, 3, 3, 54, 2])
        simulation = FastSimulation(sfg_two_inputs_two_outputs, [input0, input1])
        simulation.run()
        assert len(simulation.results["out0"]) == 5
        assert len(simulation.results["out1"]) == 5
        with pytest.raises(IndexError):
            simulation.step()

    def test_delay(self, sfg_delay):
        simulation = FastSimulation(sfg_delay)
        simulation.set_input(0, [5, -2, 25, -6, 7, 0])
        simulation.run_for(6, save_results=True)

        assert simulation.results["out0"][0] == 0
        assert simulation.results["out0"][1] == 5
        assert simulation.results["out0"][2] == -2
        assert simulation.results["out0"][3] == 25
        assert simulation.results["out0"][4] == -6
        assert simulation.results["out0"][5] == 7

    def test_find_result_key(self, precedence_sfg_delays):
        sim = FastSimulation(
            precedence_sfg_delays,
            [[0, 4, 542, 42, 31.314, 534.123, -453415, 5431]],
        )
        sim.run()
        assert (
            sim.results[precedence_sfg_delays.find_result_keys_by_name("ADD2")[0]][4]
            == 31220
        )
        assert (
            sim.results[precedence_sfg_delays.find_result_keys_by_name("A1")[0]][2]
            == 80
        )


class TestRun:
    def test_save_results(self, sfg_two_inputs_two_outputs):
        simulation = FastSimulation(sfg_two_inputs_two_outputs, [2, 3])
        assert not simulation.results
        simulation.run_for(10, save_results=False)
        assert not simulation.results
        simulation.run_for(10)
        assert len(simulation.results["out0"]) == 10
        assert len(simulation.results["out1"]) == 10
        simulation.run_for(10, save_results=True)
        assert len(simulation.results["out0"]) == 20
        assert len(simulation.results["out1"]) == 20
        simulation.run_for(10, save_results=False)
        assert len(simulation.results["out0"]) == 20
        assert len(simulation.results["out1"]) == 20
        simulation.run_for(13, save_results=True)
        assert len(simulation.results["out0"]) == 33
        assert len(simulation.results["out1"]) == 33
        simulation.step(save_results=False)
        assert len(simulation.results["out0"]) == 33
        assert len(simulation.results["out1"]) == 33
        simulation.step()
        assert len(simulation.results["out0"]) == 34
        assert len(simulation.results["out1"]) == 34
        simulation.clear_results()
        assert not simulation.results

    def test_nested(self, sfg_nested):
        input0 = np.array([5, 9])
        input1 = np.array([7, 3])
        simulation = FastSimulation(sfg_nested, [input0, input1])

        output0 = simulation.step()
        output1 = simulation.step()

        assert output0[0] == 11405
        assert output1[0] == 4221

    def test_accumulator(self, sfg_accumulator):
        data_in = np.array([5, -2, 25, -6, 7, 0])
        reset = np.array([0, 0, 0, 1, 0, 0])
        simulation = FastSimulation(sfg_accumulator, [data_in, reset])
        output0 = simulation.step()
        output1 = simulation.step()
        output2 = simulation.step()
        output3 = simulation.step()
        output4 = simulation.step()
        output5 = simulation.step()
        assert output0[0] == 0
        assert output1[0] == 5
        assert output2[0] == 3
        assert output3[0] == 28
        assert output4[0] == 0
        assert output5[0] == 7

    def test_simple_accumulator(self, sfg_simple_accumulator):
        data_in = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
        simulation = FastSimulation(sfg_simple_accumulator, [data_in])
        simulation.run()
        assert list(simulation.results["out0"]) == [
            0,
            1,
            3,
            6,
            10,
            15,
            21,
            28,
            36,
            45,
        ]

    def test_simple_filter(self, sfg_simple_filter):
        input0 = np.array([1, 2, 3, 4, 5])
        simulation = FastSimulation(sfg_simple_filter, [input0])
        simulation.run_for(len(input0), save_results=True)
        assert all(simulation.results["out0"] == np.array([0, 1.0, 2.5, 4.25, 6.125]))

    def test_custom_operation(self, sfg_custom_operation):
        simulation = FastSimulation(sfg_custom_operation, [lambda n: n + 1])
        simulation.run_for(5)
        np.testing.assert_array_equal(simulation.results["out0"], [2, 4, 6, 8, 10])
        np.testing.assert_array_equal(simulation.results["out1"], [2, 4, 8, 16, 32])


class TestLarge:
    def test_1k_additions(self):
        prev_op = Addition(Constant(1), Constant(1))
        for _ in range(999):
            prev_op = Addition(prev_op, Constant(2))
        sfg = SFG(outputs=[Output(prev_op)])
        simulation = FastSimulation(sfg, [])
        assert simulation.step()[0] == 2000

    def test_1k_subtractions(self):
        prev_op = Subtraction(Constant(0), Constant(2))
        for _ in range(999):
            prev_op = Subtraction(prev_op, Constant(2))
        sfg = SFG(outputs=[Output(prev_op)])
        simulation = FastSimulation(sfg, [])
        assert simulation.step()[0] == -2000

    def test_1k_butterfly(self):
        prev_op_add = Addition(Constant(1), Constant(1))
        prev_op_sub = Subtraction(Constant(-1), Constant(1))
        for _ in range(499):
            prev_op_add = Addition(prev_op_add, Constant(2))
        for _ in range(499):
            prev_op_sub = Subtraction(prev_op_sub, Constant(2))
        butterfly = R2Butterfly(prev_op_add, prev_op_sub)
        sfg = SFG(outputs=[Output(butterfly.output(0)), Output(butterfly.output(1))])
        simulation = FastSimulation(sfg, [])
        assert list(simulation.step()) == [0, 2000]
