import apytypes as apy
import numpy as np
import pytest

from b_asic.data_type import DataType, OverflowMode
from b_asic.quantization import QuantizationMode
from b_asic.sfg import SFG
from b_asic.signal_generator import (
    Constant,
    FromFile,
    Gaussian,
    Impulse,
    Sinusoid,
    Step,
    Uniform,
    ZeroPad,
)
from b_asic.simulation import Simulation
from b_asic.special_operations import Input, Output
from b_asic.wdf_operations import (
    ReflectionFreeParallelThreePortAdaptor,
    ReflectionFreeSeriesThreeportAdaptor,
)


class TestRunFor:
    @pytest.mark.parametrize(
        "provider",
        [
            Constant(0.5),
            Gaussian(seed=1, scale=0.1),
            Impulse(),
            Sinusoid(0.1),
            Step(),
            Uniform(seed=1, low=-0.5, high=0.5),
            ZeroPad([0.5 + 0j, 0.25 + 0j]),
        ],
    )
    def test_real_signal_generators_with_finite_data_type(self, provider):
        source = Input()
        simulation = Simulation(
            SFG([source], [Output(source)]),
            [provider],
            data_type=DataType(wl=(2, 8)),
        )

        simulation.run_for(3, save_results=True)

        assert len(simulation.results["out0"]) == 3

    def test_real_file_signal_with_finite_data_type(self, tmp_path):
        input_file = tmp_path / "input.txt"
        input_file.write_text("0.5\n0.25\n0.0\n")
        source = Input()
        simulation = Simulation(
            SFG([source], [Output(source)]),
            [FromFile(input_file)],
            data_type=DataType(wl=(2, 8)),
        )

        simulation.run_for(3, save_results=True)

        assert len(simulation.results["out0"]) == 3

    def test_with_lambdas_as_input(self, sfg_two_inputs_two_outputs):
        simulation = Simulation(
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

        assert simulation.iteration == 101

    def test_with_numpy_arrays_as_input(self, sfg_two_inputs_two_outputs):
        input0 = np.array([5, 9, 25, -5, 7])
        input1 = np.array([7, 3, 3, 54, 2])
        simulation = Simulation(sfg_two_inputs_two_outputs, [input0, input1])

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
        simulation = Simulation(sfg_two_inputs_two_outputs, [input0, input1])
        simulation.run_for(5)
        with pytest.raises(IndexError):
            simulation.step()

    def test_run_whole_numpy_array(self, sfg_two_inputs_two_outputs):
        input0 = np.array([5, 9, 25, -5, 7])
        input1 = np.array([7, 3, 3, 54, 2])
        simulation = Simulation(sfg_two_inputs_two_outputs, [input0, input1])
        simulation.run()
        assert len(simulation.results["out0"]) == 5
        assert len(simulation.results["out1"]) == 5
        with pytest.raises(IndexError):
            simulation.step()

    def test_delay(self, sfg_delay):
        simulation = Simulation(sfg_delay)
        simulation.set_input(0, [5, -2, 25, -6, 7, 0])
        simulation.run_for(6, save_results=True)

        assert simulation.results["out0"][0] == 0
        assert simulation.results["out0"][1] == 5
        assert simulation.results["out0"][2] == -2
        assert simulation.results["out0"][3] == 25
        assert simulation.results["out0"][4] == -6
        assert simulation.results["out0"][5] == 7

    def test_delay_single_input_sequence(self, sfg_delay):
        simulation = Simulation(sfg_delay, [[5, -2, 25, -6, 7, 0]])
        simulation.run_for(6, save_results=True)

        assert simulation.results["out0"][0] == 0
        assert simulation.results["out0"][1] == 5
        assert simulation.results["out0"][2] == -2
        assert simulation.results["out0"][3] == 25
        assert simulation.results["out0"][4] == -6
        assert simulation.results["out0"][5] == 7

    def test_delay_single_input_generator(self, sfg_delay):
        simulation = Simulation(sfg_delay, [Impulse()])
        simulation.run_for(3, save_results=True)

        assert simulation.results["out0"][0] == 0
        assert simulation.results["out0"][1] == 1
        assert simulation.results["out0"][2] == 0

    def test_two_inputs_single_array(self, sfg_two_inputs_two_outputs):
        input_data = [5, 7, 9]
        with pytest.raises(ValueError, match=r"Wrong number of inputs supplied"):
            Simulation(sfg_two_inputs_two_outputs, input_data)

    def test_find_result_key(self, precedence_sfg_delays):
        sim = Simulation(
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

    def test_fir_filter(self):
        from b_asic.sfg_generators import fir

        h = list(range(300))
        sfg = fir(h)

        input_data = [1] + [0 for _ in range(299)]
        simulation = Simulation(sfg, input_data)
        res = simulation.run_for(len(input_data), save_results=True)
        assert res[0] == h[-1]
        assert np.allclose(simulation.results["out0"], h)


class TestRun:
    def test_trace_widens_without_changing_snapshot(self):
        source = Input()
        sim = Simulation(SFG([source], [Output(source)]), [[1, 0.5, 2j]])
        sim.step()
        assert isinstance(sim._traces["out0"].buffer, np.ndarray)
        snapshot = sim.results["out0"]
        sim.run()
        np.testing.assert_array_equal(snapshot, [1])
        np.testing.assert_array_equal(sim.results["out0"], [1, 0.5, 2j])

    def test_unconfigured_apy_trace_checks_word_lengths(self):
        source = Input()
        samples = [apy.fx(1, 2, 0), apy.fx(0.375, 4, 3), apy.fx(-1, 2, 0)]
        sim = Simulation(SFG([source], [Output(source)]), [samples])
        sim.run()
        assert sim.results["out0"].is_identical(apy.fx([1, 0.375, -1], 4, 3))

    def test_reserved_constant_trace_only_exposes_completed_periods(self):
        from b_asic import Constant

        source = Input()
        sim = Simulation(SFG([source], [Output(source + Constant(3))]), [[1, 2]])
        with pytest.raises(IndexError):
            sim.run_for(8)
        np.testing.assert_array_equal(sim.results["c0"], [3, 3])
        sim.set_input(0, 4)
        sim.step()
        np.testing.assert_array_equal(sim.results["out0"], [4, 5, 7])
        np.testing.assert_array_equal(sim.results["c0"], [3, 3, 3])

    def test_boolean_and_numeric_traces_with_finite_arithmetic(self):
        from b_asic import GreaterThan

        source = Input()
        positive = GreaterThan(source, 0 * source)
        sim = Simulation(
            SFG([source], [Output(positive), Output(source)]),
            [[-1, 1]],
            DataType(wl=(3, 5)),
        )
        sim.run()
        assert isinstance(sim._traces["out1"].buffer, apy.APyFixedArray)
        assert sim.results["out0"].dtype == np.bool_
        np.testing.assert_array_equal(sim.results["out0"], [False, True])
        expected = apy.fx([-1, 1], 3, 5)
        assert sim.results["out1"].is_identical(expected)
        snapshot = sim.results["out1"]
        snapshot[0] = apy.fx(0, 3, 5)
        assert sim.results["out1"].is_identical(expected)

    def test_save_results(self, sfg_two_inputs_two_outputs):
        simulation = Simulation(sfg_two_inputs_two_outputs, [2, 3])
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
        simulation = Simulation(sfg_nested, [input0, input1])

        output0 = simulation.step()
        output1 = simulation.step()

        assert output0[0] == 11405
        assert output1[0] == 4221

    def test_accumulator(self, sfg_accumulator):
        data_in = np.array([5, -2, 25, -6, 7, 0])
        reset = np.array([0, 0, 0, 1, 0, 0])
        simulation = Simulation(sfg_accumulator, [data_in, reset])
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
        simulation = Simulation(sfg_simple_accumulator, [data_in])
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
        simulation = Simulation(sfg_simple_filter, [input0])
        simulation.run_for(len(input0), save_results=True)
        assert all(simulation.results["out0"] == np.array([0, 1.0, 2.5, 4.25, 6.125]))

    def test_nested_sfg(self, sfg_nested_sfg):
        sim = Simulation(sfg_nested_sfg, [[1, 2, 3, 4, 5]])
        sim.run()
        assert list(sim.results["out0"]) == [0, 1, 2, 3, 4]

    def test_custom_operation(self, sfg_custom_operation):
        simulation = Simulation(sfg_custom_operation, [lambda n: n + 1])
        simulation.run_for(5)
        assert all(simulation.results["out0"] == np.array([2, 4, 6, 8, 10]))
        assert all(simulation.results["out1"] == np.array([2, 4, 8, 16, 32]))


class TestTopologicalEvaluation:
    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize("data_type", [None, DataType(wl=(5, 4))])
    @pytest.mark.parametrize(
        ("adaptor_type", "expected"),
        [
            (
                ReflectionFreeSeriesThreeportAdaptor,
                ([1.75, 2.75, 3.75], [-6, -7, -8], [3.25, 3.25, 3.25]),
            ),
            (
                ReflectionFreeParallelThreePortAdaptor,
                ([6, 5.5, 5], [3.5, 3.75, 4], [4, 4.5, 5]),
            ),
        ],
    )
    def test_reflection_free_feedback(self, nested, data_type, adaptor_type, expected):
        from b_asic import SFG, Constant, Input, Output

        source = Input()
        adaptor = adaptor_type(0.25, source, in2=Constant(4))
        adaptor.input(1).connect(adaptor.output(1) + 1)
        graph = SFG([source], [Output(port) for port in adaptor.outputs])
        if nested:
            outer_source = Input()
            graph <<= outer_source
            graph = SFG([outer_source], [Output(port) for port in graph.outputs])

        simulation = Simulation(graph, [[2, 3, 4]], data_type)
        assert [float(value) for value in simulation.run()] == [
            values[-1] for values in expected
        ]
        for index, values in enumerate(expected):
            assert [
                float(value) for value in simulation.results[f"out{index}"]
            ] == values
        prefix = "sfg0." if nested else ""
        assert [
            float(value)
            for value in simulation.results[f"{prefix}{adaptor_type.type_name()}0.0"]
        ] == expected[0]

    @pytest.mark.parametrize("output_index", [0, 2])
    @pytest.mark.parametrize(
        "adaptor_type",
        [ReflectionFreeSeriesThreeportAdaptor, ReflectionFreeParallelThreePortAdaptor],
    )
    def test_reflection_free_combinational_cycle(self, output_index, adaptor_type):
        from b_asic import SFG, Constant, Input, Output

        source = Input()
        adaptor = adaptor_type(0.25, source, in2=Constant(4))
        adaptor.input(1).connect(adaptor.output(output_index))
        with pytest.raises(RuntimeError, match="Direct feedback loop"):
            Simulation(SFG([source], [Output(adaptor.output(1))]))

    def test_reflection_free_feedback_updates_delay(self):
        from b_asic import SFG, Delay, Input, Output

        source = Input()
        delay = Delay(initial_value=4)
        adaptor = ReflectionFreeSeriesThreeportAdaptor(0.25, source, in2=delay)
        adaptor.input(1).connect(adaptor.output(1) + 1)
        delay <<= adaptor.output(2)
        simulation = Simulation(
            SFG([source], [Output(port) for port in adaptor.outputs]), [2]
        )
        assert simulation.run_for(3) == [1.75, -4.5, 1.75]
        np.testing.assert_array_equal(simulation.results["t0"], [4, 3.25, 2.5])
        np.testing.assert_array_equal(simulation.results["out2"], [3.25, 2.5, 1.75])

    def test_reuses_evaluation_order(self, sfg_delay, monkeypatch):
        get_order = Simulation._build_evaluation_order
        calls = []

        def counted_get_order(self):
            calls.append(self)
            return get_order(self)

        monkeypatch.setattr(Simulation, "_build_evaluation_order", counted_get_order)
        simulation = Simulation(sfg_delay, [1])
        assert simulation.run_for(3) == [1]
        assert len(calls) == 1

    def test_setup_copies_graph_once_and_isolates_evaluation(self, monkeypatch):
        from b_asic import ConstantMultiplication

        source = Input()
        graph = SFG(source, Output(ConstantMultiplication(2, source)))
        copies = []
        copy_graph = SFG.__call__

        def counted_copy(self, *args, **kwargs):
            copies.append(self)
            return copy_graph(self, *args, **kwargs)

        monkeypatch.setattr(SFG, "__call__", counted_copy)
        simulation = Simulation(graph, [[3, 4]])
        graph.find_by_type(ConstantMultiplication)[0].value = 10
        assert simulation.step() == [6]
        assert copies == [graph]
        assert graph.input_operations[0].value == 0

        exposed = simulation.sfg
        assert exposed.input_operations[0].value == 3
        exposed.find_by_type(ConstantMultiplication)[0].value = 20
        assert simulation.step() == [8]
        assert simulation.sfg is exposed
        assert exposed.input_operations[0].value == 4

    def test_binds_builtin_scalar_calls(self, monkeypatch):
        from b_asic import MAD, Addition, Negation
        from b_asic.operation import AbstractOperation

        source = Input()
        graph = SFG([source], [Output(MAD(-source, source, source + 1))])
        simulation = Simulation(graph, [[0.5, 1.5]], DataType(wl=(3, 2)))

        def unexpected_lookup(*args, **kwargs):
            pytest.fail("The scalar plan should use the methods bound at construction")

        for cls in (Input, Negation, Addition, MAD):
            monkeypatch.setattr(cls, "evaluate", unexpected_lookup)
        monkeypatch.setattr(AbstractOperation, "evaluate_output", unexpected_lookup)
        monkeypatch.setattr(AbstractOperation, "_cast_to_data_type", unexpected_lookup)
        simulation.run()
        assert simulation.results["out0"].is_identical(apy.fx([1.25, 0.25], 3, 2))

    def test_custom_scalar_uses_evaluate_output(self):
        from b_asic import Negation

        class CustomScalar(Negation):
            def evaluate_output(self, index, input_values, *args, **kwargs):
                return super().evaluate_output(index, input_values, *args, **kwargs) + 1

        source = Input()
        simulation = Simulation(SFG([source], [Output(CustomScalar(source))]), [3])
        assert simulation.step() == [-2]

    def test_scalar_plan_preserves_result_validation(self):
        source = Input()
        sim = Simulation(SFG([source], [Output(source)]), [lambda i: [1] * (i + 1)])
        assert sim.step() == [1]
        with pytest.raises(RuntimeError, match="incorrect number of outputs"):
            sim.step()

    def test_deep_graph(self):
        import sys

        from b_asic import SFG, Input, Output

        source = Input()
        value = source
        depth = sys.getrecursionlimit() + 100
        for _ in range(depth):
            value = value + 1
        simulation = Simulation(SFG([source], [Output(value)]), [2])
        assert simulation.step() == [depth + 2]

    def test_nested_without_recursive_evaluation(self, sfg_nested, monkeypatch):
        from b_asic import SFG

        def recursive_evaluation(*args, **kwargs):
            pytest.fail("Simulation must not call the recursive SFG evaluator")

        monkeypatch.setattr(SFG, "evaluate_output", recursive_evaluation)
        monkeypatch.setattr(SFG, "_evaluate_source", recursive_evaluation)
        simulation = Simulation(sfg_nested, [5, 7])
        assert simulation.step() == [11405]

    def test_nested_feedback(self):
        from b_asic import SFG, Delay, Input, Output

        inner_input = Input()
        inner = SFG([inner_input], [Output(Delay(inner_input, initial_value=3))])
        source = Input()
        inner <<= source + inner
        simulation = Simulation(SFG([source], [Output(inner)]), [[1, 2, 3]])
        assert simulation.run() == [6]
        np.testing.assert_array_equal(simulation.results["out0"], [3, 4, 6])
        np.testing.assert_array_equal(simulation.results["sfg0.t0"], [3, 4, 6])

    def test_nested_passthrough_aliases(self):
        from b_asic import Delay

        source = Input()
        passthrough = SFG(source, Output(source))
        outer = Input()
        chain = passthrough(passthrough(outer))
        graph = SFG(outer, [Output(chain + 1), Output(Delay(chain))])
        simulation = Simulation(graph, [[3, 4]])
        assert simulation.run() == [5, 3]
        for key in ("sfg0", "sfg0.in0", "sfg1", "sfg1.in0"):
            np.testing.assert_array_equal(simulation.results[key], [3, 4])

    def test_interface_only_feedback(self):
        source = Input()
        passthrough = SFG(source, Output(source))
        passthrough <<= passthrough
        with pytest.raises(RuntimeError, match="Direct feedback loop"):
            Simulation(SFG([], Output(passthrough)))

    def test_nested_delay_states_are_independent(self):
        from b_asic import SFG, Delay, Input, Output

        inner_input = Input()
        inner = SFG([inner_input], [Output(Delay(inner_input))])
        source = Input()
        graph = SFG([source], [Output(inner(source) + inner(source * 2))])
        simulation = Simulation(graph, [[1, 2, 3]])
        simulation.run()
        np.testing.assert_array_equal(simulation.results["out0"], [0, 3, 6])
        assert "sfg0.t0" in simulation.results
        assert "sfg1.t0" in simulation.results

    def test_nested_finite_word_length(self, sfg_nested_sfg):
        simulation = Simulation(
            sfg_nested_sfg, [[0.25, 0.5, 0.75]], DataType(wl=(2, 4))
        )
        simulation.run()
        assert [float(v) for v in simulation.results["out0"]] == [0, 0.25, 0.5]

    def test_simultaneous_delay_updates_and_clear_state(self):
        from b_asic import SFG, Delay, Output

        first = Delay(initial_value=3)
        second = Delay(first, initial_value=7)
        first <<= second
        simulation = Simulation(SFG([], [Output(first), Output(second)]))
        assert simulation.step() == [3, 7]
        assert simulation.step() == [7, 3]
        simulation.clear_state()
        assert simulation.step() == [3, 7]

    def test_multi_output_evaluated_once(self, sfg_custom_operation, monkeypatch):
        operation = sfg_custom_operation.find_by_id("custom0")
        evaluate = type(operation).evaluate
        calls = []

        def counted_evaluate(self, *args, **kwargs):
            calls.append(args)
            return evaluate(self, *args, **kwargs)

        monkeypatch.setattr(type(operation), "evaluate", counted_evaluate)
        simulation = Simulation(sfg_custom_operation, [lambda n: n + 1])
        assert simulation.run_for(3) == [6, 8]
        assert len(calls) == 3

    def test_combinational_cycle(self):
        from b_asic import SFG, Addition, Input, Output

        source = Input()
        add = Addition(source)
        add.input(1).connect(add)
        with pytest.raises(RuntimeError, match="Direct feedback loop"):
            Simulation(SFG([source], [Output(add)]))


class TestFiniteWordLength:
    def test_custom_outputs_are_quantized_before_the_next_operation(self):
        from b_asic import R2Butterfly

        class Pair(R2Butterfly):
            def evaluate(self, a, b, data_type=None):
                return a + b, a - b

        a, b = Input(), Input()
        pair = Pair(a, b)
        graph = SFG([a, b], [Output(pair.output(0)), Output(-pair.output(1))])
        sim = Simulation(graph, [1.5, 1], DataType(wl=(2, 2)))
        first, second = sim.step()
        assert first.is_identical(apy.fx(-1.5, 2, 2))
        assert second.is_identical(apy.fx(-0.5, 2, 2))

    def test_accumulator_overflow(self):
        from b_asic import SFG, Delay, Input, Output

        in0 = Input()
        d = Delay()
        d <<= in0 + d
        out0 = Output(d)
        sfg = SFG([in0], [out0])

        sim1 = Simulation(sfg, [lambda n: n / 16])
        sim1.run_for(10)

        sim2 = Simulation(sfg, [lambda n: n / 16], DataType(wl=8))
        sim2.run_for(10)

        unsigned_err = sim2.results["out0"] - sim1.results["out0"]
        assert all(unsigned_err == 0)  # no error unless cast to float is done

        err = [float(e) for e in sim2.results["out0"]] - sim1.results["out0"]
        assert all(
            err[:7] == 0
        )  # no error in first 7 iterations due to sufficient word length
        assert all(err[7:] != 0)  # overflow occurs at iteration 8

    def test_accumulator_saturation(self):
        from b_asic import SFG, Delay, Input, Output

        in0 = Input()
        d = Delay()
        d <<= in0 + d
        out0 = Output(d)
        sfg = SFG([in0], [out0])

        sim1 = Simulation(sfg, [lambda n: n / 16])
        sim1.run_for(10)

        sim2 = Simulation(
            sfg,
            [lambda n: n / 16],
            DataType(
                wl=8,
                overflow_mode=OverflowMode.SATURATION,
            ),
        )
        sim2.run_for(10)

        unsigned_err = sim2.results["out0"] - sim1.results["out0"]
        assert all(unsigned_err[:7] == 0)
        assert all(unsigned_err[7:] != 0)  # saturation occurs after iteration 8

        err = [float(e) for e in sim2.results["out0"]] - sim1.results["out0"]
        assert all(
            err[:7] == 0
        )  # no error in first 7 iterations due to sufficient word length
        assert all(err[7:] != 0)  # saturation occurs after iteration 8

        assert all(
            float(sim2.results["out0"][i]) == 1 - 2**-7 for i in range(8, 10)
        )  # saturated value

        sim3 = Simulation(sfg, [lambda n: n / 16])
        sim3.run_for(20)

        sim4 = Simulation(
            sfg,
            [lambda n: n / 16],
            DataType(
                wl=(2, 6),
                overflow_mode=OverflowMode.SATURATION,
            ),
        )
        sim4.run_for(20)

        err = [float(e) for e in sim4.results["out0"]] - sim3.results["out0"]
        assert all(
            err[:9] == 0
        )  # no error in first 9 iterations due to sufficient word length
        assert all(err[9:] != 0)  # saturation occurs after iteration 9
        assert all(
            float(sim4.results["out0"][i]) == 2 - 2**-6 for i in range(9, 20)
        )  # saturated value

    def test_iir_impulse_response(self, sfg_direct_form_iir_lp_filter):
        sim1 = Simulation(sfg_direct_form_iir_lp_filter, [[1.0] + [0.0] * 19])
        sim1.run()

        dt = DataType(wl=(2, 4))
        sim2 = Simulation(sfg_direct_form_iir_lp_filter, [[1.0] + [0.0] * 19], dt)
        sim2.run()

        err = [float(e) for e in sim2.results["out0"]] - sim1.results["out0"]

        assert all(err != 0)
        assert all(abs(err) > 10e-6)

    def test_iir_impulse_response_magnitude_truncation(
        self, sfg_direct_form_iir_lp_filter
    ):
        dt = DataType(
            wl=(3, 7),
            quantization_mode=QuantizationMode.TRUNCATION,
        )
        sim1 = Simulation(sfg_direct_form_iir_lp_filter, [[1.0] + [0.0] * 19], dt)
        sim1.run()

        dt = DataType(
            wl=(3, 7),
            quantization_mode=QuantizationMode.MAGNITUDE_TRUNCATION,
        )
        sim2 = Simulation(sfg_direct_form_iir_lp_filter, [[1.0] + [0.0] * 19], dt)
        sim2.run()

        err = np.array([float(e) for e in sim2.results["out0"]]) - np.array(
            [float(e) for e in sim1.results["out0"]]
        )

        assert any(err != 0)
        assert all(
            err >= 0
        )  # no negative errors with magnitude truncation compared to truncation
