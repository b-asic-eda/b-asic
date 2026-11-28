import numpy as np
import pytest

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


@pytest.mark.parametrize("depth", [2, 17])
def test_nested_custom_operations(depth):
    source = Input()
    value = source
    for _ in range(depth):
        value = Negation(AddSub(in0=value, in1=Constant(1), in0_scale=1))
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


@pytest.mark.parametrize(("quantize", "expected"), [(True, 2), (False, 18)])
def test_global_quantization_override(quantize, expected):
    source = Input()
    graph = SFG([source], [Output(Addition(source, source))])
    simulation = FastSimulation(graph, [[9]])

    assert simulation.run(bits_override=3, quantize=quantize) == [expected]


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

    # def test_custom_operation(self, sfg_custom_operation):
    #     simulation = FastSimulation(sfg_custom_operation, [lambda n: n + 1])
    #     simulation.run_for(5)
    #     assert all(simulation.results["out0"] == np.array([2, 4, 6, 8, 10]))
    #     assert all(simulation.results["out1"] == np.array([2, 4, 8, 16, 32]))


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
