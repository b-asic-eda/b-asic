import io
import itertools
import random
import re
import string
import sys
from collections import Counter
from copy import deepcopy
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from b_asic import FastSimulation, Input, Output, Signal
from b_asic.core_operations import (
    Absolute,
    Addition,
    AddSub,
    ComplexConjugate,
    Constant,
    ConstantMultiplication,
    Division,
    Hypot,
    ImaginaryMultiplication,
    Max,
    Min,
    Multiplication,
    Negation,
    Shift,
    SquareRoot,
    Subtraction,
)
from b_asic.fft_operations import R2Butterfly
from b_asic.operation import ResultKey
from b_asic.save_load_structure import python_to_sfg, sfg_to_python
from b_asic.sfg import SFG, GraphID
from b_asic.sfg_generators import wdf_allpass
from b_asic.simulation import Simulation
from b_asic.special_operations import Delay
from b_asic.wdf_operations import SymmetricTwoportAdaptor


@pytest.mark.parametrize("same_type_name", [False, True])
@pytest.mark.parametrize("reuse_target_id", [False, True])
def test_replace_changed_operation_type_cannot_reuse_target_id(
    same_type_name, reuse_target_id
):
    class SpecializedAddition(Addition):
        __slots__ = ()

    a, b = Input(), Input()
    graph = SFG([a, b], [Output(Addition(a, b))])
    original_id = graph.find_by_type(Addition)[0].graph_id
    replacement_type = SpecializedAddition if same_type_name else Subtraction
    replacement = replacement_type()
    if reuse_target_id:
        replacement.graph_id = original_id

    result = graph.replace(original_id, replacement)

    operation = result.find_by_type(replacement_type)[0]
    assert operation.graph_id.removeprefix(operation.type_name()).isdigit()
    assert result.find_by_id(original_id) is None
    assert graph.find_by_id(original_id) is not None
    assert result.evaluate(2, 3) == (5 if same_type_name else -1)
    assert graph.evaluate(2, 3) == 5


def test_rebalance_subtraction_tree():
    inputs = [Input() for _ in range(4)]
    total = Subtraction(Subtraction(Subtraction(*inputs[:2]), inputs[2]), inputs[3])
    graph = SFG(inputs, [Output(total)])

    transformed = graph.rebalance_summation_trees()
    root = transformed.output_operations[0].input(0).connected_source.operation

    assert all(
        isinstance(port.connected_source.operation, (Addition, Subtraction, AddSub))
        for port in root.inputs
    )
    assert transformed.evaluate(17, 3, 5, 7) == graph.evaluate(17, 3, 5, 7) == 2


@pytest.mark.parametrize("right_associative", [False, True])
def test_rebalance_mixed_add_sub_trees(right_associative):
    def make_operation(kind, left, right):
        if kind == 0:
            return Addition(left, right)
        if kind == 1:
            return Subtraction(left, right)
        return AddSub(is_add=kind == 2, in0=left, in1=right)

    def depth(operation):
        if not isinstance(operation, (Addition, Subtraction, AddSub)):
            return 0
        return 1 + max(
            depth(port.connected_source.operation) for port in operation.inputs
        )

    for kinds in itertools.product(range(4), repeat=4):
        inputs = [Input() for _ in range(5)]
        if right_associative:
            total = inputs[-1]
            for kind, source in zip(
                reversed(kinds), reversed(inputs[:-1]), strict=True
            ):
                total = make_operation(kind, source, total)
        else:
            total = inputs[0]
            for kind, source in zip(kinds, inputs[1:], strict=True):
                total = make_operation(kind, total, source)
        graph = SFG(inputs, [Output(total)])
        transformed = graph.rebalance_summation_trees()
        root = transformed.output_operations[0].input(0).connected_source.operation

        assert depth(root) == 3
        assert transformed.evaluate(1, 2, 4, 8, 16) == graph.evaluate(1, 2, 4, 8, 16)
        for operation in transformed.operations:
            if isinstance(operation, (Addition, Subtraction, AddSub)):
                assert operation in transformed.find_by_type_name(operation.type_name())


def test_rebalance_subtraction_preserves_replaced_operation_metadata():
    inputs = [Input() for _ in range(4)]
    first = Subtraction(*inputs[:2])
    middle = Subtraction(first, inputs[2], name="middle", execution_time=3)
    middle.input(0).latency_offset = 1
    middle.output(0).latency_offset = 4
    middle.set_param("custom", [1, 2])
    graph = SFG(inputs, [Output(Subtraction(middle, inputs[3]))])

    transformed = graph.rebalance_summation_trees()
    replacement = transformed.find_by_name("middle")[0]

    assert isinstance(replacement, Addition)
    assert replacement.execution_time == 3
    assert replacement.input(0).latency_offset == 1
    assert replacement.input(1).latency_offset == 0
    assert replacement.output(0).latency_offset == 4
    assert replacement.param("custom") == [1, 2]
    assert replacement in transformed.find_by_type_name("add")
    assert isinstance(graph.find_by_name("middle")[0], Subtraction)


def test_rebalance_replaced_root_with_shared_outputs():
    inputs = [Input() for _ in range(5)]
    partial = Addition(
        Subtraction(Subtraction(inputs[0], inputs[1]), inputs[2]),
        inputs[3],
        name="shared",
    )
    graph = SFG(inputs, [Output(partial), Output(Addition(partial, inputs[4]))])

    transformed = graph.rebalance_summation_trees()
    shared = transformed.find_by_name("shared")[0]

    assert isinstance(shared, Subtraction)
    assert len(shared.output(0).signals) == 2
    assert transformed.evaluate(13, 2, 3, 5, 7) == graph.evaluate(13, 2, 3, 5, 7)
    assert shared in transformed.find_by_type_name("sub")


def test_rebalance_mixed_tree_in_nested_feedback():
    inputs = [Input() for _ in range(4)]
    total = AddSub(
        is_add=False,
        in0=Subtraction(Subtraction(inputs[0], inputs[1]), inputs[2]),
        in1=inputs[3],
    )
    inner = SFG(inputs, [Output(total)])
    source = Input()
    delay = Delay(initial_value=2)
    result = inner(source, source, source, delay)
    delay.input(0).connect(result)
    graph = SFG([source], [Output(result)])

    transformed = graph.rebalance_summation_trees()
    inner_copy = transformed.find_by_type(SFG)[0]
    root = inner_copy.output_operations[0].input(0).connected_source.operation
    assert all(
        isinstance(port.connected_source.operation, (Addition, Subtraction, AddSub))
        for port in root.inputs
    )
    original_simulation = Simulation(graph, [lambda iteration: iteration])
    transformed_simulation = Simulation(transformed, [lambda iteration: iteration])
    original_simulation.run_for(6, save_results=True)
    transformed_simulation.run_for(6, save_results=True)

    assert list(transformed_simulation.results["out0"]) == list(
        original_simulation.results["out0"]
    )
    fast_simulation = FastSimulation(transformed, [lambda iteration: iteration])
    fast_simulation.run_for(6, save_results=True)
    assert list(fast_simulation.results["out0"]) == list(
        original_simulation.results["out0"]
    )


@pytest.mark.parametrize("count", range(2, 11))
def test_rebalance_summation_tree(count):
    inputs = [Input() for _ in range(count)]
    total = inputs[0]
    for source in inputs[1:]:
        total = Addition(total, source)
    graph = SFG(inputs=inputs, outputs=[Output(total)])

    def addition_depth(operation):
        if not isinstance(operation, Addition):
            return 0
        return 1 + max(
            addition_depth(port.connected_source.operation) for port in operation.inputs
        )

    def input_order(operation):
        if not isinstance(operation, Addition):
            return [operation.graph_id]
        return [
            graph_id
            for port in operation.inputs
            for graph_id in input_order(port.connected_source.operation)
        ]

    transformed = graph.rebalance_summation_trees()

    original_root = graph.output_operations[0].input(0).connected_source.operation
    transformed_root = (
        transformed.output_operations[0].input(0).connected_source.operation
    )
    assert addition_depth(original_root) == count - 1
    assert addition_depth(transformed_root) == (count - 1).bit_length()
    assert input_order(transformed_root) == input_order(original_root)
    assert (
        transformed.evaluate(*range(count))
        == graph.evaluate(*range(count))
        == sum(range(count))
    )
    assert len(transformed.find_by_type(Addition)) == count - 1


@pytest.mark.parametrize("operation_type", [Addition, Subtraction, AddSub])
@pytest.mark.parametrize("boundary", ["fanout", "scale", "mul_j"])
def test_rebalance_summation_tree_boundaries(boundary, operation_type):
    inputs = [Input() for _ in range(6)]
    partial = operation_type(
        in0=Addition(inputs[0], inputs[1]), in1=inputs[2], name="partial"
    )
    if boundary == "scale":
        partial.out0_scale = 1
    elif boundary == "mul_j":
        partial.mul_j = True
    total = Addition(Addition(Addition(partial, inputs[3]), inputs[4]), inputs[5])
    outputs = [Output(total)]
    if boundary == "fanout":
        outputs.append(Output(partial))
    graph = SFG(inputs, outputs)

    transformed = graph.rebalance_summation_trees()
    transformed_partial = transformed.find_by_name("partial")[0]
    assert transformed.evaluate(*range(6)) == graph.evaluate(*range(6))
    assert len(transformed_partial.output(0).signals) == (
        2 if boundary == "fanout" else 1
    )
    assert transformed_partial.mul_j == (boundary == "mul_j")
    assert transformed_partial.out0_scale == (1 if boundary == "scale" else 0)


def test_rebalance_summation_tree_nested_sfg():
    inputs = [Input() for _ in range(4)]
    total = Addition(Addition(Addition(*inputs[:2]), inputs[2]), inputs[3])
    inner = SFG(inputs, [Output(total)], name="inner")
    outer_inputs = [Input() for _ in inputs]
    graph = SFG(outer_inputs, [Output(inner(*outer_inputs))])

    transformed = graph.rebalance_summation_trees()
    inner_copy = transformed.find_by_type(SFG)[0]
    root = inner_copy.output_operations[0].input(0).connected_source.operation
    assert all(
        isinstance(port.connected_source.operation, Addition) for port in root.inputs
    )
    assert transformed.evaluate(*range(4)) == graph.evaluate(*range(4)) == 6


def test_rebalance_summation_tree_feedback_and_metadata():
    source = Input()
    delay = Delay(initial_value=2)
    first = Addition(source, delay, name="first", latency=2, execution_time=3)
    first.input(0).signals[0].name = "operand"
    total = Addition(Addition(first, source), source, name="total")
    delay.input(0).connect(total)
    graph = SFG([source], [Output(total)])

    transformed = graph.rebalance_summation_trees()
    original_simulation = Simulation(graph, [lambda iteration: iteration])
    transformed_simulation = Simulation(transformed, [lambda iteration: iteration])
    original_simulation.run_for(6, save_results=True)
    transformed_simulation.run_for(6, save_results=True)

    assert list(transformed_simulation.results["out0"]) == list(
        original_simulation.results["out0"]
    )
    assert transformed.find_by_name("operand")
    addition = transformed.find_by_name("first")[0]
    assert addition.execution_time == 3
    assert addition.latency == 2
    assert (
        transformed.find_by_name("total")[0].graph_id
        == graph.find_by_name("total")[0].graph_id
    )


def test_split_constant_fanout():
    constant = Constant(3, "shared")
    addition = Addition(constant, constant)
    addition.input(0).signals[0].name = "first"
    graph = SFG(outputs=[Output(addition), Output(constant)])
    original_constant = graph.find_by_type(Constant)[0]
    original_constant.execution_time = 2
    original_constant.output(0).latency_offset = 1

    transformed = graph.split_constant_fanout()
    constants = transformed.find_by_type(Constant)

    assert len(constants) == 3
    assert all(len(item.output(0).signals) == 1 for item in constants)
    assert all(item.value == 3 and item.name == "shared" for item in constants)
    assert all(item.execution_time == 2 for item in constants)
    assert all(item.output(0).latency_offset == 1 for item in constants)
    assert transformed.find_by_name("first")
    assert transformed.evaluate() == graph.evaluate() == [6, 3]
    assert len(original_constant.output(0).signals) == 3
    assert len(transformed.split_constant_fanout().find_by_type(Constant)) == 3


def test_split_constant_fanout_nested_sfg():
    constant = Constant(5)
    source = Input()
    inner = SFG(
        inputs=[source],
        outputs=[Output(Addition(source, Addition(constant, constant)))],
        name="inner",
    )
    outer_source = Input()
    graph = SFG(inputs=[outer_source], outputs=[Output(inner(outer_source))])
    original_inner = graph.find_by_type(SFG)[0]
    original_inner.execution_time = 3
    original_inner.input(0).latency_offset = 1

    transformed = graph.split_constant_fanout()
    transformed_inner = transformed.find_by_type(SFG)[0]

    assert len(transformed_inner.find_by_type(Constant)) == 2
    assert all(
        len(item.output(0).signals) == 1
        for item in transformed_inner.find_by_type(Constant)
    )
    assert len(original_inner.find_by_type(Constant)) == 1
    assert transformed_inner.execution_time == 3
    assert transformed_inner.input(0).latency_offset == 1
    assert transformed.evaluate(2) == graph.evaluate(2) == 12


def test_split_constant_fanout_preserves_existing_constant_ids():
    shared = Constant(7)
    graph = SFG(outputs=[Output(shared), Output(shared), Output(Constant(9))])
    transformed = graph.split_constant_fanout()
    for op in graph.find_by_type(Constant):
        assert transformed.find_by_id(op.graph_id).value == op.value


def test_split_constant_fanout_without_shared_constants():
    source = Input()
    graph = SFG(inputs=[source], outputs=[Output(Addition(source, Constant(4)))])

    transformed = graph.split_constant_fanout()

    assert transformed is not graph
    assert len(transformed.find_by_type(Constant)) == 1
    assert transformed.evaluate(3) == graph.evaluate(3) == 7


def test_deepcopy_nested_sfg_with_fanout():
    source = Input()
    inner = SFG([source], [Output(ConstantMultiplication(0.5, source, latency=1))])
    for _ in range(3):
        source = Input()
        inner = SFG([source], [Output(inner(source))])
    source = Input()
    nested = inner(source)
    original = SFG([source], [Output(nested + nested)])

    cloned = deepcopy(original)

    assert cloned.evaluate(4) == original.evaluate(4) == 4
    addition = cloned.find_by_type(Addition)[0]
    assert addition.input(0).signals[0].source is addition.input(1).signals[0].source
    assert addition.input(0).signals[0].source.operation in cloned.operations
    assert addition.input(0).signals[0].source.operation not in original.operations


class TestInit:
    def test_owned_operations_are_indexed_without_copying(self):
        source = Input()
        shared = Addition(source, Constant(1))
        outputs = [Output(source), Output(shared), Output(shared + source)]
        graph = SFG(source, outputs, _take_ownership=True)

        assert graph.input_operations[0] is source
        assert graph.output_operations == outputs
        assert graph.find_by_id(shared.graph_id) is shared
        assert graph.evaluate_outputs([2]) == [2, 3, 5]
        clone = graph()
        assert clone.find_by_id(shared.graph_id) is not shared
        assert clone.evaluate_outputs([3]) == [3, 4, 7]

    @pytest.mark.parametrize("single_input", [False, True])
    @pytest.mark.parametrize("single_output", [False, True])
    def test_single_or_sequence_boundaries(self, single_input, single_output):
        source = Input("source")
        output = Output(source + 1, "output")
        sfg = SFG(
            source if single_input else [source],
            output if single_output else [output],
        )

        assert sfg.input_count == 1
        assert sfg.output_count == 1
        assert sfg.evaluate(2) == 3
        assert sfg.input_operations[0] is not source
        assert sfg.output_operations[0] is not output

    def test_mixed_single_and_multiple_boundaries(self):
        first = Input("first")
        second = Input("second")
        combined = Output(first + second)
        two_inputs = SFG([first, second], combined)
        assert two_inputs.evaluate(2, 3) == 5

        source = Input("source")
        two_outputs = SFG(source, [Output(source), Output(source + 1)])
        assert two_outputs.evaluate(2) == [2, 3]

    def test_direct_input_to_output_sfg_construction(self):
        in1 = Input("IN1")
        out1 = Output(None, "OUT1")
        out1.input(0).connect(in1, "S1")

        sfg = SFG(inputs=[in1], outputs=[out1])  # in1 ---s1---> out1

        assert len(list(sfg.components)) == 3
        assert len(list(sfg.operations)) == 2
        assert sfg.input_count == 1
        assert sfg.output_count == 1

    def test_same_signal_input_and_output_sfg_construction(self):
        add1 = Addition(None, None, "ADD1")
        add2 = Addition(None, None, "ADD2")

        s1 = add2.input(0).connect(add1, "S1")

        # in1 ---s1---> out1
        sfg = SFG(input_signals=[s1], output_signals=[s1])

        assert len(list(sfg.components)) == 3
        assert len(list(sfg.operations)) == 2
        assert sfg.input_count == 1
        assert sfg.output_count == 1

    def test_outputs_construction(self, operation_tree):
        sfg = SFG(outputs=[Output(operation_tree)])

        assert len(list(sfg.components)) == 7
        assert len(list(sfg.operations)) == 4
        assert sfg.input_count == 0
        assert sfg.output_count == 1

    def test_signals_construction(self, operation_tree):
        sfg = SFG(output_signals=[Signal(source=operation_tree.output(0))])

        assert len(list(sfg.components)) == 7
        assert len(list(sfg.operations)) == 4
        assert sfg.input_count == 0
        assert sfg.output_count == 1


class TestPrintSfg:
    def test_one_addition(self):
        inp1 = Input("INP1")
        inp2 = Input("INP2")
        add1 = Addition(inp1, inp2, "ADD1")
        out1 = Output(add1, "OUT1")
        sfg = SFG(inputs=[inp1, inp2], outputs=[out1], name="SFG1")

        assert (
            sfg.__str__()
            == "id: no_id, \tname: SFG1, \tinputs: {0: '-'}, \toutputs: {0: '-'}\n"
            + "Internal Operations:\n"
            + "--------------------------------------------------------------------"
            + "--------------------------------\n"
            + sfg.find_by_name("INP1")[0]._graph_str()
            + "\n"
            + sfg.find_by_name("INP2")[0]._graph_str()
            + "\n"
            + sfg.find_by_name("ADD1")[0]._graph_str()
            + "\n"
            + sfg.find_by_name("OUT1")[0]._graph_str()
            + "\n"
            + "--------------------------------------------------------------------"
            + "--------------------------------\n"
        )

    def test_add_mul(self):
        inp1 = Input("INP1")
        inp2 = Input("INP2")
        inp3 = Input("INP3")
        add1 = Addition(inp1, inp2, "ADD1")
        mul1 = Multiplication(add1, inp3, "MUL1")
        out1 = Output(mul1, "OUT1")
        sfg = SFG(inputs=[inp1, inp2, inp3], outputs=[out1], name="mac_sfg")

        assert (
            sfg.__str__()
            == "id: no_id, \tname: mac_sfg, \tinputs: {0: '-'}, \toutputs: {0: '-'}\n"
            + "Internal Operations:\n"
            + "--------------------------------------------------------------------"
            + "--------------------------------\n"
            + sfg.find_by_name("INP1")[0]._graph_str()
            + "\n"
            + sfg.find_by_name("INP2")[0]._graph_str()
            + "\n"
            + sfg.find_by_name("ADD1")[0]._graph_str()
            + "\n"
            + sfg.find_by_name("INP3")[0]._graph_str()
            + "\n"
            + sfg.find_by_name("MUL1")[0]._graph_str()
            + "\n"
            + sfg.find_by_name("OUT1")[0]._graph_str()
            + "\n"
            + "--------------------------------------------------------------------"
            + "--------------------------------\n"
        )

    def test_constant(self):
        inp1 = Input("INP1")
        const1 = Constant(3, "CONST")
        add1 = Addition(const1, inp1, "ADD1")
        out1 = Output(add1, "OUT1")

        sfg = SFG(inputs=[inp1], outputs=[out1], name="sfg")

        assert (
            sfg.__str__()
            == "id: no_id, \tname: sfg, \tinputs: {0: '-'}, \toutputs: {0: '-'}\n"
            + "Internal Operations:\n"
            + "--------------------------------------------------------------------"
            + "--------------------------------\n"
            + sfg.find_by_name("CONST")[0]._graph_str()
            + "\n"
            + sfg.find_by_name("INP1")[0]._graph_str()
            + "\n"
            + sfg.find_by_name("ADD1")[0]._graph_str()
            + "\n"
            + sfg.find_by_name("OUT1")[0]._graph_str()
            + "\n"
            + "--------------------------------------------------------------------"
            + "--------------------------------\n"
        )

    def test_simple_filter(self, sfg_simple_filter):
        assert (
            sfg_simple_filter.__str__()
            == "id: no_id, \tname: simple_filter, \tinputs: {0: '-'},"
            " \toutputs: {0: '-'}\n"
            + "Internal Operations:\n"
            + "--------------------------------------------------------------------"
            + "--------------------------------\n"
            + sfg_simple_filter.find_by_name("IN")[0]._graph_str()
            + "\n"
            + sfg_simple_filter.find_by_name("T")[0]._graph_str()
            + "\n"
            + sfg_simple_filter.find_by_name("CMUL")[0]._graph_str()
            + "\n"
            + sfg_simple_filter.find_by_name("ADD")[0]._graph_str()
            + "\n"
            + sfg_simple_filter.find_by_name("OUT")[0]._graph_str()
            + "\n"
            + "--------------------------------------------------------------------"
            + "--------------------------------\n"
        )


class TestPrintExpression:
    def test_one_addition(self):
        a = Input()
        b = Input()
        add1 = a + b
        y = Output(add1)
        sfg = SFG([a, b], [y])
        assert sfg.expression == "out0 = in0 + in1"

    def test_add_mul(self):
        a = Input()
        b = Input()
        c = Input()
        add1 = a + b
        mul1 = add1 * c
        y = Output(mul1)
        sfg = SFG([a, b, c], [y])
        assert sfg.expression == "out0 = (in0 + in1) * in2"

    def test_add_mul_delay(self):
        a = Input()
        b = Input()
        c = Input()
        add1 = a + b
        add1 = Delay(add1)
        mul1 = add1 * c
        y = Output(mul1)
        sfg = SFG([a, b, c], [y])
        assert sfg.expression == ("out0 = t0 * in2\nt0+ = in0 + in1")

    def test_several_delays(self):
        a = Input()
        b = Input()
        c = Input()
        d = Input()
        s0 = a + b
        s1 = b + c
        s1 = Delay(s1)
        s3 = d + c
        s4 = s1 + s3
        s4 = Delay(s4)
        s2 = s0 * s1
        y0 = Output(s2, "y0")
        y1 = Output(s4, "y1")
        y2 = Output(s0, "y2")
        sfg = SFG([a, b, c, d], [y0, y1, y2])
        assert sfg.expression == (
            "out0 = (in0 + in1) * t0\n"
            "out1 = t1\n"
            "out2 = in0 + in1\n"
            "t0+ = in1 + in2\n"
            "t1+ = t0 + (in3 + in2)"
        )

    def test_custom_operation(self, sfg_custom_operation):
        assert sfg_custom_operation.expression == (
            "out0 = CustomOperation(in0).0\nout1 = CustomOperation(in0).1"
        )


class TestDeepCopy:
    def test_deep_copy_no_duplicates(self):
        inp1 = Input("INP1")
        inp2 = Input("INP2")
        inp3 = Input("INP3")
        add1 = Addition(inp1, inp2, "ADD1")
        mul1 = Multiplication(add1, inp3, "MUL1")
        out1 = Output(mul1, "OUT1")

        mac_sfg = SFG(inputs=[inp1, inp2], outputs=[out1], name="mac_sfg")
        mac_sfg_new = mac_sfg()

        assert mac_sfg.name == "mac_sfg"
        assert mac_sfg_new.name == "mac_sfg"

        for g_id, component in mac_sfg._components_by_id.items():
            component_copy = mac_sfg_new.find_by_id(g_id)
            assert component.name == component_copy.name

    def test_deep_copy(self):
        inp1 = Input("INP1")
        inp2 = Input("INP2")
        inp3 = Input("INP3")
        add1 = Addition(None, None, "ADD1")
        add2 = Addition(None, None, "ADD2")
        mul1 = Multiplication(None, None, "MUL1")
        out1 = Output(None, "OUT1")

        add1.input(0).connect(inp1, "S1")
        add1.input(1).connect(inp2, "S2")
        add2.input(0).connect(add1, "S4")
        add2.input(1).connect(inp3, "S3")
        mul1.input(0).connect(add1, "S5")
        mul1.input(1).connect(add2, "S6")
        out1.input(0).connect(mul1, "S7")

        mac_sfg = SFG(
            inputs=[inp1, inp2],
            outputs=[out1],
            id_number_offset=100,
            name="mac_sfg",
        )
        mac_sfg_new = mac_sfg(name="mac_sfg2")

        assert mac_sfg.name == "mac_sfg"
        assert mac_sfg_new.name == "mac_sfg2"
        assert mac_sfg.id_number_offset == 100
        assert mac_sfg_new.id_number_offset == 100

        for g_id, component in mac_sfg._components_by_id.items():
            component_copy = mac_sfg_new.find_by_id(g_id)
            assert component.name == component_copy.name

    def test_deep_copy_with_new_sources(self):
        inp1 = Input("INP1")
        inp2 = Input("INP2")
        inp3 = Input("INP3")
        add1 = Addition(inp1, inp2, "ADD1")
        mul1 = Multiplication(add1, inp3, "MUL1")
        out1 = Output(mul1, "OUT1")

        mac_sfg = SFG(inputs=[inp1, inp2], outputs=[out1], name="mac_sfg")

        a = Addition(Constant(3), Constant(5))
        b = Constant(2)
        mac_sfg_new = mac_sfg(a, b)
        assert mac_sfg_new.input(0).signals[0].source.operation is a
        assert mac_sfg_new.input(1).signals[0].source.operation is b


class TestEvaluateOutput:
    def test_evaluate_outputs_shares_work_within_one_call(self):
        class CountingAddition(Addition):
            calls = 0

            def evaluate(self, a, b, data_type=None):
                CountingAddition.calls += 1
                return super().evaluate(a, b, data_type=data_type)

        source = Input()
        shared = CountingAddition(source, Constant(1))
        graph = SFG(source, [Output(shared), Output(shared * 2)])
        assert graph.evaluate_outputs([3]) == [4, 8]
        assert graph.evaluate_outputs([5]) == [6, 12]
        assert CountingAddition.calls == 2

    def test_evaluate_outputs_advances_shared_delay_once(self):
        source = Input()
        state = Delay(source, initial_value=7)
        graph = SFG(source, [Output(state), Output(state + source)])
        delays = {}
        assert graph.evaluate_outputs([2], delays=delays, prefix="g") == [7, 9]
        results = {}
        assert graph.evaluate_outputs([3], results, delays, "g") == [2, 5]
        assert results["g.0"] == 2
        assert results["g.1"] == 5

    def test_evaluate_output(self, operation_tree):
        sfg = SFG(outputs=[Output(operation_tree)])
        assert sfg.evaluate_output(0, []) == 5

    def test_evaluate_output_large(self, large_operation_tree):
        sfg = SFG(outputs=[Output(large_operation_tree)])
        assert sfg.evaluate_output(0, []) == 14

    def test_evaluate_output_cycle(self, operation_graph_with_cycle):
        sfg = SFG(outputs=[Output(operation_graph_with_cycle)])
        with pytest.raises(RuntimeError, match=r"Direct feedback loop detected"):
            sfg.evaluate_output(0, [])


class TestComponents:
    def test_advanced_components(self):
        inp1 = Input("INP1")
        inp2 = Input("INP2")
        inp3 = Input("INP3")
        add1 = Addition(None, None, "ADD1")
        add2 = Addition(None, None, "ADD2")
        mul1 = Multiplication(None, None, "MUL1")
        out1 = Output(None, "OUT1")

        add1.input(0).connect(inp1, "S1")
        add1.input(1).connect(inp2, "S2")
        add2.input(0).connect(add1, "S4")
        add2.input(1).connect(inp3, "S3")
        mul1.input(0).connect(add1, "S5")
        mul1.input(1).connect(add2, "S6")
        out1.input(0).connect(mul1, "S7")

        mac_sfg = SFG(inputs=[inp1, inp2], outputs=[out1], name="mac_sfg")

        assert {comp.name for comp in mac_sfg.components} == {
            "INP1",
            "INP2",
            "INP3",
            "ADD1",
            "ADD2",
            "MUL1",
            "OUT1",
            "S1",
            "S2",
            "S3",
            "S4",
            "S5",
            "S6",
            "S7",
        }


class TestReplace:
    def test_replace_addition_by_id(self, operation_tree):
        sfg = SFG(outputs=[Output(operation_tree)])
        component_id = "add0"

        sfg = sfg.replace(component_id, Multiplication(name="Multi"))
        assert component_id not in sfg._components_by_id
        assert "Multi" in sfg._components_by_name

    def test_replace_addition_large_tree(self, large_operation_tree):
        sfg = SFG(outputs=[Output(large_operation_tree)])
        component_id = "add2"

        sfg = sfg.replace(component_id, Multiplication(name="Multi"))
        assert "Multi" in sfg._components_by_name
        assert component_id not in sfg._components_by_id

    def test_replace_no_input_component(self, operation_tree):
        sfg = SFG(outputs=[Output(operation_tree)])
        component_id = "c0"
        const_ = sfg.find_by_id(component_id)

        sfg = sfg.replace(component_id, Constant(1))
        assert const_ is not sfg.find_by_id(component_id)

    def test_no_match_on_replace(self, large_operation_tree):
        sfg = SFG(outputs=[Output(large_operation_tree)])
        component_id = "addd0"

        with pytest.raises(
            ValueError,
            match=r"No target operation with Graph ID addd0 found in the SFG",
        ):
            sfg = sfg.replace(component_id, Multiplication(name="Multi"))

    def test_not_equal_input(self, large_operation_tree):
        sfg = SFG(outputs=[Output(large_operation_tree)])
        component_id = "c0"

        with pytest.raises(
            TypeError,
            match=r"The input count may not differ between the provided component and target",
        ):
            sfg = sfg.replace(component_id, Multiplication(name="Multi"))


class TestRewriteAddSub:
    @pytest.mark.parametrize("operation_type", [Addition, Subtraction, AddSub])
    @pytest.mark.parametrize("shift_input", [0, 1])
    @pytest.mark.parametrize("mul_j", [False, True])
    @pytest.mark.parametrize("input_scale", [0, 1, 2])
    def test_shift_fusion(self, operation_type, shift_input, mul_j, input_scale):
        inputs = [Input("first"), Input("second")]
        shift = Shift(2, inputs[shift_input])
        sources = list(inputs)
        sources[shift_input] = shift
        scales = [0, 0]
        scales[shift_input] = input_scale
        scales[1 - shift_input] = 1
        kwargs = {"is_add": False} if operation_type is AddSub else {}
        arithmetic = operation_type(
            in0=sources[0],
            in1=sources[1],
            in0_scale=scales[0],
            in1_scale=scales[1],
            out0_scale=1,
            mul_j=mul_j,
            name="arithmetic",
            latency=3,
            execution_time=2,
            **kwargs,
        )
        original = SFG(inputs, [Output(arithmetic)])
        rewritten = original._rewrite_AddSub()
        fused = rewritten.find_by_type(AddSub)[0]
        scales[shift_input] += 2
        assert (fused.in0_scale, fused.in1_scale) == tuple(scales)
        assert fused.out0_scale == 1
        assert fused.mul_j == mul_j
        assert fused.name == arithmetic.name
        assert fused.latency_offsets == arithmetic.latency_offsets
        assert fused.execution_time == arithmetic.execution_time
        assert not rewritten.find_by_type(Shift)
        values = [9 + 3j, -7 + 5j]
        assert rewritten.evaluate_output(0, values) == original.evaluate_output(
            0, values
        )

        combined = getattr(shift, f"_combine_{operation_type.__name__}")()
        for index in range(2):
            assert combined.input(index).connected_source is inputs[index].output(0)
        assert combined.params == fused.params
        assert combined.evaluate(*values) == original.evaluate_output(0, values)

    def test_simple_filter(self, sfg_simple_filter: SFG):
        targets = [
            op
            for op in sfg_simple_filter.operations
            if isinstance(op, ConstantMultiplication)
        ]
        new_sfg = sfg_simple_filter.rewrite(AddSub, targets)
        assert not any(
            isinstance(op, ConstantMultiplication) for op in new_sfg.operations
        )

        assert len(sfg_simple_filter.operations) == 5
        assert len(new_sfg.operations) == 5

        shift = new_sfg.find_by_id("shift0")
        assert shift is not None
        assert shift.value == 1
        assert shift.input(0).signals[0].source.operation == new_sfg.find_by_id("t0")
        assert shift.output(0).signals[0].destination_operation == new_sfg.find_by_id(
            "add0"
        )

        sim1 = Simulation(sfg_simple_filter, [[1, 0, 0, 0, 0]])
        sim1.run_for(5)
        sim2 = Simulation(new_sfg, [[1, 0, 0, 0, 0]])
        sim2.run_for(5)
        assert list(sim1.results["out0"]) == list(sim2.results["out0"])

    def test_sfg_two_inputs_two_outputs_independent_with_cmul_scaled(
        self, sfg_two_inputs_two_outputs_independent_with_cmul_scaled: SFG
    ):
        sfg = sfg_two_inputs_two_outputs_independent_with_cmul_scaled
        assert len(sfg.operations) == 9
        new_sfg = sfg()
        new_sfg = sfg.rewrite(AddSub, ["cmul0", "cmul1", "cmul2"])
        assert len(new_sfg.operations) == 9
        assert len(new_sfg.find_by_type(ConstantMultiplication)) == 0

        sim1 = Simulation(sfg, [[1], [2]])
        sim1.run()
        sim2 = Simulation(new_sfg, [[1], [2]])
        sim2.run()
        assert [sim1.results[f"out{i}"] for i in range(2)] == [
            sim2.results[f"out{i}"] for i in range(2)
        ]

    def test_positive_cmul(self):
        in0 = Input()
        val = 4689375 / 2**23
        cmul = ConstantMultiplication(val, in0)
        out0 = Output(cmul)
        sfg = SFG(inputs=[in0], outputs=[out0])
        sfg = sfg.rewrite(AddSub, ["cmul0"])

        assert len(sfg.find_by_type(ConstantMultiplication)) == 0
        for op in sfg.operations:
            assert isinstance(op, (Input, Output, AddSub, Shift))
        assert sfg.get_impulse_responses()["out0"] == [val]

    def test_negative_cmul(self):
        in0 = Input()
        val = -4689375 / 2**23
        cmul = ConstantMultiplication(val, in0)
        out0 = Output(cmul)
        sfg = SFG(inputs=[in0], outputs=[out0])
        sfg = sfg.rewrite(AddSub, ["cmul0"])

        assert len(sfg.find_by_type(ConstantMultiplication)) == 0
        for op in sfg.operations:
            assert isinstance(op, (Input, Output, AddSub, Shift, Negation))
        assert sfg.get_impulse_responses()["out0"] == [val]

    def test_mag_larger_than_unity_pos(self):
        in0 = Input()
        val = 3.5
        cmul = ConstantMultiplication(val, in0)
        out0 = Output(cmul)
        sfg = SFG(inputs=[in0], outputs=[out0])
        sfg = sfg.rewrite(AddSub, ["cmul0"])

        assert len(sfg.find_by_type(ConstantMultiplication)) == 0
        for op in sfg.operations:
            assert isinstance(op, (Input, Output, AddSub, Shift, Negation))
        assert sfg.get_impulse_responses()["out0"] == [val]

        # 3.5 = 4 - 0.5
        assert sfg.find_by_id("shift0").value == -2  # left shift two steps (x4)
        assert sfg.find_by_id("addsub0").in1_scale == 1
        assert not sfg.find_by_id("addsub0").is_add  # -0.5

    def test_mag_larger_than_unity_neg(self):
        in0 = Input()
        val = -1.75
        cmul = ConstantMultiplication(val, in0)
        out0 = Output(cmul)
        sfg = SFG(inputs=[in0], outputs=[out0])
        sfg = sfg.rewrite(AddSub, ["cmul0"])

        assert len(sfg.find_by_type(ConstantMultiplication)) == 0
        for op in sfg.operations:
            assert isinstance(op, (Input, Output, AddSub, Shift, Negation))
        assert sfg.get_impulse_responses()["out0"] == [val]

        # -1.75 = -2 + 0.25
        assert sfg.find_by_id("shift0").value == -1  # left shift one step (x2)
        assert sfg.find_by_id("addsub0").in1_scale == 2
        assert sfg.find_by_id("addsub0").is_add  # +0.25

    def test_chained_complex_cmul(self):
        c310 = 55 / 64
        c311 = 129 / 128
        c312 = 1j

        in0 = Input()
        out0 = Output(((in0 * c310) * c311) * c312)
        sfg = SFG(inputs=[in0], outputs=[out0])

        sfg = sfg.rewrite(AddSub, ConstantMultiplication)

        assert len(sfg.find_by_type(ConstantMultiplication)) == 0
        for op in sfg.operations:
            assert isinstance(
                op,
                (Input, Output, AddSub, Shift, Negation, ImaginaryMultiplication),
            )
        assert len(sfg.find_by_type(ImaginaryMultiplication)) == 1
        assert len(sfg.find_by_type(AddSub)) == 3
        assert sfg.get_impulse_responses()["out0"] == [c310 * c311 * c312]


class TestConstructSFG:
    def test_1k_additions(self):
        prev_op = Addition(Constant(1), Constant(1))
        for _ in range(999):
            prev_op = Addition(prev_op, Constant(2))
        sfg = SFG(outputs=[Output(prev_op)])
        sim = FastSimulation(sfg)
        sim.step()
        assert sim.results["out0"][0].real == 2000

    def test_1k_subtractions(self):
        prev_op = Subtraction(Constant(0), Constant(2))
        for _ in range(999):
            prev_op = Subtraction(prev_op, Constant(2))
        sfg = SFG(outputs=[Output(prev_op)])
        sim = FastSimulation(sfg)
        sim.step()
        assert sim.results["out0"][0].real == -2000

    def test_1k_butterfly(self):
        prev_op_add = Addition(Constant(1), Constant(1))
        prev_op_sub = Subtraction(Constant(-1), Constant(1))
        for _ in range(499):
            prev_op_add = Addition(prev_op_add, Constant(2))
        for _ in range(499):
            prev_op_sub = Subtraction(prev_op_sub, Constant(2))
        butterfly = R2Butterfly(prev_op_add, prev_op_sub)
        sfg = SFG(outputs=[Output(butterfly.output(0)), Output(butterfly.output(1))])
        sim = FastSimulation(sfg)
        sim.step()
        assert sim.results["out0"][0].real == 0
        assert sim.results["out1"][0].real == 2000

    def test_1k_multiplications(self):
        prev_op = Multiplication(Constant(3), Constant(0.5))
        for _ in range(999):
            prev_op = Multiplication(prev_op, Constant(1.01))
        sfg = SFG(outputs=[Output(prev_op)])
        sim = FastSimulation(sfg)
        sim.step()
        assert sim.results["out0"][0].real == 31127.458868040336

    def test_1k_divisions(self):
        prev_op = Division(Constant(3), Constant(0.5))
        for _ in range(999):
            prev_op = Division(prev_op, Constant(1.01))
        sfg = SFG(outputs=[Output(prev_op)])
        sim = FastSimulation(sfg)
        sim.step()
        # Different results on x86 and macOS ARM
        assert sim.results["out0"][0].real in (
            0.0002891337850016637,
            0.00028913378500165966,
        )

    def test_1k_mins(self):
        prev_op = Min(Constant(3.14159), Constant(43.14123843))
        for _ in range(999):
            prev_op = Min(prev_op, Constant(43.14123843))
        sfg = SFG(outputs=[Output(prev_op)])
        sim = FastSimulation(sfg)
        sim.step()
        assert sim.results["out0"][0].real == 3.14159

    def test_1k_maxs(self):
        prev_op = Max(Constant(3.14159), Constant(43.14123843))
        for _ in range(999):
            prev_op = Max(prev_op, Constant(3.14159))
        sfg = SFG(outputs=[Output(prev_op)])
        sim = FastSimulation(sfg)
        sim.step()
        assert sim.results["out0"][0].real == 43.14123843

    def test_1k_square_roots(self):
        prev_op = SquareRoot(Constant(1000000))
        for _ in range(4):
            prev_op = SquareRoot(prev_op)
        sfg = SFG(outputs=[Output(prev_op)])
        sim = FastSimulation(sfg)
        sim.step()
        assert sim.results["out0"][0].real == 1.539926526059492

    def test_1k_complex_conjugates(self):
        prev_op = ComplexConjugate(Constant(10 + 5j))
        for _ in range(999):
            prev_op = ComplexConjugate(prev_op)
        sfg = SFG(outputs=[Output(prev_op)])
        sim = FastSimulation(sfg)
        sim.step()
        assert sim.results["out0"] == [10 + 5j]

    def test_1k_absolutes(self):
        prev_op = Absolute(Constant(-3.14159))
        for _ in range(999):
            prev_op = Absolute(prev_op)
        sfg = SFG(outputs=[Output(prev_op)])
        sim = FastSimulation(sfg)
        sim.step()
        assert sim.results["out0"][0].real == 3.14159

    def test_1k_constant_multiplications(self):
        prev_op = ConstantMultiplication(1.02, Constant(3.14159))
        for _ in range(999):
            prev_op = ConstantMultiplication(1.02, prev_op)
        sfg = SFG(outputs=[Output(prev_op)])
        sim = FastSimulation(sfg)
        sim.step()
        assert sim.results["out0"][0].real == 1251184247.0026844


class TestFindComponentsWithTypeName:
    def test_mac_components(self):
        inp1 = Input("INP1")
        inp2 = Input("INP2")
        inp3 = Input("INP3")
        add1 = Addition(None, None, "ADD1")
        add2 = Addition(None, None, "ADD2")
        mul1 = Multiplication(None, None, "MUL1")
        out1 = Output(None, "OUT1")

        add1.input(0).connect(inp1, "S1")
        add1.input(1).connect(inp2, "S2")
        add2.input(0).connect(add1, "S4")
        add2.input(1).connect(inp3, "S3")
        mul1.input(0).connect(add1, "S5")
        mul1.input(1).connect(add2, "S6")
        out1.input(0).connect(mul1, "S7")

        mac_sfg = SFG(inputs=[inp1, inp2], outputs=[out1], name="mac_sfg")

        assert {comp.name for comp in mac_sfg.find_by_type_name(inp1.type_name())} == {
            "INP1",
            "INP2",
            "INP3",
        }

        assert {comp.name for comp in mac_sfg.find_by_type_name(add1.type_name())} == {
            "ADD1",
            "ADD2",
        }

        assert {comp.name for comp in mac_sfg.find_by_type_name(mul1.type_name())} == {
            "MUL1"
        }

        assert {comp.name for comp in mac_sfg.find_by_type_name(out1.type_name())} == {
            "OUT1"
        }

        assert {
            comp.name for comp in mac_sfg.find_by_type_name(Signal.type_name())
        } == {"S1", "S2", "S3", "S4", "S5", "S6", "S7"}


class TestGetPrecedenceList:
    def test_inputs_delays(self, precedence_sfg_delays):
        # No cached precedence list
        assert not precedence_sfg_delays._precedence_list

        precedence_list = precedence_sfg_delays.get_precedence_list()

        assert len(precedence_list) == 7

        # Cached precedence list
        assert len(precedence_sfg_delays._precedence_list) == 7

        assert {
            port.operation.key(port.index, port.operation.name)
            for port in precedence_list[0]
        } == {"IN1", "T1", "T2"}

        assert {
            port.operation.key(port.index, port.operation.name)
            for port in precedence_list[1]
        } == {"C0", "B1", "B2", "A1", "A2"}

        assert {
            port.operation.key(port.index, port.operation.name)
            for port in precedence_list[2]
        } == {"ADD2", "ADD3"}

        assert {
            port.operation.key(port.index, port.operation.name)
            for port in precedence_list[3]
        } == {"ADD1"}

        assert {
            port.operation.key(port.index, port.operation.name)
            for port in precedence_list[4]
        } == {"Q1"}

        assert {
            port.operation.key(port.index, port.operation.name)
            for port in precedence_list[5]
        } == {"A0"}

        assert {
            port.operation.key(port.index, port.operation.name)
            for port in precedence_list[6]
        } == {"ADD4"}

        # Trigger cache
        precedence_list = precedence_sfg_delays.get_precedence_list()

        assert len(precedence_list) == 7

    def test_inputs_constants_delays_multiple_outputs(
        self, precedence_sfg_delays_and_constants
    ):
        precedence_list = precedence_sfg_delays_and_constants.get_precedence_list()

        assert len(precedence_list) == 7

        assert {
            port.operation.key(port.index, port.operation.name)
            for port in precedence_list[0]
        } == {"IN1", "T1", "CONST1"}

        assert {
            port.operation.key(port.index, port.operation.name)
            for port in precedence_list[1]
        } == {"C0", "B1", "B2", "A1", "A2"}

        assert {
            port.operation.key(port.index, port.operation.name)
            for port in precedence_list[2]
        } == {"ADD2", "ADD3"}

        assert {
            port.operation.key(port.index, port.operation.name)
            for port in precedence_list[3]
        } == {"ADD1"}

        assert {
            port.operation.key(port.index, port.operation.name)
            for port in precedence_list[4]
        } == {"Q1"}

        assert {
            port.operation.key(port.index, port.operation.name)
            for port in precedence_list[5]
        } == {"A0"}

        assert {
            port.operation.key(port.index, port.operation.name)
            for port in precedence_list[6]
        } == {"BFLY1.0", "BFLY1.1"}

    def test_precedence_multiple_outputs_same_precedence(
        self, sfg_two_inputs_two_outputs
    ):
        sfg_two_inputs_two_outputs.name = "NESTED_SFG"

        in1 = Input("IN1")
        sfg_two_inputs_two_outputs.input(0).connect(in1, "S1")
        in2 = Input("IN2")
        cmul1 = ConstantMultiplication(10, None, "CMUL1")
        cmul1.input(0).connect(in2, "S2")
        sfg_two_inputs_two_outputs.input(1).connect(cmul1, "S3")

        out1 = Output(sfg_two_inputs_two_outputs.output(0), "OUT1")
        out2 = Output(sfg_two_inputs_two_outputs.output(1), "OUT2")

        sfg = SFG(inputs=[in1, in2], outputs=[out1, out2])

        precedence_list = sfg.get_precedence_list()

        assert len(precedence_list) == 3

        assert {
            port.operation.key(port.index, port.operation.name)
            for port in precedence_list[0]
        } == {"IN1", "IN2"}

        assert {
            port.operation.key(port.index, port.operation.name)
            for port in precedence_list[1]
        } == {"CMUL1"}

        assert {
            port.operation.key(port.index, port.operation.name)
            for port in precedence_list[2]
        } == {"NESTED_SFG.0", "NESTED_SFG.1"}

    def test_precedence_sfg_multiple_outputs_different_precedences(
        self, sfg_two_inputs_two_outputs_independent
    ):
        sfg_two_inputs_two_outputs_independent.name = "NESTED_SFG"

        in1 = Input("IN1")
        in2 = Input("IN2")
        sfg_two_inputs_two_outputs_independent.input(0).connect(in1, "S1")
        cmul1 = ConstantMultiplication(10, None, "CMUL1")
        cmul1.input(0).connect(in2, "S2")
        sfg_two_inputs_two_outputs_independent.input(1).connect(cmul1, "S3")
        out1 = Output(sfg_two_inputs_two_outputs_independent.output(0), "OUT1")
        out2 = Output(sfg_two_inputs_two_outputs_independent.output(1), "OUT2")

        sfg = SFG(inputs=[in1, in2], outputs=[out1, out2])

        precedence_list = sfg.get_precedence_list()

        assert len(precedence_list) == 3

        assert {
            port.operation.key(port.index, port.operation.name)
            for port in precedence_list[0]
        } == {"IN1", "IN2"}

        assert {
            port.operation.key(port.index, port.operation.name)
            for port in precedence_list[1]
        } == {"CMUL1"}

        assert {
            port.operation.key(port.index, port.operation.name)
            for port in precedence_list[2]
        } == {"NESTED_SFG.0", "NESTED_SFG.1"}


class TestPrintPrecedence:
    def test_delays(self, precedence_sfg_delays):
        sfg = precedence_sfg_delays

        captured_output = io.StringIO()
        sys.stdout = captured_output

        sfg.print_precedence_graph()

        sys.stdout = sys.__stdout__

        captured_output = captured_output.getvalue()

        assert (
            captured_output
            == "-" * 120
            + "\n"
            + "1.1 \t"
            + sfg.find_by_name("IN1")[0]._graph_str()
            + "\n"
            + "1.2 \t"
            + sfg.find_by_name("T1")[0]._graph_str()
            + "\n"
            + "1.3 \t"
            + sfg.find_by_name("T2")[0]._graph_str()
            + "\n"
            + "-" * 120
            + "\n"
            + "2.1 \t"
            + sfg.find_by_name("C0")[0]._graph_str()
            + "\n"
            + "2.2 \t"
            + sfg.find_by_name("A1")[0]._graph_str()
            + "\n"
            + "2.3 \t"
            + sfg.find_by_name("B1")[0]._graph_str()
            + "\n"
            + "2.4 \t"
            + sfg.find_by_name("A2")[0]._graph_str()
            + "\n"
            + "2.5 \t"
            + sfg.find_by_name("B2")[0]._graph_str()
            + "\n"
            + "-" * 120
            + "\n"
            + "3.1 \t"
            + sfg.find_by_name("ADD3")[0]._graph_str()
            + "\n"
            + "3.2 \t"
            + sfg.find_by_name("ADD2")[0]._graph_str()
            + "\n"
            + "-" * 120
            + "\n"
            + "4.1 \t"
            + sfg.find_by_name("ADD1")[0]._graph_str()
            + "\n"
            + "-" * 120
            + "\n"
            + "5.1 \t"
            + sfg.find_by_name("Q1")[0]._graph_str()
            + "\n"
            + "-" * 120
            + "\n"
            + "6.1 \t"
            + sfg.find_by_name("A0")[0]._graph_str()
            + "\n"
            + "-" * 120
            + "\n"
            + "7.1 \t"
            + sfg.find_by_name("ADD4")[0]._graph_str()
            + "\n"
            + "-" * 120
            + "\n"
        )


class TestDepends:
    def test_depends_sfg(self, sfg_two_inputs_two_outputs):
        assert set(sfg_two_inputs_two_outputs.inputs_required_for_output(0)) == {0, 1}
        assert set(sfg_two_inputs_two_outputs.inputs_required_for_output(1)) == {0, 1}

    def test_depends_sfg_independent(self, sfg_two_inputs_two_outputs_independent):
        assert set(
            sfg_two_inputs_two_outputs_independent.inputs_required_for_output(0)
        ) == {0}
        assert set(
            sfg_two_inputs_two_outputs_independent.inputs_required_for_output(1)
        ) == {1}


class TestConnectExternalSignalsToComponentsSoloComp:
    def test_connect_external_signals_to_components_mac(self):
        """Replace a MAC with inner components in an SFG."""
        inp1 = Input("INP1")
        inp2 = Input("INP2")
        inp3 = Input("INP3")
        add1 = Addition(None, None, "ADD1")
        add2 = Addition(None, None, "ADD2")
        mul1 = Multiplication(None, None, "MUL1")
        out1 = Output(None, "OUT1")

        add1.input(0).connect(inp1, "S1")
        add1.input(1).connect(inp2, "S2")
        add2.input(0).connect(add1, "S3")
        add2.input(1).connect(inp3, "S4")
        mul1.input(0).connect(add1, "S5")
        mul1.input(1).connect(add2, "S6")
        out1.input(0).connect(mul1, "S7")

        mac_sfg = SFG(inputs=[inp1, inp2], outputs=[out1])

        inp4 = Input("INP4")
        inp5 = Input("INP5")
        out2 = Output(None, "OUT2")

        mac_sfg.input(0).connect(inp4, "S8")
        mac_sfg.input(1).connect(inp5, "S9")
        out2.input(0).connect(mac_sfg.outputs[0], "S10")

        test_sfg = SFG(inputs=[inp4, inp5], outputs=[out2])
        assert test_sfg.evaluate(1, 2) == 9
        mac_sfg.connect_external_signals_to_components()
        assert test_sfg.evaluate(1, 2) == 9
        assert not test_sfg.connect_external_signals_to_components()

    def test_connect_external_signals_to_components_operation_tree(
        self, operation_tree
    ):
        """
        Replaces an SFG with only a operation_tree component with its inner components.
        """
        sfg1 = SFG(outputs=[Output(operation_tree)])
        out1 = Output(None, "OUT1")
        out1.input(0).connect(sfg1.outputs[0], "S1")
        test_sfg = SFG(outputs=[out1])
        assert test_sfg.evaluate_output(0, []) == 5
        sfg1.connect_external_signals_to_components()
        assert test_sfg.evaluate_output(0, []) == 5
        assert not test_sfg.connect_external_signals_to_components()

    def test_connect_external_signals_to_components_large_operation_tree(
        self, large_operation_tree
    ):
        """
        Replaces an SFG with only a large_operation_tree component with its inner
        components.
        """
        sfg1 = SFG(outputs=[Output(large_operation_tree)])
        out1 = Output(None, "OUT1")
        out1.input(0).connect(sfg1.outputs[0], "S1")
        test_sfg = SFG(outputs=[out1])
        assert test_sfg.evaluate_output(0, []) == 14
        sfg1.connect_external_signals_to_components()
        assert test_sfg.evaluate_output(0, []) == 14
        assert not test_sfg.connect_external_signals_to_components()

    def test_connect_external_signals_to_components_multiple_operations_after_input(
        self,
    ):
        """
        Replaces an SFG with a symmetric two-port adaptor to test when the input
        port goes to multiple operations.
        """
        sfg1 = wdf_allpass(0.5)
        sfg2 = sfg1.replace("sym2p0", sfg1.find_by_id("sym2p0").to_sfg())
        sfg2.find_by_id("sfg0").connect_external_signals_to_components()
        test_sfg = SFG(sfg2.input_operations, sfg2.output_operations)
        assert sfg1.evaluate(1) == -0.5
        assert test_sfg.evaluate(1) == -0.5
        assert not test_sfg.connect_external_signals_to_components()


class TestConnectExternalSignalsToComponentsMultipleComp:
    def test_connect_external_signals_to_components_operation_tree(
        self, operation_tree
    ):
        """Replaces a operation_tree in an SFG with other components."""
        sfg1 = SFG(outputs=[Output(operation_tree)])

        inp1 = Input("INP1")
        inp2 = Input("INP2")
        out1 = Output(None, "OUT1")

        add1 = Addition(None, None, "ADD1")
        add2 = Addition(None, None, "ADD2")

        add1.input(0).connect(inp1, "S1")
        add1.input(1).connect(inp2, "S2")
        add2.input(0).connect(add1, "S3")
        add2.input(1).connect(sfg1.outputs[0], "S4")
        out1.input(0).connect(add2, "S5")

        test_sfg = SFG(inputs=[inp1, inp2], outputs=[out1])
        assert test_sfg.evaluate(1, 2) == 8
        sfg1.connect_external_signals_to_components()
        assert test_sfg.evaluate(1, 2) == 8
        assert not test_sfg.connect_external_signals_to_components()

    def test_connect_external_signals_to_components_large_operation_tree(
        self, large_operation_tree
    ):
        """Replaces a large_operation_tree in an SFG with other components."""
        sfg1 = SFG(outputs=[Output(large_operation_tree)])

        inp1 = Input("INP1")
        inp2 = Input("INP2")
        out1 = Output(None, "OUT1")
        add1 = Addition(None, None, "ADD1")
        add2 = Addition(None, None, "ADD2")

        add1.input(0).connect(inp1, "S1")
        add1.input(1).connect(inp2, "S2")
        add2.input(0).connect(add1, "S3")
        add2.input(1).connect(sfg1.outputs[0], "S4")
        out1.input(0).connect(add2, "S5")

        test_sfg = SFG(inputs=[inp1, inp2], outputs=[out1])
        assert test_sfg.evaluate(1, 2) == 17
        sfg1.connect_external_signals_to_components()
        assert test_sfg.evaluate(1, 2) == 17
        assert not test_sfg.connect_external_signals_to_components()

    def create_sfg(self, op_tree):
        """Create a simple SFG with either operation_tree or large_operation_tree."""
        sfg1 = SFG(outputs=[Output(op_tree)])

        inp1 = Input("INP1")
        inp2 = Input("INP2")
        out1 = Output(None, "OUT1")
        add1 = Addition(None, None, "ADD1")
        add2 = Addition(None, None, "ADD2")

        add1.input(0).connect(inp1, "S1")
        add1.input(1).connect(inp2, "S2")
        add2.input(0).connect(add1, "S3")
        add2.input(1).connect(sfg1.outputs[0], "S4")
        out1.input(0).connect(add2, "S5")

        return SFG(inputs=[inp1, inp2], outputs=[out1])

    def test_connect_external_signals_to_components_many_op(self, large_operation_tree):
        """Replace an sfg component in a larger SFG with several component operations."""
        inp1 = Input("INP1")
        inp2 = Input("INP2")
        inp3 = Input("INP3")
        inp4 = Input("INP4")
        out1 = Output(None, "OUT1")
        add1 = Addition(None, None, "ADD1")
        sub1 = Subtraction(None, None, "SUB1")

        add1.input(0).connect(inp1, "S1")
        add1.input(1).connect(inp2, "S2")

        sfg1 = self.create_sfg(large_operation_tree)

        sfg1.input(0).connect(add1, "S3")
        sfg1.input(1).connect(inp3, "S4")
        sub1.input(0).connect(sfg1.outputs[0], "S5")
        sub1.input(1).connect(inp4, "S6")
        out1.input(0).connect(sub1, "S7")

        test_sfg = SFG(inputs=[inp1, inp2, inp3, inp4], outputs=[out1])

        assert test_sfg.evaluate(1, 2, 3, 4) == 16
        sfg1.connect_external_signals_to_components()
        assert test_sfg.evaluate(1, 2, 3, 4) == 16
        assert not test_sfg.connect_external_signals_to_components()

    def test_add_two_sfgs(self):
        c1 = ConstantMultiplication(0.5)
        c1_sfg = c1.to_sfg()

        c2 = ConstantMultiplication(0.5)
        c2_sfg = c2.to_sfg()

        in1 = Input()
        in2 = Input()

        output = Output(c1_sfg + c2_sfg)
        c1_sfg <<= in1
        c2_sfg <<= in2

        sfg = SFG([in1, in2], [output])
        assert not sfg.find_by_type_name(ConstantMultiplication.type_name())

        c1_sfg.connect_external_signals_to_components()
        sfg = SFG([in1, in2], [output])
        assert len(sfg.find_by_type_name(ConstantMultiplication.type_name())) == 1

        c2_sfg.connect_external_signals_to_components()
        sfg = SFG([in1, in2], [output])
        assert len(sfg.find_by_type_name(ConstantMultiplication.type_name())) == 2


class TestTopologicalOrderOperations:
    @staticmethod
    def assert_valid_order(sfg):
        order = list(sfg.get_operations_topological_order())
        positions = {op: index for index, op in enumerate(order)}
        assert len(order) == len(positions) == len(sfg.operations)
        assert set(order) == set(sfg.operations)
        for op in order:
            if not isinstance(op, Delay):
                for port in op.inputs:
                    assert positions[port.connected_source.operation] < positions[op]
        assert (
            sfg.get_operations_topological_order()
            is sfg.get_operations_topological_order()
        )

    def test_feedback_sfg(self, sfg_simple_filter):
        self.assert_valid_order(sfg_simple_filter)

    def test_multiple_independent_inputs(self, sfg_two_inputs_two_outputs_independent):
        topological_order = (
            sfg_two_inputs_two_outputs_independent.get_operations_topological_order()
        )

        assert [comp.name for comp in topological_order] == [
            "IN1",
            "OUT1",
            "IN2",
            "C1",
            "ADD1",
            "OUT2",
        ]

    def test_complex_graph(self, precedence_sfg_delays):
        self.assert_valid_order(precedence_sfg_delays)

    def test_repeated_source(self):
        source = Input()
        self.assert_valid_order(SFG([source], [Output(source + source)]))

    def test_multiple_outputs_to_same_operation(self):
        source = Input()
        butterfly = R2Butterfly(source, source)
        self.assert_valid_order(
            SFG([source], [Output(butterfly.output(0) + butterfly.output(1))])
        )

    def test_delay_only_feedback(self):
        first = Delay()
        second = Delay(first)
        first <<= second
        self.assert_valid_order(SFG([], [Output(first), Output(second)]))

    def test_empty_graph(self):
        self.assert_valid_order(SFG([], []))

    def test_combinational_cycle(self):
        source = Input()
        add = Addition(source)
        add.input(1).connect(add)
        graph = SFG([source], [Output(add)])
        with pytest.raises(RuntimeError, match="Direct feedback loop"):
            graph.get_operations_topological_order()
        assert "add0" in str(graph)


class TestRemove:
    def test_remove_single_input_outputs(self, sfg_simple_filter):
        new_sfg = sfg_simple_filter.remove_operation("cmul0")

        assert {
            op.name
            for op in sfg_simple_filter.find_by_name("T")[0].subsequent_operations
        } == {"CMUL", "OUT"}
        assert {
            op.name for op in new_sfg.find_by_name("T")[0].subsequent_operations
        } == {"ADD", "OUT"}

        assert {
            op.name
            for op in sfg_simple_filter.find_by_name("ADD")[0].preceding_operations
        } == {"CMUL", "IN"}
        assert {
            op.name for op in new_sfg.find_by_name("ADD")[0].preceding_operations
        } == {"T", "IN"}

        assert "S1" in {
            sig.name for sig in sfg_simple_filter.find_by_name("T")[0].output(0).signals
        }
        assert "S2" in {
            sig.name for sig in new_sfg.find_by_name("T")[0].output(0).signals
        }

    def test_remove_multiple_inputs_outputs(self, butterfly_operation_tree):
        out1 = Output(butterfly_operation_tree.output(0), "OUT1")
        out2 = Output(butterfly_operation_tree.output(1), "OUT2")

        sfg = SFG(outputs=[out1, out2])

        new_sfg = sfg.remove_operation(sfg.find_by_name("r2bfly2")[0].graph_id)

        assert sfg.find_by_name("r2bfly3")[0].output(0).signal_count == 1
        assert new_sfg.find_by_name("r2bfly3")[0].output(0).signal_count == 1

        sfg_dest_0 = sfg.find_by_name("r2bfly3")[0].output(0).signals[0].destination
        new_sfg_dest_0 = (
            new_sfg.find_by_name("r2bfly3")[0].output(0).signals[0].destination
        )

        assert sfg_dest_0.index == 0
        assert new_sfg_dest_0.index == 0
        assert sfg_dest_0.operation.name == "r2bfly2"
        assert new_sfg_dest_0.operation.name == "r2bfly1"

        assert sfg.find_by_name("r2bfly3")[0].output(1).signal_count == 1
        assert new_sfg.find_by_name("r2bfly3")[0].output(1).signal_count == 1

        sfg_dest_1 = sfg.find_by_name("r2bfly3")[0].output(1).signals[0].destination
        new_sfg_dest_1 = (
            new_sfg.find_by_name("r2bfly3")[0].output(1).signals[0].destination
        )

        assert sfg_dest_1.index == 1
        assert new_sfg_dest_1.index == 1
        assert sfg_dest_1.operation.name == "r2bfly2"
        assert new_sfg_dest_1.operation.name == "r2bfly1"

        assert sfg.find_by_name("r2bfly1")[0].input(0).signal_count == 1
        assert new_sfg.find_by_name("r2bfly1")[0].input(0).signal_count == 1

        sfg_source_0 = sfg.find_by_name("r2bfly1")[0].input(0).signals[0].source
        new_sfg_source_0 = new_sfg.find_by_name("r2bfly1")[0].input(0).signals[0].source

        assert sfg_source_0.index == 0
        assert new_sfg_source_0.index == 0
        assert sfg_source_0.operation.name == "r2bfly2"
        assert new_sfg_source_0.operation.name == "r2bfly3"

        sfg_source_1 = sfg.find_by_name("r2bfly1")[0].input(1).signals[0].source
        new_sfg_source_1 = new_sfg.find_by_name("r2bfly1")[0].input(1).signals[0].source

        assert sfg_source_1.index == 1
        assert new_sfg_source_1.index == 1
        assert sfg_source_1.operation.name == "r2bfly2"
        assert new_sfg_source_1.operation.name == "r2bfly3"

        assert "r2bfly2" not in {op.name for op in new_sfg.operations}

    def remove_different_number_inputs_outputs(self, sfg_simple_filter):
        with pytest.raises(ValueError, match=r"foo"):
            sfg_simple_filter.remove_operation("add1")


class TestSaveLoadSFG:
    @pytest.mark.parametrize("operation_type", [Addition, Subtraction, AddSub])
    def test_addsub_roundtrip(self, tmp_path, operation_type):
        inputs = [Input(), Input()]
        kwargs = {"is_add": False} if operation_type is AddSub else {}
        operation = operation_type(
            in0=inputs[0],
            in1=inputs[1],
            in0_scale=1,
            in1_scale=2,
            out0_scale=1,
            mul_j=True,
            **kwargs,
        )
        original = SFG(inputs, [Output(operation)])
        path = tmp_path / "scaled.py"
        path.write_text(sfg_to_python(original))
        restored, _ = python_to_sfg(path)
        assert restored.find_by_type(operation_type)[0].params == operation.params
        values = [9 + 3j, -7 + 5j]
        assert restored.evaluate_output(0, values) == original.evaluate_output(
            0, values
        )

    # TODO: Rewrite to use TempDir/TempFileF
    def get_path(self, existing=False) -> Path:
        path = Path("".join(random.choices(string.ascii_uppercase, k=4)) + ".py")
        while path.exists() if not existing else not path.exists():
            path = Path("".join(random.choices(string.ascii_uppercase, k=4)) + ".py")

        return path

    def test_save_simple_sfg(self, sfg_simple_filter):
        result = sfg_to_python(sfg_simple_filter)
        path = self.get_path()

        assert not path.exists()
        with path.open("w") as file_obj:
            file_obj.write(result)

        assert path.exists()

        with path.open() as file_obj:
            assert file_obj.read() == result

        path.unlink()

    def test_save_complex_sfg(self, precedence_sfg_delays_and_constants):
        result = sfg_to_python(precedence_sfg_delays_and_constants)
        path = self.get_path()

        assert not path.exists()
        with path.open("w") as file_obj:
            file_obj.write(result)

        assert path.exists()

        with path.open() as file_obj:
            assert file_obj.read() == result

        path.unlink()

    def test_load_simple_sfg(self, sfg_simple_filter):
        result = sfg_to_python(sfg_simple_filter)
        path = self.get_path()

        assert not path.exists()
        with path.open("w") as file_obj:
            file_obj.write(result)

        assert path.exists()

        simple_filter_, _ = python_to_sfg(path)

        assert str(sfg_simple_filter) == str(simple_filter_)
        assert sfg_simple_filter.evaluate([2]) == simple_filter_.evaluate([2])

        path.unlink()

    def test_load_complex_sfg(self, precedence_sfg_delays_and_constants):
        result = sfg_to_python(precedence_sfg_delays_and_constants)
        path = self.get_path()

        assert not path.exists()
        with path.open("w") as file_obj:
            file_obj.write(result)

        assert path.exists()

        precedence_sfg_registers_and_constants_, _ = python_to_sfg(path)

        assert str(precedence_sfg_delays_and_constants) == str(
            precedence_sfg_registers_and_constants_
        )

        path.unlink()

    def test_load_invalid_path(self):
        path = self.get_path(existing=False)
        with pytest.raises(FileNotFoundError):
            python_to_sfg(path)


class TestGetComponentsOfType:
    def test_get_no_operations_of_type_name(self, sfg_two_inputs_two_outputs):
        assert [
            op.name
            for op in sfg_two_inputs_two_outputs.find_by_type_name(
                Multiplication.type_name()
            )
        ] == []

    def test_get_multiple_operations_of_type_name(self, sfg_two_inputs_two_outputs):
        assert [
            op.name
            for op in sfg_two_inputs_two_outputs.find_by_type_name(Addition.type_name())
        ] == ["ADD1", "ADD2"]

        assert [
            op.name
            for op in sfg_two_inputs_two_outputs.find_by_type_name(Input.type_name())
        ] == ["IN1", "IN2"]

        assert [
            op.name
            for op in sfg_two_inputs_two_outputs.find_by_type_name(Output.type_name())
        ] == ["OUT1", "OUT2"]

    def test_get_no_operations_of_type(self, sfg_two_inputs_two_outputs):
        assert [
            op.name for op in sfg_two_inputs_two_outputs.find_by_type(Multiplication)
        ] == []

    def test_get_multiple_operations_of_type(self, sfg_two_inputs_two_outputs):
        assert (
            [op.name for op in sfg_two_inputs_two_outputs.find_by_type(Addition)]
        ) == ["ADD1", "ADD2"]

        assert ([op.name for op in sfg_two_inputs_two_outputs.find_by_type(Input)]) == [
            "IN1",
            "IN2",
        ]

        assert (
            [op.name for op in sfg_two_inputs_two_outputs.find_by_type(Output)]
        ) == ["OUT1", "OUT2"]


class TestPrecedenceGraph:
    def test_precedence_graph(self, sfg_simple_filter):
        res = (
            'digraph {\n\tfontname="DejaVu Serif" rankdir=LR\n'
            '\tnode [fontname="DejaVu Serif"]\n\tedge [fontname="DejaVu Serif"]\n'
            '\tsubgraph cluster_0 {\n\t\tlabel=N0\n\t\t"in0.0"'
            ' [label=in0 height=0.1 shape=rectangle width=0.1]\n\t\t"t0.0" [label=t0'
            " height=0.1 shape=rectangle width=0.1]\n\t}\n\tsubgraph cluster_1"
            ' {\n\t\tlabel=N1\n\t\t"cmul0.0" [label=cmul0 height=0.1 shape=rectangle'
            ' width=0.1]\n\t}\n\tsubgraph cluster_2 {\n\t\tlabel=N2\n\t\t"add0.0"'
            ' [label=add0 height=0.1 shape=rectangle width=0.1]\n\t}\n\t"in0.0" ->'
            ' add0\n\tadd0 [label=add0 shape=ellipse]\n\tin0 -> "in0.0"\n\tin0'
            ' [label=in0 shape=cds]\n\t"t0.0" -> cmul0\n\tcmul0 [label=cmul0'
            ' shape=ellipse]\n\t"t0.0" -> out0\n\tout0 [label=out0 shape=cds]\n\tt0Out'
            ' -> "t0.0"\n\tt0Out [label=t0 shape=square]\n\t"cmul0.0" -> add0\n\tadd0'
            ' [label=add0 shape=ellipse]\n\tcmul0 -> "cmul0.0"\n\tcmul0 [label=cmul0'
            ' shape=ellipse]\n\t"add0.0" -> t0In\n\tt0In [label=t0'
            ' shape=square]\n\tadd0 -> "add0.0"\n\tadd0 [label=add0 shape=ellipse]\n}'
        )

        assert sfg_simple_filter.precedence_graph.source in (res, res + "\n")


class TestSFGGraph:
    def test_sfg_colored(self, sfg_simple_filter):
        graph = sfg_simple_filter.display(colored=True, fontname=None)
        assert 'fillcolor="#D7EFF2"' in graph.source
        assert 'fillcolor="#D5F1EB"' in graph.source
        assert 'fillcolor="#D2EEF9"' in graph.source
        assert '"t0.0" [shape=point]' in graph.source

    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            ({"colored": True}, 'fillcolor="#D5F1EB"'),
            ({"show_ids": False}, 'in0 [label=IN id="sfg-op-in0" shape=cds]'),
        ],
    )
    def test_show_sfg_options(
        self, sfg_simple_filter, monkeypatch, tmp_path, kwargs, expected
    ):
        graphs = []

        def capture_graph(graph, **kwargs):
            graphs.append(graph)
            return b""

        monkeypatch.setattr("graphviz.Digraph.pipe", capture_graph)
        monkeypatch.setattr(
            "b_asic._sfg_svg.interactive_svg", lambda *args, **kwargs: b"<svg/>"
        )
        monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
        monkeypatch.setattr("webbrowser.open", lambda url: None)
        sfg_simple_filter.show(**kwargs)
        assert len(graphs) == 1
        assert expected in graphs[0].source

    def test_sfg_hide_ids_for_named_operations(self, sfg_simple_filter):
        source = sfg_simple_filter.display(show_ids=False, fontname=None).source
        assert "in0 [label=IN shape=cds]" in source
        assert "add0 [label=ADD shape=ellipse]" in source
        assert "(in0)" not in source

    def test_sfg_hide_ids_keeps_unnamed_operations(self):
        input_op = Input()
        graph = SFG([input_op], [Output(input_op)])
        source = graph.display(show_ids=False, fontname=None).source
        assert "in0 [shape=cds]" in source
        assert "out0 [shape=cds]" in source

    def test_sfg_colored_vertical(self, sfg_simple_filter):
        source = sfg_simple_filter.display(
            colored=True, show_ids=False, direction="TB", fontname=None
        ).source
        assert 'in0 [label=IN fillcolor="#D7EFF2"' in source
        assert "shape=invhouse style=filled" in source

    def test_sfg(self, sfg_simple_filter):
        res = """digraph {
	label=simple_filter labelloc=t rankdir=LR splines=spline
	in0 [label="IN
(in0)" shape=cds]
	in0:e -> add0 [headlabel=0]
	out0 [label="OUT
(out0)" shape=cds]
	"t0.0" -> out0:w
	"t0.0" [shape=point]
	t0 -> "t0.0" [arrowhead=none]
	add0 [label="ADD
(add0)" shape=ellipse]
	cmul0 -> add0 [headlabel=1]
	cmul0 [label="CMUL
(cmul0)" shape=ellipse]
	add0 -> t0
	t0 [label="T
(t0)" shape=square]
	"t0.0" -> cmul0
}"""
        assert sfg_simple_filter.display(fontname=None).source in (
            res,
            res + "\n",
        )

    def test_sfg_show_signal_id(self, sfg_simple_filter):
        res = """digraph {
	label=simple_filter labelloc=t rankdir=LR splines=spline
	in0 [label="IN
(in0)" shape=cds]
	in0:e -> add0 [label=s0 headlabel=0]
	out0 [label="OUT
(out0)" shape=cds]
	"t0.0" -> out0:w [label=s1]
	"t0.0" [shape=point]
	t0 -> "t0.0" [arrowhead=none]
	add0 [label="ADD
(add0)" shape=ellipse]
	cmul0 -> add0 [label=s2 headlabel=1]
	cmul0 [label="CMUL
(cmul0)" shape=ellipse]
	add0 -> t0 [label=s3]
	t0 [label="T
(t0)" shape=square]
	"t0.0" -> cmul0 [label=s4]
}"""

        assert sfg_simple_filter.display(info="id", fontname=None).source in (
            res,
            res + "\n",
        )

    def test_sfg_no_branch(self, sfg_simple_filter):
        res = """digraph {
	label=simple_filter labelloc=t rankdir=LR splines=spline
	in0 [label="IN
(in0)" shape=cds]
	in0:e -> add0 [headlabel=0]
	out0 [label="OUT
(out0)" shape=cds]
	t0 -> out0:w
	add0 [label="ADD
(add0)" shape=ellipse]
	cmul0 -> add0 [headlabel=1]
	cmul0 [label="CMUL
(cmul0)" shape=ellipse]
	add0 -> t0
	t0 [label="T
(t0)" shape=square]
	t0 -> cmul0
}"""
        assert sfg_simple_filter.display(branch_node=False, fontname=None).source in (
            res,
            res + "\n",
        )

    def test_sfg_no_port_numbering(self, sfg_simple_filter):
        res = """digraph {
	label=simple_filter labelloc=t rankdir=LR splines=spline
	in0 [label="IN
(in0)" shape=cds]
	in0:e -> add0
	out0 [label="OUT
(out0)" shape=cds]
	"t0.0" -> out0:w
	"t0.0" [shape=point]
	t0 -> "t0.0" [arrowhead=none]
	add0 [label="ADD
(add0)" shape=ellipse]
	cmul0 -> add0
	cmul0 [label="CMUL
(cmul0)" shape=ellipse]
	add0 -> t0
	t0 [label="T
(t0)" shape=square]
	"t0.0" -> cmul0
}"""

        assert sfg_simple_filter.display(
            port_numbering=False, fontname=None
        ).source in (
            res,
            res + "\n",
        )

    @pytest.mark.parametrize("fontname", [None, "DejaVu Sans"])
    def test_show_font(self, sfg_simple_filter, monkeypatch, fontname):
        graphs = []

        def capture_graph(graph):
            graphs.append(graph)

        monkeypatch.setattr("graphviz.Digraph.view", capture_graph)
        kwargs = {} if fontname is None else {"fontname": fontname}
        sfg_simple_filter.show(fmt="pdf", **kwargs)
        expected = fontname or "DejaVu Serif"
        assert f'fontname="{expected}"' in graphs[0].source
        assert 'fontname="DejaVu Serif"' in sfg_simple_filter.display().source

    def test_show_sfg_invalid_format(self, sfg_simple_filter):
        with pytest.raises(ValueError, match=r"unknown format: 'ppddff'"):
            sfg_simple_filter.show(fmt="ppddff")

    def test_show_sfg_invalid_engine(self, sfg_simple_filter):
        with pytest.raises(ValueError, match=r"unknown engine: 'ppddff'"):
            sfg_simple_filter.show(engine="ppddff")


class TestSFGErrors:
    def test_dangling_output(self):
        in1 = Input()
        in2 = Input()
        adaptor = SymmetricTwoportAdaptor(0.5, in1, in2)
        out1 = Output(adaptor.output(0))
        # No error, maybe should be?
        _ = SFG([in1, in2], [out1])

    def test_unconnected_input_port(self):
        in1 = Input()
        adaptor = SymmetricTwoportAdaptor(0.5, in1)
        out1 = Output(adaptor.output(0))
        with pytest.raises(ValueError, match=r"Unconnected input port in SFG"):
            SFG([in1], [out1])

    def test_unconnected_output(self):
        in1 = Input()
        in2 = Input()
        adaptor = SymmetricTwoportAdaptor(0.5, in1, in2)
        out1 = Output(adaptor.output(0))
        out2 = Output()
        with pytest.raises(
            ValueError,
            match=r"At least one output operation is not connected!, Tips: Check for output ports that are connected to the same signal",
        ):
            SFG([in1, in2], [out1, out2])

    def test_unconnected_input(self):
        in1 = Input()
        in2 = Input()
        adaptor = SymmetricTwoportAdaptor(0.5, in1)
        out1 = Output(adaptor.output(0))
        out2 = Output(adaptor.output(1))
        # Correct error?
        with pytest.raises(ValueError, match=r"Unconnected input port in SFG"):
            SFG([in1, in2], [out1, out2])

    def test_duplicate_input(self):
        in1 = Input()
        in2 = Input()
        adaptor = SymmetricTwoportAdaptor(0.5, in1, in2)
        out1 = Output(adaptor.output(0))
        out2 = Output(adaptor.output(1))
        with pytest.raises(ValueError, match=r"Duplicate input operation"):
            SFG([in1, in1], [out1, out2])

    def test_duplicate_output(self):
        in1 = Input()
        in2 = Input()
        adaptor = SymmetricTwoportAdaptor(0.5, in1, in2)
        out1 = Output(adaptor.output(0))
        Output(adaptor.output(1))
        with pytest.raises(ValueError, match=r"Duplicate output operation"):
            SFG([in1, in2], [out1, out1])

    def test_unconnected_input_signal(self):
        in1 = Input()
        in2 = Input()
        adaptor = SymmetricTwoportAdaptor(0.5, in1, in2)
        out1 = Output(adaptor.output(0))
        out2 = Output(adaptor.output(1))
        signal = Signal()
        with pytest.raises(
            ValueError, match=r"Input signal #0 is missing destination in SFG"
        ):
            SFG([in1, in2], [out1, out2], [signal])

    def test_unconnected_output_signal(self):
        in1 = Input()
        in2 = Input()
        adaptor = SymmetricTwoportAdaptor(0.5, in1, in2)
        out1 = Output(adaptor.output(0))
        out2 = Output(adaptor.output(1))
        signal = Signal()
        with pytest.raises(
            ValueError, match=r"Output signal #0 is missing source in SFG"
        ):
            SFG([in1, in2], [out1, out2], output_signals=[signal])

    def test_duplicate_input_signal(self):
        in1 = Input()
        signal = Signal()
        adaptor = SymmetricTwoportAdaptor(0.5, in1, signal)
        out1 = Output(adaptor.output(0))
        out2 = Output(adaptor.output(1))
        with pytest.raises(ValueError, match=r"Duplicate input signal"):
            SFG([in1], [out1, out2], [signal, signal])

    def test_duplicate_output_signal(self):
        in1 = Input()
        in2 = Input()
        adaptor = SymmetricTwoportAdaptor(0.5, in1, in2)
        out1 = Output(adaptor.output(0))
        signal = Signal(adaptor.output(1))
        with pytest.raises(
            ValueError,
            match=r"At least one output operation is not connected!, Tips: Check for output ports that are connected to the same signal",
        ):
            SFG([in1, in2], [out1], output_signals=[signal, signal])

    def test_dangling_input_signal(self):
        in1 = Input()
        signal = Signal()
        adaptor = SymmetricTwoportAdaptor(0.5, in1, signal)
        out1 = Output(adaptor.output(0))
        out2 = Output(adaptor.output(1))
        with pytest.raises(ValueError, match=r"Dangling signal without source in SFG"):
            SFG([in1], [out1, out2])

    def test_remove_signal_with_different_number_of_inputs_and_outputs(self):
        in1 = Input()
        in2 = Input()
        add1 = Addition(in1, in2, name="addition")
        out1 = Output(add1)
        sfg = SFG([in1, in2], [out1])
        # Try to remove non-existent operation
        sfg1 = sfg.remove_operation("foo")
        assert sfg1 is None
        with pytest.raises(
            ValueError,
            match=r"Different number of input and output ports of operation with",
        ):
            sfg.remove_operation("add0")

    def test_inputs_required_for_output(self):
        in1 = Input()
        in2 = Input()
        add1 = Addition(in1, in2, name="addition")
        out1 = Output(add1)
        sfg = SFG([in1, in2], [out1])
        with pytest.raises(
            IndexError,
            match=re.escape("Output index out of range (expected 0-0, got 1)"),
        ):
            sfg.inputs_required_for_output(1)


class TestInputDuplicationBug:
    def test_input_is_not_duplicated_in_operation_list(self):
        # Inputs:
        in1 = Input(name="in1")
        out1 = Output(name="out1")

        # Operations:
        t1 = Delay(initial_value=0, name="")
        t1.inputs[0].connect(in1)
        add1 = t1 + in1

        out1.inputs[0].connect(add1)

        twotapfir = SFG(inputs=[in1], outputs=[out1], name="twotapfir")

        assert len([op for op in twotapfir.operations if isinstance(op, Input)]) == 1


class TestCriticalPath:
    def test_single_accumulator(self, sfg_simple_accumulator: SFG):
        sfg_simple_accumulator.set_latency_of_type_name(Addition.type_name(), 5)
        assert sfg_simple_accumulator.critical_path_time() == 5

        sfg_simple_accumulator.set_latency_of_type_name(Addition.type_name(), 6)
        assert sfg_simple_accumulator.critical_path_time() == 6


class TestUnfold:
    def count_kinds(self, sfg: SFG) -> dict[type, int]:
        return Counter([type(op) for op in sfg.operations])

    # Checks that the number of each kind of operation in sfg2 is multiple*count
    # of the same operation in sfg1.
    # Filters out delay delays
    def assert_counts_is_correct(self, sfg1: SFG, sfg2: SFG, multiple: int):
        count1 = self.count_kinds(sfg1)
        count2 = self.count_kinds(sfg2)

        # Delays should not be duplicated. Check that and then clear them
        # Using get to avoid issues if there are no delays in the sfg
        assert count1.get(Delay) == count2.get(Delay)
        count1[Delay] = 0
        count2[Delay] = 0

        # Ensure that we aren't missing any keys, or have any extras
        assert count1.keys() == count2.keys()

        for k in count1:
            assert count1[k] * multiple == count2[k]

    # This is horrifying, but I can't figure out a way to run the test on multiple
    # fixtures, so this is an ugly hack until someone that knows pytest comes along
    def test_two_inputs_two_outputs(self, sfg_two_inputs_two_outputs: SFG):
        self.do_tests(sfg_two_inputs_two_outputs)

    def test_twotapfir(self, sfg_two_tap_fir: SFG):
        self.do_tests(sfg_two_tap_fir)

    def test_delay(self, sfg_delay: SFG):
        self.do_tests(sfg_delay)

    def test_iir(self, precedence_sfg_delays: SFG):
        self.do_tests(precedence_sfg_delays)

    def test_sfg_two_inputs_two_outputs_independent(
        self, sfg_two_inputs_two_outputs_independent: SFG
    ):
        self.do_tests(sfg_two_inputs_two_outputs_independent)

    def test_threetapiir(self, sfg_direct_form_iir_lp_filter: SFG):
        self.do_tests(sfg_direct_form_iir_lp_filter)

    def do_tests(self, sfg: SFG):
        for factor in range(2, 4):
            # Ensure that the correct number of operations get created
            unfolded = sfg.unfold(factor)

            self.assert_counts_is_correct(sfg, unfolded, factor)

            double_unfolded = sfg.unfold(factor).unfold(factor)

            self.assert_counts_is_correct(sfg, double_unfolded, factor * factor)

            NUM_TESTS = 5
            # Evaluate with some random values
            # To avoid problems with missing inputs at the end of the sequence,
            # we generate i*(some large enough) number
            input_list = [
                [random.random() for _ in range(NUM_TESTS * factor)] for _ in sfg.inputs
            ]

            sim = Simulation(sfg, input_list)
            sim.run()
            ref = sim.results

            # We have i copies of the inputs, each sourcing their input from the orig
            unfolded_input_lists = [[] for _ in range(len(sfg.inputs) * factor)]
            for t in range(NUM_TESTS):
                for n in range(factor):
                    for k in range(len(sfg.inputs)):
                        unfolded_input_lists[k + n * len(sfg.inputs)].append(
                            input_list[k][t * factor + n]
                        )

            sim = Simulation(unfolded, unfolded_input_lists)
            sim.run()
            unfolded_results = sim.results

            for n, _ in enumerate(sfg.outputs):
                # Outputs for an original output
                ref_values = list(ref[ResultKey(f"out{n}")])

                # Output n will be split into `factor` output ports with naming out{n}_{iteration}
                # where iteration ranges from 0 to factor-1
                u_values = [
                    [
                        unfolded_results[ResultKey(f"out{n}_{idx}")][k]
                        for idx in list(range(factor))
                    ]
                    for k in range(int(NUM_TESTS))
                ]

                flat_u_values = list(itertools.chain.from_iterable(u_values))

                assert flat_u_values == ref_values

    def test_value_error(self, sfg_two_inputs_two_outputs: SFG):
        sfg = sfg_two_inputs_two_outputs
        with pytest.raises(ValueError, match=r"Unfolding 0 times removes the SFG"):
            sfg.unfold(0)


class TestReplaceAddAndSubWithAddSub:
    def test_batch_copies_host_once(self, monkeypatch):
        a, b = Input(), Input()
        shared = Addition(a, b)
        graph = SFG([a, b], [Output(Subtraction(shared, b)), Output(shared)])
        copies = []
        original_call = SFG.__call__

        def track_copy(self, *args, **kwargs):
            copies.append(self)
            return original_call(self, *args, **kwargs)

        monkeypatch.setattr(SFG, "__call__", track_copy)
        result = graph.rewrite(AddSub, [Addition, Subtraction])

        assert copies == [graph]
        assert result.evaluate(7, 3) == graph.evaluate(7, 3) == [7, 10]
        assert not set(graph.components).intersection(result.components)

    def test_batch_preserves_unselected_operations(self):
        a, b = Input(), Input()
        inner = SFG([a, b], [Output(Addition(a, b))])
        x, y = Input(), Input()
        existing = AddSub(is_add=False, in0=x, in1=y, name="existing")
        graph = SFG([x, y], [Output(Addition(inner(x, y), existing))])

        result = graph.rewrite(AddSub, [Addition, Subtraction])

        assert result.find_by_id("addsub0").name == "existing"
        assert isinstance(result.find_by_id("sfg0"), SFG)
        assert len(result.find_by_type(AddSub)) == 2
        assert result.evaluate(7, 3) == graph.evaluate(7, 3) == 14

    @pytest.mark.parametrize("container", [list, tuple, set, iter])
    def test_operation_types(self, container):
        a, b = Input(), Input()
        graph = SFG([a, b], [Output(Addition(Subtraction(a, b), Addition(a, b)))])

        result = graph.rewrite(AddSub, container([Addition, Subtraction]))

        assert not result.find_by_type(Addition)
        assert not result.find_by_type(Subtraction)
        assert len(result.find_by_type(AddSub)) == 3
        assert result.evaluate(7, 3) == graph.evaluate(7, 3) == 14
        assert not graph.find_by_type(AddSub)

    def test_mixed_overlapping_targets(self):
        a, b = Input(), Input()
        graph = SFG([a, b], [Output(Subtraction(Addition(a, b), b))])
        add = graph.find_by_type(Addition)[0]
        sub = graph.find_by_type(Subtraction)[0]

        result = graph.rewrite(AddSub, iter([Shift, add, Addition, sub.graph_id]))

        assert len(result.find_by_type(AddSub)) == 2
        assert result.evaluate(7, 3) == 7

    @pytest.mark.parametrize("target", [Addition, "add0", "instance"])
    def test_single_target(self, target):
        a, b = Input(), Input()
        graph = SFG([a, b], [Output(Subtraction(Addition(a, b), b))])
        if target == "instance":
            target = graph.find_by_id("add0")

        result = graph.rewrite(AddSub, target)

        assert len(result.find_by_type(AddSub)) == 1
        assert len(result.find_by_type(Subtraction)) == 1
        assert result.evaluate(7, 3) == 7

    def test_unsupported_target_does_not_stop_rewrite(self):
        a, b = Input(), Input()
        graph = SFG([a, b], [Output(Addition(a, b))])
        with pytest.warns(UserWarning, match="target operation type Input") as caught:
            result = graph.rewrite(AddSub, ["in0", Addition])
        assert len(caught) == 1
        assert len(result.find_by_type(AddSub)) == 1

    def test_simple_accumulator(self, sfg_simple_accumulator: SFG):
        sfg = sfg_simple_accumulator

        NUM_TESTS = 10
        input_list = [[random.random() for _ in range(NUM_TESTS)] for _ in sfg.inputs]
        sim_ref = Simulation(sfg, input_list)
        sim_ref.run()

        assert len(sfg.find_by_type(Addition)) == 1
        assert len(sfg.find_by_type(AddSub)) == 0

        targets = [
            op for op in sfg.operations if isinstance(op, (Addition, Subtraction))
        ]
        sfg = sfg.rewrite(AddSub, targets)

        assert len(sfg.find_by_type(Addition)) == 0
        assert len(sfg.find_by_type(AddSub)) == 1

        sim_addsub = Simulation(sfg, input_list)
        sim_addsub.run()
        for n, _ in enumerate(sfg.outputs):
            ref_values = list(sim_ref.results[ResultKey(f"out{n}")])
            addsub_values = list(sim_addsub.results[ResultKey(f"out{n}")])
            assert ref_values == addsub_values

    def test_target_ids_provided(self, sfg_two_inputs_two_outputs: SFG):
        sfg = sfg_two_inputs_two_outputs

        NUM_TESTS = 10
        input_list = [[random.random() for _ in range(NUM_TESTS)] for _ in sfg.inputs]
        sim_ref = Simulation(sfg, input_list)
        sim_ref.run()

        assert len(sfg.find_by_type(Addition)) == 2
        assert len(sfg.find_by_type(AddSub)) == 0

        sfg = sfg.rewrite(AddSub, [sfg.find_by_id("add0").graph_id])

        assert len(sfg.find_by_type(Addition)) == 1
        assert len(sfg.find_by_type(AddSub)) == 1

        sfg = sfg.rewrite(AddSub, [sfg.find_by_id("add1").graph_id])

        assert len(sfg.find_by_type(Addition)) == 0
        assert len(sfg.find_by_type(AddSub)) == 2

        sim_addsub = Simulation(sfg, input_list)
        sim_addsub.run()
        for n, _ in enumerate(sfg.outputs):
            ref_values = list(sim_ref.results[ResultKey(f"out{n}")])
            addsub_values = list(sim_addsub.results[ResultKey(f"out{n}")])
            assert ref_values == addsub_values

    def test_no_add_or_sub(self, sfg_delay: SFG):
        sfg = sfg_delay

        NUM_TESTS = 10
        input_list = [[random.random() for _ in range(NUM_TESTS)] for _ in sfg.inputs]
        sim_ref = Simulation(sfg, input_list)
        sim_ref.run()

        assert len(sfg.find_by_type(Addition)) == 0
        assert len(sfg.find_by_type(Subtraction)) == 0
        assert len(sfg.find_by_type(AddSub)) == 0

        targets = [
            op for op in sfg.operations if isinstance(op, (Addition, Subtraction))
        ]
        sfg = sfg.rewrite(AddSub, targets)

        assert len(sfg.find_by_type(Addition)) == 0
        assert len(sfg.find_by_type(Subtraction)) == 0
        assert len(sfg.find_by_type(AddSub)) == 0

        sim_addsub = Simulation(sfg, input_list)
        sim_addsub.run()
        for n, _ in enumerate(sfg.outputs):
            ref_values = list(sim_ref.results[ResultKey(f"out{n}")])
            addsub_values = list(sim_addsub.results[ResultKey(f"out{n}")])
            assert ref_values == addsub_values

    def test_target_id_not_found(self, sfg_two_inputs_two_outputs: SFG):
        with pytest.raises(
            ValueError, match=r"Graph ID foo not found in SFG and cannot be replaced"
        ):
            sfg_two_inputs_two_outputs.rewrite(AddSub, ["foo"])

    def test_target_cannot_be_rewritten(self, sfg_two_inputs_two_outputs: SFG):
        with pytest.warns(
            UserWarning,
            match=r"No rewrite method found for target operation type Input",
        ):
            new_sfg = sfg_two_inputs_two_outputs.rewrite(AddSub, ["in0"])

        assert len(sfg_two_inputs_two_outputs.operations) == len(new_sfg.operations)
        assert len(new_sfg.find_by_type(AddSub)) == 0
        assert len(new_sfg.find_by_type(Addition)) == 2
        assert len(new_sfg.find_by_type(Input)) == 2
        assert len(new_sfg.find_by_type(Output)) == 2


class TestIsLinear:
    def test_single_accumulator(self, sfg_simple_accumulator: SFG):
        assert sfg_simple_accumulator.is_linear

    def test_sfg_nested(self, sfg_nested: SFG):
        assert not sfg_nested.is_linear


class TestIsConstant:
    def test_single_accumulator(self, sfg_simple_accumulator: SFG):
        assert not sfg_simple_accumulator.is_constant

    def test_sfg_nested(self, sfg_nested: SFG):
        assert not sfg_nested.is_constant


class TestSwapIOOfOperation:
    def do_test(self, sfg: SFG, graph_id: GraphID):
        NUM_TESTS = 5
        # Evaluate with some random values
        # To avoid problems with missing inputs at the end of the sequence,
        # we generate i*(some large enough) number
        input_list = [[random.random() for _ in range(NUM_TESTS)] for _ in sfg.inputs]
        sim_ref = Simulation(sfg, input_list)
        sim_ref.run()

        sfg.swap_io_of_operation(graph_id)
        sim_swap = Simulation(sfg, input_list)
        sim_swap.run()
        for n, _ in enumerate(sfg.outputs):
            ref_values = list(sim_ref.results[ResultKey(f"out{n}")])
            swap_values = list(sim_swap.results[ResultKey(f"out{n}")])
            assert ref_values == swap_values

    def test_single_accumulator(self, sfg_simple_accumulator: SFG):
        self.do_test(sfg_simple_accumulator, "add1")


class TestInsertComponent:
    pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

    def test_insert_component_in_sfg(self, large_operation_tree_names):
        sfg = SFG(outputs=[Output(large_operation_tree_names)])
        sqrt = SquareRoot()

        _sfg = sfg.insert_operation(sqrt, sfg.find_by_name("constant4")[0].graph_id)
        assert _sfg.evaluate() != sfg.evaluate()

        assert any(isinstance(comp, SquareRoot) for comp in _sfg.operations)
        assert not any(isinstance(comp, SquareRoot) for comp in sfg.operations)

        assert not isinstance(
            sfg.find_by_name("constant4")[0].output(0).signals[0].destination.operation,
            SquareRoot,
        )
        assert isinstance(
            _sfg.find_by_name("constant4")[0]
            .output(0)
            .signals[0]
            .destination.operation,
            SquareRoot,
        )

        assert sfg.find_by_name("constant4")[0].output(0).signals[
            0
        ].destination.operation is sfg.find_by_id("add2")
        assert _sfg.find_by_name("constant4")[0].output(0).signals[
            0
        ].destination.operation is not _sfg.find_by_id("add2")
        assert _sfg.find_by_id("sqrt0").output(0).signals[
            0
        ].destination.operation is _sfg.find_by_id("add2")

    def test_insert_invalid_component_in_sfg(self, large_operation_tree):
        sfg = SFG(outputs=[Output(large_operation_tree)])

        # Should raise an exception for not matching input count to output count.
        add4 = Addition()
        with pytest.raises(TypeError, match=r"Source operation output count"):
            sfg.insert_operation(add4, "c0")

    def test_insert_at_output(self, large_operation_tree):
        sfg = SFG(outputs=[Output(large_operation_tree)])

        # Should raise an exception for trying to insert an operation after an output.
        sqrt = SquareRoot()
        with pytest.raises(TypeError, match=r"Source operation cannot be an"):
            _ = sfg.insert_operation(sqrt, "out0")

    def test_insert_multiple_output_ports(self, butterfly_operation_tree):
        sfg = SFG(outputs=list(map(Output, butterfly_operation_tree.outputs)))
        _sfg = sfg.insert_operation(R2Butterfly(name="n_bfly"), "r2bfly2")

        assert sfg.evaluate() != _sfg.evaluate()

        assert len(sfg.find_by_name("n_bfly")) == 0
        assert len(_sfg.find_by_name("n_bfly")) == 1

        # Correctly connected old output -> new input
        assert (
            _sfg.find_by_name("r2bfly3")[0].output(0).signals[0].destination.operation
            is _sfg.find_by_name("n_bfly")[0]
        )
        assert (
            _sfg.find_by_name("r2bfly3")[0].output(1).signals[0].destination.operation
            is _sfg.find_by_name("n_bfly")[0]
        )

        # Correctly connected new input -> old output
        assert (
            _sfg.find_by_name("n_bfly")[0].input(0).signals[0].source.operation
            is _sfg.find_by_name("r2bfly3")[0]
        )
        assert (
            _sfg.find_by_name("n_bfly")[0].input(1).signals[0].source.operation
            is _sfg.find_by_name("r2bfly3")[0]
        )

        # Correctly connected new output -> next input
        assert (
            _sfg.find_by_name("n_bfly")[0].output(0).signals[0].destination.operation
            is _sfg.find_by_name("r2bfly2")[0]
        )
        assert (
            _sfg.find_by_name("n_bfly")[0].output(1).signals[0].destination.operation
            is _sfg.find_by_name("r2bfly2")[0]
        )

        # Correctly connected next input -> new output
        assert (
            _sfg.find_by_name("r2bfly2")[0].input(0).signals[0].source.operation
            is _sfg.find_by_name("n_bfly")[0]
        )
        assert (
            _sfg.find_by_name("r2bfly2")[0].input(1).signals[0].source.operation
            is _sfg.find_by_name("n_bfly")[0]
        )


class TestInsertComponentAfter:
    def test_insert_component_after_in_sfg(self, large_operation_tree_names):
        sfg = SFG(outputs=[Output(large_operation_tree_names)])
        sqrt = SquareRoot()

        _sfg = sfg.insert_operation_after(
            sfg.find_by_name("constant4")[0].graph_id, sqrt
        )
        assert _sfg.evaluate() != sfg.evaluate()

        assert any(isinstance(comp, SquareRoot) for comp in _sfg.operations)
        assert not any(isinstance(comp, SquareRoot) for comp in sfg.operations)

        assert not isinstance(
            sfg.find_by_name("constant4")[0].output(0).signals[0].destination.operation,
            SquareRoot,
        )
        assert isinstance(
            _sfg.find_by_name("constant4")[0]
            .output(0)
            .signals[0]
            .destination.operation,
            SquareRoot,
        )

        assert sfg.find_by_name("constant4")[0].output(0).signals[
            0
        ].destination.operation is sfg.find_by_id("add2")
        assert _sfg.find_by_name("constant4")[0].output(0).signals[
            0
        ].destination.operation is not _sfg.find_by_id("add2")
        assert _sfg.find_by_id("sqrt0").output(0).signals[
            0
        ].destination.operation is _sfg.find_by_id("add2")

    def test_insert_multiple_output_ports(self, butterfly_operation_tree):
        sfg = SFG(outputs=list(map(Output, butterfly_operation_tree.outputs)))
        _sfg = sfg.insert_operation_after("r2bfly3", R2Butterfly(name="n_bfly"))

        assert sfg.evaluate() != _sfg.evaluate()

        assert len(sfg.find_by_name("n_bfly")) == 0
        assert len(_sfg.find_by_name("n_bfly")) == 1

        # Correctly connected old output -> new input
        assert (
            _sfg.find_by_name("r2bfly3")[0].output(0).signals[0].destination.operation
            is _sfg.find_by_name("n_bfly")[0]
        )
        assert (
            _sfg.find_by_name("r2bfly3")[0].output(1).signals[0].destination.operation
            is _sfg.find_by_name("n_bfly")[0]
        )

        # Correctly connected new input -> old output
        assert (
            _sfg.find_by_name("n_bfly")[0].input(0).signals[0].source.operation
            is _sfg.find_by_name("r2bfly3")[0]
        )
        assert (
            _sfg.find_by_name("n_bfly")[0].input(1).signals[0].source.operation
            is _sfg.find_by_name("r2bfly3")[0]
        )

        # Correctly connected new output -> next input
        assert (
            _sfg.find_by_name("n_bfly")[0].output(0).signals[0].destination.operation
            is _sfg.find_by_name("r2bfly2")[0]
        )
        assert (
            _sfg.find_by_name("n_bfly")[0].output(1).signals[0].destination.operation
            is _sfg.find_by_name("r2bfly2")[0]
        )

        # Correctly connected next input -> new output
        assert (
            _sfg.find_by_name("r2bfly2")[0].input(0).signals[0].source.operation
            is _sfg.find_by_name("n_bfly")[0]
        )
        assert (
            _sfg.find_by_name("r2bfly2")[0].input(1).signals[0].source.operation
            is _sfg.find_by_name("n_bfly")[0]
        )

    def test_insert_component_after_mimo_count_mismatch_error(
        self, large_operation_tree_names
    ):
        sfg = SFG(outputs=[Output(large_operation_tree_names)])
        comp_id = sfg.find_by_name("constant4")[0].graph_id
        with pytest.raises(TypeError, match=r"Source operation output count"):
            sfg.insert_operation_after(comp_id, SymmetricTwoportAdaptor(0.5))

    def test_insert_component_after_unknown_component_error(
        self, large_operation_tree_names
    ):
        sfg = SFG(outputs=[Output(large_operation_tree_names)])
        with pytest.raises(ValueError, match=r"Unknown component:"):
            sfg.insert_operation_after("foo", SquareRoot())

    def test_insert_after_output_error(self, large_operation_tree):
        sfg = SFG(outputs=[Output(large_operation_tree)])
        with pytest.raises(
            TypeError,
            match=r"Cannot insert after 'out0': operation has no output ports.",
        ):
            sfg.insert_operation_after("out0", SquareRoot())


class TestInsertComponentBefore:
    def test_insert_component_before_in_sfg(self, butterfly_operation_tree):
        sfg = SFG(outputs=list(map(Output, butterfly_operation_tree.outputs)))
        sqrt = SquareRoot()

        _sfg = sfg.insert_operation_before(
            sfg.find_by_name("r2bfly1")[0].graph_id, sqrt, port=0
        )
        assert _sfg.evaluate() != sfg.evaluate()

        assert any(isinstance(comp, SquareRoot) for comp in _sfg.operations)
        assert not any(isinstance(comp, SquareRoot) for comp in sfg.operations)

        assert not isinstance(
            sfg.find_by_name("r2bfly1")[0].input(0).signals[0].source.operation,
            SquareRoot,
        )
        assert isinstance(
            _sfg.find_by_name("r2bfly1")[0].input(0).signals[0].source.operation,
            SquareRoot,
        )

        assert (
            sfg.find_by_name("r2bfly1")[0].input(0).signals[0].source.operation
            is sfg.find_by_name("r2bfly2")[0]
        )
        assert (
            _sfg.find_by_name("r2bfly1")[0].input(0).signals[0].destination.operation
            is not _sfg.find_by_name("r2bfly2")[0]
        )
        assert (
            _sfg.find_by_id("sqrt0").input(0).signals[0].source.operation
            is _sfg.find_by_name("r2bfly2")[0]
        )

    def test_insert_component_before_dot_notation(self, butterfly_operation_tree):
        sfg = SFG(outputs=list(map(Output, butterfly_operation_tree.outputs)))
        graph_id = sfg.find_by_name("r2bfly1")[0].graph_id

        _sfg = sfg.insert_operation_before(f"{graph_id}.0", SquareRoot())

        assert isinstance(
            _sfg.find_by_name("r2bfly1")[0].input(0).signals[0].source.operation,
            SquareRoot,
        )
        assert (
            _sfg.find_by_id("sqrt0").input(0).signals[0].source.operation
            is _sfg.find_by_name("r2bfly2")[0]
        )

    def test_insert_mimo_operation_before(self, butterfly_operation_tree):
        sfg = SFG(outputs=list(map(Output, butterfly_operation_tree.outputs)))
        _sfg = sfg.insert_operation_before("r2bfly2", R2Butterfly(name="n_bfly"))

        assert sfg.evaluate() != _sfg.evaluate()

        assert len(sfg.find_by_name("n_bfly")) == 0
        assert len(_sfg.find_by_name("n_bfly")) == 1

        # new op's outputs connect to r2bfly2's inputs
        assert (
            _sfg.find_by_name("r2bfly2")[0].input(0).signals[0].source.operation
            is _sfg.find_by_name("n_bfly")[0]
        )
        assert (
            _sfg.find_by_name("r2bfly2")[0].input(1).signals[0].source.operation
            is _sfg.find_by_name("n_bfly")[0]
        )

        # new op's inputs come from whatever fed r2bfly2 before
        assert (
            _sfg.find_by_name("n_bfly")[0].input(0).signals[0].source.operation
            is _sfg.find_by_name("r2bfly3")[0]
        )
        assert (
            _sfg.find_by_name("n_bfly")[0].input(1).signals[0].source.operation
            is _sfg.find_by_name("r2bfly3")[0]
        )

    def test_insert_component_before_mimo_count_mismatch_error(
        self, large_operation_tree_names
    ):
        sfg = SFG(outputs=[Output(large_operation_tree_names)])
        with pytest.raises(
            TypeError, match=r"Only operations with one input and one output"
        ):
            sfg.insert_operation_before("add0", SymmetricTwoportAdaptor(0.5), port=0)

    def test_insert_component_before_unknown_component_error(
        self, large_operation_tree_names
    ):
        sfg = SFG(outputs=[Output(large_operation_tree_names)])
        with pytest.raises(ValueError, match=r"Unknown component:"):
            sfg.insert_operation_before("foo", SquareRoot())


class TestGetUsedTypeNames:
    def test_single_accumulator(self, sfg_simple_accumulator: SFG):
        assert sfg_simple_accumulator.get_used_type_names() == ["add", "in", "out", "t"]

    def test_sfg_nested(self, sfg_nested: SFG):
        assert sfg_nested.get_used_type_names() == ["in", "out", "sfg"]

    def test_large_operation_tree(self, large_operation_tree):
        sfg = SFG(outputs=[Output(large_operation_tree)])
        assert sfg.get_used_type_names() == ["add", "c", "out"]


class TestKeepGraphIDs:
    def test_single_accumulator(self):
        i = Input()
        d = Delay()
        o = Output(d)
        c = ConstantMultiplication(0.5, d)
        a = Addition(i, c)
        d.input(0).connect(a)

        sfg = SFG([i], [o])
        sfg = sfg.insert_operation_before("t0", ConstantMultiplication(8))
        sfg = sfg.insert_operation_after("t0", ConstantMultiplication(8))
        sfg = sfg.insert_operation_after("t0", ConstantMultiplication(8))
        assert sfg.get_used_graph_ids() == {
            "add0",
            "cmul0",
            "cmul1",
            "cmul2",
            "cmul3",
            "in0",
            "out0",
            "t0",
        }

    def test_large_operation_tree(self, large_operation_tree):
        sfg = SFG(outputs=[Output(large_operation_tree)])
        assert sfg.get_used_type_names() == ["add", "c", "out"]


class TestInsertDelays:
    def test_insert_delays_before_operation(self):
        in1 = Input()
        bfly = R2Butterfly()
        d1 = bfly.input(0).delay(2)
        d2 = bfly.input(1).delay(1)
        d1 <<= in1
        d2 <<= in1
        out1 = Output(bfly.output(0))
        out2 = Output(bfly.output(1))
        sfg = SFG([in1], [out1, out2])

        d_type_name = d1.operation.type_name()

        assert len(sfg.find_by_type_name(d_type_name)) == 3

        sfg.find_by_id("out1").input(0).delay(3)
        sfg = sfg()

        assert len(sfg.find_by_type_name(d_type_name)) == 6
        source1 = sfg.find_by_id("out1").input(0).signals[0].source.operation
        source2 = source1.input(0).signals[0].source.operation
        source3 = source2.input(0).signals[0].source.operation
        source4 = source3.input(0).signals[0].source.operation
        assert source1.type_name() == d_type_name
        assert source2.type_name() == d_type_name
        assert source3.type_name() == d_type_name
        assert source4.type_name() == bfly.type_name()


class TestResourceLowerBound:
    def test_empty_sfg(self):
        sfg = SFG()
        assert sfg.resource_lower_bound("add", 2) == 0
        assert sfg.resource_lower_bound("cmul", 1000) == 0

    def test_type_not_in_sfg(self, sfg_simple_accumulator):
        assert sfg_simple_accumulator.resource_lower_bound("r2bfly", 2) == 0
        assert sfg_simple_accumulator.resource_lower_bound("r2bfly", 1000) == 0

    def test_negative_schedule_time(self, precedence_sfg_delays):
        precedence_sfg_delays.set_latency_of_type_name("add", 2)
        precedence_sfg_delays.set_latency_of_type_name("cmul", 3)
        precedence_sfg_delays.set_execution_time_of_type_name("add", 1)
        precedence_sfg_delays.set_execution_time_of_type_name("cmul", 1)

        with pytest.raises(
            ValueError,
            match=r"Schedule time must be positive, current schedule time is: 0.",
        ):
            precedence_sfg_delays.resource_lower_bound("add", 0)

        with pytest.raises(
            ValueError,
            match=r"Schedule time must be positive, current schedule time is: -1.",
        ):
            precedence_sfg_delays.resource_lower_bound("cmul", -1)

    def test_accumulator(self, sfg_simple_accumulator):
        sfg_simple_accumulator.set_latency_of_type_name("add", 2)
        sfg_simple_accumulator.set_execution_time_of_type_name("add", None)

        with pytest.raises(
            ValueError,
            match=r"Execution times not set for all operations of type add.",
        ):
            sfg_simple_accumulator.resource_lower_bound("add", 2)

        sfg_simple_accumulator.set_execution_time_of_type_name("add", 2)
        assert sfg_simple_accumulator.resource_lower_bound("add", 2) == 1
        assert sfg_simple_accumulator.resource_lower_bound("add", 1) == 2

    def test_secondorder_iir(self, precedence_sfg_delays):
        precedence_sfg_delays.set_latency_of_type_name("add", 2)
        precedence_sfg_delays.set_latency_of_type_name("cmul", 3)

        precedence_sfg_delays.set_execution_time_of_type_name("add", 1)
        assert precedence_sfg_delays.resource_lower_bound("add", 1) == 4
        assert precedence_sfg_delays.resource_lower_bound("add", 2) == 2
        assert precedence_sfg_delays.resource_lower_bound("add", 4) == 1

        precedence_sfg_delays.set_execution_time_of_type_name("cmul", 1)
        assert precedence_sfg_delays.resource_lower_bound("cmul", 1) == 7
        assert precedence_sfg_delays.resource_lower_bound("cmul", 2) == 4
        assert precedence_sfg_delays.resource_lower_bound("cmul", 4) == 2
        assert precedence_sfg_delays.resource_lower_bound("cmul", 7) == 1


class TestIterationPeriodBound:
    def test_feedback_input_offset(self):
        source = Input()
        delay = Delay()
        addition = Addition(
            source,
            delay,
            latency_offsets={"in0": 0, "in1": 3, "out0": 5},
        )
        delay.input(0).connect(addition)
        sfg = SFG([source], [Output(addition)])

        assert sfg.iteration_period_bound() == 2

    def test_feedback_output_offset(self):
        source = Input()
        delay = Delay()
        butterfly = R2Butterfly(
            source,
            delay,
            latency_offsets={"in0": 0, "in1": 2, "out0": 9, "out1": 5},
        )
        delay.input(0).connect(butterfly.output(1))
        sfg = SFG([source], [Output(butterfly.output(0))])

        assert sfg.iteration_period_bound() == 3

    @pytest.mark.parametrize("offsets", [(1, 3), (3, 1)])
    def test_parallel_feedback_connections(self, offsets):
        source = Input()
        delay = Delay()
        first = Addition(source, delay, latency=2)
        second = Addition(
            first,
            first,
            latency_offsets={"in0": offsets[0], "in1": offsets[1], "out0": 5},
        )
        delay.input(0).connect(second)
        sfg = SFG([source], [Output(second)])

        assert sfg.iteration_period_bound() == 6

    def test_fractional_port_offsets(self):
        source = Input()
        delay = Delay()
        addition = Addition(
            source,
            Delay(delay),
            latency_offsets={"in0": 0, "in1": 2, "out0": 5},
        )
        delay.input(0).connect(addition)
        sfg = SFG([source], [Output(addition)])

        assert sfg.iteration_period_bound() == Fraction(3, 2)

    def test_individual_latencies(self):
        source = Input()
        delay = Delay()
        first = Addition(source, delay, latency=2)
        second = Addition(first, source, latency=5)
        delay.input(0).connect(second)
        sfg = SFG([source], [Output(second)])

        assert sfg.iteration_period_bound() == 7

    def test_overlapping_type_names(self):
        source = Input()
        delay = Delay()
        addition = Addition(source, delay, latency=2)
        constant_mul = ConstantMultiplication(0.5, addition, latency=3)
        multiplication = Multiplication(constant_mul, source, latency=7)
        delay.input(0).connect(multiplication)
        sfg = SFG([source], [Output(multiplication)])

        assert sfg.iteration_period_bound() == 12

    def test_accumulator(self, sfg_simple_accumulator):
        sfg_simple_accumulator.set_latency_of_type_name("add", 2)
        assert sfg_simple_accumulator.iteration_period_bound() == 2

    def test_no_latency(self, sfg_simple_accumulator):
        sfg_simple_accumulator.find_by_id("add0").output(0).latency_offset = None
        with pytest.raises(
            ValueError,
            match=r"All native offsets have to set to a non-negative value to",
        ):
            sfg_simple_accumulator.iteration_period_bound()

    def test_secondorder_iir(self, precedence_sfg_delays):
        precedence_sfg_delays.set_latency_of_type_name("add", 2)
        precedence_sfg_delays.set_latency_of_type_name("cmul", 3)
        assert precedence_sfg_delays.iteration_period_bound() == 10

    def test_fractional_value(self):
        # Create the SFG for a digital filter (seen in an exam question from TSTE87).
        x = Input()
        t0 = Delay()
        t1 = Delay(t0)
        b = ConstantMultiplication(0.5, x)
        d = ConstantMultiplication(0.5, t1)
        a1 = Addition(x, d)
        a = ConstantMultiplication(0.5, a1)
        t2 = Delay(a1)
        c = ConstantMultiplication(0.5, t2)
        a2 = Addition(b, c)
        a3 = Addition(a2, a)
        t0.input(0).connect(a3)
        y = Output(a2)

        sfg = SFG([x], [y])
        sfg.set_latency_of_type_name(Addition.type_name(), 1)
        sfg.set_latency_of_type_name(ConstantMultiplication.type_name(), 1)
        assert sfg.iteration_period_bound() == 4 / 2

        sfg = sfg.insert_operation_before("t0", ConstantMultiplication(10, latency=1))
        assert sfg.iteration_period_bound() == 5 / 2

    def test_no_delays(self, sfg_two_inputs_two_outputs):
        assert sfg_two_inputs_two_outputs.iteration_period_bound() == -1


class TestIsRecursive:
    @pytest.mark.parametrize(
        ("fixture_name", "expected"),
        [
            ("sfg_two_inputs_two_outputs", False),
            ("sfg_delay", False),
            ("sfg_nested", False),
            ("sfg_simple_accumulator", True),
            ("sfg_simple_filter", True),
            ("sfg_direct_form_iir_lp_filter", True),
        ],
    )
    def test_existing_graphs(self, request, fixture_name, expected):
        graph = request.getfixturevalue(fixture_name)
        assert graph.is_recursive is expected
        assert graph.is_recursive == bool(graph.loops)

    def test_empty_graph(self):
        assert SFG([], []).is_recursive is False

    def test_constant_graph(self):
        assert SFG([], [Output(Constant(1))]).is_recursive is False

    def test_self_loop(self):
        source = Input()
        addition = Addition(source)
        addition.input(1).connect(addition)
        graph = SFG([source], [Output(addition)])

        assert graph.is_recursive is True

    @pytest.mark.parametrize("recursive", [False, True])
    def test_parallel_connections(self, recursive):
        source = Input()
        delay = Delay()
        first = Addition(source, delay) if recursive else Delay(source)
        second = Addition(first, first)
        if recursive:
            delay.input(0).connect(second)
        graph = SFG([source], [Output(second)])

        assert graph.is_recursive is recursive

    @pytest.mark.parametrize("with_input", [False, True])
    def test_cycle_not_reachable_from_inputs(self, with_input):
        delay = Delay()
        delay.input(0).connect(delay)
        inputs = [Input()] if with_input else []
        outputs = [Output(source) for source in inputs] + [Output(delay)]
        graph = SFG(inputs, outputs)

        assert graph.is_recursive is True

    @pytest.mark.parametrize("recursive", [False, True])
    def test_nested_graph(self, recursive):
        source = Input()
        delay = Delay()
        if recursive:
            addition = Addition(source, delay)
            delay.input(0).connect(addition)
        else:
            delay.input(0).connect(source)
        graph = SFG([source], [Output(delay)])
        for _ in range(2):
            outer_source = Input()
            graph = SFG([outer_source], [Output(graph(outer_source))])

        assert graph.is_recursive is recursive

    def test_long_path(self):
        source = Input()
        result = source
        for _ in range(sys.getrecursionlimit() + 1):
            result = Delay(result)
        graph = SFG([source], [Output(result)])

        assert graph.is_recursive is False

    def test_does_not_enumerate_loops(self, sfg_simple_accumulator, monkeypatch):
        def unexpected_loop_enumeration(*args, **kwargs):
            pytest.fail("is_recursive must not enumerate loops")

        monkeypatch.setattr(SFG, "_iter_loops", unexpected_loop_enumeration)

        assert sfg_simple_accumulator.is_recursive is True


class TestLoops:
    def test_accumulator(self, sfg_simple_accumulator):
        loops = sfg_simple_accumulator.loops
        assert loops == [[("add0", 1, 0), ("t0", 0, 0), ("add0", 1, 0)]]
        assert loops[0][0].graph_id == "add0"
        assert loops[0][0].input_index == 1
        assert loops[0][0].output_index == 0

    def test_simple_filter(self, sfg_simple_filter):
        loops = sfg_simple_filter.loops
        assert loops == [
            [("add0", 1, 0), ("t0", 0, 0), ("cmul0", 0, 0), ("add0", 1, 0)]
        ]

    def test_direct_form_iir_filter(self, sfg_direct_form_iir_lp_filter):
        loops = sfg_direct_form_iir_lp_filter.loops
        assert loops == [
            [
                ("add0", 0, 0),
                ("t0", 0, 0),
                ("cmul4", 0, 0),
                ("add1", 0, 0),
                ("add0", 0, 0),
            ],
            [
                ("add0", 0, 0),
                ("t0", 0, 0),
                ("t1", 0, 0),
                ("cmul3", 0, 0),
                ("add1", 1, 0),
                ("add0", 0, 0),
            ],
        ]

    def test_parallel_connections(self):
        source = Input()
        delay = Delay()
        first = Addition(source, delay)
        second = Addition(first, first)
        delay.input(0).connect(second)
        sfg = SFG([source], [Output(second)])

        assert sfg.loops == [
            [("add0", 1, 0), ("add1", 0, 0), ("t0", 0, 0), ("add0", 1, 0)],
            [("add0", 1, 0), ("add1", 1, 0), ("t0", 0, 0), ("add0", 1, 0)],
        ]

    def test_adjacent_parallel_connections(self):
        source = Input()
        first = Addition(source, None)
        middle = R2Butterfly(first, first, name="middle")
        last = R2Butterfly(middle.output(0), middle.output(1), name="last")
        first.input(1).connect(last.output(1))
        sfg = SFG([source], [Output(last.output(0))])
        middle_id = sfg.find_by_name("middle")[0].graph_id
        last_id = sfg.find_by_name("last")[0].graph_id

        assert sfg.loops == [
            [
                ("add0", 1, 0),
                (middle_id, input_index, output_index),
                (last_id, output_index, 1),
                ("add0", 1, 0),
            ]
            for input_index in range(2)
            for output_index in range(2)
        ]

    def test_reconvergent_feedforward_paths(self):
        source = Input()
        value = Addition(source, source)
        for _ in range(12):
            butterfly = R2Butterfly(value, value)
            value = Addition(butterfly.output(0), butterfly.output(1))
        sfg = SFG([source], [Output(value)])

        assert sfg.loops == []
        assert sfg.iteration_period_bound() == -1

    def test_feedback_after_feedforward_paths(self):
        source = Input()
        feedforward = Addition(source, source)
        first_delay = Delay(name="first_delay")
        first = Addition(feedforward, first_delay, name="first")
        first_delay.input(0).connect(first)
        second_delay = Delay(name="second_delay")
        second = Addition(feedforward, second_delay, name="second")
        second_delay.input(0).connect(second)
        sfg = SFG([source], [Output(Addition(first, second))])
        first_id = sfg.find_by_name("first")[0].graph_id
        second_id = sfg.find_by_name("second")[0].graph_id
        first_delay_id = sfg.find_by_name("first_delay")[0].graph_id
        second_delay_id = sfg.find_by_name("second_delay")[0].graph_id

        assert sfg.loops == sorted(
            [
                [(first_id, 1, 0), (first_delay_id, 0, 0), (first_id, 1, 0)],
                [(second_id, 1, 0), (second_delay_id, 0, 0), (second_id, 1, 0)],
            ]
        )

    def test_overlapping_cycles(self):
        source = Input()
        first_delay = Delay()
        first = Addition(source, first_delay, name="first")
        second_delay = Delay()
        second = Addition(first, second_delay, name="second")
        first_delay.input(0).connect(second)
        second_delay.input(0).connect(second)
        sfg = SFG([source], [Output(second)])
        first_id = sfg.find_by_name("first")[0].graph_id
        second_id = sfg.find_by_name("second")[0].graph_id

        assert sfg.loops == [
            [
                (first_id, 1, 0),
                (second_id, 0, 0),
                ("t0", 0, 0),
                (first_id, 1, 0),
            ],
            [(second_id, 1, 0), ("t1", 0, 0), (second_id, 1, 0)],
        ]

    def test_parallel_outputs(self):
        source = Input()
        delay = Delay()
        butterfly = R2Butterfly(
            source,
            delay,
            latency_offsets={"in0": 0, "in1": 2, "out0": 9, "out1": 5},
        )
        addition = Addition(butterfly.output(0), butterfly.output(1), latency=1)
        delay.input(0).connect(addition)
        sfg = SFG([source], [Output(addition)])
        butterfly_id = sfg.find_by_type(R2Butterfly)[0].graph_id

        loops = sfg.loops
        assert len(loops) == 2
        assert {
            (element.input_index, element.output_index)
            for loop in loops
            for element in loop[:-1]
            if element.graph_id == butterfly_id
        } == {(1, 0), (1, 1)}
        assert sfg.iteration_period_bound() == 8

    def test_self_loop(self):
        source = Input()
        addition = Addition(source, None, latency=2)
        addition.input(1).connect(addition)
        sfg = SFG([source], [Output(addition)])

        assert sfg.loops == [[("add0", 1, 0), ("add0", 1, 0)]]
        assert sfg.iteration_period_bound() == 2

    def test_parallel_self_connections(self):
        inner_inputs = [Input() for _ in range(3)]
        inner = SFG(inner_inputs, [Output(source) for source in inner_inputs])
        source = Input()
        inner.input(0).connect(source)
        inner.input(1).connect(inner.output(1))
        inner.input(2).connect(inner.output(2))
        sfg = SFG([source], [Output(inner.output(0))])

        assert sfg.loops == [
            [("sfg0", 1, 1), ("sfg0", 1, 1)],
            [("sfg0", 2, 2), ("sfg0", 2, 2)],
        ]

    def test_empty_sfg(self):
        loops = SFG([], []).loops
        assert loops == []


class TestGetImpulseResponses:
    def test_add_all_nodes(self):
        in1 = Input()
        in2 = Input()
        add1 = in1 + in2
        out1 = Output(add1)
        sfg = SFG(inputs=[in1, in2], outputs=[out1])

        impulse_responses = sfg.get_impulse_responses(all_nodes=True)

        assert len(impulse_responses) == 2

        assert "add0" in impulse_responses
        assert len(impulse_responses["add0"]) == 2
        assert np.array_equal(impulse_responses["add0"][0], np.array([1.0]))
        assert np.array_equal(impulse_responses["add0"][1], np.array([1.0]))

        assert "out0" in impulse_responses
        assert len(impulse_responses["out0"]) == 2
        assert np.array_equal(impulse_responses["out0"][0], np.array([1.0]))
        assert np.array_equal(impulse_responses["out0"][1], np.array([1.0]))

    def test_cmul_all_nodes(self):
        in1 = Input()
        mul1 = in1 * 0.5
        out1 = Output(mul1)
        sfg = SFG(inputs=[in1], outputs=[out1])

        impulse_responses = sfg.get_impulse_responses(all_nodes=True)

        assert len(impulse_responses) == 2

        assert "cmul0" in impulse_responses
        assert len(impulse_responses["cmul0"]) == 1
        assert np.array_equal(impulse_responses["cmul0"][0], np.array([0.5]))

        assert "out0" in impulse_responses
        assert len(impulse_responses["out0"]) == 1
        assert np.array_equal(impulse_responses["out0"][0], np.array([0.5]))

    def test_sfg_two_inputs_two_outputs_all_nodes(self, sfg_two_inputs_two_outputs):
        impulse_responses = sfg_two_inputs_two_outputs.get_impulse_responses(
            all_nodes=True
        )

        assert len(impulse_responses) == 4

        assert "add0" in impulse_responses
        assert len(impulse_responses["add0"]) == 2
        assert np.array_equal(impulse_responses["add0"][0], np.array([1.0]))
        assert np.array_equal(impulse_responses["add0"][1], np.array([1.0]))

        assert "add1" in impulse_responses
        assert len(impulse_responses["add1"]) == 2
        assert np.array_equal(impulse_responses["add1"][0], np.array([1.0]))
        assert np.array_equal(impulse_responses["add1"][1], np.array([2.0]))

        assert "out0" in impulse_responses
        assert len(impulse_responses["out0"]) == 2
        assert np.array_equal(impulse_responses["out0"][0], np.array([1.0]))
        assert np.array_equal(impulse_responses["out0"][1], np.array([1.0]))

        assert "out1" in impulse_responses
        assert len(impulse_responses["out1"]) == 2
        assert np.array_equal(impulse_responses["out1"][0], np.array([1.0]))
        assert np.array_equal(impulse_responses["out1"][1], np.array([2.0]))

    def test_add(self):
        in1 = Input()
        in2 = Input()
        add1 = in1 + in2
        out1 = Output(add1)
        sfg = SFG(inputs=[in1, in2], outputs=[out1])

        impulse_responses = sfg.get_impulse_responses(all_nodes=False)

        assert len(impulse_responses) == 1

        assert "out0" in impulse_responses
        assert len(impulse_responses["out0"]) == 2
        assert np.array_equal(impulse_responses["out0"][0], np.array([1.0]))
        assert np.array_equal(impulse_responses["out0"][1], np.array([1.0]))

    def test_cmul(self):
        in1 = Input()
        mul1 = in1 * 0.5
        out1 = Output(mul1)
        sfg = SFG(inputs=[in1], outputs=[out1])

        impulse_responses = sfg.get_impulse_responses(all_nodes=False)

        assert len(impulse_responses) == 1

        assert "out0" in impulse_responses
        assert len(impulse_responses["out0"]) == 1
        assert np.array_equal(impulse_responses["out0"][0], np.array([0.5]))

    def test_sfg_two_inputs_two_outputs(self, sfg_two_inputs_two_outputs):
        impulse_responses = sfg_two_inputs_two_outputs.get_impulse_responses(
            all_nodes=False
        )

        assert len(impulse_responses) == 2

        assert "out0" in impulse_responses
        assert len(impulse_responses["out0"]) == 2
        assert np.array_equal(impulse_responses["out0"][0], np.array([1.0]))
        assert np.array_equal(impulse_responses["out0"][1], np.array([1.0]))

        assert "out1" in impulse_responses
        assert len(impulse_responses["out1"]) == 2
        assert np.array_equal(impulse_responses["out1"][0], np.array([1.0]))
        assert np.array_equal(impulse_responses["out1"][1], np.array([2.0]))

    def test_sfg_simple_accumulator(self, sfg_simple_accumulator):
        impulse_responses = sfg_simple_accumulator.get_impulse_responses(
            all_nodes=True, max_iters=4
        )

        assert len(impulse_responses) == 3

        assert "add0" in impulse_responses
        assert len(impulse_responses["add0"]) == 1
        assert np.array_equal(impulse_responses["add0"][0], np.array([1, 1, 1, 1]))

        assert "t0" in impulse_responses
        assert len(impulse_responses["t0"]) == 1
        assert np.array_equal(impulse_responses["t0"][0], np.array([0, 1, 1, 1]))

        assert "out0" in impulse_responses
        assert len(impulse_responses["out0"]) == 1
        assert np.array_equal(impulse_responses["out0"][0], np.array([1, 1, 1, 1]))

    def test_sfg_two_tap_fir(self, sfg_two_tap_fir):
        impulse_responses = sfg_two_tap_fir.get_impulse_responses(all_nodes=True)

        assert len(impulse_responses) == 5

        assert "t0" in impulse_responses
        assert len(impulse_responses["t0"]) == 1
        assert np.array_equal(impulse_responses["t0"][0], np.array([0, 1]))

        assert "cmul0" in impulse_responses
        assert len(impulse_responses["cmul0"]) == 1
        assert np.array_equal(impulse_responses["cmul0"][0], np.array([0, 0.5]))

        assert "cmul1" in impulse_responses
        assert len(impulse_responses["cmul1"]) == 1
        assert np.array_equal(impulse_responses["cmul1"][0], np.array([0.5]))

        assert "add0" in impulse_responses
        assert len(impulse_responses["add0"]) == 1
        assert np.array_equal(impulse_responses["add0"][0], np.array([0.5, 0.5]))

        assert "out0" in impulse_responses
        assert len(impulse_responses["out0"]) == 1
        assert np.array_equal(impulse_responses["out0"][0], np.array([0.5, 0.5]))

    def test_sfg_two_tap_fir_with_delay(self, sfg_two_tap_fir):
        sfg = sfg_two_tap_fir.insert_operation_after("in0", Delay())
        sfg = sfg.insert_operation_after("in0", Delay())
        sfg = sfg.insert_operation_after("in0", Delay())
        sfg = sfg.insert_operation_after("in0", Delay())
        sfg = sfg.insert_operation_after("in0", Delay())

        impulse_responses = sfg.get_impulse_responses(all_nodes=True)

        assert len(impulse_responses) == 10

        assert "t5" in impulse_responses
        assert len(impulse_responses["t5"]) == 1
        assert np.array_equal(impulse_responses["t5"][0], np.array([0, 1]))

        assert "t4" in impulse_responses
        assert len(impulse_responses["t4"]) == 1
        assert np.array_equal(impulse_responses["t4"][0], np.array([0, 0, 1]))

        assert "t3" in impulse_responses
        assert len(impulse_responses["t3"]) == 1
        assert np.array_equal(impulse_responses["t3"][0], np.array([0, 0, 0, 1]))

        assert "t2" in impulse_responses
        assert len(impulse_responses["t2"]) == 1
        assert np.array_equal(impulse_responses["t2"][0], np.array([0, 0, 0, 0, 1]))

        assert "t1" in impulse_responses
        assert len(impulse_responses["t1"]) == 1
        assert np.array_equal(impulse_responses["t1"][0], np.array([0, 0, 0, 0, 0, 1]))
        assert "t0" in impulse_responses
        assert len(impulse_responses["t0"]) == 1
        assert np.array_equal(
            impulse_responses["t0"][0], np.array([0, 0, 0, 0, 0, 0, 1])
        )

        assert "cmul0" in impulse_responses
        assert len(impulse_responses["cmul0"]) == 1
        assert np.array_equal(
            impulse_responses["cmul0"][0], np.array([0, 0, 0, 0, 0, 0, 0.5])
        )

        assert "cmul1" in impulse_responses
        assert len(impulse_responses["cmul1"]) == 1
        assert np.array_equal(
            impulse_responses["cmul1"][0], np.array([0, 0, 0, 0, 0, 0.5])
        )
        assert "add0" in impulse_responses
        assert len(impulse_responses["add0"]) == 1
        assert np.array_equal(
            impulse_responses["add0"][0], np.array([0, 0, 0, 0, 0, 0.5, 0.5])
        )

        assert "out0" in impulse_responses
        assert len(impulse_responses["out0"]) == 1
        assert np.array_equal(
            impulse_responses["out0"][0], np.array([0, 0, 0, 0, 0, 0.5, 0.5])
        )

    def test_two_port_adaptor(self):
        in0 = Input()
        in1 = Input()
        sym2p = SymmetricTwoportAdaptor(0.2, in0, in1)
        out0 = Output(sym2p.output(0))
        out1 = Output(sym2p.output(1))
        sfg = SFG(inputs=[in0, in1], outputs=[out0, out1])

        impulse_responses = sfg.get_impulse_responses(all_nodes=True)

        assert len(impulse_responses) == 4

        assert "sym2p0.0" in impulse_responses
        assert len(impulse_responses["sym2p0.0"]) == 2
        assert np.array_equal(
            impulse_responses["sym2p0.0"],
            [np.array([-0.2]), np.array([1.2])],
        )

        assert "sym2p0.1" in impulse_responses
        assert len(impulse_responses["sym2p0.1"]) == 2
        assert np.array_equal(
            impulse_responses["sym2p0.1"],
            [np.array([0.8]), np.array([0.2])],
        )

        assert "out0" in impulse_responses
        assert len(impulse_responses["out0"]) == 2
        assert np.array_equal(
            impulse_responses["out0"],
            [np.array([-0.2]), np.array([1.2])],
        )

        assert "out1" in impulse_responses
        assert len(impulse_responses["out1"]) == 2
        assert np.array_equal(
            impulse_responses["out1"],
            [np.array([0.8]), np.array([0.2])],
        )


class TestToSS:
    def test_accumulator(self, sfg_simple_accumulator):
        ss = sfg_simple_accumulator.to_ss()

        assert ss.A.shape == (1, 1)
        assert ss.B.shape == (1, 1)
        assert ss.C.shape == (1, 1)
        assert ss.D.shape == (1, 1)

        np.testing.assert_array_equal(ss.A, np.array([[1.0]]))
        np.testing.assert_array_equal(ss.B, np.array([[1.0]]))
        np.testing.assert_array_equal(ss.C, np.array([[1.0]]))
        np.testing.assert_array_equal(ss.D, np.array([[1.0]]))

    def test_secondorder_iir(self, precedence_sfg_delays):
        ss = precedence_sfg_delays.to_ss()

        assert ss.A.shape == (2, 2)
        assert ss.B.shape == (2, 1)
        assert ss.C.shape == (1, 2)
        assert ss.D.shape == (1, 1)

        np.testing.assert_array_equal(ss.A, np.array([[3 * 1, 2 * 1], [1, 0]]))
        np.testing.assert_array_equal(ss.B, np.array([[5 * 1], [0]]))
        np.testing.assert_array_equal(ss.C, np.array([[3 * 1 * 7 + 4, 2 * 1 * 7 + 6]]))
        np.testing.assert_array_equal(ss.D, np.array([[5 * 1 * 7]]))

    def test_sfg_two_tap_fir(self, sfg_two_tap_fir):
        ss = sfg_two_tap_fir.to_ss()

        assert ss.A.shape == (1, 1)
        assert ss.B.shape == (1, 1)
        assert ss.C.shape == (1, 1)
        assert ss.D.shape == (1, 1)

        np.testing.assert_array_equal(ss.A, np.array([[0.0]]))
        np.testing.assert_array_equal(ss.B, np.array([[1.0]]))
        np.testing.assert_array_equal(ss.C, np.array([[0.5]]))
        np.testing.assert_array_equal(ss.D, np.array([[0.5]]))

    def test_non_linear_sfg(self):
        in0 = Input()
        in1 = Input()
        out0 = Output(in0 * in1)
        sfg = SFG(inputs=[in0, in1], outputs=[out0])
        with pytest.raises(
            ValueError,
            match=r"SFG must be linear to generate state-space representation",
        ):
            sfg.to_ss()

    def test_sfg_with_multiple_outputs(self):
        in0 = Input()
        in1 = Input()
        in2 = Input()
        c0 = in0 * 0.5
        d0 = Delay(c0)
        a0 = d0 + in1
        d1 = Delay(a0)
        a1 = d1 + in2
        y0 = Output(a0)
        y1 = Output(a1)
        sfg = SFG([in0, in1, in2], [y0, y1])

        ss = sfg.to_ss()

        assert ss.A.shape == (2, 2)
        assert ss.B.shape == (2, 3)
        assert ss.C.shape == (2, 2)
        assert ss.D.shape == (2, 3)

        np.testing.assert_array_equal(ss.A, np.array([[0, 0], [1, 0]]))
        np.testing.assert_array_equal(ss.B, np.array([[0.5, 0, 0], [0, 1, 0]]))
        np.testing.assert_array_equal(ss.C, np.array([[1, 0], [0, 1]]))
        np.testing.assert_array_equal(ss.D, np.array([[0, 1, 0], [0, 0, 1]]))

    def test_two_port_adaptor(self):
        in0 = Input()
        in1 = Input()
        sym2p = SymmetricTwoportAdaptor(0.2, in0, in1)
        out0 = Output(sym2p.output(0))
        out1 = Output(sym2p.output(1))
        sfg = SFG(inputs=[in0, in1], outputs=[out0, out1])

        ss = sfg.to_ss()

        assert ss.A.shape == (0, 0)
        assert ss.B.shape == (0, 2)
        assert ss.C.shape == (2, 0)
        assert ss.D.shape == (2, 2)

        np.testing.assert_array_equal(
            ss.D,
            np.array([[-0.2, 1.2], [0.8, 0.2]]),
        )


class TestToTF:
    def test_fir(self):
        from b_asic.sfg_generators import fir

        sfg = fir([0.1, 0.2, 0.3, 0.4, 0.5])
        tf = sfg.to_tf()

        assert tf.numerator.keys() == {"in0"}

        np.testing.assert_allclose(tf.numerator["in0"], [0.1, 0.2, 0.3, 0.4, 0.5])
        np.testing.assert_array_equal(tf.denominator, np.array([1.0]))

    def test_direct_form_1_iir(self):
        from b_asic.sfg_generators import direct_form_1_iir

        sfg = direct_form_1_iir([0.5, 0.25, 0.30], [1.0, -0.3, 0.12])
        tf = sfg.to_tf()

        assert tf.numerator.keys() == {"in0"}

        np.testing.assert_allclose(tf.numerator["in0"], [0.5, 0.25, 0.30])
        np.testing.assert_allclose(tf.denominator, [1.0, -0.3, 0.12])

    def test_direct_form_2_iir(self):
        from b_asic.sfg_generators import direct_form_2_iir

        sfg = direct_form_2_iir([0.75, -0.5, 0.2, 0.1], [1.0, 0.3, -0.9, 0.8])
        tf = sfg.to_tf()

        assert tf.numerator.keys() == {"in0"}

        np.testing.assert_allclose(tf.numerator["in0"], [0.75, -0.5, 0.2, 0.1])
        np.testing.assert_allclose(tf.denominator, [1.0, 0.3, -0.9, 0.8])

    def test_passthrough(self):
        in0 = Input()
        out0 = Output(in0)
        sfg = SFG(inputs=[in0], outputs=[out0])

        tf = sfg.to_tf()

        assert tf.numerator.keys() == {"in0"}

        np.testing.assert_array_equal(tf.numerator["in0"], [1.0])
        np.testing.assert_array_equal(tf.denominator, [1.0])


class TestToZKG:
    def test_fir(self):
        from b_asic.sfg_generators import fir

        sfg = fir([0.1, 0.2, 0.3, 0.4, 0.5])
        zpk = sfg.to_zpk()

        sp = pytest.importorskip("scipy")
        z, p, k = sp.signal.tf2zpk([0.1, 0.2, 0.3, 0.4, 0.5], [1])

        np.testing.assert_allclose(zpk["in0"][0], z)
        np.testing.assert_allclose(zpk["in0"][1], p)
        np.testing.assert_allclose(zpk["in0"][2], k)

    def test_direct_form_1_iir(self):
        from b_asic.sfg_generators import direct_form_1_iir

        b = [0.1, -0.2, 0.3]
        a = [1, 0.5, -0.6]
        sfg = direct_form_1_iir(b, a)
        zpk = sfg.to_zpk()

        sp = pytest.importorskip("scipy")
        z_ref, p_ref, k_ref = sp.signal.tf2zpk(b, a)

        np.testing.assert_allclose(zpk["in0"][0], z_ref)
        np.testing.assert_allclose(zpk["in0"][1], p_ref)
        np.testing.assert_allclose(zpk["in0"][2], k_ref)

    def test_direct_form_2_iir(self):
        from b_asic.sfg_generators import direct_form_2_iir

        b = [0.1, -0.2, 0.3]
        a = [1, 0.5, -0.6]
        sfg = direct_form_2_iir(b, a)
        zpk = sfg.to_zpk()

        sp = pytest.importorskip("scipy")
        z_ref, p_ref, k_ref = sp.signal.tf2zpk(b, a)

        np.testing.assert_allclose(zpk["in0"][0], z_ref)
        np.testing.assert_allclose(zpk["in0"][1], p_ref)
        np.testing.assert_allclose(zpk["in0"][2], k_ref)


class TestGetImpulseResponsesFromNodes:
    def test_accumulator(self, sfg_simple_accumulator):
        noise_responses = sfg_simple_accumulator.get_impulse_responses_from_nodes(
            max_iters=6
        )

        assert len(noise_responses) == 1

        assert len(noise_responses["out0"]) == 1
        assert np.array_equal(
            noise_responses["out0"]["add0"], np.array([1, 1, 1, 1, 1, 1])
        )

    def test_secondorder_iir(self, precedence_sfg_delays):
        noise_responses = precedence_sfg_delays.get_impulse_responses_from_nodes(
            max_iters=6
        )

        assert len(noise_responses) == 1

        assert len(noise_responses["out0"]) == 11
        np.testing.assert_array_equal(
            noise_responses["out0"]["add2"],
            np.array([1]),
        )
        np.testing.assert_array_equal(
            noise_responses["out0"]["add3"],
            np.array([1]),
        )
        np.testing.assert_array_equal(
            noise_responses["out0"]["cmul2"],
            np.array([1]),
        )
        np.testing.assert_array_equal(
            noise_responses["out0"]["cmul3"],
            np.array([1]),
        )
        np.testing.assert_array_equal(
            noise_responses["out0"]["cmul4"],
            np.array([1]),
        )
        np.testing.assert_array_equal(
            noise_responses["out0"]["add0"], np.array([7, 25, 95, 335, 1195, 4255])
        )
        np.testing.assert_array_equal(
            noise_responses["out0"]["add1"], np.array([7, 25, 95, 335, 1195, 4255])
        )
        np.testing.assert_array_equal(
            noise_responses["out0"]["cmul0"], np.array([7, 25, 95, 335, 1195, 4255])
        )
        np.testing.assert_array_equal(
            noise_responses["out0"]["cmul1"], np.array([7, 25, 95, 335, 1195, 4255])
        )
        np.testing.assert_array_equal(
            noise_responses["out0"]["cmul5"], np.array([7, 25, 95, 335, 1195, 4255])
        )
        np.testing.assert_array_equal(
            noise_responses["out0"]["cmul6"], np.array([7, 25, 95, 335, 1195, 4255])
        )

    def test_modified_iir(self):
        from b_asic.core_operations import Subtraction
        from b_asic.sfg_generators import direct_form_2_iir

        sfg = direct_form_2_iir([0.75, 0.5], [1, 0.3])
        sfg = sfg.replace("add0", Subtraction())
        noise_responses = sfg.get_impulse_responses_from_nodes(max_iters=10)

        assert len(noise_responses) == 1
        assert len(noise_responses["out0"]) == 5

        np.testing.assert_allclose(
            noise_responses["out0"]["sub0"],
            np.array(
                [
                    7.500000e-01,
                    7.250000e-01,
                    2.175000e-01,
                    6.525000e-02,
                    1.957500e-02,
                    5.872500e-03,
                    1.761750e-03,
                    5.285250e-04,
                    1.585575e-04,
                    4.756725e-05,
                ]
            ),
        )
        np.testing.assert_allclose(
            noise_responses["out0"]["cmul0"],
            np.array(
                [
                    -7.500000e-01,
                    -7.250000e-01,
                    -2.175000e-01,
                    -6.525000e-02,
                    -1.957500e-02,
                    -5.872500e-03,
                    -1.761750e-03,
                    -5.285250e-04,
                    -1.585575e-04,
                    -4.756725e-05,
                ]
            ),
        )
        np.testing.assert_equal(noise_responses["out0"]["cmul1"], np.array([1]))
        np.testing.assert_equal(noise_responses["out0"]["add1"], np.array([1]))
        np.testing.assert_equal(noise_responses["out0"]["cmul2"], np.array([1]))

    def test_fir(self):
        from b_asic.sfg_generators import fir

        sfg = fir([0.5, 0.3, 0.7])
        noise_responses = sfg.get_impulse_responses_from_nodes()

        assert len(noise_responses) == 1
        assert len(noise_responses["out0"]) == 5

        assert noise_responses["out0"]["cmul0"] == np.array([1])
        assert noise_responses["out0"]["add0"] == np.array([1])
        assert noise_responses["out0"]["cmul1"] == np.array([1])
        assert noise_responses["out0"]["add1"] == np.array([1])
        assert noise_responses["out0"]["cmul2"] == np.array([1])

    def test_nodes_specified(self, precedence_sfg_delays):
        noise_responses = precedence_sfg_delays.get_impulse_responses_from_nodes(
            nodes=["add0"], max_iters=5
        )

        assert len(noise_responses) == 1

        assert len(noise_responses["out0"]) == 1

        np.testing.assert_array_equal(
            noise_responses["out0"]["add0"], np.array([7, 25, 95, 335, 1195])
        )


class TestFlatten:
    def test_single_level(self):
        """Inline a single nested SFG containing an addition."""
        a, b = Input(), Input()
        add = Addition()
        add.input(0).connect(a)
        add.input(1).connect(b)
        inner = SFG(inputs=[a, b], outputs=[Output(add)])

        x, y = Input(), Input()
        inst = inner()
        inst.input(0).connect(x)
        inst.input(1).connect(y)
        outer = SFG(inputs=[x, y], outputs=[Output(inst)])

        assert any(isinstance(op, SFG) for op in outer.operations)
        flat = outer.flatten()
        assert not any(isinstance(op, SFG) for op in flat.operations)
        assert flat.evaluate_output(0, [3, 5]) == 8

    def test_recursive(self):
        """Recursively inline doubly-nested SFGs."""
        a, b = Input(), Input()
        add = Addition()
        add.input(0).connect(a)
        add.input(1).connect(b)
        inner = SFG(inputs=[a, b], outputs=[Output(add)])

        x, y = Input(), Input()
        inst = inner()
        inst.input(0).connect(x)
        inst.input(1).connect(y)
        mul = ConstantMultiplication(2)
        mul.input(0).connect(inst)
        middle = SFG(inputs=[x, y], outputs=[Output(mul)])

        p, q = Input(), Input()
        mid_inst = middle()
        mid_inst.input(0).connect(p)
        mid_inst.input(1).connect(q)
        outer = SFG(inputs=[p, q], outputs=[Output(mid_inst)])

        flat = outer.flatten()
        assert not any(isinstance(op, SFG) for op in flat.operations)
        assert flat.evaluate_output(0, [3, 5]) == 16

    def test_no_nested_sfg_unchanged(self):
        """flatten() on a flat SFG returns an equivalent SFG."""
        inp = Input()
        mul = ConstantMultiplication(3)
        mul.input(0).connect(inp)
        sfg = SFG(inputs=[inp], outputs=[Output(mul)])

        flat = sfg.flatten()
        assert not any(isinstance(op, SFG) for op in flat.operations)
        assert flat.evaluate_output(0, [7]) == 21

    def test_multiple_sub_sfgs(self):
        """Inline two independent sub-SFGs in one outer SFG."""
        # sub1: out = a * 2
        a = Input()
        m1 = ConstantMultiplication(2)
        m1.input(0).connect(a)
        sub1 = SFG(inputs=[a], outputs=[Output(m1)])

        # sub2: out = b * 3
        b = Input()
        m2 = ConstantMultiplication(3)
        m2.input(0).connect(b)
        sub2 = SFG(inputs=[b], outputs=[Output(m2)])

        # outer: out = sub1(x) + sub2(y)
        x, y = Input(), Input()
        s1, s2 = sub1(), sub2()
        s1.input(0).connect(x)
        s2.input(0).connect(y)
        add = Addition()
        add.input(0).connect(s1)
        add.input(1).connect(s2)
        outer = SFG(inputs=[x, y], outputs=[Output(add)])

        flat = outer.flatten()
        assert not any(isinstance(op, SFG) for op in flat.operations)
        assert flat.evaluate_output(0, [4, 5]) == 23  # 4*2 + 5*3

    def test_expand_composite_operation(self):
        """expand=True decomposes composite operations via to_sfg()."""
        sfg = wdf_allpass(0.5)
        assert any(isinstance(op, SymmetricTwoportAdaptor) for op in sfg.operations)

        expanded = sfg.flatten(expand=True)
        assert not any(isinstance(op, SFG) for op in expanded.operations)
        assert not any(
            isinstance(op, SymmetricTwoportAdaptor) for op in expanded.operations
        )
        assert sfg.evaluate_output(0, [1]) == expanded.evaluate_output(0, [1])

    def test_expand_false_leaves_composite_unchanged(self):
        """flatten() without expand=True leaves composite operations in place."""
        sfg = wdf_allpass(0.5)
        flat = sfg.flatten()
        assert any(isinstance(op, SymmetricTwoportAdaptor) for op in flat.operations)

    @pytest.mark.parametrize("selection", [Hypot, [Hypot]])
    def test_flatten_rejects_selectors(self, selection):
        with pytest.raises(TypeError, match="expand must be a bool"):
            wdf_allpass(0.5).flatten(expand=selection)


class TestExpand:
    @pytest.mark.parametrize("by_id", [False, True])
    def test_expand_one_instance(self, by_id):
        x, y = Input(), Input()
        first = Hypot(x, y, name="first")
        graph = SFG([x, y], [Output(Hypot(first, y, name="second"))])
        target = graph.find_by_name("first")[0]
        result = graph.expand(target.graph_id if by_id else target)
        assert [op.name for op in result.find_by_type(Hypot)] == ["second"]
        assert [op.name for op in result.find_by_type(SquareRoot)] == ["first"]
        assert len(graph.find_by_type(Hypot)) == 2
        assert result.evaluate(3, 4) == pytest.approx(graph.evaluate(3, 4))

    def test_expand_mixed_selectors(self):
        x, y = Input(), Input()
        first = Hypot(x, y)
        second = Hypot(first, x)
        butterfly = R2Butterfly(first, second)
        graph = SFG([x, y], [Output(port) for port in butterfly.outputs])
        a, b = graph.find_by_type(Hypot)
        selection = iter([a, a.graph_id, b.graph_id, R2Butterfly, Addition])
        result = graph.expand(selection)
        assert not result.find_by_type(Hypot)
        assert not result.find_by_type(R2Butterfly)
        assert len(result.find_by_type(SquareRoot)) == 2
        assert len(result.find_by_type(Addition)) == 3
        assert result.evaluate(3, 4) == pytest.approx(graph.evaluate(3, 4))

    def test_nested_selection_with_duplicate_local_ids(self):
        a, b = Input(), Input()
        inner = SFG([a, b], [Output(Hypot(a, b, name="inner"))])
        x, y = Input(), Input()
        graph = SFG([x, y], [Output(Hypot(inner(x, y), y, name="outer"))])
        (target,) = graph.find_by_type(Hypot)
        assert target.graph_id == inner.find_by_type(Hypot)[0].graph_id
        for result in (graph.expand(), graph.expand(Hypot), graph.expand(target)):
            (nested,) = result.find_by_type(SFG)
            assert [op.name for op in nested.find_by_type(Hypot)] == ["inner"]
            assert not result.find_by_type(Hypot)
            assert [op.name for op in result.find_by_type(SquareRoot)] == ["outer"]
            assert result.evaluate(3, 4) == pytest.approx(graph.evaluate(3, 4))

        assert graph.expand([]).find_by_type(Hypot)
        flat = graph.flatten()
        assert not flat.find_by_type(SFG)
        assert len(flat.find_by_type(Hypot)) == 2
        result = flat.expand(Hypot)
        assert not result.find_by_type(Hypot)
        assert len(result.find_by_type(SquareRoot)) == 2
        assert result.evaluate(3, 4) == pytest.approx(graph.evaluate(3, 4))

    def test_invalid_expansion_selectors(self):
        x, y = Input(), Input()
        graph = SFG([x, y], [Output(Hypot(x, y))])
        with pytest.raises(ValueError, match="Unknown operation"):
            graph.expand("missing")
        with pytest.raises(ValueError, match="belong"):
            graph.expand(graph().find_by_type(Hypot)[0])
        with pytest.raises(TypeError, match="signal"):
            graph.expand(graph.find_by_type(Signal)[0].graph_id)
        with pytest.raises(TypeError, match="Operation subclasses"):
            graph.expand([Hypot, int])
