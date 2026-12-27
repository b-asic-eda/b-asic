"""Single-bit gates, truth tables, and sharing across scheduled modes."""

from itertools import product

import pytest

from b_asic import (
    SFG,
    And,
    AndNot,
    DontCare,
    FastSimulation,
    Input,
    Nand,
    Nor,
    Not,
    NotAnd,
    NotOr,
    Or,
    OrNot,
    Output,
    Select,
    SignalType,
    Simulation,
    TwoInputBoolean,
    TwoInputBooleanMode,
    Xnor,
    Xor,
)
from b_asic.data_type import DataType
from b_asic.save_load_structure import sfg_to_python

GATES = {
    And: lambda a, b: a and b,
    Or: lambda a, b: a or b,
    Xor: lambda a, b: a != b,
    Nand: lambda a, b: not (a and b),
    Nor: lambda a, b: not (a or b),
    Xnor: lambda a, b: a == b,
    AndNot: lambda a, b: a and not b,
    NotAnd: lambda a, b: not a and b,
    OrNot: lambda a, b: a or not b,
    NotOr: lambda a, b: not a or b,
}
BITS = list(product((False, True), repeat=2))


@pytest.mark.parametrize("gate", GATES)
def test_gate_and_rewrite(gate):
    a, b = Input(), Input()
    op = gate(a, b, name="gate", latency=2, execution_time=1)
    graph = SFG([a, b], [Output(op)])
    shared = graph.rewrite(TwoInputBoolean, gate)
    (converted,) = shared.find_by_type(TwoInputBoolean)
    assert (converted.name, converted.latency, converted.execution_time) == (
        "gate",
        2,
        1,
    )
    assert converted.mode == op.mode
    assert (
        op.is_swappable
        == converted.is_swappable
        == (gate in (And, Or, Xor, Nand, Nor, Xnor))
    )
    assert (
        graph.port_types
        == shared.port_types
        == ((SignalType.BOOLEAN,) * 2, (SignalType.BOOLEAN,))
    )
    for x, y in BITS:
        expected = GATES[gate](x, y)
        assert graph.evaluate(x, y) is expected
        assert shared.evaluate(x, y) is expected


def test_boolean_type_constraints():
    for kind in (SignalType.INTEGER, SignalType.ALGORITHM):
        with pytest.raises(TypeError, match="Incompatible signal types"):
            _ = And(Input(signal_type=kind), Input()).port_types
    with pytest.raises(ValueError, match="TwoInputBooleanMode"):
        TwoInputBoolean("missing")


def test_not_rewrite_and_roundtrip():
    a, b = Input(), Input()
    gate = Not(a, name="invert", latency=2, execution_time=1)
    graph = SFG([a, b], [Output(And(gate, b)), Output(gate)])
    shared = graph.rewrite(TwoInputBoolean, [And, Not])
    assert not shared.find_by_type(Not)
    (dummy,) = shared.find_by_type(DontCare)
    (inverter,) = shared.find_by_name("invert")
    assert inverter.input(1).connected_source is dummy.output(0)
    assert dummy.output(0).signal_type is SignalType.BOOLEAN
    assert inverter.mode == "not"
    assert tuple(inverter.inputs_required_for_output(0)) == (0,)
    assert inverter.latency == 2
    namespace = {}
    exec(sfg_to_python(shared), namespace)
    for result in (graph, shared, namespace["sfg"], shared.complex_to_real()):
        for x, y in BITS:
            assert result.evaluate(x, y) == [not x and y, not x]


def test_unused_operands_and_symbolic_control():
    a, b = Input(), Input()
    left = TwoInputBoolean("not", a)
    right = TwoInputBoolean("not_b", in1=b)
    graph = SFG([a, b], [Output(Select(Or(left, right), a, b))])
    assert len(graph.find_by_type(DontCare)) == 2
    assert graph.to_lean().count(" : Prop :=") == 3
    model = graph.to_sympy()
    u, v = model.inputs
    for x, y in BITS:
        assert int(model.outputs[0].subs({u: int(x), v: int(y)})) == graph.evaluate(
            x, y
        )


@pytest.mark.parametrize("simulator", [Simulation, FastSimulation])
@pytest.mark.parametrize("dt", [None, DataType(8)])
def test_all_truth_tables(simulator, dt):
    a, b = Input(), Input()
    gates = [TwoInputBoolean(mode, a, b) for mode in TwoInputBooleanMode]
    graph = SFG([a, b], [Output(g) for g in gates])
    sim = simulator(graph, list(zip(*BITS, strict=True)), data_type=dt)
    tables = set()
    for gate in gates:
        tables.add(tuple(gate.evaluate(x, y) for x, y in BITS))
    assert len(tables) == 16
    for x, y in BITS:
        assert sim.step() == graph.evaluate(x, y)
