"""
B-ASIC Simulation Module.

Contains a class for simulating the result of an SFG given a set of input values.
"""

import operator
from collections.abc import Callable, Iterable, Mapping, MutableMapping, Sequence
from graphlib import CycleError, TopologicalSorter
from numbers import Number
from typing import NamedTuple

import apytypes as apy
import numpy as np
from apytypes.typing import APyArray, APyScalar

from b_asic.comparison_operations import _Selector
from b_asic.core_operations import (
    Addition,
    AddSub,
    Constant,
    ConstantMultiplication,
    Negation,
    Subtraction,
)
from b_asic.data_type import DataType
from b_asic.operation import AbstractOperation, MutableDelayMap, Operation, ResultKey
from b_asic.port import InputPort
from b_asic.sfg import SFG
from b_asic.signal_type import SignalType
from b_asic.special_arithmetic_operations import AddSubMinMax
from b_asic.special_operations import Delay, Output
from b_asic.types import Num
from b_asic.utility_operations import DontCare, Probe

ResultArray = np.ndarray | APyArray
ResultArrayMap = Mapping[ResultKey, ResultArray]
MutableResultArrayMap = MutableMapping[ResultKey, ResultArray]
InputFunction = Callable[[int], Num]
InputProvider = Num | Sequence[Num] | InputFunction
_ScalarEvaluation = Callable[[dict[ResultKey, Num]], Num]
_BUILTIN_OPERATION_MODULES = frozenset(
    {
        "b_asic.boolean_operations",
        "b_asic.comparison_operations",
        "b_asic.core_operations",
        "b_asic.fft_operations",
        "b_asic.special_arithmetic_operations",
        "b_asic.special_operations",
        "b_asic.utility_operations",
        "b_asic.wdf_operations",
    }
)
_SCALARS = (
    int,
    float,
    complex,
    apy.APyFixed,
    apy.APyCFixed,
    apy.APyFloat,
    apy.APyCFloat,
    Number,
)


def _match_trace_format(trace: APyArray, value: Num) -> tuple[ResultArray, Num]:
    """Widen a trace when phases or samples have different numeric formats."""
    if isinstance(trace, (apy.APyFixedArray, apy.APyCFixedArray)) and isinstance(
        value, (apy.APyFixed, apy.APyCFixed)
    ):
        widths = (
            max(trace.int_bits, value.int_bits),
            max(trace.frac_bits, value.frac_bits),
        )
        if (trace.int_bits, trace.frac_bits) != widths:
            trace = trace.cast(int_bits=widths[0], frac_bits=widths[1])
        if (value.int_bits, value.frac_bits) != widths:
            value = value.cast(int_bits=widths[0], frac_bits=widths[1])
        if isinstance(trace, apy.APyFixedArray) and isinstance(value, apy.APyCFixed):
            trace = apy.fx(trace, *widths, force_complex=True)
        elif isinstance(trace, apy.APyCFixedArray) and isinstance(value, apy.APyFixed):
            value = apy.fx(value, *widths, force_complex=True)
    elif (
        isinstance(trace, (apy.APyFloatArray, apy.APyCFloatArray))
        and isinstance(value, (apy.APyFloat, apy.APyCFloat))
        and (trace.exp_bits, trace.man_bits, trace.bias)
        == (value.exp_bits, value.man_bits, value.bias)
    ):
        if isinstance(trace, apy.APyFloatArray) and isinstance(value, apy.APyCFloat):
            trace = apy.fp(
                trace, trace.exp_bits, trace.man_bits, trace.bias, force_complex=True
            )
        elif isinstance(trace, apy.APyCFloatArray) and isinstance(value, apy.APyFloat):
            value = apy.fp(
                value, value.exp_bits, value.man_bits, value.bias, force_complex=True
            )
    else:
        # Incompatible formats cannot share an APy array without changing values.
        trace = np.fromiter(trace, dtype=object, count=len(trace))
    return trace, value


class _InputBinding(NamedTuple):
    sample: InputFunction
    periods: int | None


class _EvaluationStep(NamedTuple):
    key: ResultKey
    operation: Operation
    index: int
    input_keys: tuple[ResultKey, ...]
    prefix: str
    evaluate_scalar: _ScalarEvaluation | None
    integer: bool
    cache_outputs: bool


def _integer_value(value: Num) -> int:
    """Convert an exactly integral sample, without going through a double."""
    if type(value) is int:
        return value
    if isinstance(value, (complex, np.complexfloating, apy.APyCFixed, apy.APyCFloat)):
        if value.imag != 0:
            raise ValueError("Integer signals require real integral values")
        value = value.real
    if isinstance(value, (apy.APyFixed, apy.APyFloat)):
        numerator, denominator = value.as_integer_ratio()
        if denominator == 1:
            return numerator
    else:
        integer = int(value)
        if value == integer:
            return integer
    raise ValueError("Integer signals require real integral values")


def _integer_kernel(op: Operation) -> Callable[..., int] | None:
    """Bind the integer semantics of built-ins whose numeric evaluation differs."""
    if type(op) in (Addition, Subtraction, AddSub, AddSubMinMax):
        if op.param("mul_j"):
            raise ValueError("Integer arithmetic does not support mul_j")
        if isinstance(op, AddSubMinMax):
            combine = op._combine
        else:
            add = isinstance(op, Addition) or (isinstance(op, AddSub) and op.is_add)
            combine = operator.add if add else operator.sub
        left, right, out = op.in0_scale, op.in1_scale, op.out0_scale
        if not (left or right or out):
            return combine
        return lambda a, b: combine(a >> left, b >> right) >> out
    if type(op) is ConstantMultiplication:
        coefficient = _integer_value(op.value)
        return lambda a: a * coefficient
    if type(op) is Negation:
        return operator.neg
    if type(op) is DontCare:
        return lambda: 0
    if type(op) is Constant:
        literal = _integer_value(op.value)
        return lambda: literal
    return None


def _bind_inputs(
    evaluate: Callable[..., Num],
    keys: tuple[ResultKey, ...],
    data_type: DataType | None,
) -> _ScalarEvaluation:
    """Bind the argument positions once; avoid building an input list per sample."""
    match keys:
        case ():
            return lambda _: evaluate(data_type=data_type)
        case (a,):
            return lambda results: evaluate(results[a], data_type=data_type)
        case (a, b):
            return lambda results: evaluate(results[a], results[b], data_type=data_type)
        case (a, b, c):
            return lambda results: evaluate(
                results[a], results[b], results[c], data_type=data_type
            )
        case _:
            return lambda results: evaluate(
                *(results[key] for key in keys), data_type=data_type
            )


def _bind_scalar_evaluation(
    op: Operation,
    keys: tuple[ResultKey, ...],
    data_type: DataType | None,
    integer: bool,
    boolean: bool,
) -> _ScalarEvaluation | None:
    # Custom classes (including subclasses of built-ins) retain their evaluator.
    if (
        type(op).__module__ not in _BUILTIN_OPERATION_MODULES
        or not isinstance(op, AbstractOperation)
        or isinstance(op, Delay)
        or op.output_count != 1
        or getattr(op.evaluate_output, "__func__", None)
        is not AbstractOperation.evaluate_output
    ):
        return None

    if boolean and isinstance(op, _Selector):
        # A literal one must stay true even when the algorithm format cannot represent it.
        select = _bind_inputs(op.evaluate, keys, None)
        return lambda results: bool(select(results) != 0)
    if integer:
        kernel = _integer_kernel(op)
        if kernel is not None:
            return lambda results: kernel(
                *(_integer_value(results[key]) for key in keys)
            )
        evaluate = _bind_inputs(op.evaluate, keys, None)
    else:
        evaluate = _bind_inputs(op.evaluate, keys, data_type)
    cast_output = (
        op._cast_to_data_type
        if data_type is not None and op._quantize_outputs
        else None
    )

    def evaluate_scalar(results: dict[ResultKey, Num]) -> Num:
        value = evaluate(results)
        if not isinstance(value, _SCALARS):
            # Retain singleton-sequence handling and diagnostics, including for
            # values supplied to an Input by a user callable.
            value = op._normalize_evaluated_outputs(value)[0]
        if integer:
            return _integer_value(value)
        return cast_output(value, data_type) if cast_output is not None else value

    return evaluate_scalar


class _Trace:
    """One buffer shared by result keys with the same ordered phase sources."""

    def __init__(
        self, phases: tuple[ResultKey, ...], constants: Mapping[ResultKey, Constant]
    ):
        self.rate = len(phases)
        self.constant_phases = [
            (i, constants[key], key) for i, key in enumerate(phases) if key in constants
        ]
        self.dynamic_phases = [
            (i, key) for i, key in enumerate(phases) if key not in constants
        ]
        self.first_source = (
            self.dynamic_phases[0][1] if self.dynamic_phases else phases[0]
        )
        self.buffer: ResultArray | None = None
        self.direct_type: type | None = None

    def reserve(self, sample: Num, start: int, stop: int) -> None:
        """Allocate for the whole run, with amortized growth for repeated steps."""
        old = self.buffer
        if old is not None and len(old) >= stop:
            return
        size = stop if old is None else max(stop, 2 * len(old))
        if old is not None:
            sample = old[0]
        if isinstance(old, np.ndarray):
            self.buffer = np.empty(size, dtype=old.dtype)
        elif isinstance(sample, APyScalar):
            self.buffer = apy.full((size,), sample)
        else:
            self.buffer = np.empty(size, dtype=np.asarray(sample).dtype)
        if old is not None and start:
            self.buffer[:start] = old[:start]

    def write_checked(self, index: int | slice, value: Num, finite: bool) -> None:
        """Handle a new scalar type without attempting a mismatched assignment."""
        buf = self.buffer
        assert buf is not None
        self.direct_type = None
        if isinstance(buf, APyArray):
            original = value
            buf, value = _match_trace_format(buf, value)
            if finite and value is original and isinstance(buf, APyArray):
                # Operation outputs already have the simulation word length.
                self.direct_type = type(value)
        else:
            dtype = np.asarray(value).dtype
            if buf.dtype != dtype:
                common = np.promote_types(buf.dtype, dtype)
                if buf.dtype.kind in "iu" and dtype.kind in "iu" and common.kind == "f":
                    common = np.dtype(object)
                if common != buf.dtype:
                    buf = buf.astype(common)
            if dtype == buf.dtype and (type(value) is not int or dtype == np.int64):
                self.direct_type = type(value)
        buf[index] = value
        self.buffer = buf


class Simulation:
    """
    Simulation of an SFG.

    Build a topological evaluation order once, including nested SFGs, and reuse
    it for each iteration. Delay states are updated after all outputs are computed.

    Use FastSimulation (from the C++ extension module) for a more effective
    simulation when running many iterations.

    Graphs containing Expansion or Compression are normalized on an internal
    copy. One iteration processes one common period, consuming
    ``input_samples_per_iteration`` samples per input and producing
    ``output_samples_per_iteration`` samples per output. Input callables receive
    their local sample index. Saved traces contain consecutive samples at each
    signal's own rate. Run methods return the last sample of each output in the
    last period. Finite input arrays must contain whole periods of equal duration.

    Parameters
    ----------
    sfg : :class:`~b_asic.sfg.SFG`
        The signal flow graph to simulate.
    input_providers : list, optional
        Input values, one list item per input. Each list item can be an array of values,
        a callable taking a time index and returning the value, or a
        number (constant input). If a value is not provided for an input, it will be 0.
    data_type : :class:`~b_asic.data_type.DataType`, optional
        Finite arithmetic format for algorithm signals. Logical integer signals
        remain exact integers.
    """

    _sfg: SFG
    _delays: MutableDelayMap
    _iteration: int
    _inputs: list[_InputBinding]
    _data_type: DataType | None

    def __init__(
        self,
        sfg: SFG,
        input_providers: Sequence[InputProvider | None] | None = None,
        data_type: DataType | None = None,
    ) -> None:
        """Construct a Simulation of an SFG."""
        if not isinstance(sfg, SFG):
            raise TypeError("An SFG must be provided")

        # Copy the SFG to make sure it's not modified from the outside.
        self._sfg = sfg()
        self._public_sfg: SFG | None = None
        self._saved_periods = 0
        self._delays = {}
        self._iteration = 0
        self._inputs = [_InputBinding(lambda _: 0, None)] * self._sfg.input_count
        self._data_type = data_type
        self._rate_normalization = (
            self._sfg.to_single_rate() if self._sfg.is_multirate else None
        )
        self._input_samples = (
            self._rate_normalization.input_samples
            if self._rate_normalization is not None
            else (1,) * self._sfg.input_count
        )
        self._output_samples = (
            self._rate_normalization.output_samples
            if self._rate_normalization is not None
            else (1,) * self._sfg.output_count
        )
        self._rate_simulation: Simulation | None = None
        if input_providers is not None:
            self.set_inputs(input_providers)
        if self._rate_normalization is not None:
            self._rate_simulation = Simulation(
                self._rate_normalization.sfg, data_type=data_type
            )

            def phase_input(original: int, phase: int) -> InputFunction:
                count = self._input_samples[original]
                return lambda n: self._inputs[original].sample(n * count + phase)

            self._rate_simulation.set_inputs(
                [phase_input(*phase) for phase in self._rate_normalization.input_phases]
            )
            evaluator = self._rate_simulation
            result_phases = self._rate_normalization.result_phases
            constant_keys = self._rate_normalization.constant_keys
        else:
            self._evaluation_order, self._delay_updates, self._result_aliases = (
                self._build_evaluation_order()
            )
            evaluator = self
            result_phases = {step.key: (step.key,) for step in self._evaluation_order}
            result_phases.update({key: (key,) for key in self._integer_aliases})
            result_phases.update(
                {key: (source,) for key, source in self._result_aliases.items()}
            )
            constant_keys = {
                step.key
                for step in self._evaluation_order
                if isinstance(step.operation, Constant)
            }

        constants = {
            step.key: step.operation
            for step in evaluator._evaluation_order
            if isinstance(step.operation, Constant)
        }
        self._integer_keys = {
            step.key for step in evaluator._evaluation_order if step.integer
        } | evaluator._integer_aliases.keys()
        canonical = {
            key: tuple(evaluator._result_aliases.get(phase, phase) for phase in phases)
            for key, phases in result_phases.items()
        }
        literal_phases = {canonical[key] for key in constant_keys}
        traces = {
            phases: _Trace(phases, constants)
            for phases in dict.fromkeys(canonical.values())
        }
        self._traces = {key: traces[phases] for key, phases in canonical.items()}
        self._trace_plan = [
            (trace, phases in literal_phases) for phases, trace in traces.items()
        ]
        self._writes = [
            (trace, key, trace.rate, offset)
            for trace in traces.values()
            for offset, key in trace.dynamic_phases
        ]
        self._output_keys = [
            canonical[op.graph_id][-1] for op in self._sfg.output_operations
        ]

    def _build_evaluation_order(
        self,
    ) -> tuple[
        list[_EvaluationStep], dict[ResultKey, ResultKey], dict[ResultKey, ResultKey]
    ]:
        """Order individual outputs, resolving nested interfaces by result key."""
        graph = self._sfg
        resolved = graph.validate_signal_types()
        self._boolean_inputs = (
            [
                i
                for i, op in enumerate(graph.input_operations)
                if resolved[op.output(0)] is SignalType.BOOLEAN
            ]
            if self._data_type is not None or SignalType.INTEGER in resolved.values()
            else []
        )
        integer_keys = set()
        aliases: dict[ResultKey, ResultKey] = {}
        graphs = [(graph, "")]
        operations = []

        def source_key(port: InputPort, prefix: str) -> ResultKey:
            source = port.connected_source
            if source is None:
                raise ValueError("Missing source in signal.")
            return source.operation.key(
                source.index, prefix + source.operation.graph_id
            )

        while graphs:
            current_graph, prefix = graphs.pop()
            for op in current_graph.operations:
                key_base = prefix + op.graph_id
                for port in op.outputs:
                    if resolved[port] is SignalType.INTEGER:
                        integer_keys.add(op.key(port.index, key_base))
                if (
                    isinstance(op, (Output, Probe))
                    and resolved[op.input(0)] is SignalType.INTEGER
                ):
                    integer_keys.add(key_base)
                if isinstance(op, Probe):
                    aliases[op.key(0, key_base)] = source_key(op.input(0), prefix)
                if isinstance(op, SFG):
                    inner_prefix = key_base + "."
                    graphs.append((op, inner_prefix))
                    for port, input_op in zip(
                        op.inputs, op.input_operations, strict=True
                    ):
                        aliases[input_op.key(0, inner_prefix + input_op.graph_id)] = (
                            source_key(port, prefix)
                        )
                    for index, output in enumerate(op.output_operations):
                        aliases[op.key(index, key_base)] = source_key(
                            output.input(0), inner_prefix
                        )
                elif op.output_count and key_base not in aliases:
                    # Nested input operations are aliases, not evaluation steps.
                    operations.append((op, prefix, key_base))

        for output in graph.output_operations:
            aliases[output.graph_id] = source_key(output.input(0), "")

        # Bypass interface chains in the plan instead of copying and rewiring
        # the graph. Keep the aliases themselves for hierarchical traces.
        for key, source in aliases.items():
            if source not in aliases:
                continue
            visited = {key}
            while source in aliases:
                if source in visited:
                    raise RuntimeError("Direct feedback loop through SFG interfaces.")
                visited.add(source)
                source = aliases[source]
            for alias in visited:
                aliases[alias] = source

        def dependency_key(port: InputPort, prefix: str) -> ResultKey:
            key = source_key(port, prefix)
            return aliases.get(key, key)

        steps_by_key = {}
        delay_updates = {}
        sorter = TopologicalSorter()
        for op, prefix, key_base in operations:
            cache_outputs = not any(
                op.key(port.index, key_base) in integer_keys for port in op.outputs
            )
            if isinstance(op, Delay):
                delay_updates[op.key(0, key_base)] = dependency_key(op.input(0), prefix)
                input_keys = ()
            else:
                input_keys = tuple(dependency_key(port, prefix) for port in op.inputs)
            for port in op.outputs:
                key = op.key(port.index, key_base)
                dependencies = (
                    ()
                    if isinstance(op, Delay)
                    else tuple(
                        input_keys[index]
                        for index in op.inputs_required_for_output(port.index)
                    )
                )
                integer = key in integer_keys
                evaluate_scalar = (
                    _bind_scalar_evaluation(
                        op,
                        input_keys,
                        self._data_type,
                        integer,
                        resolved[port] is SignalType.BOOLEAN,
                    )
                    if dependencies == input_keys
                    else None
                )
                steps_by_key[key] = _EvaluationStep(
                    key,
                    op,
                    port.index,
                    input_keys,
                    key_base,
                    evaluate_scalar,
                    integer,
                    cache_outputs,
                )
                sorter.add(key, *dependencies)
        try:
            steps = [steps_by_key[key] for key in sorter.static_order()]
        except CycleError as exc:
            raise RuntimeError(
                "Direct feedback loop detected when ordering simulation outputs."
            ) from exc
        # A boolean can feed an integer interface without widening its other fanout.
        self._integer_aliases = {}
        for key in integer_keys.intersection(aliases):
            if aliases[key] not in integer_keys:
                self._integer_aliases[key] = aliases.pop(key)
        return steps, delay_updates, aliases

    def set_input(self, index: int, input_provider: InputProvider) -> None:
        """
        Replace one input without resetting the current iteration.

        Parameters
        ----------
        index : int
            The input index.
        input_provider : list, callable, or number
            Can be an array of values, a callable taking a time index and returning
            the value, or a number (constant input).
        """
        if index < 0 or index >= len(self._inputs):
            raise IndexError(
                "Input index out of range (expected"
                f" 0-{len(self._inputs) - 1}, got {index})"
            )
        self._replace_inputs([(index, input_provider)])

    def _prepare_input(
        self, index: int, input_provider: InputProvider
    ) -> _InputBinding:
        if callable(input_provider):
            return _InputBinding(input_provider, None)
        if isinstance(input_provider, Number):
            return _InputBinding(lambda _: input_provider, None)
        count = self._input_samples[index]
        length, remainder = divmod(len(input_provider), count)
        if remainder:
            raise ValueError(
                "Input arrays must contain whole simulation periods "
                f"({count} samples per iteration for input {index})."
            )
        return _InputBinding(lambda n: input_provider[n], length)

    def _replace_inputs(
        self, replacements: Iterable[tuple[int, InputProvider]]
    ) -> None:
        inputs = self._inputs.copy()
        for index, provider in replacements:
            inputs[index] = self._prepare_input(index, provider)
        lengths = {binding.periods for binding in inputs if binding.periods is not None}
        if len(lengths) > 1:
            raise ValueError(
                f"Inconsistent input length for simulation: {sorted(lengths)}"
            )
        self._inputs = inputs

    def set_inputs(self, input_providers: Sequence[InputProvider | None]) -> None:
        """
        Set the input functions used to get values for the inputs to the internal SFG.

        Parameters
        ----------
        input_providers : sequence of list, callable, or number
            The input functions to use. None leaves an input unchanged. All finite
            inputs must span the same number of periods after replacement.
        """
        if self._sfg.input_count == 1 and (
            not np.iterable(input_providers) or len(input_providers) != 1
        ):
            input_providers = [input_providers]
        if len(input_providers) != self._sfg.input_count:
            raise ValueError(
                "Wrong number of inputs supplied to simulation (expected"
                f" {self._sfg.input_count}, got {len(input_providers)})"
            )
        self._replace_inputs(
            (i, provider)
            for i, provider in enumerate(input_providers)
            if provider is not None
        )

    def step(self, save_results: bool = True) -> Sequence[Num]:
        """
        Run one iteration of the simulation and return the resulting output values.

        Parameters
        ----------
        save_results : bool, default: True
            Whether the results should be saved.

        Returns
        -------
        list[:data:`~b_asic.types.Num`]
            Output values for the simulated iteration, in SFG output order.
        """
        return self.run_for(1, save_results)

    def run_until(self, iteration: int, save_results: bool = True) -> Sequence[Num]:
        """
        Run the simulation until the iteration number.

        Will run until the number of iterations is greater than or equal to the given
        iteration and return the output values of the last iteration. The number of
        iterations actually simulated depends on the current state of the Simulation.

        Parameters
        ----------
        iteration : int
            Iteration number to stop the simulation at.
        save_results : bool, default: True
            Whether the results should be saved.

        Returns
        -------
        list[:data:`~b_asic.types.Num`]
            Output values of the last iteration, in SFG output order.
        """
        evaluator = self._rate_simulation or self
        start = self._iteration
        stop = self._saved_periods + iteration - start
        results = {}
        while self._iteration < iteration:
            results = evaluator._evaluate_iteration(self._iteration)
            if save_results:
                period = self._saved_periods
                if self._iteration == start:
                    self._reserve_traces(results, period, stop)
                for trace, source, rate, offset in self._writes:
                    value = results[source]
                    index = period * rate + offset
                    # A Python int can outgrow int64 without changing its type.
                    if type(value) is trace.direct_type and (
                        trace.direct_type is not int or value.bit_length() < 64
                    ):
                        trace.buffer[index] = value
                    else:
                        trace.write_checked(index, value, self._data_type is not None)
                self._saved_periods += 1
            self._iteration += 1
        return [results[key] for key in self._output_keys] if results else []

    def _reserve_traces(
        self, results: Mapping[ResultKey, Num], start: int, stop: int
    ) -> None:
        """Reserve each distinct history once and fill its constant phase slices."""
        for trace, literal in self._trace_plan:
            trace.direct_type = None
            sample = results[trace.first_source]
            cast_constants = (
                self._data_type is not None
                and not literal
                and trace.first_source not in self._integer_keys
            )
            if cast_constants and not trace.dynamic_phases:
                # A rate change can interleave only constants, e.g. expanding a literal.
                _, op, _ = trace.constant_phases[0]
                sample = op._cast_to_data_type(sample, self._data_type)
            trace.reserve(sample, start * trace.rate, stop * trace.rate)
            for offset, op, source in trace.constant_phases:
                value = results[source]
                if cast_constants:
                    if isinstance(sample, bool) and value == 0:
                        value = False
                    else:
                        value = op._cast_to_data_type(value, self._data_type)
                section = slice(
                    start * trace.rate + offset, stop * trace.rate, trace.rate
                )
                trace.write_checked(section, value, self._data_type is not None)

    def _evaluate_iteration(self, iteration: int) -> dict[ResultKey, Num]:
        """Evaluate a single-rate graph and advance its delay state."""
        results = {}
        # Fetch the input values for this iteration
        input_values = [binding.sample(iteration) for binding in self._inputs]
        for i in self._boolean_inputs:
            input_values[i] = bool(input_values[i])

        # Set the input operation outputs to the fetched input values
        for i, input_op in enumerate(self._sfg.input_operations):
            input_op.value = input_values[i]
            if self._public_sfg is not None:
                self._public_sfg.input_operations[i].value = input_values[i]

        for step in self._evaluation_order:
            if step.evaluate_scalar is not None:
                results[step.key] = step.evaluate_scalar(results)
                continue
            # Evaluating one output normally also populates the other outputs.
            if step.key in results:
                continue
            op = step.operation
            if isinstance(op, Delay):
                value = op.current_output(step.index, self._delays, step.prefix)
                results[step.key] = (
                    _integer_value(value)
                    if step.integer
                    else op._cast_to_data_type(value, self._data_type)
                )
            else:
                # Only required inputs are guaranteed to be ready. A zero
                # placeholder cannot affect this output, but other outputs
                # from the same evaluation must not be cached yet.
                inputs_ready = all(key in results for key in step.input_keys)
                input_vals = [results.get(key, 0) for key in step.input_keys]
                results[step.key] = op.evaluate_output(
                    step.index,
                    input_vals,
                    results if inputs_ready and step.cache_outputs else None,
                    self._delays,
                    step.prefix,
                    data_type=None if step.integer else self._data_type,
                )
                if step.integer:
                    results[step.key] = _integer_value(results[step.key])

        for key, source in self._integer_aliases.items():
            results[key] = _integer_value(results[source])
        # All delay inputs read this iteration's values before state advances.
        self._delays.update(
            {
                key: _integer_value(results[source])
                if key in self._integer_keys
                else results[source]
                for key, source in self._delay_updates.items()
            }
        )
        return results

    def run_for(self, iterations: int, save_results: bool = True) -> Sequence[Num]:
        """
        Run a given number of iterations of the simulation.

        Return the output values of the last iteration.

        Parameters
        ----------
        iterations : int
            Number of iterations to simulate.
        save_results : bool, default: True
            Whether the results should be saved.

        Returns
        -------
        list[:data:`~b_asic.types.Num`]
            Output values of the last iteration, in SFG output order.
        """
        return self.run_until(self._iteration + iterations, save_results)

    def run(self, save_results: bool = True) -> Sequence[Num]:
        """
        Run the simulation until the end of its input arrays.

        Return the output values of the last iteration.

        Parameters
        ----------
        save_results : bool, default: True
            Whether the results should be saved.

        Returns
        -------
        list[:data:`~b_asic.types.Num`]
            Output values of the last iteration, in SFG output order.
        """
        for binding in self._inputs:
            if binding.periods is not None:
                return self.run_until(binding.periods, save_results)
        raise IndexError("Tried to run unlimited simulation")

    @property
    def iteration(self) -> int:
        """Get the current iteration number of the simulation."""
        return self._iteration

    @property
    def input_samples_per_iteration(self) -> tuple[int, ...]:
        """Get the number of samples consumed per original input in one period."""
        return self._input_samples

    @property
    def output_samples_per_iteration(self) -> tuple[int, ...]:
        """Get the number of samples produced per original output in one period."""
        return self._output_samples

    def latest_result(self, key: str) -> Num:
        """Return the last saved sample for key, or raise KeyError if none exists."""
        trace = self._traces[ResultKey(key)]
        if not self._saved_periods or trace.buffer is None:
            raise KeyError(key)
        return trace.buffer[self._saved_periods * trace.rate - 1]

    @property
    def results(self) -> ResultArrayMap:
        """
        Return a snapshot of the saved traces, indexed by operation result key.

        Each array contains consecutive saved samples at that signal's own rate.
        Finite arithmetic uses the configured word length, except that a
        Constant and aliases of its trace retain the literal's format.
        Ordinary numeric and boolean traces are NumPy arrays. Aliases share
        internal storage but have independent arrays in this snapshot.
        Logical integer signals use exact integer arithmetic independently of the
        algorithm data type. Traces that exceed machine integer range can use
        NumPy object arrays containing Python integers.
        """
        snapshot = {}
        for key, trace in self._traces.items():
            if trace.buffer is not None and self._saved_periods:
                size = self._saved_periods * trace.rate
                # NumPy slices are views; APyTypes slices are independent.
                values = trace.buffer[:size]
                snapshot[key] = (
                    values.copy() if isinstance(values, np.ndarray) else values
                )
        return snapshot

    def clear_results(self) -> None:
        """Clear all results that were saved until now."""
        for trace, _ in self._trace_plan:
            trace.buffer = None
            trace.direct_type = None
        self._saved_periods = 0

    def clear_state(self) -> None:
        """
        Clear all current state of the simulation, except for the results and iteration.
        """
        self._delays.clear()
        if self._rate_simulation is not None:
            self._rate_simulation.clear_state()

    @property
    def sfg(self) -> SFG:
        """The signal flow graph being simulated."""
        if self._rate_normalization is not None:
            # Multirate evaluation already runs on a separate normalized graph.
            return self._sfg
        # Keep edits to the exposed graph separate from the bound operations,
        # but only pay for this copy when a caller asks for it.
        if self._public_sfg is None:
            self._public_sfg = self._sfg()
            for source, target in zip(
                self._sfg.input_operations,
                self._public_sfg.input_operations,
                strict=True,
            ):
                target.value = source.value
        return self._public_sfg

    def show(self) -> None:
        """Show the simulation results."""
        # import here to avoid cyclic imports
        from b_asic.gui_utils.plot_window import (  # noqa: PLC0415
            start_simulation_dialog,
        )

        start_simulation_dialog(self.results, sfg=self.sfg)
