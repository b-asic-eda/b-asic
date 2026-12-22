"""Deterministic processing-element setup shared by the operator golden tests."""

from b_asic.architecture import ProcessingElement
from b_asic.core_operations import Constant
from b_asic.process import OperatorProcess
from b_asic.resources import ProcessCollection
from b_asic.signal_type import SignalType


def make_pe(
    operations,
    latency=2,
    *,
    execution_time=1,
    latency_offsets=None,
    start_times=None,
    schedule_time=8,
):
    """Build a solver-free PE, retaining explicitly requested port offsets."""
    if start_times is None:
        start_times = range(0, 4 * len(operations), 4)
    processes = []
    for index, (operation, start_time) in enumerate(
        zip(operations, start_times, strict=True)
    ):
        if not isinstance(operation, Constant):
            operation.set_latency(latency)
        # set_latency resets every port offset, so apply overrides afterwards.
        if latency_offsets is not None:
            operation.set_latency_offsets(latency_offsets)
        operation.execution_time = execution_time
        operation.graph_id = f"{operation.type_name()}{index}"
        processes.append(OperatorProcess(start_time, operation))
    return ProcessingElement(
        ProcessCollection(processes, schedule_time=schedule_time, cyclic=True),
        entity_name="operator",
    )


def check_pe(tmp_path, assert_golden, case, printer, pe, **options):
    """Compare a complete standalone PE and its optional complex-type package."""
    # Match design-level dispatch, including boolean results of comparisons
    # and output interfaces whose format is determined by their input.
    inputs, outputs = pe.processes[0].operation.port_types
    render = {
        SignalType.ALGORITHM: printer.print_ProcessingElement,
        SignalType.INTEGER: printer.print_ProcessingElement_integer,
        SignalType.BOOLEAN: printer.print_ProcessingElement_boolean,
    }[(outputs or inputs)[0]]
    code = render(pe, **options)
    assert code is not None
    (tmp_path / "operator.vhdl").write_text(code, encoding="utf-8", newline="\n")
    if printer.is_complex:
        (tmp_path / "types.vhdl").write_text(
            printer.print_types(), encoding="utf-8", newline="\n"
        )
    assert_golden(case, tmp_path)
