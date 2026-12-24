# ruff: noqa: D400, D415
"""
==================================
A custom three-mode audio selector
==================================

A stereo selector can forward the left channel, forward the right channel, or
mute both. Each operation in the graph has a fixed mode, but all three can
share one processing element (PE): the schedule selects its mode each cycle.
"""

from enum import IntEnum

from b_asic import SFG, Input, Output
from b_asic.architecture import ProcessingElement
from b_asic.code_printer import VhdlPrinter
from b_asic.data_type import DataType
from b_asic.graph_component import TypeName
from b_asic.operation import AbstractOperation
from b_asic.process import OperatorProcess
from b_asic.resources import ProcessCollection

# %%
# Define the operation
# --------------------
# Store the mode as a numeric operation parameter. This preserves it when
# the graph is copied and gives the PE a control signal named ``channel``.


class Channel(IntEnum):
    """Control codes shared by the Python model and the VHDL core."""

    MUTE = 0
    LEFT = 1
    RIGHT = 2


class AudioSelector(AbstractOperation):
    """Route one of two input samples to the output, or emit silence."""

    def __init__(self, channel=Channel.MUTE, left=None, right=None):
        super().__init__(
            input_count=2,
            output_count=1,
            input_sources=[left, right],
            latency=1,
            execution_time=1,
        )
        self.set_param("channel", Channel(channel))

    @classmethod
    def type_name(cls):
        return TypeName("audiosel")

    def evaluate(self, left, right, data_type=None):
        """Return the selected sample in the requested numeric format."""
        channel = self.param("channel")
        if channel == Channel.LEFT:
            sample = left
        elif channel == Channel.RIGHT:
            sample = right
        else:
            sample = 0
        return self._cast_to_data_type(sample, data_type)

    @staticmethod
    def _vhdl(pe, dt, **kwargs):
        """Return output cast widths and the VHDL declarations and statements."""
        # Selection does not widen or round the operands. Drive the formatted
        # result directly and return an empty list of casts for the printer.
        declarations = f"    signal res_overflow_0 : {dt.type_str};\n"
        statements = (
            f"    res_overflow_0 <= op_0 when channel = {Channel.LEFT.value} else\n"
            f"                      op_1 when channel = {Channel.RIGHT.value} else\n"
            f"                      {dt.init_val};\n"
        )
        return [], (declarations, statements)


# %%
# Check all three modes with distinct, exactly representable inputs.

left, right = Input(), Input()
modes = (Channel.LEFT, Channel.RIGHT, Channel.MUTE)
selectors = [AudioSelector(mode, left, right) for mode in modes]
sfg = SFG([left, right], [Output(selector) for selector in selectors])
assert sfg.evaluate(0.5, -0.25) == [0.5, -0.25, 0]
sfg  # noqa: B018 - Sphinx-Gallery displays the graph.

# %%
# Generate one shared VHDL processing element
# -------------------------------------------
# Schedule left, right, and mute in successive cycles of a repeating period.
# The printer calls ``_vhdl(pe, dt, **kwargs)`` for the combinational datapath.
# It generates the ``channel`` control from the scheduled parameters and adds
# the one output register required by ``latency=1``. The hook can ignore
# printer options it does not use.

processes = [OperatorProcess(cycle, op) for cycle, op in enumerate(selectors)]
pe = ProcessingElement(
    ProcessCollection(processes, schedule_time=len(modes), cyclic=True),
    entity_name="audio_selector",
)
printer = VhdlPrinter(dt=DataType((1, 7)))  # Signed samples with seven fractional bits.
vhdl = printer.print_ProcessingElement(pe)
print(vhdl)
