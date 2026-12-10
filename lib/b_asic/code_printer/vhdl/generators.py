"""Extension interface for generated VHDL processing-element arithmetic."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from b_asic.architecture import ProcessingElement
    from b_asic.data_type import _VhdlDataType


@dataclass(frozen=True)
class GeneratedCore:
    """
    Arithmetic replacing the built-in body (not the PE entity or schedule).

    Read physical operands ``op_0``, ... and declare and drive the final,
    port-typed ``res_overflow_0``, ... signals. Internal pipeline stages
    must honor ``en`` on the rising edge of ``clk``. Each stage reported in
    ``input_stages`` replaces one wrapper input register; output registers
    and scheduled control cycles are unchanged.
    """

    declarations: str
    statements: str
    input_stages: int = 0


type OperationGenerator = Callable[
    ["ProcessingElement", "_VhdlDataType", int], GeneratedCore
]
