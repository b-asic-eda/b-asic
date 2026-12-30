"""
B-ASIC GUI Module.

Graphical user interface for B-ASIC.
"""

from b_asic._qt import ensure_qt6

ensure_qt6()

from b_asic.sfg_gui.main_window import start_editor  # noqa: E402
from b_asic.sfg_gui.sfg_generator import SFGGenerator  # noqa: E402

__all__ = ["SFGGenerator", "start_editor"]
