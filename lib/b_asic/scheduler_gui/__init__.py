"""
B-ASIC Scheduler-gui Module.

Graphical user interface for B-ASIC scheduler.
"""

from b_asic._qt import ensure_qt6

ensure_qt6()

from b_asic.scheduler_gui.main_window import start_scheduler  # noqa: E402

__all__ = ["start_scheduler"]
