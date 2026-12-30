"""Select a single Qt 6 binding when a B-ASIC GUI is first imported."""

import os
import sys
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path


def _preferred_api() -> str:
    # Prefer a complete binding/docking pair so opening the SFG editor first
    # doesn't lock the scheduler into a binding without its docking library.
    fallback = None
    for binding, docking in (("PyQt6", "PyQt6Ads"), ("PySide6", "PySide6QtAds")):
        if find_spec(binding) is None:
            continue
        if find_spec(docking) is not None:
            return binding.lower()
        fallback = fallback or binding.lower()
    if fallback is None:
        raise ImportError("B-ASIC GUIs require the pyqt6 or pyside6 extra.")
    return fallback


def ensure_qt6() -> None:
    """Initialize QtPy before any GUI, QtAwesome or Matplotlib Qt imports."""
    # QtPy defaults to PyQt5. Respect explicit choices and bindings already
    # loaded by the host application rather than mixing bindings in one process.
    if "QT_API" not in os.environ and not any(
        name in sys.modules for name in ("qtpy", "PyQt5", "PySide2", "PyQt6", "PySide6")
    ):
        os.environ["QT_API"] = _preferred_api()

    try:
        qtpy = import_module("qtpy")
    except ImportError:
        if not (
            sys.platform == "win32"
            and "PyQt6" in sys.modules
            and (Path(sys.prefix) / "Library/bin/icuuc.dll").is_file()
        ):
            raise

        # Qt's Windows wheels expect unversioned ICU symbols. Conda's icuuc.dll
        # can shadow the Windows DLL and export only versioned names instead.
        import ctypes  # noqa: PLC0415

        load_library_search_system32 = 0x00000800
        ctypes.WinDLL("icuuc.dll", winmode=load_library_search_system32)
        qtpy = import_module("qtpy")

    if not qtpy.QT6:
        raise ImportError(
            f"B-ASIC GUIs require Qt 6, but QtPy selected {qtpy.API_NAME}. "
            "Restart Python with QT_API=pyqt6 or QT_API=pyside6 before importing Qt."
        )
