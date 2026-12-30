"""Qt selection must not depend on which B-ASIC GUI opens first."""

import ctypes
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from b_asic import _qt


@pytest.mark.parametrize(
    ("installed", "expected"),
    [
        ({"PyQt5", "PyQt6", "PyQt6Ads"}, "pyqt6"),
        ({"PyQt5", "PySide6"}, "pyside6"),
        ({"PyQt6", "PySide6", "PySide6QtAds"}, "pyside6"),
        ({"PyQt6", "PyQt6Ads", "PySide6", "PySide6QtAds"}, "pyqt6"),
    ],
)
def test_select_qt6_before_qtpy(monkeypatch, installed, expected):
    monkeypatch.setattr(_qt, "os", SimpleNamespace(environ={}))
    monkeypatch.setattr(_qt, "sys", SimpleNamespace(modules={}))
    monkeypatch.setattr(
        _qt, "find_spec", lambda name: name if name in installed else None
    )

    def import_qtpy(name):
        assert name == "qtpy"
        assert _qt.os.environ["QT_API"] == expected
        return SimpleNamespace(QT6=True)

    monkeypatch.setattr(_qt, "import_module", import_qtpy)
    _qt.ensure_qt6()


def test_respect_explicit_binding(monkeypatch):
    monkeypatch.setenv("QT_API", "pyside6")
    monkeypatch.setattr(_qt, "sys", SimpleNamespace(modules={}))
    monkeypatch.setattr(_qt, "find_spec", lambda name: name)
    monkeypatch.setattr(_qt, "import_module", lambda name: SimpleNamespace(QT6=True))
    _qt.ensure_qt6()
    assert _qt.os.environ["QT_API"] == "pyside6"


def test_already_loaded_qt5_requires_restart(monkeypatch):
    qtpy = SimpleNamespace(QT6=False, API_NAME="PyQt5")
    monkeypatch.setattr(_qt, "sys", SimpleNamespace(modules={"qtpy": qtpy}))
    monkeypatch.setattr(_qt, "import_module", lambda name: qtpy)
    with pytest.raises(ImportError, match=r"PyQt5.*Restart Python"):
        _qt.ensure_qt6()


def test_retry_with_windows_icu_after_qt_import_failure(monkeypatch):
    conda = SimpleNamespace(
        platform="win32", prefix="conda", modules={"PyQt6": object()}
    )
    monkeypatch.setattr(_qt, "sys", conda)
    monkeypatch.setattr(_qt.Path, "is_file", lambda path: path.name == "icuuc.dll")
    load_dll = Mock()
    monkeypatch.setattr(ctypes, "WinDLL", load_dll, raising=False)
    import_qtpy = Mock(side_effect=[ImportError(), SimpleNamespace(QT6=True)])
    monkeypatch.setattr(_qt, "import_module", import_qtpy)

    _qt.ensure_qt6()

    load_dll.assert_called_once_with("icuuc.dll", winmode=0x800)
    assert import_qtpy.call_count == 2
