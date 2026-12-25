"""Recent-file settings and menu actions shared by the GUI windows."""

import logging
from collections import deque
from pathlib import Path

from qtpy.QtCore import QFileInfo, QSettings
from qtpy.QtWidgets import QAction


def _read_recent_files(settings: QSettings, key: str, limit: int) -> deque[str]:
    try:
        stored = settings.value(key, [])
    except (RuntimeError, TypeError):
        # PySide and PyQt raise different errors for unreadable Python objects.
        stored = None

    # QSettings can return a single path as a scalar. Older versions saved deques.
    if isinstance(stored, str):
        stored = [stored]
    if not isinstance(stored, (list, tuple, deque)) or not all(
        isinstance(path, str) and path.strip() for path in stored
    ):
        logging.getLogger(__name__).warning("Discarding unreadable history: %s", key)
        settings.remove(key)
        stored = []
    return deque(stored, maxlen=limit)


def update_recent_file_list(
    settings: QSettings,
    key: str,
    actions: list[QAction],
    filename: str | Path | None = None,
) -> None:
    """Optionally record a file and refresh the menu from the bounded history."""
    paths = _read_recent_files(settings, key, len(actions))
    if filename is not None:
        path = str(filename)
        if path.strip() and path not in paths:
            paths.append(path)
        # Store only Qt-compatible values, even when migrating a legacy history.
        settings.setValue(key, list(paths))

    for i, action in enumerate(actions):
        action.setVisible(i < len(paths))
        if i < len(paths):
            action.setText(paths[i])
            action.setData(QFileInfo(paths[i]))
