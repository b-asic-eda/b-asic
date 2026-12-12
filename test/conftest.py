import shutil
from pathlib import Path

import pytest

from test.fixtures.architecture import *
from test.fixtures.integration import *
from test.fixtures.operation_tree import *
from test.fixtures.port import *
from test.fixtures.resources import *
from test.fixtures.schedule import *
from test.fixtures.sfg import *
from test.fixtures.signal import signal, signals  # noqa: F401


def pytest_addoption(parser):
    parser.getgroup("codegen").addoption(
        "--update-golden",
        action="store_true",
        default=False,
        help="Replace the selected code-generation golden files with current output.",
    )


@pytest.fixture
def qtbot(qtbot, qapp):
    from qtpy.QtCore import QEvent

    yield qtbot
    # pytest-qt closes registered widgets with deleteLater(). Without a running
    # event loop, processEvents() alone does not deliver their DeferredDelete events.
    qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete)


@pytest.fixture
def datadir(tmpdir, request):
    filepath = Path(request.module.__file__)

    test_dir = filepath.parent / filepath.stem

    if test_dir.is_dir():
        shutil.copytree(test_dir, Path(tmpdir), dirs_exist_ok=True)

    return tmpdir
