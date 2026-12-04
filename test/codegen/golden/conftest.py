"""Fixtures scoped to simulator-independent code-generation golden tests."""

from datetime import datetime
from pathlib import Path

import pytest

from b_asic.code_printer.vhdl import common
from test.codegen.golden._support import check_golden_files


@pytest.fixture(autouse=True)
def stable_codegen_metadata(monkeypatch):
    """Keep the real preamble, fixing only its time and package-version inputs."""

    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2000, 1, 1, tzinfo=tz)

    monkeypatch.setattr(common, "datetime", FixedDateTime)
    monkeypatch.setattr(common, "version", "golden-test")


@pytest.fixture
def assert_golden(request):
    """Check every text file in a case's output directory against its model."""

    def check(case, actual_dir):
        expected_dir = Path(__file__).parent / "models" / case
        try:
            check_golden_files(
                actual_dir,
                expected_dir,
                update=request.config.getoption("--update-golden"),
            )
        except AssertionError as error:
            raise pytest.fail.Exception(str(error), pytrace=False) from None

    return check
