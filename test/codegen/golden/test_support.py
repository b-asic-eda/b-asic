"""Exercise the approval workflow without touching the repository's models."""

import pytest

from test.codegen.golden._support import check_golden_files


def write_files(directory, files):
    for name, text in files.items():
        target = directory / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8", newline="\n")


@pytest.mark.parametrize(
    ("expected", "actual", "message"),
    [
        ({}, {"unit.vhdl": "code\n"}, "Added generated file"),
        (
            {"unit.vhdl": "code\n", "stale.vhdl": "old\n"},
            {"unit.vhdl": "code\n"},
            "Removed generated file",
        ),
        (
            {"unit.vhdl": "old\n"},
            {"unit.vhdl": "new\n"},
            "--- golden/unit.vhdl\n+++ actual/unit.vhdl\n@@ -1 +1 @@\n-old\n+new",
        ),
        ({"unit.vhdl": "code\n"}, {"unit.vhdl": "code"}, "golden/unit.vhdl"),
        ({"unit.vhdl": "code\n"}, {"unit.vhdl": "code \n"}, "golden/unit.vhdl"),
    ],
    ids=[
        "missing-model",
        "removed-file",
        "changed-code",
        "final-newline",
        "whitespace",
    ],
)
def test_comparison_is_read_only(tmp_path, expected, actual, message):
    model = tmp_path / "model"
    output = tmp_path / "output"
    write_files(model, expected)
    write_files(output, actual)
    with pytest.raises(AssertionError) as error:
        check_golden_files(output, model)
    assert message in str(error.value)
    assert "--update-golden" in str(error.value)
    assert {
        path.relative_to(model).as_posix(): path.read_text(encoding="utf-8")
        for path in model.rglob("*")
        if path.is_file()
    } == expected
    assert model.exists() == bool(expected)


def test_update_replaces_only_selected_case(tmp_path):
    model = tmp_path / "models" / "selected"
    output = tmp_path / "output"
    actual = {"unit.vhdl": "new\n", "nested/types.vhdl": "package\n"}
    write_files(output, actual)
    write_files(model, {"unit.vhdl": "old\n", "stale.vhdl": "removed\n"})
    other_model = tmp_path / "models" / "unselected"
    write_files(other_model, {"other.vhdl": "unchanged\n"})

    check_golden_files(output, model, update=True)
    check_golden_files(output, model)
    assert not (model / "stale.vhdl").exists()
    assert (other_model / "other.vhdl").read_text(encoding="utf-8") == "unchanged\n"


def test_update_creates_model(tmp_path):
    output = tmp_path / "output"
    model = tmp_path / "model"
    write_files(output, {"unit.vhdl": "code\n"})
    check_golden_files(output, model, update=True)
    check_golden_files(output, model)


@pytest.mark.parametrize("update", [False, True])
def test_empty_output_cannot_approve_deletions(tmp_path, update):
    model = tmp_path / "model"
    write_files(model, {"unit.vhdl": "code\n"})
    with pytest.raises(AssertionError, match="No generated files"):
        check_golden_files(tmp_path / "empty", model, update=update)
    assert (model / "unit.vhdl").read_text(encoding="utf-8") == "code\n"


def test_line_endings_are_portable(tmp_path):
    model = tmp_path / "model"
    output = tmp_path / "output"
    write_files(model, {"unit.vhdl": "first\nsecond\n"})
    output.mkdir()
    (output / "unit.vhdl").write_bytes(b"first\r\nsecond\r\n")
    check_golden_files(output, model)
