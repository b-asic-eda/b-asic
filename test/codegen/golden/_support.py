"""Text-file comparison shared by the code-generation golden tests."""

from difflib import unified_diff
from pathlib import Path


def check_golden_files(actual_dir: Path, expected_dir: Path, *, update=False):
    """Compare complete file sets, updating only this case when explicitly asked."""
    actual = {
        path.relative_to(actual_dir): path.read_text(encoding="utf-8")
        for path in actual_dir.rglob("*")
        if path.is_file()
    }
    if not actual:
        raise AssertionError(f"No generated files found in {actual_dir}")

    expected = {
        path.relative_to(expected_dir): path.read_text(encoding="utf-8")
        for path in expected_dir.rglob("*")
        if path.is_file()
    }
    if update:
        for name in expected.keys() - actual.keys():
            (expected_dir / name).unlink()
        for name, text in actual.items():
            target = expected_dir / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8", newline="\n")
        return

    differences = []
    for name in sorted(actual.keys() - expected.keys()):
        differences.append(f"Added generated file (no golden model): {name.as_posix()}")
    for name in sorted(expected.keys() - actual.keys()):
        differences.append(
            f"Removed generated file (still in golden model): {name.as_posix()}"
        )
    for name in sorted(actual.keys() & expected.keys()):
        if actual[name] != expected[name]:
            differences.append(
                "".join(
                    unified_diff(
                        expected[name].splitlines(keepends=True),
                        actual[name].splitlines(keepends=True),
                        fromfile=f"golden/{name.as_posix()}",
                        tofile=f"actual/{name.as_posix()}",
                    )
                )
            )
    if differences:
        raise AssertionError(
            "Generated code differs from the golden model.\n"
            f"Golden files: {expected_dir}\n"
            f"Actual files: {actual_dir}\n"
            "Review the differences, then rerun the selected test with "
            "--update-golden to approve them.\n\n" + "\n".join(differences)
        )
