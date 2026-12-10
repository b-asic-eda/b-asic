"""Analyze every checked-in VHDL golden model with each available analyzer."""

import shutil
import subprocess
from pathlib import Path

import pytest

MODEL_ROOT = Path(__file__).parent / "models"
VHDL_SUFFIXES = {".vhd", ".vhdl"}
# Each directory is a separate design: many cases intentionally reuse entity
# names and provide incompatible versions of the work.types package.
GOLDEN_MODELS = sorted(
    {
        source.parent
        for source in MODEL_ROOT.rglob("*")
        if source.is_file() and source.suffix.lower() in VHDL_SUFFIXES
    }
)


def ordered_sources(model_dir):
    """Honor example manifests and load standalone complex types before the PE."""
    sources = {
        source.name: source
        for source in model_dir.iterdir()
        if source.is_file() and source.suffix.lower() in VHDL_SUFFIXES
    }
    assert sources, f"No VHDL sources in {model_dir}"
    manifest = model_dir / "compile_order.txt"
    if manifest.is_file():
        names = manifest.read_text(encoding="utf-8").splitlines()
        assert len(names) == len(set(names)), f"Repeated source in {manifest}"
        assert set(names) == sources.keys(), (
            f"{manifest} must list every VHDL source exactly once.\n"
            f"Unlisted sources: {sorted(sources.keys() - set(names))}\n"
            f"Unknown sources: {sorted(set(names) - sources.keys())}"
        )
        return [sources[name] for name in names]
    return sorted(
        sources.values(),
        key=lambda source: (source.stem.lower() != "types", source.name),
    )


@pytest.mark.vhdl
@pytest.mark.parametrize("analyzer", ["nvc", "ghdl", "yavs"])
@pytest.mark.parametrize(
    "model_dir",
    GOLDEN_MODELS,
    ids=lambda directory: directory.relative_to(MODEL_ROOT).as_posix(),
)
def test_golden_models_analyze(tmp_path, model_dir, analyzer):
    executable = shutil.which(analyzer)
    if executable is None:
        pytest.skip(f"{analyzer} is not available on PATH")

    # VHDL-2008 covers both the numeric_std models and IEEE fixed/float packages.
    # Analysis, unlike elaboration, does not require the external vendor IP
    # implementations referenced by floating-point component declarations.
    if analyzer == "nvc":
        options = ["--std=2008", "-a"]
    elif analyzer == "yavs":
        options = ["analyze", "--std=2008", "--work=work:work"]
    else:
        options = ["-a", "--std=08"]
    command = [
        executable,
        *options,
        *(str(source.resolve()) for source in ordered_sources(model_dir)),
    ]
    result = subprocess.run(
        command,
        # All compiler products stay out of the golden directory. A fresh work
        # library per case/analyzer prevents stale units hiding missing sources.
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, (
        f"{analyzer} rejected golden model {model_dir}\n"
        f"Command: {command}\n"
        f"stdout:\n{result.stdout}\n"
        f"stderr:\n{result.stderr}"
    )
