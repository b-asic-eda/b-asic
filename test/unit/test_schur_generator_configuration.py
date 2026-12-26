"""GUI configuration of Schur partitions and public generator helpers."""

import pytest

pytest.importorskip("qtpy.QtWidgets", exc_type=ImportError)

from b_asic import sfg_generators
from b_asic.sfg import SFG
from b_asic.sfg_gui.generator_window import GeneratorWindow, _parse_value
from b_asic.sfg_gui.sfg_generator import SFGGenerator, builtin_generators


def test_builtin_generators_exclude_leaf_helper():
    assert "Leaf" in sfg_generators.__all__
    functions = {config.generator for config in builtin_generators()}
    assert sfg_generators.Leaf not in functions
    assert sfg_generators.schur_matrix_inverse in functions


@pytest.mark.parametrize(
    "partition", ["balanced", "top", "bot", "[2, 2]", "(1, (1, 2))"]
)
def test_schur_generator_partition_configuration(qtbot, partition):
    window = GeneratorWindow(
        generators=[SFGGenerator(sfg_generators.schur_matrix_inverse)]
    )
    qtbot.addWidget(window)
    window._fields["N"].setText("4")
    window._fields["partition"].setText(partition)
    with qtbot.waitSignal(window.generated) as signal:
        window._generate()
    assert isinstance(signal.args[0], SFG)


@pytest.mark.parametrize(
    "text", ["None", "{'mode': 'mult'}", "{'mode': 'hybrid', 'hybrid_split': 1}"]
)
def test_schur_generator_leaf_options(text):
    config = SFGGenerator(sfg_generators.schur_matrix_inverse)
    annotation = config.parameters["leaf_options"].annotation
    options = _parse_value(text, annotation)
    assert isinstance(
        config.generate(N=4, leaf_method="ldlt", leaf_options=options), SFG
    )


@pytest.mark.parametrize("text", ["unknown", "[2, 'bad']", "(1, (1, 'bad'))"])
def test_schur_generator_invalid_partition_types(text):
    config = SFGGenerator(sfg_generators.schur_matrix_inverse)
    annotation = config.parameters["partition"].annotation
    with pytest.raises(ValueError, match=r"Enter a number|Expected"):
        _parse_value(text, annotation)


def test_schur_generator_invalid_leaf_option_types():
    config = SFGGenerator(sfg_generators.schur_matrix_inverse)
    annotation = config.parameters["leaf_options"].annotation
    with pytest.raises(ValueError, match="Expected"):
        _parse_value("{'hybrid_split': 1.5}", annotation)


def test_schur_generator_invalid_leaf_mode_type():
    config = SFGGenerator(sfg_generators.schur_matrix_inverse)
    annotation = config.parameters["leaf_options"].annotation
    # Integers are valid for hybrid_split, so only the generator can reject this mode.
    options = _parse_value("{'mode': 1}", annotation)
    with pytest.raises(TypeError, match="ldlt leaf mode must be a string"):
        config.generate(N=4, leaf_method="ldlt", leaf_options=options)
