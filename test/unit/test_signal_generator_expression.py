"""Restricted construction of composed signal generator expressions."""

import inspect

import pytest

from b_asic import signal_generator
from b_asic.signal_generator import Constant, SignalGenerator
from b_asic.signal_generator_expression import (
    GENERATOR_CLASSES,
    parse_signal_expression,
)


def test_all_public_generators_available():
    expected = {
        name
        for name, cls in inspect.getmembers(signal_generator, inspect.isclass)
        if issubclass(cls, SignalGenerator)
        and cls is not SignalGenerator
        and not name.startswith("_")
    }
    assert set(GENERATOR_CLASSES) == expected


@pytest.mark.parametrize(
    "expression",
    [
        "Impulse(delay=2)",
        "Step(3)",
        "Constant(1 + 2j)",
        "ZeroPad([1, -2, 3j])",
        "Periodic((1, -2, 3j))",
        "Sinusoid(0.25, phase=0.5)",
        "ComplexExponential(-0.25)",
        "Chirp(0, 1, duration=10)",
        "Gaussian(seed=42, loc=2, scale=0.1)",
        "Uniform(seed=42, low=-2, high=2)",
        "Delay(Sinusoid(0.1), delay=2)",
        "Upsample([1, 2j], factor=3, phase=1)",
        "Downsample(Periodic([1, 2, 3]), 2)",
        "0.5 * (Sinusoid(0.25) + ComplexExponential(0.5)) / 2 - Step(2)",
        "1 / (2 + Sinusoid(0.25))",
        "2 - Sinusoid(0.25)",
    ],
)
def test_expression_matches_direct_construction(expression):
    # eval is used only as a reference for these fixed, trusted test expressions.
    reference = eval(expression, {"__builtins__": {}, **GENERATOR_CLASSES})
    actual = parse_signal_expression(expression)
    for time in [-2, 0, 1, 2, 10]:
        assert actual(time) == pytest.approx(reference(time))


def test_fromfile_expression(tmp_path):
    path = tmp_path / "input.txt"
    path.write_text("1\n2\n3\n", encoding="utf-8")
    generator = parse_signal_expression(f"2 * FromFile({str(path)!r})")
    assert [generator(time) for time in range(4)] == [2, 4, 6, 0]


def test_constants_and_unary_signs():
    generator = parse_signal_expression(" 1 + 2j ")
    assert isinstance(generator, Constant)
    assert generator(100) == 1 + 2j
    generator = parse_signal_expression("-Sinusoid(0.5) + +Step(1)")
    assert generator(1) == pytest.approx(0)
    assert generator(3) == pytest.approx(2)


@pytest.mark.parametrize(
    "expression",
    [
        "",
        "Sinusoid(",
        "__import__('os')",
        "Constant.__init__(1)",
        "Sinusoid(0.1)(2)",
        "Sinusoid(0.1)._frequency",
        "[x for x in [1]]",
        "[1][0]",
        "lambda: Impulse()",
        "Impulse; Step",
        "Sinusoid(frequency=0.1, frequency=0.2)",
        "Sinusoid(**{})",
        "ZeroPad(*[[1, 2]])",
        "unknown",
        "True",
        "[1, 2]",
        "'text'",
        "'text' * 100000000",
        "[1] * 100000000",
        "2 ** 100000000",
        "1 / 0",
        "Chirp(0, 1, 0)",
        "Periodic([])",
        "Sinusoid()",
        "Impulse(unknown=1)",
        "-None",
    ],
)
def test_invalid_expressions(expression):
    with pytest.raises(ValueError, match=r".+"):
        parse_signal_expression(expression)


def test_expression_limits():
    with pytest.raises(ValueError, match="too long"):
        parse_signal_expression("1" * 65537)
    with pytest.raises(ValueError, match="too complex"):
        parse_signal_expression("ZeroPad([" + "0," * 5000 + "])")


def test_parsing_does_not_sample_noise():
    first = parse_signal_expression("Gaussian(seed=1234)")
    second = parse_signal_expression("Gaussian(seed=1234)")
    assert first(0) == second(0) == pytest.approx(-1.6038368053963015)
