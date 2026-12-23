"""Pack schedule columns using direct or inverted connections to a ROM."""

import logging
import math
from time import perf_counter
from typing import Literal

log = logging.getLogger("b_asic.logger")

type Column = tuple[int, int]  # Masks of cycles requiring zero and one.
type CompressionStrategy = Literal["greedy", "heuristic", "hybrid"]


def _store_column(stored: list[Column], column: Column) -> tuple[int, bool]:
    """Prefer a direct wire, then an inverter, before widening the ROM."""
    for inverted in (False, True):
        zeros, ones = column[::-1] if inverted else column
        for index, (old_zero, old_one) in enumerate(stored):
            if not (zeros & old_one or ones & old_zero):
                stored[index] = (old_zero | zeros, old_one | ones)
                return index, inverted
    stored.append(column)
    return len(stored) - 1, False


def _first_fit(columns: list[Column]) -> dict[Column, Column]:
    stored: list[Column] = []
    placements = {column: _store_column(stored, column) for column in columns}
    return {
        column: stored[index][::-1] if inverted else stored[index]
        for column, (index, inverted) in placements.items()
    }


def _solve(
    columns: list[Column], upper_bound: int, time_limit: float | None
) -> dict[Column, Column] | None:
    """Search only for strictly narrower packings, retaining the caller's fallback."""
    from ortools.sat.python import cp_model  # noqa: PLC0415

    deadline = None if time_limit is None else perf_counter() + time_limit
    model = cp_model.CpModel()
    # A signed, one-based column number encodes both storage and polarity.
    # Conflicting requirements prohibit equal labels; conflicting requirements
    # after inversion prohibit opposite labels. This enforces consistent signs
    # across a whole group, not just pairwise compatibility.
    labels = []
    width = 0
    for i, (zeros, ones) in enumerate(columns):
        if deadline is not None and perf_counter() >= deadline:
            log.debug("Control compression model reached its time limit")
            return None
        limit = min(i + 1, upper_bound - 1)
        label = model.new_int_var(-limit, limit, f"column_{i}")
        model.add(label != 0)
        # Break symmetry: introduce columns in order, first use positive.
        model.add(label >= -width)
        model.add(label <= width + 1)
        next_width = model.new_int_var(1, limit, f"width_{i}")
        model.add_max_equality(next_width, [width, label])
        width = next_width
        for j, other in enumerate(labels):
            other_zero, other_one = columns[j]
            if zeros & other_one or ones & other_zero:
                model.add(label != other)
            if zeros & other_zero or ones & other_one:
                model.add(label != -other)
        labels.append(label)
    model.minimize(width)
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    if deadline is not None:
        solver.parameters.max_time_in_seconds = max(0.0, deadline - perf_counter())
    status = solver.solve(model)
    log.debug("Control compression CP-SAT: %s", solver.status_name(status))
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None

    # Rebuild from the actual care masks, leaving unused cycles unspecified.
    assignments = [solver.value(label) for label in labels]
    stored = [(0, 0)] * solver.value(width)
    for column, label in zip(columns, assignments, strict=True):
        index = abs(label) - 1
        zeros, ones = column if label > 0 else column[::-1]
        old_zero, old_one = stored[index]
        stored[index] = old_zero | zeros, old_one | ones
    return {
        column: stored[label - 1] if label > 0 else stored[-label - 1][::-1]
        for column, label in zip(columns, assignments, strict=True)
    }


def merge_dont_cares(
    patterns: dict[Column, bool],
    period: int,
    strategy: CompressionStrategy,
    time_limit: float | None = None,
) -> dict[Column, Column]:
    """Select a packing without ever widening the first-fit result."""
    if strategy not in ("greedy", "heuristic", "hybrid"):
        raise ValueError(
            "control_compression_strategy must be 'greedy', 'heuristic' or 'hybrid'"
        )
    if time_limit is not None and (
        isinstance(time_limit, bool)
        or not isinstance(time_limit, (int, float))
        or not math.isfinite(time_limit)
        or time_limit < 0
    ):
        raise ValueError(
            "control_compression_time_limit must be None or a finite nonnegative number"
        )

    # One representative per complementary pair. Either polarity may have
    # an exact-only consumer, in which case neither may be filled.
    unique = {}
    for pattern, enabled in patterns.items():
        if pattern[::-1] not in unique:
            unique[pattern] = enabled and patterns.get(pattern[::-1], True)
    columns = [column for column, enabled in unique.items() if enabled]
    full = (1 << period) - 1
    fixed_width = sum((zeros | ones) == full for zeros, ones in columns)
    if fixed_width == len(columns):
        return {}

    best = _first_fit(columns)
    if strategy != "greedy":
        # Dense columns have fewer choices. Break ties by masks rather than
        # object identity or hash iteration order.
        ordered = sorted(columns, key=lambda c: (-(c[0] | c[1]).bit_count(), c))
        locked = {min(c, c[::-1]) for c, enabled in unique.items() if not enabled}

        def width(packing: dict[Column, Column]) -> int:
            # A completed pattern may also reuse an exact-only column.
            return len(locked | {min(c, c[::-1]) for c in packing.values()})

        candidate = _first_fit(ordered)
        if width(candidate) < width(best):
            best = candidate
        if strategy == "hybrid" and time_limit != 0:
            bound = len({min(c, c[::-1]) for c in best.values()})
            if bound > max(1, fixed_width):
                solution = _solve(ordered, bound, time_limit)
                if solution is not None and width(solution) < width(best):
                    best = solution
        log.debug(
            "Control compression (%s): %d distinct columns to %d",
            strategy,
            len(unique),
            width(best),
        )

    return best | {c[::-1]: merged[::-1] for c, merged in best.items()}
