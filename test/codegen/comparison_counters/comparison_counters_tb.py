"""Cocotb checks for signed Q1.8 samples and two counters capped at 1023."""

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, Timer


@cocotb.test(timeout_time=1, timeout_unit="ms")
async def comparison_counters_test(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    dut.rst.value = 1
    dut.en.value = 0
    dut.sample_0_in.value = 0
    await FallingEdge(dut.clk)
    dut.rst.value = 0
    dut.en.value = 1

    limit, period = 1023, 16
    thresholds = (64, 128)  # 0.25 and 0.5 in Q1.8.
    # Negative values, both equality boundaries and adjacent LSBs, independent
    # arrival at the limit, further hits, and misses after saturation.
    samples = (
        [-256, -1, 0, 63, 64, 65, 127, 128, 129, 255] * 4
        + [64] * (limit + 8)
        + [128] * (limit + 8)
        + [0] * 8
    )
    counts = [0, 0]
    capped = [False, False]
    for frame, sample in enumerate(samples):
        dut.sample_0_in.value = sample & 0x1FF
        counts = [
            min(limit, count + int(sample >= threshold))
            for count, threshold in zip(counts, thresholds, strict=True)
        ]
        for cycle in range(period):
            await Timer(1, unit="ns")
            if cycle == 11:
                assert int(dut.result0_0_out.value) == counts[0], (
                    frame,
                    sample,
                    counts,
                )
            if cycle == 12:
                assert int(dut.result1_0_out.value) == counts[1], (
                    frame,
                    sample,
                    counts,
                )
            if frame % 127 == 17 and cycle == 8:
                dut.en.value = 0
                for _ in range(2):
                    await FallingEdge(dut.clk)
                dut.en.value = 1
            await FallingEdge(dut.clk)
        capped = [
            seen or count == limit for seen, count in zip(capped, counts, strict=True)
        ]
    assert capped == [True, True]
    assert counts == [limit, limit]
