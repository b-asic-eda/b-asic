import logging
from io import StringIO

import pytest

from b_asic.architecture import Architecture, Memory
from b_asic.code_printer import VhdlPrinter
from b_asic.code_printer.test import cocotb_test, get_runner
from b_asic.code_printer.vhdl import control
from b_asic.data_type import DataType


@pytest.mark.parametrize("is_complex", [False, True])
@pytest.mark.parametrize("centralize_control", [False, True])
def test_generated_vhdl_ends_with_one_newline(
    tmp_path, arch_simple, is_complex, centralize_control
):
    printer = VhdlPrinter(dt=DataType(7, is_complex=is_complex))
    printer.print(
        arch=arch_simple, path=tmp_path, centralize_control=centralize_control
    )
    for filename in printer.get_compile_order(arch_simple):
        code = (tmp_path / filename).read_text()
        assert code.endswith(";\n")
        assert not code.endswith("\n\n")

    code = printer.print_Architecture(
        arch_simple, centralize_control=centralize_control
    )
    assert code.endswith(";\n")
    assert not code.endswith("\n\n")
    for component in arch_simple.processing_elements:
        code = printer.print_ProcessingElement(component)
        assert code.endswith(";\n")
        assert not code.endswith("\n\n")
    for memory in arch_simple.memories:
        code = printer.print_Memory(memory)
        assert code.endswith(";\n")
        assert not code.endswith("\n\n")


def test_simple_centralized_control(tmp_path, arch_simple):
    printer = VhdlPrinter(dt=DataType(7))
    printer.print(
        arch=arch_simple,
        path=tmp_path,
        io_registers=True,
        centralize_control=True,
        compress_control_columns=False,
    )

    top_level = (tmp_path / "simple.vhdl").read_text()
    assert "control_rom" in top_level.lower()
    assert (
        "control_rom"
        in printer.print_Architecture(arch_simple, centralize_control=True).lower()
    )
    assert "    -- Control signals\n    type control_rom_type" in top_level
    assert "\n\n    -- Internal signals for pipelined I/O" in top_level
    assert "\n\n    -- Component declaration" in top_level
    assert "-- Component interconnect and schedule counter signals" in top_level
    assert "\n\n    -- Centralized control" in top_level
    assert "mem0_ctrl_write_en_0 <= control_word(" in top_level
    assert "ctrl_write_adr_0" not in top_level
    memory = (tmp_path / "mem0.vhdl").read_text()
    assert 'constant ctrl_write_adr_0 : unsigned(0 downto 0) := "0";' in memory
    for component in (*arch_simple.processing_elements, *arch_simple.memories):
        code = (tmp_path / f"{component.entity_name}.vhdl").read_text()
        assert "with schedule_cnt select" not in code.lower()
        assert "case schedule_cnt" not in code.lower()
    for memory in arch_simple.memories:
        code = (tmp_path / f"{memory.entity_name}.vhdl").read_text()
        assert "schedule_cnt" not in code.lower()
        assert "signal read_adr_0_0_0" not in code
        assert "signal write_adr_0_0_0" not in code
        assert "signal write_en_0_0_0" not in code
        declaration = top_level.split(f"component {memory.entity_name} is\n", 1)[
            1
        ].split(f"end component {memory.entity_name};", 1)[0]
        assert "schedule_cnt" not in declaration
        instance = top_level.split(f"{memory.entity_name}_inst:", 1)[1].split(");", 1)[
            0
        ]
        assert "schedule_cnt" not in instance


@pytest.mark.parametrize("registered", [False, True])
def test_selective_control(tmp_path, arch_simple, registered):
    printer = VhdlPrinter(dt=DataType(7))
    printer.print(
        arch=arch_simple,
        path=tmp_path,
        centralize_control=[*arch_simple.memories, "mult"],
        pipeline_control=registered,
        compress_control_columns=False,
    )
    top = (tmp_path / "simple.vhdl").read_text()
    assert top.count("control_rom_type is array") == 1
    assert "mem0_ctrl_write_en_0 <=" in top
    assert "mem0_0_sel <=" in top
    assert "adder_1_sel <=" in top
    assert "mult_value" not in top
    assert (
        'constant value : signed(2 downto 0) := "011";'
        in (tmp_path / "mult.vhdl").read_text()
    )

    # Selecting a unit with only constant controls adds no bits to the mux ROM.
    for selection in ([], ["mult"]):
        mux_only = printer.print_Architecture(
            arch_simple, centralize_control=selection, compress_control_columns=False
        )
        assert (
            "type control_rom_type is array (0 to 7) of std_logic_vector(1 downto 0);"
            in mux_only
        )


def test_selective_control_local_ram_counter(tmp_path, arch_simple):
    printer = VhdlPrinter(dt=DataType(7))
    printer.print(
        arch=arch_simple,
        path=tmp_path,
        centralize_control=["adder"],
        compress_control_columns=False,
        external_schedule_counter=False,
    )
    top = (tmp_path / "simple.vhdl").read_text()
    assert "adder_1_sel <=" in top
    assert "mem0_0_sel <=" in top
    instance = top.split("mem0_inst:", 1)[1].split(");", 1)[0]
    assert "rst => rst" in instance
    assert "schedule_cnt" not in instance
    assert "schedule_cnt_proc" in (tmp_path / "mem0.vhdl").read_text()


def test_compressed_control_columns():
    # Keep one bit for the middle two columns; restore the outer constants.
    # The registered scalar constrains the shared bit on the idle cycle.
    controls = [
        control.Control(
            "field", "field", "signed(3 downto 0)", 4, ["1000", "1110", "----", "1000"]
        ),
        control.Control("flag", "flag", "std_logic", 1, ["0", "1", "1", "0"], True),
    ]
    packed = control.compress_columns(controls, 4, "pe_")
    assert packed.rows == ["0", "1", "1", "0"]
    code = StringIO()
    control.declarations(code, controls, 4, prefix="pe_", compressed=packed)
    control.statements(code, controls, "en", 4, prefix="pe_", compressed=packed)
    assert (
        "field <= '1' & pe_control_word(0) & pe_control_word(0) & '0';"
        in code.getvalue()
    )
    assert "flag <= pe_control_word_reg(0);" in code.getvalue()


def test_inverse_columns_share_storage_across_timing_domains():
    # The registered flag supplies the missing third bit, in opposite polarity.
    controls = [
        control.Control(
            "pair", "pair", "unsigned(1 downto 0)", 2, ["01", "10", "--", "01"]
        ),
        control.Control("flag", "flag", "std_logic", 1, ["1", "0", "0", "-"], True),
    ]
    packed = control.compress_columns(controls, 4, "")
    assert packed.rows == ["0", "1", "1", "0"]
    code = StringIO()
    control.statements(code, controls, "en", 4, compressed=packed)
    assert "pair <= control_word(0) & (not control_word(0));" in code.getvalue()
    assert "flag <= (not control_word_reg(0));" in code.getvalue()

    local = control.LocalControlTable(controls, 4)
    code = StringIO()
    local.declarations(code)
    local.statements(code)
    assert (
        "signal local_control_word : std_logic_vector(0 downto 0);" in code.getvalue()
    )
    assert (
        "local_decoded_word <= local_control_word(0) & (not local_control_word(0)) & (not local_control_word_reg(0));"
        in code.getvalue()
    )


@pytest.mark.parametrize(
    ("columns", "widths"),
    [
        # First-fit joins the first two, preventing both later matches.
        (["010-", "01-0", "0110", "0101"], (3, 2, 2)),
        # Both first-fit orders need three. Changing polarity allows two.
        (["01---", "001--", "-010-", "--010", "-0-1-", "0-1--"], (3, 3, 2)),
        # Pairwise inverted matches cannot all hold around an odd cycle.
        (["01-", "-01", "1-0"], (2, 2, 2)),
    ],
)
def test_control_compression_strategies(columns, widths):
    controls = [
        control.Control(str(i), str(i), "std_logic", 1, list(bits))
        for i, bits in enumerate(columns)
    ]
    period = len(columns[0])
    for strategy, width in zip(("greedy", "heuristic", "hybrid"), widths, strict=True):
        packed = control.compress_columns(controls, period, "", strategy=strategy)
        assert len(packed.rows[0]) == width
        # Check the emitted wiring, without requiring a particular optimal solution.
        wires = {}
        for index in range(width):
            bits = "".join(row[-1 - index] for row in packed.rows)
            wires[f"control_word({index})"] = bits
            wires[f"(not control_word({index}))"] = bits.translate(
                str.maketrans("01", "10")
            )
        for item in controls:
            (wire,) = packed.fields[item.name]
            for expected, actual in zip(item.values, wires[wire], strict=True):
                assert expected in ("-", actual)

    heuristic = control.compress_columns(controls, period, "", strategy="heuristic")
    assert heuristic == control.compress_columns(
        controls, period, "", strategy="heuristic"
    )
    assert heuristic == control.compress_columns(
        controls, period, "", strategy="hybrid", time_limit=0
    )


def test_hybrid_time_limit(monkeypatch):
    from ortools.sat.python import cp_model

    controls = [
        control.Control(str(i), str(i), "std_logic", 1, list(bits))
        for i, bits in enumerate(["01-", "-01", "1-0"])
    ]
    limits = []
    solve = cp_model.CpSolver.solve

    def record_limit(solver, model):
        limits.append(solver.parameters.max_time_in_seconds)
        return solve(solver, model)

    monkeypatch.setattr(cp_model.CpSolver, "solve", record_limit)
    control.compress_columns(controls, 3, "", strategy="hybrid")
    control.compress_columns(controls, 3, "", strategy="hybrid", time_limit=None)
    control.compress_columns(controls, 3, "", strategy="hybrid", time_limit=10)
    control.compress_columns(controls, 3, "", strategy="hybrid", time_limit=0)
    assert len(limits) == 3  # Zero skips the solver entirely.
    assert limits[:2] == [float("inf"), float("inf")]
    assert 0 < limits[2] <= 10


@pytest.mark.parametrize("strategy", ["greedy", "heuristic", "hybrid"])
def test_exact_control_columns(strategy):
    controls = [
        control.Control("a", "a", "std_logic", 1, list("01--")),
        control.Control("b", "b", "std_logic", 1, list("10--"), True),
        control.Control("c", "c", "std_logic", 1, list("0-10")),
    ]
    shared = control.compress_columns(controls, 4, "", strategy=strategy)
    exact = control.compress_columns(controls, 4, "", compress=False, strategy=strategy)
    assert shared.rows == list("0110")
    assert exact.rows == ["00", "-1", "1-", "0-"]
    assert exact.fields["b"] == ["(not control_word_reg(0))"]


@pytest.mark.parametrize("mode", [True, False])
def test_static_bits_ignore_dont_cares_in_all_modes(mode):
    static = control.Control(
        "a", "a", "unsigned(1 downto 0)", 2, ["0-", "-1", "--"], True
    )
    dynamic = control.Control(
        "b", "b", "unsigned(2 downto 0)", 3, ["010", "--1", "0--"]
    )
    code = StringIO()
    control.local_constants(code, [static, dynamic])
    assert code.getvalue().strip() == 'constant a : unsigned(1 downto 0) := "01";'
    assert not control.needs_reset([static, dynamic])
    table = control.LocalControlTable([static, dynamic], 3, compress=mode)
    assert table.compressed.rows == ["0", "1", "-"]
    assert table.compressed.fields == {"b": ["'0'", "'1'", "local_control_word(0)"]}


@pytest.mark.parametrize("mode", [True, False])
def test_control_column_merge_logging(caplog, mode):
    controls = [
        control.Control(
            "pe_pair",
            "pair",
            "unsigned(1 downto 0)",
            2,
            ["01", "10", "--", "--"],
            unit="pe",
        ),
        control.Control("pe_flag", "flag", "std_logic", 1, list("0-10"), unit="pe"),
    ]
    with caplog.at_level(logging.DEBUG, logger="b_asic.logger"):
        control.LocalControlTable(controls, 4, compress=mode)

    expected = [
        "Merged control bit pe.pair[0] with pe.pair[1] in local_control_rom column 0 (inverted, exact)"
    ]
    if mode:
        expected.append(
            "Merged control bit pe.flag[0] with pe.pair[1] in local_control_rom column 0 (direct, compatible)"
        )
    assert caplog.record_tuples == [
        ("b_asic.logger", logging.DEBUG, message) for message in expected
    ]


@pytest.mark.parametrize("duplicate", ["01--", "10--"])
@pytest.mark.parametrize("strategy", ["greedy", "heuristic", "hybrid"])
def test_mixed_columns_respect_exact_consumers(duplicate, strategy):
    strict = control.Control("a", "a", "std_logic", 1, list("01--"), unit="a")
    shared = control.Control("b", "b", "std_logic", 1, list(duplicate), unit="b")
    fill = control.Control("c", "c", "std_logic", 1, list("0-10"), unit="b")
    for items in ([strict, shared, fill], [shared, fill, strict]):
        packed = control.compress_columns(
            items, 4, "", compress={"a": False}, strategy=strategy
        )
        assert packed.rows == [
            x + y for x, y in zip("0-10", items[0].values, strict=True)
        ]
        assert packed.fields[items[0].name] == ["control_word(0)"]
        other = "b" if items[0] is strict else "a"
        expected = "control_word(0)" if duplicate == "01--" else "(not control_word(0))"
        assert packed.fields[other] == [expected]


def test_filled_column_reuses_exact_match():
    controls = [
        control.Control("a", "a", "std_logic", 1, list("01--"), unit="pe"),
        control.Control("b", "b", "std_logic", 1, list("0-10"), unit="pe"),
        control.Control("c", "c", "std_logic", 1, list("0110"), unit="mem"),
    ]
    packed = control.compress_columns(controls, 4, "", compress={"mem": False})
    assert packed.rows == list("0110")
    assert all(field == ["control_word(0)"] for field in packed.fields.values())


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("control_compression_strategy", "unsupported"),
        ("control_compression_time_limit", -1),
        ("control_compression_time_limit", float("nan")),
        ("control_compression_time_limit", True),
    ],
)
def test_invalid_compression_options(arch_simple, key, value):
    printer = VhdlPrinter(dt=DataType(7))
    with pytest.raises(ValueError, match=key):
        printer.print_Architecture(arch_simple, **{key: value})
    with pytest.raises(ValueError, match=key):
        printer.print_Memory(next(iter(arch_simple.memories)), **{key: value})
    with pytest.raises(ValueError, match=key):
        printer.print_ProcessingElement(
            next(iter(arch_simple.processing_elements)), **{key: value}
        )


def test_per_unit_mux_compression(tmp_path, arch_simple):
    printer = VhdlPrinter(
        arch=arch_simple,
        dt=DataType(7),
        path=tmp_path,
        compress_control_columns={"*": False, "adder": True},
    )
    printer.print(compress_control_columns={})
    assert (
        "mem0_0_sel <= (0 => control_word(0));"
        in (tmp_path / "simple.vhdl").read_text()
    )
    printer.print()
    top = (tmp_path / "simple.vhdl").read_text()
    assert "adder_1_sel <= (0 => control_word(0));" in top
    assert "mem0_0_sel <= (0 => control_word(1));" in top
    assert (
        "local_decoded_word <= local_control_word(0) & local_control_word(1);"
        in (tmp_path / "mem0.vhdl").read_text()
    )


@pytest.mark.parametrize("option", ["bad", {"mult": 1}, {"unknown": False}])
def test_invalid_column_compression(arch_simple, option):
    with pytest.raises(ValueError, match="compress_control_columns"):
        VhdlPrinter(dt=DataType(7)).print_Architecture(
            arch_simple, compress_control_columns=option
        )


@pytest.mark.parametrize("compress", [False, True])
def test_control_rom_omits_only_unconstrained_rows(compress):
    controls = [
        control.Control("select_a", "select_a", "std_logic", 1, list("0-10-1")),
        control.Control("select_b", "select_b", "std_logic", 1, list("0-01--")),
    ]
    packed = control.compress_columns(controls, 6, "", compress=compress)
    code = StringIO()
    control.declarations(code, controls, 6, compressed=packed)
    rom = code.getvalue()
    assert '0 => "00",' in rom
    assert '5 => "-1",' in rom
    assert "1 =>" not in rom
    assert "4 =>" not in rom
    assert "others => (others => '-')" in rom


def test_central_and_distributed_mux_compression(arch_simple):
    printer = VhdlPrinter(dt=DataType(7))
    code = printer.print_Architecture(arch_simple, centralize_control=True)
    assert (
        "type control_rom_type is array (0 to 7) of std_logic_vector(2 downto 0);"
        in code
    )
    assert "adder_1_sel <= (0 => control_word(" in code
    local = printer.print_Architecture(
        arch_simple, centralize_control=False, compress_control_columns=True
    )
    assert local.count("control_rom_type is array") == 1
    assert (
        "type control_rom_type is array (0 to 7) of std_logic_vector(0 downto 0);"
        in local
    )
    assert "adder_1_sel <= (0 => control_word(0));" in local
    assert "mem0_0_sel <= (0 => control_word(0));" in local


def test_simple_distributed_control(tmp_path, arch_simple):
    printer = VhdlPrinter(dt=DataType(7))
    printer.print(arch=arch_simple, path=tmp_path)

    assert "constant control_rom " in (tmp_path / "simple.vhdl").read_text().lower()
    for memory in arch_simple.memories:
        code = (tmp_path / f"{memory.entity_name}.vhdl").read_text().lower()
        assert "constant local_control_rom " in code
        assert "schedule_cnt : in" in code


def test_standalone_components_keep_local_control(arch_simple):
    printer = VhdlPrinter(dt=DataType(7))
    for component in arch_simple.processing_elements:
        code = printer.print_ProcessingElement(component, centralize_control=True)
        assert "control_rom" not in code.lower()
    for component in arch_simple.memories:
        code = printer.print_Memory(component, centralize_control=True)
        assert "constant local_control_rom " in code.lower()
        code = printer.print_Memory(component, external_schedule_counter=False)
        assert "schedule_cnt_proc" in code.lower()
        assert "rst : in std_logic" in code.lower()


@pytest.mark.vhdl
@pytest.mark.parametrize("centralize_control", [False, True])
def test_simple_compile(tmp_path, arch_simple, centralize_control):
    runner = get_runner()
    dt = DataType(7)
    printer = VhdlPrinter(dt=dt)
    printer.print(
        arch=arch_simple, path=tmp_path, centralize_control=centralize_control
    )

    sources = [
        tmp_path / filename for filename in printer.get_compile_order(arch_simple)
    ]

    runner.build(
        sources=sources,
        hdl_toplevel="simple",
        build_dir=tmp_path,
    )


@pytest.mark.vhdl
def test_centralized_internal_memory_counter_option(tmp_path, arch_simple):
    printer = VhdlPrinter(dt=DataType(7))
    printer.print(
        arch=arch_simple,
        path=tmp_path,
        centralize_control=True,
        external_schedule_counter=False,
        output_sync=False,
        enable_pin=False,
    )
    for memory in arch_simple.memories:
        code = (tmp_path / f"{memory.entity_name}.vhdl").read_text().lower()
        assert "schedule_cnt" not in code
        assert "rst : in" not in code
    runner = get_runner()
    runner.build(
        sources=[tmp_path / name for name in printer.get_compile_order(arch_simple)],
        hdl_toplevel="simple",
        build_dir=tmp_path,
    )


@pytest.mark.vhdl
@pytest.mark.parametrize("centralize_control", [False, True])
def test_simple_simulate(tmp_path, arch_simple, centralize_control):
    runner = get_runner()
    dt = DataType(8, 4, 7)
    printer = VhdlPrinter(dt=dt)
    printer.print(
        arch=arch_simple, path=tmp_path, centralize_control=centralize_control
    )

    sources = [
        tmp_path / filename for filename in printer.get_compile_order(arch_simple)
    ]

    runner.build(
        sources=sources,
        hdl_toplevel="simple",
        build_dir=tmp_path,
    )

    runner.test(
        hdl_toplevel="simple",
        test_module="test_simple",
        testcase="simple_test",
    )


@pytest.mark.vhdl
def test_simple_pipelined_control_simulate(tmp_path, arch_simple):
    printer = VhdlPrinter(dt=DataType(8, 4, 7))
    printer.print(
        arch=arch_simple,
        path=tmp_path,
        pipeline_control=True,
        centralize_control=True,
    )
    code = (tmp_path / "simple.vhdl").read_text()
    assert "control_word_reg <= control_rom(to_integer(schedule_cnt));" in code
    assert "control_word <= control_rom" not in code
    runner = get_runner()
    runner.build(
        sources=[tmp_path / name for name in printer.get_compile_order(arch_simple)],
        hdl_toplevel="simple",
        build_dir=tmp_path,
    )
    runner.test(
        hdl_toplevel="simple", test_module="test_simple", testcase="simple_test"
    )


def test_legacy_pipeline_options(tmp_path, arch_simple):
    printer = VhdlPrinter(dt=DataType(7))
    printer.print(
        arch=arch_simple,
        path=tmp_path,
        centralize_control=True,
        pipeline_pe_control=True,
        pipeline_mem_control=True,
        multiplexer_control_registered=True,
    )
    code = (tmp_path / "simple.vhdl").read_text()
    assert "control_word_reg <= control_rom(to_integer(schedule_cnt));" in code
    assert "control_word <= control_rom" not in code


@pytest.mark.parametrize(
    "option",
    [
        "pipeline_pe_control",
        "pipeline_mem_control",
        "pipeline_output_mux",
        "pipeline_back_edge_mux",
        "multiplexer_control_registered",
    ],
)
@pytest.mark.parametrize("registered", [False, True])
def test_central_control_rejects_conflicting_pipeline_options(
    tmp_path, arch_simple, option, registered
):
    printer = VhdlPrinter(dt=DataType(7))
    options = {
        "centralize_control": True,
        "pipeline_control": registered,
        option: not registered,
    }
    with pytest.raises(ValueError, match=option):
        printer.print(arch=arch_simple, path=tmp_path, **options)
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError, match=option):
        printer.print_Architecture(arch_simple, **options)


def test_registered_rom_requires_central_control(tmp_path, arch_simple):
    printer = VhdlPrinter(dt=DataType(7))
    with pytest.raises(ValueError, match="requires centralize_control"):
        printer.print(
            arch=arch_simple,
            path=tmp_path,
            centralize_control=False,
            pipeline_control=True,
        )


@pytest.mark.vhdl
@pytest.mark.parametrize("memory_type", ["RAM", "register"])
@pytest.mark.parametrize(
    ("pe_pipeline", "memory_pipeline", "mux_pipeline"),
    [
        (False, False, False),
        (True, True, True),
        (True, False, True),
        (False, True, False),
    ],
)
def test_control_modes_match(
    tmp_path, arch_simple, memory_type, pe_pipeline, memory_pipeline, mux_pipeline
):
    memories = [
        Memory(
            mem.collection,
            memory_type=memory_type,
            entity_name=mem.entity_name,
            assign=True,
        )
        for mem in arch_simple.memories
    ]
    arch = Architecture(
        arch_simple.processing_elements,
        memories,
        "simple",
        arch_simple.direct_interconnects,
    )
    traces = []
    for centralized in (False, True):
        directory = tmp_path / str(centralized)
        printer = VhdlPrinter(dt=DataType(8, 4, 7))
        printer.print(
            arch=arch,
            path=directory,
            centralize_control=centralized,
            pipeline_pe_control=pe_pipeline,
            pipeline_mem_control=memory_pipeline,
            pipeline_output_mux=memory_pipeline,
            pipeline_back_edge_mux=memory_pipeline,
            multiplexer_control_registered=mux_pipeline,
        )
        if centralized:
            for memory in arch.memories:
                assert (
                    "schedule_cnt"
                    not in (directory / f"{memory.entity_name}.vhdl")
                    .read_text()
                    .lower()
                )
            if memory_type == "RAM":
                word = "control_word_reg" if memory_pipeline else "control_word"
                code = (directory / "simple.vhdl").read_text()
                assert f"mem0_ctrl_write_en_0 <= {word}(" in code
        runner = get_runner()
        runner.build(
            sources=[directory / name for name in printer.get_compile_order(arch)],
            hdl_toplevel="simple",
            build_dir=directory,
        )
        trace = directory / "trace.txt"
        runner.test(
            hdl_toplevel="simple",
            test_module="test_simple",
            testcase="control_trace",
            extra_env={"CONTROL_TRACE": str(trace)},
        )
        traces.append(trace.read_text())
    assert traces[0] == traces[1]


@cocotb_test()
async def control_trace(dut):
    import os
    from pathlib import Path

    from cocotb.triggers import Timer

    dut.clk.value = 0
    dut.rst.value = 1
    dut.en.value = 0
    dut.input_0_in.value = 0
    await Timer(1, unit="ns")
    dut.clk.value = 1
    await Timer(1, unit="ns")
    dut.rst.value = 0
    trace = []
    enabled_cycles = 0
    for cycle in range(40):
        dut.clk.value = 0
        enabled = cycle not in (13, 14, 27)
        dut.en.value = int(enabled)
        dut.input_0_in.value = cycle % 8
        await Timer(1, unit="ns")
        dut.clk.value = 1
        await Timer(1, unit="ns")
        if enabled:
            enabled_cycles += 1
        # arch_simple produces out0 after five enabled edges. Between
        # outputs the shared adder need not agree across control modes.
        if enabled_cycles % 5 == 0:
            trace.append(str(int(dut.output_0_out.value)))
    Path(os.environ["CONTROL_TRACE"]).write_text("\n".join(trace))


@cocotb_test()
async def simple_test(dut):
    import cocotb
    from cocotb.triggers import Timer
    from cocotb.types import LogicArray

    cocotb.start_soon(_generate_clk(dut))

    dut.rst.value = 1
    dut.en.value = 0
    await Timer(2, "ns")
    dut.rst.value = 0
    dut.en.value = 1
    dut.input_0_in.value = LogicArray.from_signed(3, 4)

    await Timer(2, "ns")
    dut.input_0_in.value = LogicArray.from_signed(5, 4)

    await Timer(8, "ns")
    dut.input_0_in.value = LogicArray.from_signed(6, 4)
    # 4 * (3 + 5) / 8 wraps to 0 in the signed (1, 6) output.
    assert dut.output_0_out.value == LogicArray.from_signed(0, 7)
    await Timer(2, "ns")
    dut.input_0_in.value = LogicArray.from_signed(4, 4)

    await Timer(8, "ns")
    # 4 * (6 + 4) / 8 wraps to -1, encoded as -64.
    assert dut.output_0_out.value == LogicArray.from_signed(-64, 7)


async def _generate_clk(dut):
    from cocotb.triggers import Timer

    for _ in range(100):
        dut.clk.value = 0
        await Timer(1, unit="ns")
        dut.clk.value = 1
        await Timer(1, unit="ns")


@pytest.mark.vhdl
def test_simple_io_registers_compile(tmp_path, arch_simple):
    runner = get_runner()
    dt = DataType(7)
    printer = VhdlPrinter(dt=dt)
    printer.print(arch=arch_simple, path=tmp_path, io_registers=True)

    sources = [
        tmp_path / filename for filename in printer.get_compile_order(arch_simple)
    ]

    runner.build(
        sources=sources,
        hdl_toplevel="simple",
        build_dir=tmp_path,
    )


@pytest.mark.vhdl
def test_simple_io_registers_simulate(tmp_path, arch_simple):
    runner = get_runner()
    dt = DataType(8, 4, 7)
    printer = VhdlPrinter(dt=dt)
    printer.print(arch=arch_simple, path=tmp_path, io_registers=True)

    sources = [
        tmp_path / filename for filename in printer.get_compile_order(arch_simple)
    ]

    runner.build(
        sources=sources,
        hdl_toplevel="simple",
        build_dir=tmp_path,
    )

    runner.test(
        hdl_toplevel="simple",
        test_module="test_simple",
        testcase="simple_io_registers_test",
    )


@cocotb_test()
async def simple_io_registers_test(dut):
    import cocotb
    from cocotb.triggers import Timer
    from cocotb.types import LogicArray

    cocotb.start_soon(_generate_clk(dut))

    dut.rst.value = 1
    dut.en.value = 0
    await Timer(2, "ns")
    dut.rst.value = 0
    dut.en.value = 1
    dut.input_0_in.value = LogicArray.from_signed(3, 4)

    await Timer(2, "ns")
    dut.input_0_in.value = LogicArray.from_signed(5, 4)

    # Wait for computation + I/O registers (8 + 4 = 12 ns)
    await Timer(12, "ns")
    dut.input_0_in.value = LogicArray.from_signed(6, 4)
    # 4 * (3 + 5) / 8 wraps to 0 in the signed (1, 6) output.
    assert dut.output_0_out.value == LogicArray.from_signed(0, 7)
    await Timer(2, "ns")
    dut.input_0_in.value = LogicArray.from_signed(4, 4)

    await Timer(8, "ns")
    # 4 * (6 + 4) / 8 wraps to -1, encoded as -64.
    assert dut.output_0_out.value == LogicArray.from_signed(-64, 7)
