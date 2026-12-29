******************************
``b_asic.save_load_structure``
******************************

Design checkpoints
==================

Each checkpoint contains one design stage and can be reopened without
earlier files. Given an SFG, a schedule and a derived architecture::

    from b_asic import SFG, Schedule, Architecture

    sfg.save("filter")             # filter.bsfg
    schedule.save("filter")        # filter.bsched
    arch.save("filter")            # filter.barch

    graph = SFG.load("filter.bsfg")
    timing = Schedule.load("filter.bsched")
    implementation = Architecture.load("filter.barch")

Both methods accept strings and path-like objects and supply the stage's
extension when omitted. ``save`` returns the file path. ``load`` checks the
stage inside the JSON document and raises ``ValueError`` for the wrong type
or an unsupported schema. It does not execute Python scripts or unpickle objects.

An SFG checkpoint includes editor placement, orientations, wire routes and
branch points when available. A schedule includes its graph, timing decisions
and display rows. Use ``timing.sfg`` for the reconstructed graph; save the
original SFG separately to retain probes and the original delay placement.
Loading an architecture restores processing elements, direct connections,
memory allocations and physical ports without solving again. Code generation
settings are separate.

For custom operations, call ``register_operation_codec`` in the application
before saving or loading. Only register trusted callbacks.

Python scripts
==============

Use ``graph.export("filter.py")`` or ``timing.export("scheduled.py")`` for
editable Python instead of a checkpoint. Only use **Import Python** on
trusted scripts: it executes their contents. Exporting does not change the
editor's checkpoint path. Legacy pickle schedules (``.bsc``) are not loaded.

.. automodule:: b_asic.save_load_structure
   :members:
