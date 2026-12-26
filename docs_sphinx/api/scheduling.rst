Scheduling
==========

Use :class:`~b_asic.schedule.Schedule` to schedule the operations in an SFG,
inspect timing and slack, and adjust operation start times.

Scheduling with a PE budget
---------------------------

Both :class:`~b_asic.scheduler.CPScheduler` and
:class:`~b_asic.scheduler.ILPScheduler` accept hard limits on the number of
processing elements (PEs). For example, to find the shortest schedule using
at most one adder and two constant multipliers, with a deadline of 20 cycles:

.. code-block:: python

    from b_asic import Addition, CPScheduler, ILPScheduler, Schedule

    limits = {Addition: 1, "cmul": 2}
    scheduler = CPScheduler(max_resources=limits, minimize_schedule_time=True)
    shortest = Schedule(sfg, scheduler, schedule_time=20)

    # Keep that length and PE budget, then minimize peak storage.
    refine = ILPScheduler(
        max_resources=limits, warm_start=shortest,
        resource_weight=0, storage_weight=1,
    )
    compact = Schedule(sfg, refine, schedule_time=shortest.schedule_time)

With a PE budget and no ``schedule_time``, both solvers minimize time
automatically. With a specified time, the default is to keep it fixed.
When minimizing time, the resource and memory weights break ties among
shortest schedules. Set ``resource_weight=0`` to disable the preference for
fewer PEs without relaxing any limits. Unlisted operation types are uncapped.

Execution time determines how long an operation occupies a PE; output port
latencies determine when results are ready. For ``cyclic=True``, the quantity
minimized is the iteration period, and overlapping iterations share the same
PE budget. Use ``max_time`` on the scheduler to allow an absolute placement
horizon longer than the period. Period search can require several solves;
solver limits apply to each solve.

A ``warm_start`` supplies a candidate by operation ID, not a constraint.
The solver can improve it. Infeasible candidates are not passed as hints.

.. toctree::
    :maxdepth: 1

    schedule.rst
    scheduler.rst
    list_schedulers.rst
