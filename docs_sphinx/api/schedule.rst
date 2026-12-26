*******************
``b_asic.schedule``
*******************

.. automodule:: b_asic.schedule

Schedule
========

.. autoclass:: Schedule
   :show-inheritance:

Method overview
===============

.. rubric:: Schedule properties and copying

.. autosummary::
   :nosignatures:

   ~Schedule.sfg
   ~Schedule.schedule_time
   ~Schedule.cyclic
   ~Schedule.start_times
   ~Schedule.laps
   ~Schedule.copy

.. rubric:: Timing analysis

.. autosummary::
   :nosignatures:

   ~Schedule.start_time_of_operation
   ~Schedule.get_max_end_time
   ~Schedule.get_max_non_io_end_time
   ~Schedule.get_io_latency

.. rubric:: Slack analysis

.. autosummary::
   :nosignatures:

   ~Schedule.backward_slack
   ~Schedule.forward_slack
   ~Schedule.slacks
   ~Schedule.print_slacks

.. rubric:: Operation movement

.. autosummary::
   :nosignatures:

   ~Schedule.move_operation
   ~Schedule.move_operation_asap
   ~Schedule.move_operation_alap

.. rubric:: Schedule transformations

.. autosummary::
   :nosignatures:

   ~Schedule.rotate_forward
   ~Schedule.rotate_backward
   ~Schedule.unfold
   ~Schedule.remove_delays
   ~Schedule.swap_io_of_operation

.. rubric:: Timing configuration

.. autosummary::
   :nosignatures:

   ~Schedule.set_schedule_time
   ~Schedule.set_latency_of_type
   ~Schedule.set_latency_of_type_name
   ~Schedule.set_execution_time_of_type
   ~Schedule.set_execution_time_of_type_name

.. rubric:: Time resolution

.. autosummary::
   :nosignatures:

   ~Schedule.increase_time_resolution
   ~Schedule.get_possible_time_resolution_decrements
   ~Schedule.decrease_time_resolution

.. rubric:: Operations and memory variables

.. autosummary::
   :nosignatures:

   ~Schedule.get_operations
   ~Schedule.get_memory_variables
   ~Schedule.get_used_type_names

.. rubric:: Schedule layout

.. autosummary::
   :nosignatures:

   ~Schedule.get_y_location
   ~Schedule.set_y_location
   ~Schedule.move_y_location
   ~Schedule.sort_y_locations_on_start_times
   ~Schedule.sort_y_locations_on_connections
   ~Schedule.reset_y_locations

.. rubric:: Visualization and editing

.. autosummary::
   :nosignatures:

   ~Schedule.plot
   ~Schedule.show
   ~Schedule.edit

Method reference
================

Schedule properties and copying
-------------------------------

.. autoproperty:: Schedule.sfg

.. autoproperty:: Schedule.schedule_time

.. autoproperty:: Schedule.cyclic

.. autoproperty:: Schedule.start_times

.. autoproperty:: Schedule.laps

.. automethod:: Schedule.copy

Timing analysis
---------------

.. automethod:: Schedule.start_time_of_operation

.. automethod:: Schedule.get_max_end_time

.. automethod:: Schedule.get_max_non_io_end_time

.. automethod:: Schedule.get_io_latency

Slack analysis
--------------

.. automethod:: Schedule.backward_slack

.. automethod:: Schedule.forward_slack

.. automethod:: Schedule.slacks

.. automethod:: Schedule.print_slacks

Operation movement
------------------

.. automethod:: Schedule.move_operation

.. automethod:: Schedule.move_operation_asap

.. automethod:: Schedule.move_operation_alap

Schedule transformations
------------------------

.. automethod:: Schedule.rotate_forward

.. automethod:: Schedule.rotate_backward

.. automethod:: Schedule.unfold

.. automethod:: Schedule.remove_delays

.. automethod:: Schedule.swap_io_of_operation

Timing configuration
--------------------

.. automethod:: Schedule.set_schedule_time

.. automethod:: Schedule.set_latency_of_type

.. automethod:: Schedule.set_latency_of_type_name

.. automethod:: Schedule.set_execution_time_of_type

.. automethod:: Schedule.set_execution_time_of_type_name

Time resolution
---------------

.. automethod:: Schedule.increase_time_resolution

.. automethod:: Schedule.get_possible_time_resolution_decrements

.. automethod:: Schedule.decrease_time_resolution

Operations and memory variables
-------------------------------

.. automethod:: Schedule.get_operations

.. automethod:: Schedule.get_memory_variables

.. automethod:: Schedule.get_used_type_names

Schedule layout
---------------

.. automethod:: Schedule.get_y_location

.. automethod:: Schedule.set_y_location

.. automethod:: Schedule.move_y_location

.. automethod:: Schedule.sort_y_locations_on_start_times

.. automethod:: Schedule.sort_y_locations_on_connections

.. automethod:: Schedule.reset_y_locations

Visualization and editing
-------------------------

.. automethod:: Schedule.plot

.. automethod:: Schedule.show

.. automethod:: Schedule.edit
