**************
``b_asic.sfg``
**************

.. automodule:: b_asic.sfg

SFG
===

.. autoclass:: SFG
   :show-inheritance:

Method overview
===============

.. rubric:: Construction and copying

.. autosummary::
   :nosignatures:

   ~SFG.__call__
   ~SFG.copy
   ~SFG.to_sfg
   ~SFG.connect_external_signals_to_components

.. rubric:: Graph properties

.. autosummary::
   :nosignatures:

   ~SFG.type_name
   ~SFG.id_number_offset
   ~SFG.input_operations
   ~SFG.output_operations
   ~SFG.components
   ~SFG.operations
   ~SFG.is_linear
   ~SFG.is_constant
   ~SFG.is_recursive
   ~SFG.is_multirate
   ~SFG.has_probes
   ~SFG.validate_signal_types

.. rubric:: Component lookup

.. autosummary::
   :nosignatures:

   ~SFG.find_by_id
   ~SFG.__getitem__
   ~SFG.find_by_name
   ~SFG.find_by_type
   ~SFG.find_by_type_name
   ~SFG.get_used_graph_ids
   ~SFG.get_used_operation_types
   ~SFG.get_used_type_names

.. rubric:: Evaluation and simulation

.. autosummary::
   :nosignatures:

   ~SFG.evaluate
   ~SFG.evaluate_output
   ~SFG.evaluate_outputs
   ~SFG.inputs_required_for_output
   ~SFG.find_result_keys_by_name

.. rubric:: Graph modification

.. autosummary::
   :nosignatures:

   ~SFG.insert_operation_after
   ~SFG.insert_operation_before
   ~SFG.insert_operation
   ~SFG.remove_operation
   ~SFG.replace
   ~SFG.swap_io_of_operation
   ~SFG.extract
   ~SFG.join
   ~SFG.without_probes

.. rubric:: Graph transformations

.. autosummary::
   :nosignatures:

   ~SFG.split
   ~SFG.flatten
   ~SFG.expand
   ~SFG.unfold
   ~SFG.complex_to_real
   ~SFG.to_single_rate
   ~SFG.noble_transform

.. rubric:: Graph optimization

.. autosummary::
   :nosignatures:

   ~SFG.constant_propagation
   ~SFG.select_propagation
   ~SFG.negation_propagation
   ~SFG.sink_propagation
   ~SFG.rebalance_summation_trees
   ~SFG.split_constant_fanout
   ~SFG.split_fanout
   ~SFG.find_redundant_operations
   ~SFG.merge_redundant_operations
   ~SFG.simplify_delay_element_placement
   ~SFG.normalize_wdf_adaptors

.. rubric:: Pattern matching and rewriting

.. autosummary::
   :nosignatures:

   ~SFG.find_rewrites
   ~SFG.apply_rewrites
   ~SFG.transform
   ~SFG.rewrite

.. rubric:: Timing and port configuration

.. autosummary::
   :nosignatures:

   ~SFG.set_latency_of_type
   ~SFG.set_latency_of_type_name
   ~SFG.set_latency_offsets_of_type
   ~SFG.set_latency_offsets_of_type_name
   ~SFG.set_execution_time_of_type
   ~SFG.set_execution_time_of_type_name
   ~SFG.set_port_mapping_of_type
   ~SFG.set_port_mapping_of_type_name

.. rubric:: Precedence and dependencies

.. autosummary::
   :nosignatures:

   ~SFG.get_operations_topological_order
   ~SFG.get_precedence_list
   ~SFG.loops

.. rubric:: Timing and resource analysis

.. autosummary::
   :nosignatures:

   ~SFG.critical_path_time
   ~SFG.iteration_period_bound
   ~SFG.operation_counter
   ~SFG.resource_lower_bound

.. rubric:: Signal processing analysis

.. autosummary::
   :nosignatures:

   ~SFG.get_impulse_responses
   ~SFG.get_impulse_responses_from_nodes
   ~SFG.get_l1_norms
   ~SFG.get_l2_norms
   ~SFG.to_ss
   ~SFG.to_tf
   ~SFG.to_zpk

.. rubric:: Symbolic and formal representations

.. autosummary::
   :nosignatures:

   ~SFG.expression
   ~SFG.to_sympy
   ~SFG.to_lean

.. rubric:: Visualization and editing

.. autosummary::
   :nosignatures:

   ~SFG.display
   ~SFG.show
   ~SFG.edit
   ~SFG.precedence_graph
   ~SFG.show_precedence_graph
   ~SFG.print_precedence_graph
   ~SFG.precedence_histogram

Method reference
================

Construction and copying
------------------------

.. automethod:: SFG.__call__

.. automethod:: SFG.copy

.. automethod:: SFG.to_sfg

.. automethod:: SFG.connect_external_signals_to_components

Graph properties
----------------

.. automethod:: SFG.type_name

.. autoproperty:: SFG.id_number_offset

.. autoproperty:: SFG.input_operations

.. autoproperty:: SFG.output_operations

.. autoproperty:: SFG.components

.. autoproperty:: SFG.operations

.. autoproperty:: SFG.is_linear

.. autoproperty:: SFG.is_constant

.. autoproperty:: SFG.is_recursive

.. autoproperty:: SFG.is_multirate

.. autoproperty:: SFG.has_probes

.. automethod:: SFG.validate_signal_types

Component lookup
----------------

.. automethod:: SFG.find_by_id

.. automethod:: SFG.__getitem__

.. automethod:: SFG.find_by_name

.. automethod:: SFG.find_by_type

.. automethod:: SFG.find_by_type_name

.. automethod:: SFG.get_used_graph_ids

.. automethod:: SFG.get_used_operation_types

.. automethod:: SFG.get_used_type_names

Evaluation and simulation
-------------------------

.. automethod:: SFG.evaluate

.. automethod:: SFG.evaluate_output

.. automethod:: SFG.evaluate_outputs

.. automethod:: SFG.inputs_required_for_output

.. automethod:: SFG.find_result_keys_by_name

Graph modification
------------------

.. automethod:: SFG.insert_operation_after

.. automethod:: SFG.insert_operation_before

.. automethod:: SFG.insert_operation

.. automethod:: SFG.remove_operation

.. automethod:: SFG.replace

.. automethod:: SFG.swap_io_of_operation

.. automethod:: SFG.extract

.. automethod:: SFG.join

.. automethod:: SFG.without_probes

Graph transformations
---------------------

.. automethod:: SFG.split

.. automethod:: SFG.flatten

.. automethod:: SFG.expand

.. automethod:: SFG.unfold

.. automethod:: SFG.complex_to_real

.. automethod:: SFG.to_single_rate

.. automethod:: SFG.noble_transform

Graph optimization
------------------

.. automethod:: SFG.constant_propagation

.. automethod:: SFG.select_propagation

.. automethod:: SFG.negation_propagation

.. automethod:: SFG.sink_propagation

.. automethod:: SFG.rebalance_summation_trees

.. automethod:: SFG.split_constant_fanout

.. automethod:: SFG.split_fanout

.. automethod:: SFG.find_redundant_operations

.. automethod:: SFG.merge_redundant_operations

.. automethod:: SFG.simplify_delay_element_placement

.. automethod:: SFG.normalize_wdf_adaptors

Pattern matching and rewriting
------------------------------

.. automethod:: SFG.find_rewrites

.. automethod:: SFG.apply_rewrites

.. automethod:: SFG.transform

.. automethod:: SFG.rewrite

Timing and port configuration
-----------------------------

.. automethod:: SFG.set_latency_of_type

.. automethod:: SFG.set_latency_of_type_name

.. automethod:: SFG.set_latency_offsets_of_type

.. automethod:: SFG.set_latency_offsets_of_type_name

.. automethod:: SFG.set_execution_time_of_type

.. automethod:: SFG.set_execution_time_of_type_name

.. automethod:: SFG.set_port_mapping_of_type

.. automethod:: SFG.set_port_mapping_of_type_name

Precedence and dependencies
---------------------------

.. automethod:: SFG.get_operations_topological_order

.. automethod:: SFG.get_precedence_list

.. autoproperty:: SFG.loops

Timing and resource analysis
----------------------------

.. automethod:: SFG.critical_path_time

.. automethod:: SFG.iteration_period_bound

.. automethod:: SFG.operation_counter

.. automethod:: SFG.resource_lower_bound

Signal processing analysis
--------------------------

.. automethod:: SFG.get_impulse_responses

.. automethod:: SFG.get_impulse_responses_from_nodes

.. automethod:: SFG.get_l1_norms

.. automethod:: SFG.get_l2_norms

.. automethod:: SFG.to_ss

.. automethod:: SFG.to_tf

.. automethod:: SFG.to_zpk

Symbolic and formal representations
-----------------------------------

.. autoproperty:: SFG.expression

.. automethod:: SFG.to_sympy

.. automethod:: SFG.to_lean

Visualization and editing
-------------------------

.. automethod:: SFG.display

.. automethod:: SFG.show

.. automethod:: SFG.edit

.. autoproperty:: SFG.precedence_graph

.. automethod:: SFG.show_precedence_graph

.. automethod:: SFG.print_precedence_graph

.. automethod:: SFG.precedence_histogram

GraphIDGenerator
================

.. autoclass:: GraphIDGenerator
   :members:
   :show-inheritance:
