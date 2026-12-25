****************
Sorting networks
****************

.. currentmodule:: b_asic.sfg_generators

A sorting network orders a fixed number of inputs using a sequence of
compare-and-exchange operations that does not depend on the input values.
All generators return the values in ascending order. Compare networks
of the same size by their number of comparators and the depth of the graph.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Generator
     - Description
   * - :func:`bubble_sort`
     - Sort by comparing adjacent values in successive passes.
   * - :func:`insertion_sort`
     - Insert each value into the sorted prefix using the same network as
       bubble sort.
   * - :func:`bitonic_sort`
     - Use Batcher's bitonic merges to combine oppositely ordered sequences.
   * - :func:`odd_even_merge_sort`
     - Merge the odd and even subsequences separately using Batcher's network.
   * - :func:`pairwise_sort`
     - Use Parberry's pairwise network to order pairs and merge the results.
   * - :func:`shell_sort`
     - Compare values at decreasing distances using Pratt's gap sequence.

API reference
=============

.. autofunction:: bubble_sort

.. autofunction:: insertion_sort

.. autofunction:: bitonic_sort

.. autofunction:: odd_even_merge_sort

.. autofunction:: pairwise_sort

.. autofunction:: shell_sort
