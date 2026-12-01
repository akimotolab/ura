"""Upper-Level Ranking Approximation (URA) for black-box bilevel optimization.

Solvers
-------
- ``ura.bilevel_cma``: continuous URA with CMA-ES (``BilevelCMA``) and the
  grey-box gradient variants (``BilevelCMAGrad``, ``BilevelCMABFGS``,
  ``BilevelCMALBFGS``).
- ``ura.bilevel_asng``: mixed-categorical URA with ASNG at the upper level
  (``BilevelASNG``); ``ura.catcma`` provides the CatCMA baseline.

Benchmarks live in ``ura.benchmarks``.
"""
