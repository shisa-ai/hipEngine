"""Judge-free task evals against a live chat endpoint.

A task is committed request data (``benchmarks/evals/*.jsonl``) plus one scoring
function. ``tasks.TASKS`` is the only list of tasks. ``runner`` sends requests
and stores replies without knowing what they ask. ``report`` counts and compares
runs. Everything here uses the standard library; code answers run in the
bubblewrap sandbox of ``agentic_quality2_sandbox``.
"""
