# calcx — the sandbox repository

A small, real Python package used as FixGen AI's target codebase. It exists so
that Layer 3 (dependency-graph fault localisation) and Layer 4 (patch validation
by running the test suite) operate on genuine source code and genuine tests
rather than on mock objects.

Five modules each contain exactly one seeded defect, and each has a matching
test file that fails because of it:

| Module              | Defect                                   | Failing test              |
|---------------------|------------------------------------------|---------------------------|
| `calcx/stats.py`    | `mean([])` divides by zero               | `tests/test_stats.py`     |
| `calcx/evaluator.py`| division by a zero denominator           | `tests/test_evaluator.py` |
| `calcx/cache.py`    | cache miss raises `KeyError`             | `tests/test_cache.py`     |
| `calcx/formatter.py`| `None` value dereferenced                | `tests/test_formatter.py` |
| `calcx/series.py`   | out-of-range index                       | `tests/test_series.py`    |

One defect per module is deliberate: patch validation runs only the tests for
the module it patched, so an unrelated defect can never mask a genuine
red -> green result.

Run the suite yourself: `cd sandbox_project && python -m pytest -q`
(5 failures expected — that is the point).

**Scaling up to Defects4J.** Point `projects.repo_path` at a Defects4J checkout
and set `language='java'`; `graph_builder.build_java_graph` and the same
validator flow apply, with `defects4j test` in place of `pytest`. calcx is the
version that runs on a laptop in seconds with no JDK 8 and no Maven.
