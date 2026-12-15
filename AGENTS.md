# Agent contribution guide

This is the shared instruction file for AI-assisted contributions throughout this
repository. It is tool-neutral: do not require personal skills, absolute machine
paths or a particular AI provider. More specific `AGENTS.md` files, if added, apply
within their directories.

`scikit-link` (import name `sklink`) is a scikit-learn compatible library for
machine learning on relational, multi-table data. The package lives in
`src/sklink/`: the `Database` handle, the expression catalog and evaluation
engine, `RelationalFeaturizer`, relational decision trees and random forests,
inspection helpers, synthetic datasets and the relational estimator checks in
`sklink.utils.estimator_checks`. `benchmarks/` holds the reproducible benchmark
harness; it is not part of the distributed package. Read
[CONTRIBUTING.md](CONTRIBUTING.md) for the development setup. Check what exists
before relying on a module this guide mentions, and do not invent a substitute
when something is missing; say so.

## Before editing

- Establish the expected observable result first. Read the issue, the relevant
  code and its tests. Ask when a contract is unclear rather than guessing.
- Inspect `git status` and preserve changes from other contributors or sessions.
  Search for existing helpers, fixtures and checks before adding new ones.
- Keep one problem per change. Add dependencies, abstractions or configuration only
  for a concrete requirement. Remove code, imports, tests and documentation
  orphaned by the change. Do not hide failures with broad catches or silent defaults.
- Dependency constraints and tool configuration live in `pyproject.toml`; sessions
  in `noxfile.py`; CI jobs in `.github/workflows/`. Check those sources rather than
  assuming versions. Verify the current API of a dependency in its documentation
  or installed source before using it; do not code from memory of older versions.
- Development happens on Windows as well as Linux and macOS. Scripts and commands
  must not depend on bash, Make or POSIX-only paths.

## Project contracts

These are the invariants most likely to be broken by a plausible-looking change.

**Data contract**

- `X` is the population table: one row per sample, holding the entity key and,
  optionally, a cutoff time and sample-level features. The relational data is an
  immutable `sklink.Database` passed as the `database` hyperparameter. It never
  travels through `fit` arguments or metadata routing.
- One output row per input row, in order. Duplicate rows of `X` are distinct
  samples and are never deduplicated in the output.
- `Database.__sklearn_clone__`, `__copy__` and `__deepcopy__` return the same
  object. Nothing may copy tables during `clone`, cross-validation or bagging.
- `key` and `time` accept names or integer positions. Several scikit-learn
  meta-estimators pass `X` as a bare `ndarray`; positional resolution must keep working.
- With `database=None` an estimator is a plain tabular estimator and must pass the
  full `check_estimator` suite.

**Time is optional**

- No API may require a time column. The static case is the default in code,
  fixtures, synthetic data, examples and documentation.
- Features derive from the semantic type of each column. Time-based primitives and
  the cutoff filter exist only when the estimator receives `time=`.
- Do not add warnings, defaults or examples that assume dates are present or that
  treat a date column as the primary attribute.

**No leakage**

- Everything learned in `fit` (expression catalogs, category vocabularies, bin
  edges, thresholds) is computed only from rows reachable from the training samples.
- `transform` and `predict` evaluate what was learned; they never recompute statistics.
- A sample's prediction must not depend on which other samples share the batch.
- Reverse navigation through shared tables stays blocked unless the user opts in.
- Caches store expression values keyed by the database fingerprint, never learned state.

**scikit-learn compatibility**

- Public scikit-learn API only. Never import underscore-prefixed modules or
  symbols from scikit-learn, patch it or copy its internals. Version differences
  are handled only in `sklink/_compat.py`.
- `__init__` stores parameters and nothing else: no validation, no copies, no
  logic. Validation happens in `fit`. Learned attributes end in `_`. A second
  `fit` discards all previous state.
- Mixins go left of `BaseEstimator`. Tags come from `__sklearn_tags__` and must be
  truthful. A parameter that shares a name with scikit-learn shares its meaning
  and default; if the meaning differs, the name differs (`max_depth` is tree
  depth, `max_relationship_depth` is hops between tables).
- Results are deterministic for a given `random_state`, independent of `n_jobs`
  and of the physical row order of the database tables.
- Nothing is densified, dropped or cast silently. Do what was asked or raise an
  informative error. Error messages and logs name tables, columns, relationships
  or expressions, and never include row values.
- Optional dependencies (pandas, Polars, PyArrow, RelBench, matplotlib) stay
  optional and lazily imported. `import sklink` must not import them.
- Public behavior changes need updated docstrings (NumPy style), documentation
  where relevant and a changelog fragment in `changelog.d/`.

## Testing policy

Tests exist to catch broken observable behavior, not to reach a count or a
coverage number. **Do not assume every function, class or branch needs a unit test.**

- Default to integration and end-to-end tests through the public API
  (`Database`, `fit`, `transform`, `predict`, the public checks), using the small
  synthetic databases from `sklink.datasets` and the real engine.
- Before adding any test, check whether an existing contract, end-to-end or
  integration test already fails when the behavior breaks. If it does, add
  nothing. If it does not, extend that test or its parametrization first.
- A new estimator is registered in the parametrized contract suites (scikit-learn
  checks and `sklink.utils.estimator_checks`) rather than given its own copies of
  those tests. Behavior every estimator must satisfy is written once as a check.
- A unit test is the exception and must be justified. It is acceptable only when
  at least one of these applies:

  | Code | When it applies |
  |---|---|
  | `numeric-kernel` | Delicate numeric or index code where a small error would not visibly change an integration result |
  | `persistent-format` | Parser or serializer of a public or persisted format, where unusual inputs do not occur in example data |
  | `error-message` | User-facing validation or error text with many branches not reachable cheaply from a full flow |
  | `regression` | A real past bug that is disproportionately expensive to reproduce at integration level (link the issue) |
  | `cost` | The only integration test that would cover the case takes more than a few seconds and the case matters |

- Every test under `tests/unit/` starts its docstring with the justification:

  ```python
  def test_prefix_sums_match_bruteforce():
      """Justification (numeric-kernel): off-by-one errors in block offsets shift
      the gain slightly and integration tests would still pass."""
  ```

- Not valid justifications: raising coverage, "each function should have a test",
  testing that a getter returns what was set, that a default equals the signature,
  or that a mock was called.
- Do not mock the project's own components. Fake only what is external and slow
  (network, clock).
- Delete a unit test once an integration test covers the same behavior.
- Test layout: `tests/contract/` (scikit-learn and relational checks, routing,
  interoperability with scikit-learn meta-estimators), `tests/e2e/` (user flows
  and predictive-quality checks with fixed margins), `tests/integration/` (engine
  against a naive oracle, leakage, determinism, persistence), `tests/unit/`
  (justified only; it does not mirror `src/`).

## Validation proportional to the change

Run commands from the repository root. The project is managed with `uv`; `nox`
defines the sessions CI runs. Example setup:

```powershell
uv sync --all-extras
```

- Every behavior change needs a test of its observable result, at the highest
  level where it can be reproduced at reasonable cost. For a bug fix, run the
  regression test before the fix and confirm it fails for the intended reason.
- Run the affected tests and adjacent flows, not the whole suite, while iterating:

```powershell
uv run pytest tests/e2e/test_package.py -k version
uv run pytest tests/integration -k guard
```

- Use small databases and few estimators. Seed every stochastic component and use
  `n_jobs=1` unless the test is about parallelism. Assert contracts and fixed
  margins, not exact unseeded scores or timings.
- Mark long-running tests `slow` and tests that need network access `network`.
  Neither runs by default; select them with `-m slow` or `-m network`.
- Do not remove assertions, add skips, mark tests flaky, loosen tolerances or
  widen `expected_failed_checks` to make a check pass. If a test is obsolete,
  explain why in the change.
- Lint and types for the files you changed, then the sessions before handing off
  a substantial change:

```powershell
uv run ruff check src tests
uv run ruff format --check src tests
uv run nox -s lint types
uv run nox -s tests-3.12
```

- The full Python matrix and the `tests_min`, `tests_no_extras`, `build` and `docs`
  sessions belong before merge or release or on explicit request, not after every
  edit. Run heavy sessions sequentially.
- For Markdown-only edits, check formatting, referenced paths and links; do not
  run the Python suite.
- For performance changes, measure before and after with the same seed, data and
  environment. Report measured results honestly, including regressions. The
  harness in `benchmarks/` (see its README) has its own dependency group,
  installed with `uv sync --group benchmarks`.

## Documentation changes

For documentation, plots and diagrams follow the [documentation workflow](.agents/references/documentation.md).

## Delivery and release boundaries

- Before declaring completion, review the final diff and verify the requested
  result. Report any validation you could not run.
- The handoff or PR states the problem, the resulting behavior, the exact checks
  run with their outcomes, checks not run, and remaining risks. Never claim an
  unrun check passed. List each unit test added with its justification code.
- Fill the AI assistance section of the pull request template: name the tool and
  the parts it produced. The human contributor reviews the change and ticks the
  review boxes; an agent never ticks them.
- Stage only intended paths and inspect the staged diff. Do not revert unrelated
  work, bypass hooks, force-push, publish or deploy without explicit authorization.
- Never commit credentials, local agent settings, logs or temporary artifacts.
- The package version comes from git tags (`hatch-vcs`); do not hard-code it.
  Release tags trigger publishing to PyPI and documentation deployment; creating
  or pushing a tag requires explicit authorization.

Keep this file concise and maintained with the commands and contracts it describes.
Add instructions for recurring project-specific mistakes; leave task history and
personal preferences out. Prefer links to authoritative repository files over duplication.
