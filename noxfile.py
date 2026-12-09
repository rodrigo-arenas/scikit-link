"""Automation sessions. Run `uv run nox -l` to list them.

Sessions install from `uv.lock`, so local runs and CI use the same versions.
`tests_min` and `tests_nightly` resolve on purpose against the package indexes.
"""

import os
import shutil
import sys
from pathlib import Path

import nox

nox.needs_version = ">=2025.2.9"
nox.options.default_venv_backend = "uv"
nox.options.sessions = ["lint", "types", "tests"]
nox.options.reuse_existing_virtualenvs = True

PYTHONS = ["3.12", "3.13", "3.14", "3.15"]
MIN_PYTHON = PYTHONS[0]
ROOT = Path(__file__).parent
DOCS = ROOT / "docs"
# Optional dependencies, as named in [project.optional-dependencies].
EXTRAS = ["pandas", "polars", "pyarrow"]
# Libraries tested by tests_ecosystem, outside the lock file and its groups.
ECOSYSTEM = ["shap", "skops", "skrub"]
NIGHTLY_WHEELS = "https://pypi.anaconda.org/scientific-python-nightly-wheels/simple"
# Informative only: duckdb publishes no free-threaded wheel yet and is built
# from source. Optional dependencies are left out.
FREE_THREADED_PYTHON = "3.14t"
GIL_CHECK = """
import sys
import sklink.cluster, sklink.ensemble, sklink.feature_extraction
import sklink.inspection, sklink.tree
sys.exit("The GIL is enabled." if sys._is_gil_enabled() else None)
"""
NO_EXTRAS_CHECK = """
import importlib.util, sys
found = [name for name in sys.argv[1:] if importlib.util.find_spec(name)]
sys.exit(f"Optional dependencies are installed: {found}" if found else None)
"""


def sync(session: nox.Session, *groups: str, extras: bool = False) -> None:
    """Install the project and the given dependency groups from the lock file.

    The project is always reinstalled: its version comes from git, so a reused
    environment would otherwise report the version of an older commit.
    """
    args = ["uv", "sync", "--locked", "--no-default-groups"]
    args += ["--reinstall-package", "scikit-link"]
    for group in groups:
        args += ["--group", group]
    if extras:
        args.append("--all-extras")
    session.run_install(
        *args,
        f"--python={session.virtualenv.location}",
        env={"UV_PROJECT_ENVIRONMENT": session.virtualenv.location},
    )


@nox.session(python=MIN_PYTHON)
def lint(session: nox.Session) -> None:
    """Ruff, spelling, workflow audit and the unit-test justification guard."""
    sync(session, "lint")
    session.run("ruff", "check", ".")
    session.run("ruff", "format", "--check", ".")
    session.run("codespell")
    session.run("zizmor", "--offline", ".github")
    session.run("python", "tools/check_unit_test_justification.py")


@nox.session(python=MIN_PYTHON)
def types(session: nox.Session) -> None:
    """Static type checking with mypy in strict mode."""
    # The package imports pytest and the optional table libraries lazily; mypy
    # needs them installed to check those calls against their real types.
    sync(session, "types", "test", extras=True)
    session.run("mypy")


@nox.session(python=PYTHONS)
def tests(session: nox.Session) -> None:
    """Test suite with every optional dependency installed."""
    sync(session, "test", extras=True)
    session.run("pytest", "--cov", "--cov-report=term", *session.posargs)


@nox.session(python=MIN_PYTHON)
def tests_browser(session: nox.Session) -> None:
    """Browser tests of sklink.plotting figures in Chromium, through Playwright."""
    sync(session, "test", "browser", extras=True)
    # SKLINK_CHROMIUM points the tests at a Chromium that is already installed.
    if not os.environ.get("SKLINK_CHROMIUM"):
        install = ["playwright", "install", "chromium"]
        if sys.platform == "linux" and os.environ.get("CI"):
            install.insert(2, "--with-deps")  # system libraries of Chromium
        session.run(*install)
    session.run(
        "pytest",
        "tests/e2e/test_plotting_browser.py",
        *session.posargs,
        env={"SKLINK_REQUIRE_BROWSER": "1"},
    )


@nox.session(python=MIN_PYTHON)
def tests_no_extras(session: nox.Session) -> None:
    """Test suite with only the required dependencies, and without Numba.

    Numba is a dependency, but where it has no wheels (Intel macOS, a Python
    it does not support yet) it is not installed: the NumPy loops must work
    alone.
    """
    sync(session, "test")
    session.run_install(
        "uv",
        "pip",
        "uninstall",
        "numba",
        "llvmlite",
        f"--python={session.virtualenv.location}",
    )
    # The session proves nothing if a test dependency pulls an extra in.
    session.run("python", "-c", NO_EXTRAS_CHECK, *EXTRAS, "numba")
    session.run("pytest", *session.posargs)


@nox.session(python=FREE_THREADED_PYTHON)
def tests_free_threaded(session: nox.Session) -> None:
    """Test suite on free-threaded Python, with only the required dependencies."""
    sync(session, "test")
    # An extension module not marked as free-threading safe turns the GIL back
    # on when it is imported. The estimators must not need one.
    session.run("python", "-c", GIL_CHECK)
    # duckdb is not marked yet; it only reads the bundled datasets. Keep the GIL
    # off for it too, or the suite would run with the GIL.
    session.run("pytest", *session.posargs, env={"PYTHON_GIL": "0"})


# A fresh environment: an existing one would keep newer versions that still
# satisfy the lower bounds.
@nox.session(python=MIN_PYTHON, reuse_venv=False)
def tests_min(session: nox.Session) -> None:
    """Test suite against the lowest versions allowed by pyproject.toml."""
    session.run_install(
        "uv",
        "pip",
        "install",
        "--resolution=lowest-direct",
        f"--editable=.[{','.join(EXTRAS)}]",
        "--group=test",
        f"--python={session.virtualenv.location}",
    )
    session.run("uv", "pip", "list", f"--python={session.virtualenv.location}")
    session.run("pytest", *session.posargs)


@nox.session(python=PYTHONS[-1])
def tests_nightly(session: nox.Session) -> None:
    """Contract suite and the callback of the live figure against the development
    version of scikit-learn."""
    sync(session, "test", extras=True)
    session.run_install(
        "uv",
        "pip",
        "install",
        "--pre",
        "--upgrade-package=scikit-learn",
        f"--extra-index-url={NIGHTLY_WHEELS}",
        "scikit-learn",
        f"--python={session.virtualenv.location}",
    )
    session.run("python", "-c", "import sklearn; print(sklearn.__version__)")
    session.run(
        "pytest",
        "tests/contract",
        "tests/integration/test_plotting_fit.py",
        *session.posargs,
    )


@nox.session(python=MIN_PYTHON)
def tests_ecosystem(session: nox.Session) -> None:
    """Interoperability tests with libraries outside the lock file (skops, skrub,
    SHAP), at their latest releases; without them those tests are skipped."""
    sync(session, "test", extras=True)
    session.run_install(
        "uv",
        "pip",
        "install",
        *ECOSYSTEM,
        f"--python={session.virtualenv.location}",
    )
    # The tests skip when an import fails: a broken release must fail here.
    session.run("python", "-c", "import shap, skops.io, skrub")
    session.run(
        "pytest",
        "tests/contract/test_interoperability.py",
        "tests/integration/test_database_persistence.py",
        *session.posargs,
    )


@nox.session(python=MIN_PYTHON)
def docs(session: nox.Session) -> None:
    """Generate the API reference and build the site (needs Node.js)."""
    sync(session, "docs")
    session.run("python", "docs/scripts/build_api.py")
    with session.chdir(DOCS):
        session.run("npm", "ci", external=True)
        session.run("npm", "run", "docs:build:all", external=True)


@nox.session(python=MIN_PYTHON)
def docs_examples(session: nox.Session) -> None:
    """Run the examples of the README and the docs and compare their output.

    Pass pages to check only those, or `--update` to rewrite the output blocks.
    """
    sync(session, "docs", extras=True)
    session.run("python", "docs/scripts/check_examples.py", *session.posargs)


@nox.session(python=MIN_PYTHON)
def build(session: nox.Session) -> None:
    """Build sdist and wheel, validate metadata and smoke-test the wheel."""
    dist = ROOT / "dist"
    shutil.rmtree(dist, ignore_errors=True)
    session.run("uv", "build", external=True)
    artifacts = sorted(str(path) for path in dist.glob("scikit_link-*"))
    session.run("uvx", "twine", "check", "--strict", *artifacts, external=True)
    wheel = next(path for path in artifacts if path.endswith(".whl"))
    session.run_install(
        "uv", "pip", "install", wheel, f"--python={session.virtualenv.location}"
    )
    session.run("python", "-c", "import sklink; sklink.show_versions()")
