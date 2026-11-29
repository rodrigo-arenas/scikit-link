"""The installed package exposes what a new user touches first."""

import os
import sys
from importlib.metadata import version

import pytest

import sklink


def test_version_matches_installed_metadata():
    assert sklink.__version__ == version("scikit-link")


@pytest.mark.parametrize(
    "thread_variable",
    ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"],
)
def test_show_versions_reports_every_dependency(capsys, monkeypatch, thread_variable):
    thread_variables = (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMBA_NUM_THREADS",
    )
    for name in thread_variables:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(thread_variable, "2")

    sklink.show_versions()

    report = capsys.readouterr().out
    for name in ("python", "scikit-link", "scikit-learn", "numpy", "duckdb", "polars"):
        assert f"{name}:" in report
    assert f"scikit-link: {sklink.__version__}" in report
    system = report.split("\nDependencies:", 1)[0]
    cpu_count = (
        os.process_cpu_count() if sys.version_info >= (3, 13) else os.cpu_count()
    )
    assert f"cpu_count: {cpu_count}" in system
    for name in thread_variables:
        expected = "2" if name == thread_variable else "not set"
        assert f"{name}: {expected}" in system
