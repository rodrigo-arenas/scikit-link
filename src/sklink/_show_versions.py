"""Environment report used in bug reports."""

import os
import platform
import sys
from importlib.metadata import PackageNotFoundError, version

_REQUIRED = ("scikit-link", "scikit-learn", "numpy", "scipy", "narwhals", "duckdb")
_OPTIONAL = ("pandas", "polars", "pyarrow", "numba")


def _installed_version(distribution: str) -> str | None:
    try:
        return version(distribution)
    except PackageNotFoundError:
        return None


def show_versions() -> None:
    """Print package versions, the platform, CPU count and thread settings.

    Paste the output into bug reports. Optional dependencies that are not
    installed are listed as ``not installed``. No dependencies are imported to
    build the report: versions are read from the installed package metadata.
    CPU availability and the OpenMP, BLAS and Numba thread environment variables
    are included to help diagnose oversubscription. Unset variables are listed
    as ``not set``.

    Examples
    --------
    >>> import sklink
    >>> sklink.show_versions()  # doctest: +ELLIPSIS
    System:
    ...
    """
    if sys.version_info >= (3, 13):
        cpu_count = os.process_cpu_count()
    else:
        cpu_count = os.cpu_count()
    rows = [
        ("python", sys.version.replace("\n", " ")),
        ("platform", platform.platform()),
        ("cpu_count", str(cpu_count)),
    ]
    rows.extend(
        (name, os.environ.get(name, "not set"))
        for name in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMBA_NUM_THREADS",
        )
    )
    print("System:")
    for name, value in rows:
        print(f"{name:>20}: {value}")

    print("\nDependencies:")
    for name in _REQUIRED:
        print(f"{name:>14}: {_installed_version(name) or 'not installed'}")

    print("\nOptional dependencies:")
    for name in _OPTIONAL:
        print(f"{name:>14}: {_installed_version(name) or 'not installed'}")
