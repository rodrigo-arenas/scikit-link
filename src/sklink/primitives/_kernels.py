"""Reference NumPy implementations of the built-in primitives.

Every kernel receives the rows reached through a path, already filtered by
visibility and by the ``where`` conditions, as ``group`` (sorted group index of
each row) and ``values`` (``float64``; categorical codes for categorical
columns; missing values already removed). It returns the result per group and a
mask of missing results.
"""

from collections.abc import Mapping
from statistics import mean
from typing import Any

import numpy as np
import numpy.typing as npt

from sklink.primitives._registry import KernelContext, Primitive, register_primitive

__all__: list[str] = []

Result = tuple[npt.NDArray[np.float64], npt.NDArray[np.bool_]]
_SECONDS_PER_DAY = 86_400.0


def _counts(group: np.ndarray, n_groups: int) -> npt.NDArray[np.float64]:
    return np.bincount(group, minlength=n_groups).astype(np.float64)


def _segments(group: np.ndarray, n_groups: int) -> tuple[np.ndarray, np.ndarray]:
    """Start of each non-empty segment and the groups that own them."""
    if group.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    change = np.flatnonzero(group[1:] != group[:-1]) + 1
    starts = np.concatenate(([0], change))
    return starts, group[starts]


def _count(
    group: np.ndarray,
    values: Any,
    n: int,
    params: Mapping[str, Any],
    ctx: KernelContext,
) -> Result:
    return _counts(group, n), np.zeros(n, dtype=bool)


def _exists(
    group: np.ndarray,
    values: Any,
    n: int,
    params: Mapping[str, Any],
    ctx: KernelContext,
) -> Result:
    return (_counts(group, n) > 0).astype(np.float64), np.zeros(n, dtype=bool)


def _proportion(
    group: np.ndarray,
    values: Any,
    n: int,
    params: Mapping[str, Any],
    ctx: KernelContext,
) -> Result:
    total = _counts(ctx.all_group, n)
    hits = _counts(group, n)
    missing = total == 0
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(missing, np.nan, hits / np.where(missing, 1.0, total))
    return out, missing


def _sum(
    group: np.ndarray,
    values: np.ndarray,
    n: int,
    params: Mapping[str, Any],
    ctx: KernelContext,
) -> Result:
    return np.bincount(group, weights=values, minlength=n), np.zeros(n, dtype=bool)


def _mean(
    group: np.ndarray,
    values: np.ndarray,
    n: int,
    params: Mapping[str, Any],
    ctx: KernelContext,
) -> Result:
    count = _counts(group, n)
    total = np.bincount(group, weights=values, minlength=n)
    missing = count == 0
    out = np.full(n, np.nan)
    out[~missing] = total[~missing] / count[~missing]
    # A finite group's sum may overflow even though its mean is representable.
    # Keep the fast result for ordinary groups and for actual infinite inputs.
    for owner in np.flatnonzero(np.isinf(total)):
        start = np.searchsorted(group, owner)
        readings = values[start : start + int(count[owner])]
        if np.isfinite(readings).all():
            out[owner] = mean(map(float, readings))
    return out, missing


def _reduce(ufunc: np.ufunc, group: np.ndarray, values: np.ndarray, n: int) -> Result:
    out = np.full(n, np.nan)
    missing = np.ones(n, dtype=bool)
    starts, owners = _segments(group, n)
    if starts.size:
        out[owners] = ufunc.reduceat(values, starts)
        missing[owners] = False
    return out, missing


def _min(
    group: np.ndarray,
    values: np.ndarray,
    n: int,
    params: Mapping[str, Any],
    ctx: KernelContext,
) -> Result:
    return _reduce(np.minimum, group, values, n)


def _max(
    group: np.ndarray,
    values: np.ndarray,
    n: int,
    params: Mapping[str, Any],
    ctx: KernelContext,
) -> Result:
    return _reduce(np.maximum, group, values, n)


def _centered_std(
    group: np.ndarray,
    values: np.ndarray,
    starts: np.ndarray,
    lengths: np.ndarray,
    count: np.ndarray,
    missing: np.ndarray,
) -> np.ndarray:
    """Two-pass sample deviation in the group's local coordinates."""
    centered = np.repeat(values[starts], lengths)
    np.subtract(values, centered, out=centered)
    mean = np.bincount(group, weights=centered, minlength=count.size).astype(
        np.float64, copy=False
    )
    np.divide(mean, count, out=mean, where=count > 0)
    centered -= mean[group]
    np.square(centered, out=centered)
    squares = np.bincount(group, weights=centered, minlength=count.size)
    out = np.full(count.size, np.nan)
    out[~missing] = np.sqrt(squares[~missing] / (count[~missing] - 1))
    return out


def _std(
    group: np.ndarray,
    values: np.ndarray,
    n: int,
    params: Mapping[str, Any],
    ctx: KernelContext,
) -> Result:
    count = _counts(group, n)
    missing = count < 2
    starts, occupied = _segments(group, n)
    lengths = np.diff(np.append(starts, group.size))
    try:
        with np.errstate(over="raise", under="raise", invalid="raise"):
            out = _centered_std(group, values, starts, lengths, count, missing)
        # bincount can accumulate infinity without signaling overflow.
        if not np.isinf(out).any():
            return out, missing
    except FloatingPointError:
        pass  # Retry in bounded coordinates below.

    # In this range binary64 has room both to square a one-ulp difference
    # and to accumulate squared differences over an intp-sized group.
    magnitudes = np.maximum.reduceat(np.abs(values), starts)
    extreme = (lengths > 1) & (
        (magnitudes > 2.0**400) | ((magnitudes > 0) & (magnitudes < 2.0**-400))
    )
    scaled_groups = occupied[extreme]
    exponents = np.frexp(magnitudes[extreme])[1]
    if scaled_groups.size:
        selected = np.repeat(extreme, lengths)
        values = values.copy()
        # A power of two preserves adjacent large readings. Tiny readings
        # beside huge ones may round to zero relative to the group scale.
        with np.errstate(under="ignore"):
            values[selected] = np.ldexp(
                values[selected], -np.repeat(exponents, lengths[extreme])
            )
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        out = _centered_std(group, values, starts, lengths, count, missing)
        # The result itself may be subnormal or exceed the float64 range.
        out[scaled_groups] = np.ldexp(out[scaled_groups], exponents)
    return out, missing


def _skew(
    group: np.ndarray,
    values: np.ndarray,
    n: int,
    params: Mapping[str, Any],
    ctx: KernelContext,
) -> Result:
    """Return the adjusted sample skewness, as ``scipy.stats.skew(..., bias=False)``."""
    count = _counts(group, n)
    out = np.full(n, np.nan)
    if group.size == 0:
        return out, np.ones(n, dtype=bool)
    starts, _ = _segments(group, n)
    lengths = np.diff(np.append(starts, group.size))
    # Local coordinates: subtract each group's first value, then its mean,
    # so a large shared offset does not cost precision.
    centered = np.repeat(values[starts], lengths)
    np.subtract(values, centered, out=centered)
    safe = np.where(count > 0, count, 1.0)
    centered -= (np.bincount(group, weights=centered, minlength=n) / safe)[group]
    m2 = np.bincount(group, weights=centered**2, minlength=n) / safe
    m3 = np.bincount(group, weights=centered**3, minlength=n) / safe
    # Fewer than 3 rows, or no spread at all, has no defined skewness.
    defined = (count >= 3) & (m2 > 0)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        adjust = np.sqrt(count * (count - 1.0)) / np.maximum(count - 2.0, 1.0)
        out[defined] = adjust[defined] * m3[defined] / m2[defined] ** 1.5
    return out, ~defined


def _sorted_by_group_value(
    group: np.ndarray, values: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    order = np.lexsort((values, group))
    return group[order], values[order]


def _nunique(
    group: np.ndarray,
    values: np.ndarray,
    n: int,
    params: Mapping[str, Any],
    ctx: KernelContext,
) -> Result:
    if group.size == 0:
        return np.zeros(n), np.zeros(n, dtype=bool)
    g, v = _sorted_by_group_value(group, values)
    new = np.ones(g.size, dtype=bool)
    new[1:] = (g[1:] != g[:-1]) | (v[1:] != v[:-1])
    return np.bincount(g[new], minlength=n).astype(np.float64), np.zeros(n, dtype=bool)


def _mode(
    group: np.ndarray,
    values: np.ndarray,
    n: int,
    params: Mapping[str, Any],
    ctx: KernelContext,
) -> Result:
    out = np.full(n, np.nan)
    missing = np.ones(n, dtype=bool)
    if group.size == 0:
        return out, missing
    # Category values are nonnegative integer codes. A dense histogram costs
    # at most one counter per reached row here. Sparse or high-cardinality
    # columns keep the sort-based path.
    width = int(values.max()) + 1
    if n * width <= group.size:
        slots = values.astype(np.intp)
        slots += group * width
        counts = np.bincount(slots, minlength=n * width).reshape(n, width)
        modes = counts.argmax(axis=1)  # smallest code wins a tie
        missing = counts[np.arange(n), modes] == 0
        out[~missing] = modes[~missing]
        return out, missing
    g, v = _sorted_by_group_value(group, values)
    new = np.ones(g.size, dtype=bool)
    new[1:] = (g[1:] != g[:-1]) | (v[1:] != v[:-1])
    starts = np.flatnonzero(new)
    run_g, run_v = g[starts], v[starts]
    run_n = np.diff(np.append(starts, g.size))
    # Runs are already grouped. Only codes with the maximum count are
    # eligible, and the smallest of those wins a tie.
    group_starts, owners = _segments(run_g, n)
    max_counts = np.maximum.reduceat(run_n, group_starts)
    runs_per_group = np.diff(np.append(group_starts, run_n.size))
    candidates = np.where(run_n == np.repeat(max_counts, runs_per_group), run_v, np.inf)
    out[owners] = np.minimum.reduceat(candidates, group_starts)
    missing[owners] = False
    return out, missing


def _quantile_at(group: np.ndarray, values: np.ndarray, n: int, q: float) -> Result:
    out = np.full(n, np.nan)
    missing = np.ones(n, dtype=bool)
    if group.size == 0:
        return out, missing
    g, v = _sorted_by_group_value(group, values)
    count = np.bincount(g, minlength=n)
    offsets = np.concatenate(([0], np.cumsum(count)))
    present = np.flatnonzero(count)
    pos = q * (count[present] - 1)
    lo = np.floor(pos).astype(np.int64)
    hi = np.ceil(pos).astype(np.int64)
    base = offsets[present]
    lo_v, hi_v = v[base + lo], v[base + hi]
    out[present] = lo_v + (hi_v - lo_v) * (pos - lo)
    missing[present] = False
    return out, missing


def _median(
    group: np.ndarray,
    values: np.ndarray,
    n: int,
    params: Mapping[str, Any],
    ctx: KernelContext,
) -> Result:
    return _quantile_at(group, values, n, 0.5)


def _quantile(
    group: np.ndarray,
    values: np.ndarray,
    n: int,
    params: Mapping[str, Any],
    ctx: KernelContext,
) -> Result:
    q = float(params["q"])
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"quantile needs 0 <= q <= 1, got {q}.")
    return _quantile_at(group, values, n, q)


def _any(
    group: np.ndarray,
    values: np.ndarray,
    n: int,
    params: Mapping[str, Any],
    ctx: KernelContext,
) -> Result:
    hits = np.bincount(group, weights=(values > 0).astype(np.float64), minlength=n)
    return (hits > 0).astype(np.float64), np.zeros(n, dtype=bool)


def _all(
    group: np.ndarray,
    values: np.ndarray,
    n: int,
    params: Mapping[str, Any],
    ctx: KernelContext,
) -> Result:
    count = _counts(group, n)
    hits = np.bincount(group, weights=(values > 0).astype(np.float64), minlength=n)
    missing = count == 0
    out = np.where(missing, np.nan, (hits == count).astype(np.float64))
    return out, missing


def _entropy(
    group: np.ndarray,
    values: np.ndarray,
    n: int,
    params: Mapping[str, Any],
    ctx: KernelContext,
) -> Result:
    out = np.full(n, np.nan)
    missing = np.ones(n, dtype=bool)
    if group.size == 0:
        return out, missing
    width = int(values.max()) + 1
    if n * width <= group.size:
        # Only occupied slots contribute. Reading them in ascending order
        # preserves the group/code summation order of the sorted runs.
        slots = values.astype(np.intp)
        slots += group * width
        counts = np.bincount(slots, minlength=n * width)
        occupied = np.flatnonzero(counts)
        run_g = occupied // width
        run_n = counts[occupied].astype(np.float64)
    else:
        g, v = _sorted_by_group_value(group, values)
        new = np.ones(g.size, dtype=bool)
        new[1:] = (g[1:] != g[:-1]) | (v[1:] != v[:-1])
        starts = np.flatnonzero(new)
        run_g = g[starts]
        run_n = np.diff(np.append(starts, g.size)).astype(np.float64)
    total = np.bincount(run_g, weights=run_n, minlength=n)
    p = run_n / total[run_g]
    ent = np.bincount(run_g, weights=-p * np.log(p), minlength=n)
    present = total > 0
    out[present] = ent[present]
    missing[present] = False
    return out, missing


def _time_since(last: bool):  # type: ignore[no-untyped-def]
    def kernel(
        group: np.ndarray,
        values: np.ndarray,
        n: int,
        params: Mapping[str, Any],
        ctx: KernelContext,
    ) -> Result:
        if ctx.cutoff_seconds is None:
            raise ValueError("time_since primitives need temporal mode (time=...).")
        extreme, missing = _reduce(np.maximum if last else np.minimum, group, values, n)
        out = (ctx.cutoff_seconds - extreme) / _SECONDS_PER_DAY
        out[missing] = np.nan
        return out, missing

    return kernel


def _row_seconds(ctx: KernelContext, name: str) -> np.ndarray:
    if ctx.row_seconds is None:
        raise ValueError(
            f"{name} needs temporal mode (time=...) and a time column on the "
            "aggregated table."
        )
    return ctx.row_seconds


def _at_time_extreme(latest: bool):  # type: ignore[no-untyped-def]
    def kernel(
        group: np.ndarray,
        values: np.ndarray,
        n: int,
        params: Mapping[str, Any],
        ctx: KernelContext,
    ) -> Result:
        seconds = _row_seconds(ctx, "last" if latest else "first")
        times = ctx.row_time_ns
        if times is None:
            # Backends supplying only row_seconds can include unknown times.
            times = seconds
            known = ~np.isnan(times)
            if not known.all():
                group, values, times = group[known], values[known], times[known]
        if group.size == 0:
            return np.full(n, np.nan), np.ones(n, dtype=bool)
        # Groups are already contiguous. Reduce to their extreme time first
        # and resolve ties only among the rows at that time.
        starts, owners = _segments(group, n)
        extreme = np.empty(n, dtype=times.dtype)
        reducer = np.maximum if latest else np.minimum
        extreme[owners] = reducer.reduceat(times, starts)
        tied = times == extreme[group]
        return _reduce(np.minimum, group[tied], values[tied], n)

    return kernel


def _trend(
    group: np.ndarray,
    values: np.ndarray,
    n: int,
    params: Mapping[str, Any],
    ctx: KernelContext,
) -> Result:
    seconds = _row_seconds(ctx, "trend")
    known = ~np.isnan(seconds)
    group, values = group[known], values[known]
    days = seconds[known] / _SECONDS_PER_DAY
    count = _counts(group, n)
    safe = np.where(count > 0, count, 1.0)
    # Centre on each group's means: days since the epoch are large numbers.
    mean_t = np.bincount(group, weights=days, minlength=n) / safe
    mean_v = np.bincount(group, weights=values, minlength=n) / safe
    dt = days - mean_t[group]
    dv = values - mean_v[group]
    sxx = np.bincount(group, weights=dt * dt, minlength=n)
    sxy = np.bincount(group, weights=dt * dv, minlength=n)
    # Rows less than a second apart in total carry no trend.
    missing = (count < 2) | (sxx <= (1.0 / _SECONDS_PER_DAY) ** 2)
    out = np.full(n, np.nan)
    out[~missing] = sxy[~missing] / sxx[~missing]
    return out, missing


_NUM = frozenset({"numeric"})
_ROWS = frozenset({"rows"})
_BUILTINS: list[tuple[Primitive, Any]] = [
    (Primitive("count", _ROWS, "numeric", "zero", True), _count),
    (Primitive("exists", _ROWS, "boolean", "false", True), _exists),
    (
        Primitive("proportion", _ROWS, "numeric", "missing", True, needs_where=True),
        _proportion,
    ),
    (Primitive("sum", _NUM, "numeric", "zero", True), _sum),
    (
        Primitive(
            "mean", frozenset({"numeric", "boolean"}), "numeric", "missing", True
        ),
        _mean,
    ),
    (Primitive("min", _NUM, "numeric", "missing", False), _min),
    (Primitive("max", _NUM, "numeric", "missing", False), _max),
    (Primitive("std", _NUM, "numeric", "missing", False), _std),
    (Primitive("median", _NUM, "numeric", "missing", False), _median),
    (Primitive("skew", _NUM, "numeric", "missing", False), _skew),
    (
        Primitive("quantile", _NUM, "numeric", "missing", False, params=("q",)),
        _quantile,
    ),
    (
        Primitive(
            "nunique",
            frozenset({"categorical", "id", "numeric"}),
            "numeric",
            "zero",
            False,
        ),
        _nunique,
    ),
    (Primitive("mode", frozenset({"categorical"}), "same", "missing", False), _mode),
    (
        Primitive("entropy", frozenset({"categorical"}), "numeric", "missing", False),
        _entropy,
    ),
    (Primitive("any", frozenset({"boolean"}), "boolean", "false", False), _any),
    (Primitive("all", frozenset({"boolean"}), "boolean", "missing", False), _all),
    (
        Primitive(
            "time_since_last",
            frozenset({"datetime"}),
            "numeric",
            "missing",
            False,
            requires_time=True,
        ),
        _time_since(True),
    ),
    (
        Primitive(
            "time_since_first",
            frozenset({"datetime"}),
            "numeric",
            "missing",
            False,
            requires_time=True,
        ),
        _time_since(False),
    ),
    (
        Primitive(
            "last",
            frozenset({"numeric", "categorical", "boolean"}),
            "same",
            "missing",
            False,
            requires_time=True,
        ),
        _at_time_extreme(True),
    ),
    (
        Primitive(
            "first",
            frozenset({"numeric", "categorical", "boolean"}),
            "same",
            "missing",
            False,
            requires_time=True,
        ),
        _at_time_extreme(False),
    ),
    (
        Primitive("trend", _NUM, "numeric", "missing", False, requires_time=True),
        _trend,
    ),
]

for _primitive, _kernel in _BUILTINS:
    register_primitive(_primitive, backends={"numpy": _kernel}, overwrite=True)
