"""Shared fixtures: small databases from ``sklink.utils._testing`` and a naive oracle.

Hypothesis profiles (TEST-14): ``ci`` is derandomized and keeps no example
database; ``dev`` is random. ``CI`` in the environment selects ``ci``;
``HYPOTHESIS_PROFILE`` overrides the choice.
"""

import os

# scikit-learn runs its array API check on NumPy only when SciPy's array API
# support is on, and SciPy reads this variable once, when it is imported. It must
# be set before anything imports SciPy (the noxfile may set it as well).
os.environ.setdefault("SCIPY_ARRAY_API", "1")
# Each pytest-xdist worker would otherwise start one OpenMP thread per core for
# scikit-learn's histogram gradient boosting, and the workers would fight over
# the cores (a 0.2 s test took 20 s with four workers). The OpenMP runtime reads
# the variable when it is loaded, so it is set before anything imports
# scikit-learn. Tests about parallelism use worker processes, not OpenMP.
if "PYTEST_XDIST_WORKER" in os.environ:
    os.environ.setdefault("OMP_NUM_THREADS", "1")

import datetime as dt
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pytest
from hypothesis import settings

from sklink import Database, Schema
from sklink.expressions import Aggregate, Attribute, Condition, Expression
from sklink.utils import _testing  # noqa: PLC2701

settings.register_profile("ci", derandomize=True, database=None, deadline=None)
settings.register_profile("dev", deadline=None)
settings.load_profile(
    os.environ.get("HYPOTHESIS_PROFILE", "ci" if os.environ.get("CI") else "dev")
)


@pytest.fixture(scope="session")
def shop_db() -> Database:
    """Static shop database (customers, orders, order_items, products)."""
    return _testing.make_shop_db()


@pytest.fixture(scope="session")
def temporal_db() -> Database:
    """The shop with declared time columns."""
    return _testing.make_temporal_db()


# ------------------------------------------------------------------ oracle
_EPOCH = dt.datetime(1970, 1, 1)


def _is_null(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float | np.floating):
        return bool(np.isnan(value))
    if isinstance(value, np.datetime64):
        return bool(np.isnat(value))
    return False


def _seconds(value: Any) -> float:
    if isinstance(value, np.datetime64):
        return float(value.astype("datetime64[ns]").astype(np.int64)) / 1e9
    if isinstance(value, dt.datetime):
        if value.tzinfo is not None:
            value = value.astimezone(dt.UTC).replace(tzinfo=None)
        return (value - _EPOCH).total_seconds()
    raise TypeError(type(value))


class NaiveOracle:
    """Row-by-row evaluation of expressions, written independently of the engine.

    Tables are kept as lists of row dictionaries (through pandas when it is
    installed, else from the NumPy columns directly) and every expression is
    evaluated per sample by following relationships one row at a time, so a
    mistake in the vectorized engine cannot be repeated here.
    """

    def __init__(
        self, tables: Mapping[str, Mapping[str, np.ndarray]], schema: Schema
    ) -> None:
        self.schema = schema
        self.rows: dict[str, list[dict[str, Any]]] = {}
        for name, columns in tables.items():
            names = list(columns)
            n = len(next(iter(columns.values())))
            self.rows[name] = [
                {c: self._scalar(columns[c][i]) for c in names} for i in range(n)
            ]

    @staticmethod
    def _scalar(value: Any) -> Any:
        if isinstance(value, np.datetime64):
            return None if np.isnat(value) else value.astype("datetime64[ns]")
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, float) and math.isnan(value):
            return None
        return value

    # ---------------------------------------------------------- visibility
    def _visible(self, table: str, row: dict[str, Any], cutoff: Any) -> bool:
        if cutoff is None:
            return True
        column = self.schema.table(table).time_column
        if column is None:
            return True
        value = row[column]
        return value is not None and _seconds(value) < cutoff

    def _reach(
        self, expression: Expression, entity: str, key: tuple[Any, ...], cutoff: Any
    ) -> tuple[str, list[dict[str, Any]]]:
        pk = self.schema.table(entity).primary_key
        assert pk is not None
        current = [
            r
            for r in self.rows[entity]
            if all(r[c] == k for c, k in zip(pk, key, strict=True))
            and self._visible(entity, r, cutoff)
        ]
        table = entity
        for hop in expression.path.hops:
            rel = self.schema.relationship(hop.relationship)
            if hop.direction == "to_many":
                target, mine, theirs = (
                    rel.child_table,
                    rel.parent_columns,
                    rel.child_columns,
                )
            else:
                target, mine, theirs = (
                    rel.parent_table,
                    rel.child_columns,
                    rel.parent_columns,
                )
            reached = []
            for row in current:
                if any(row[c] is None for c in mine):
                    continue
                for other in self.rows[target]:
                    if all(
                        other[t] == row[m] for m, t in zip(mine, theirs, strict=True)
                    ) and self._visible(target, other, cutoff):
                        reached.append(other)
            current, table = reached, target
        return table, current

    # ---------------------------------------------------------- conditions
    def _value(self, table: str, column: str, value: Any) -> Any:
        if value is None:
            return None
        semantic = self.schema.table(table).column(column).semantic_type
        if semantic == "datetime":
            return _seconds(value)
        if semantic in {"numeric", "boolean"}:
            return float(value)
        return value

    def _parent(
        self, table: str, row: dict[str, Any], relationship: str, cutoff: Any
    ) -> dict[str, Any] | None:
        """The visible parent row of ``row`` along ``relationship``, if any."""
        rel = self.schema.relationship(relationship)
        if any(row[c] is None for c in rel.child_columns):
            return None
        for other in self.rows[rel.parent_table]:
            if all(
                other[p] == row[c]
                for c, p in zip(rel.child_columns, rel.parent_columns, strict=True)
            ):
                return other if self._visible(rel.parent_table, other, cutoff) else None
        return None

    def _holds(
        self, table: str, row: dict[str, Any], condition: Condition, cutoff: Any
    ) -> bool:
        # A lookup reads the column on the parent row; no parent means null.
        current: dict[str, Any] | None = row
        for hop in condition.lookup.hops:
            assert current is not None
            current = self._parent(table, current, hop.relationship, cutoff)
            table = hop.target
            if current is None:
                return condition.op == "is_null"
        assert current is not None
        value = current[condition.column]
        if condition.op == "is_null":
            return value is None
        if condition.op == "not_null":
            return value is not None
        if value is None:
            return False
        semantic = self.schema.table(table).column(condition.column).semantic_type
        targets = (
            condition.value
            if isinstance(condition.value, tuple)
            else (condition.value,)
        )
        if semantic == "datetime":
            value = _seconds(value)
            targets = tuple(_seconds(t) for t in targets)
        elif semantic in {"numeric", "boolean"}:
            value = float(value)
            targets = tuple(float(t) for t in targets)
        target = targets[0]
        return {
            "==": lambda: value == target,
            "!=": lambda: value != target,
            "in": lambda: value in targets,
            "<": lambda: value < target,
            "<=": lambda: value <= target,
            ">": lambda: value > target,
            ">=": lambda: value >= target,
        }[condition.op]()

    # ---------------------------------------------------------- primitives
    @staticmethod
    def _quantile(values: Sequence[float], q: float) -> float:
        ordered = sorted(values)
        position = q * (len(ordered) - 1)
        low, high = math.floor(position), math.ceil(position)
        return ordered[low] + (ordered[high] - ordered[low]) * (position - low)

    def _aggregate(
        self, expression: Aggregate, table: str, rows: list[dict[str, Any]], cutoff: Any
    ) -> Any:
        if expression.window is not None:
            column = self.schema.table(table).time_column
            start = cutoff - expression.window.duration.total_seconds()
            rows = [
                r
                for r in rows
                if r[column] is not None and start <= _seconds(r[column]) < cutoff
            ]
        hits = [
            r
            for r in rows
            if all(self._holds(table, r, c, cutoff) for c in expression.where)
        ]
        name = expression.primitive
        if name == "count":
            return float(len(hits))
        if name == "exists":
            return float(bool(hits))
        if name == "proportion":
            return None if not rows else len(hits) / len(rows)
        column = expression.column
        assert column is not None
        values = [
            self._value(table, column, r[column]) for r in hits if r[column] is not None
        ]
        if name == "nunique":
            return float(len(set(values)))
        if name == "sum":
            return float(sum(values))
        if name == "any":
            return float(any(v > 0 for v in values))
        if not values:
            return None
        params = dict(expression.params)
        if name == "mean":
            return sum(values) / len(values)
        if name == "min":
            return min(values)
        if name == "max":
            return max(values)
        if name == "std":
            if len(values) < 2:
                return None
            mean = sum(values) / len(values)
            return math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))
        if name == "skew":
            count = len(values)
            if count < 3 or all(v == values[0] for v in values):
                return None
            mean = sum(values) / count
            m2 = sum((v - mean) ** 2 for v in values) / count
            m3 = sum((v - mean) ** 3 for v in values) / count
            return math.sqrt(count * (count - 1)) / (count - 2) * m3 / m2**1.5
        if name == "median":
            return self._quantile(values, 0.5)
        if name == "quantile":
            return self._quantile(values, float(params["q"]))
        if name == "all":
            return float(all(v > 0 for v in values))
        if name == "mode":
            counts = Counter(values)
            best = max(counts.values())
            return min(v for v, n in counts.items() if n == best)
        if name == "entropy":
            counts = Counter(values)
            total = sum(counts.values())
            return -sum(n / total * math.log(n / total) for n in counts.values())
        if name in {"last", "first", "trend"}:
            time_column = self.schema.table(table).time_column
            timed = [
                (_seconds(r[time_column]), self._value(table, column, r[column]))
                for r in hits
                if r[column] is not None and r[time_column] is not None
            ]
            if name == "trend":
                if len(timed) < 2:
                    return None
                days = [t / 86_400 for t, _ in timed]
                mean_t = sum(days) / len(days)
                mean_v = sum(v for _, v in timed) / len(timed)
                sxx = sum((t - mean_t) ** 2 for t in days)
                if sxx <= (1 / 86_400) ** 2:
                    return None
                sxy = sum(
                    (t - mean_t) * (v - mean_v)
                    for t, (_, v) in zip(days, timed, strict=True)
                )
                return sxy / sxx
            if not timed:
                return None
            # The latest (or earliest) row; the smallest value among ties.
            sign = -1 if name == "last" else 1
            return min(timed, key=lambda tv: (sign * tv[0], tv[1]))[1]
        if name == "time_since_last":
            return (cutoff - max(values)) / 86_400
        if name == "time_since_first":
            return (cutoff - min(values)) / 86_400
        raise NotImplementedError(name)

    # -------------------------------------------------------------- public
    def evaluate(
        self,
        expression: Expression,
        entity: str,
        keys: Sequence[tuple[Any, ...]],
        cutoffs: Sequence[Any] | None = None,
    ) -> list[Any]:
        """One value per sample: a float, a category label, or ``None``.

        ``cutoffs`` (``datetime64`` per sample) switches on temporal mode.
        """
        out = []
        for i, key in enumerate(keys):
            cutoff = None if cutoffs is None else _seconds(np.datetime64(cutoffs[i]))
            table, rows = self._reach(expression, entity, tuple(key), cutoff)
            if isinstance(expression, Attribute):
                if not rows or rows[0][expression.column] is None:
                    out.append(None)
                else:
                    out.append(
                        self._value(
                            table, expression.column, rows[0][expression.column]
                        )
                    )
            else:
                assert isinstance(expression, Aggregate)
                out.append(self._aggregate(expression, table, rows, cutoff))
        return out


def expected_column(
    values: Sequence[Any], categories: np.ndarray | None = None
) -> np.ndarray:
    """Oracle values as the ``float64`` column an estimator emits.

    Category labels become their position in ``categories``; missing values
    and labels outside the vocabulary become ``NaN``.
    """
    out = np.full(len(values), np.nan)
    labels = None if categories is None else list(categories.tolist())
    for i, value in enumerate(values):
        if value is None:
            continue
        if labels is not None:
            out[i] = labels.index(value) if value in labels else np.nan
        else:
            out[i] = float(value)
    return out


@pytest.fixture
def oracle():
    """Factory: ``oracle(tables, schema)`` returns a :class:`NaiveOracle`."""
    return NaiveOracle


@pytest.fixture
def expected():
    """The :func:`expected_column` helper."""
    return expected_column
