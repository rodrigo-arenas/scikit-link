"""A-ENG-1 and A-EXP-2: the engine and the featurizer agree with a naive oracle.

The oracle (``tests/conftest.py``) follows relationships one row at a time in
plain Python; it shares no code with the vectorized engine. Every default
primitive, the optional ones (``median``, ``quantile``, ``entropy``,
``proportion``, ``first``) and every condition operator are compared on small databases
with the edge cases of PRIM-04 to PRIM-06: entities without children,
all-missing columns, mode ties, a single row for ``std``, duplicated and unknown
keys, composite keys, a three-hop path through a dimension and temporal mode
with windows.
"""

import numpy as np
import pytest

from sklink import Database
from sklink.engine import Population, Visibility, get_backend
from sklink.expressions import parse
from sklink.feature_extraction import RelationalFeaturizer
from sklink.utils._testing import export_tables, make_shop_tables  # noqa: PLC2701

DEFAULT_PRIMITIVES = {
    "count",
    "exists",
    "sum",
    "mean",
    "min",
    "max",
    "std",
    "nunique",
    "mode",
    "proportion",
    "any",
    "all",
}
# Every customer, a duplicated one and a key that is not in the table.
KEYS = [1, 2, 3, 4, 5, 6, 7, 8, 3, 3, 99]


def object_X(*columns):
    X = np.empty((len(columns[0]), len(columns)), dtype=object)
    for j, column in enumerate(columns):
        X[:, j] = list(column)
    return X


def assert_matches_oracle(featurizer, X, keys, cutoffs, oracle, expected):
    out = featurizer.transform(X)
    assert out.shape == (len(keys), len(featurizer.expressions_))
    for j, expression in enumerate(featurizer.expressions_):
        values = oracle.evaluate(expression, featurizer.entity, keys, cutoffs)
        categories = (
            featurizer.categories_[expression.name]
            if featurizer.categorical_features_[j]
            else None
        )
        np.testing.assert_allclose(
            out[:, j],
            expected(values, categories),
            rtol=1e-9,
            atol=0,
            equal_nan=True,
            err_msg=expression.name,
        )


def test_default_featurizer_matches_oracle_static(shop_db, oracle, expected):
    """A-ENG-1: every default expression, static mode, duplicated and unknown keys."""
    featurizer = RelationalFeaturizer(
        shop_db,
        entity="customers",
        key=0,
        max_relationship_depth=3,
        handle_unknown_entity="empty",
    )
    X = np.array(KEYS).reshape(-1, 1)
    featurizer.fit(X)

    primitives = {getattr(e, "primitive", None) for e in featurizer.expressions_}
    assert primitives >= DEFAULT_PRIMITIVES
    names = list(featurizer.get_feature_names_out())
    # Three hops, the last one through the products dimension.
    assert "mean(orders.order_items.products.price)" in names
    assert "count(orders[channel == 'web'])" in names
    assert not any("time_since" in n for n in names)
    assert_matches_oracle(
        featurizer,
        X,
        [(k,) for k in KEYS],
        None,
        oracle(export_tables(shop_db), shop_db.schema),
        expected,
    )


def test_default_featurizer_matches_oracle_temporal(temporal_db, oracle, expected):
    """A-ENG-1: temporal mode with windows, ``time_since_*`` and row visibility.

    Cutoffs differ per sample, the same customer appears with two cutoffs, one
    cutoff equals the date of an order (strictly before is visible), one
    customer signs up after most cutoffs and one order has no date.
    """
    keys = [*KEYS, 1, 8]
    cutoffs = np.array(
        [
            "2020-07-01",
            "2020-07-01",
            "2020-04-01",
            "2020-07-01",
            "2020-12-31",
            "2020-07-01",
            "2020-07-01",
            "2020-07-01",
            "2020-09-10",
            "2020-07-01",
            "2020-07-01",
            "2020-03-01",
            "2021-06-01",
        ],
        dtype="datetime64[ns]",
    )
    X = object_X(keys, cutoffs)
    featurizer = RelationalFeaturizer(
        temporal_db,
        entity="customers",
        key=0,
        time=1,
        windows=["30d", "90d"],
        max_relationship_depth=3,
        handle_unknown_entity="empty",
    ).fit(X)

    names = list(featurizer.get_feature_names_out())
    primitives = {getattr(e, "primitive", None) for e in featurizer.expressions_}
    assert primitives >= DEFAULT_PRIMITIVES | {
        "time_since_last",
        "time_since_first",
        "last",
        "trend",
    }
    assert "mean(orders.amount|30d)" in names
    assert "count(orders.order_items|90d)" in names
    assert_matches_oracle(
        featurizer,
        X,
        [(k,) for k in keys],
        list(cutoffs),
        oracle(export_tables(temporal_db), temporal_db.schema),
        expected,
    )


def test_featurizer_matches_oracle_with_composite_keys(oracle, expected):
    """A-ENG-1: composite primary and foreign keys, a null key component."""
    tables = {
        "accounts": {
            "bank": np.array(["A", "A", "B", "B"], dtype=object),
            "number": np.array([1, 2, 1, 3]),
            "tier": np.array(["gold", "basic", "basic", None], dtype=object),
        },
        "transfers": {
            "transfer_id": np.arange(7),
            "bank": np.array(["A", "A", "B", "A", "B", None, "B"], dtype=object),
            "number": np.array([1, 1, 1, 2, 1, 2, 1]),
            "amount": np.array([1.0, 2.0, 4.0, 8.0, np.nan, 3.0, 5.0]),
            "kind": np.array(
                ["in", "out", "in", "in", "out", "in", None], dtype=object
            ),
        },
    }
    db = Database(
        tables,
        primary_keys={"accounts": ["bank", "number"], "transfers": "transfer_id"},
        relationships=[
            (
                ("transfers.bank", "transfers.number"),
                ("accounts.bank", "accounts.number"),
            )
        ],
    )
    keys = [("A", 1), ("B", 1), ("A", 2), ("B", 3), ("A", 1), ("B", 2)]
    X = object_X([k[0] for k in keys], [k[1] for k in keys])
    featurizer = RelationalFeaturizer(
        db, entity="accounts", key=[0, 1], handle_unknown_entity="empty"
    ).fit(X)

    assert "mean(transfers.amount)" in featurizer.get_feature_names_out()
    assert_matches_oracle(
        featurizer, X, keys, None, oracle(export_tables(db), db.schema), expected
    )


def test_entropy_with_dense_and_sparse_occupancy():
    """Adding empty groups preserves entropy, including ties and missing histories."""
    labels = ["a", "b", "c", None] * 12 + ["b"] * 12 + [None] * 6
    db = Database(
        {
            "owners": {"id": np.arange(80)},
            "events": {
                "id": np.arange(len(labels)),
                "owner": np.repeat([0, 1, 2], [48, 12, 6]),
                "label": np.asarray(labels, dtype=object),
            },
        },
        primary_keys={"owners": "id", "events": "id"},
        relationships=[("events.owner", "owners.id")],
    )
    model = RelationalFeaturizer(
        db,
        entity="owners",
        key=0,
        primitives=["entropy"],
        include=["entropy(events.label)"],
    ).fit(np.arange(4)[:, None])
    expected = [np.log(3), 0, np.nan, np.nan]
    dense = model.transform(np.arange(4)[:, None])[:, 0]
    sparse = model.transform(np.arange(80)[:, None])[:, 0]
    np.testing.assert_allclose(dense, expected, rtol=1e-15)
    np.testing.assert_array_equal(dense, sparse[:4])
    assert np.isnan(sparse[4:]).all()


ENGINE_EXPRESSIONS = [
    "median(orders.amount)",
    "median(orders.order_items.quantity)",
    "quantile(orders.amount, q=0.9)",
    "quantile(orders.order_items.quantity, q=0.25)",
    "quantile(orders.order_items.products.price, q=1.0)",
    "skew(orders.amount)",
    "skew(orders.order_items.quantity)",
    "entropy(orders.channel)",
    "entropy(orders.order_items.products.category)",
    "proportion(orders[channel == 'web'])",
    "proportion(orders[amount > 5.0])",
    "count(orders[channel == 'store'])",
    "count(orders[channel != 'web'])",
    "count(orders[channel in ('phone', 'store')])",
    "sum(orders.amount[amount < 7.5])",
    "sum(orders.amount[amount <= 7.5])",
    "count(orders[amount > 7.5])",
    "count(orders[amount >= 7.5])",
    "count(orders[amount == 7.5])",
    "count(orders[amount != 7.5])",
    "count(orders[amount in (3.0, 100.0)])",
    "count(orders[amount is null])",
    "count(orders[channel is not null])",
    "count(orders[express is null])",
    "mean(orders.amount[express == true])",
    "mean(orders.amount[channel == 'web' & express == false])",
    "count(orders.order_items[product_id == 3])",
    "count(orders.order_items[product_id in (1, 5)])",
    "sum(orders.order_items.quantity[quantity >= 2])",
    "mode(orders.order_items.products.category[price < 10.0])",
    "mean(orders.discount)",
    "max(orders.discount[discount is null])",
    "proportion(orders.order_items.products[category == 'books'])",
    "nunique(orders.order_items.products.category)",
]


@pytest.mark.parametrize("temporal", [False, True], ids=["static", "temporal"])
def test_engine_conditions_and_optional_primitives_match_oracle(
    temporal_db, oracle, expected, temporal
):
    """A-ENG-1: optional primitives and every condition operator, via the engine.

    The same database is evaluated in static mode (time columns are plain
    datetime attributes, VIS-05) and in temporal mode. Datetime conditions and
    windows are included.
    """
    names = [
        *ENGINE_EXPRESSIONS,
        "count(orders[ordered_at >= datetime('2020-05-01T00:00:00')])",
        "count(orders[ordered_at < datetime('2020-04-01T00:00:00')])",
    ]
    if temporal:
        names += [
            "median(orders.amount|90d)",
            "proportion(orders[channel == 'web']|90d)",
            "time_since_last(orders.order_items.added_at)",
            "first(orders.amount)",
            "first(orders.channel)",
            "last(orders.channel|90d)",
            "last(orders.order_items.quantity)",
            "trend(orders.amount[channel == 'web'])",
        ]
    expressions = [parse(n, temporal_db.schema, entity="customers") for n in names]
    keys = [*KEYS, 1]
    cutoffs = None
    if temporal:
        cutoffs = np.array(
            ["2020-07-01"] * len(KEYS) + ["2020-02-15"], dtype="datetime64[ns]"
        )
    population = Population(
        [np.array(keys)],
        np.zeros(len(keys), dtype=bool),
        None if cutoffs is None else cutoffs.view(np.int64),
    )
    visibility = Visibility(time=temporal)
    with get_backend("numpy").open(temporal_db) as session:
        resolved = session.resolve_population("customers", population, visibility)
        block = session.evaluate(expressions, resolved, visibility)

    naive = oracle(export_tables(temporal_db), temporal_db.schema)
    for expression in expressions:
        values = naive.evaluate(
            expression,
            "customers",
            [(k,) for k in keys],
            None if cutoffs is None else list(cutoffs),
        )
        actual = block.values[expression.name]
        # Categorical results are codes into the database's labels.
        expect = expected(values, block.categories.get(expression.name))
        np.testing.assert_allclose(
            actual, expect, rtol=1e-9, atol=0, equal_nan=True, err_msg=expression.name
        )
        np.testing.assert_array_equal(
            block.masks[expression.name], np.isnan(expect), err_msg=expression.name
        )


def lookup_db(*, with_time):
    """The shop with lookup edge cases: orphan and null product keys, a product
    without category, a product launched after some cutoffs and a second level
    (products -> brands) with its own time column."""
    tables = make_shop_tables(with_time=with_time)
    items = tables["order_items"]
    # Item 14 is an orphan, item 15 has no product, item 16 a product without
    # category whose brand is founded late.
    items["item_id"] = np.arange(1, 17)
    items["order_id"] = np.append(items["order_id"], [101, 108, 109])
    items["product_id"] = np.array(
        [*items["product_id"].tolist(), 99, None, 6], dtype=object
    )
    items["quantity"] = np.append(items["quantity"], [2, 7, 3])
    if with_time:
        items["added_at"] = np.append(items["added_at"], items["added_at"][[0, 8, 9]])
    products = tables["products"]
    products["product_id"] = np.arange(1, 7)
    products["category"] = np.array(
        ["toys", "books", "toys", "food", "books", None], dtype=object
    )
    products["price"] = np.array([9.99, 15.0, 4.5, 2.25, np.nan, 6.0])
    products["brand_id"] = np.array([1, 2, 1, None, 2, 3], dtype=object)
    tables["brands"] = {
        "brand_id": np.arange(1, 4),
        "country": np.array(["fr", "es", "fr"], dtype=object),
    }
    options = {
        "primary_keys": {
            "customers": "customer_id",
            "orders": "order_id",
            "order_items": "item_id",
            "products": "product_id",
            "brands": "brand_id",
        },
        "relationships": [
            ("orders.customer_id", "customers.customer_id"),
            ("order_items.order_id", "orders.order_id"),
            ("order_items.product_id", "products.product_id"),
            ("products.brand_id", "brands.brand_id"),
        ],
        "orphans": "ignore",
    }
    if with_time:
        products["launched_at"] = np.array(
            [
                "2019-01-01",
                "2019-01-01",
                "2020-09-01",
                "2019-01-01",
                None,
                "2019-01-01",
            ],
            dtype="datetime64[ns]",
        )
        tables["brands"]["founded_at"] = np.array(
            ["2000-01-01", "2000-01-01", "2020-08-01"], dtype="datetime64[ns]"
        )
        options["time_columns"] = {
            "customers": "signup_at",
            "orders": "ordered_at",
            "order_items": "added_at",
            "products": "launched_at",
            "brands": "founded_at",
        }
    return Database(tables, **options)


LOOKUP_EXPRESSIONS = [
    "proportion(orders.order_items[products.category == 'toys'])",
    "count(orders.order_items[products.category != 'toys'])",
    "count(orders.order_items[products.category in ('books', 'food')])",
    "count(orders.order_items[products.category is null])",
    "exists(orders.order_items[products.category is not null])",
    "sum(orders.order_items.quantity[products.price > 5.0])",
    "mean(orders.order_items.quantity[quantity >= 2 & products.price <= 9.99])",
    "count(orders.order_items[products.brands.country == 'fr'])",
    "count(orders.order_items[products.brands.country is null])",
    "count(orders.order_items[products.category == 'toys' & "
    "products.brands.country == 'fr'])",
    "nunique(orders.order_items.products.category[brands.country == 'fr'])",
]


@pytest.mark.parametrize("temporal", [False, True], ids=["static", "temporal"])
def test_lookup_conditions_match_oracle(oracle, expected, temporal):
    """A-ENG-1 for lookup conditions: a column of the parent row of each row.

    Orphan and null keys, a parent without the value and, in temporal mode, a
    parent (or grandparent) created after the cutoff all read as missing: only
    ``is null`` holds. The tree's training block of the same lookup agrees.
    """
    db = lookup_db(with_time=temporal)
    expressions = [parse(n, db.schema, entity="customers") for n in LOOKUP_EXPRESSIONS]
    assert [e.name for e in expressions] == LOOKUP_EXPRESSIONS
    keys = [*KEYS, 1, 5]
    cutoffs = None
    if temporal:
        cutoffs = np.array(
            ["2020-12-31"] * len(KEYS) + ["2020-07-01", "2020-07-01"],
            dtype="datetime64[ns]",
        )
    population = Population(
        [np.array(keys)],
        np.zeros(len(keys), dtype=bool),
        None if cutoffs is None else cutoffs.view(np.int64),
    )
    visibility = Visibility(time=temporal)
    with get_backend("numpy").open(db) as session:
        resolved = session.resolve_population("customers", population, visibility)
        block = session.evaluate(expressions, resolved, visibility)
        items = expressions[0].path
        lookup = expressions[0].where[0].lookup
        child = session.child_block(
            items, ["category"], resolved, visibility, lookup=lookup
        )
        top = session.column_stats(
            items, "category", resolved, visibility, kind="top_k", lookup=lookup
        )

    naive = oracle(export_tables(db), db.schema)
    for expression in expressions:
        values = naive.evaluate(
            expression,
            "customers",
            [(k,) for k in keys],
            None if cutoffs is None else list(cutoffs),
        )
        expect = expected(values, block.categories.get(expression.name))
        np.testing.assert_allclose(
            block.values[expression.name],
            expect,
            rtol=1e-9,
            atol=0,
            equal_nan=True,
            err_msg=expression.name,
        )
    # The child block holds the same per-row lookup values, in row order.
    toys = int(np.flatnonzero(child.categories["category"] == "toys")[0])
    present = child.masks["category"]
    is_toy = ~present & (np.nan_to_num(child.columns["category"], nan=-1) == toys)
    per_group = np.bincount(child.group, weights=is_toy, minlength=resolved.n_groups)
    total = np.diff(child.offsets)
    with np.errstate(invalid="ignore", divide="ignore"):
        share = np.where(total > 0, per_group / total, np.nan)
    np.testing.assert_allclose(
        share[resolved.sample_to_group],
        block.values[expressions[0].name],
        equal_nan=True,
    )
    # Category statistics count each reachable row once, missing parents aside.
    labels = child.categories["category"]
    codes = child.columns["category"][~present].astype(np.int64)
    counts = np.bincount(codes, minlength=len(labels))
    order = sorted(np.flatnonzero(counts), key=lambda c: (-counts[c], labels[c]))
    assert top.tolist() == labels[order].tolist()


def test_oracle_sees_the_documented_edge_cases(shop_db):
    """The shop fixture really contains the edge cases the oracle tests rely on."""
    tables = make_shop_tables()
    orders = tables["orders"]
    with_orders = set(orders["customer_id"].tolist())
    assert {7, 8}.isdisjoint(with_orders)
    assert np.isnan(orders["amount"][orders["customer_id"] == 4]).all()
    assert np.isnan(orders["discount"]).all()
    assert (orders["customer_id"] == 2).sum() == 1
    channels = orders["channel"][orders["customer_id"] == 3].tolist()
    assert sorted(channels) == ["store", "web"]
    assert shop_db.n_rows("customers") == 8


@pytest.mark.parametrize("cardinality", [2, 32])
def test_modes_and_time_extremes_with_ties(cardinality, oracle, expected):
    # The same population covers concentrated and sparse category codes,
    # empty groups, repeated keys and several values at the extreme time.
    rows = np.arange(64)
    days = np.datetime64("2024-01-01") + rows % 5
    database = Database(
        {
            "users": {"id": np.arange(6)},
            "events": {
                "id": rows,
                "user": rows % 3,
                "day": days,
                "value": 100 - rows,
                "kind": np.array([f"k{i % cardinality}" for i in rows]),
            },
        },
        primary_keys={"users": "id", "events": "id"},
        relationships=[("events.user", "users.id")],
        time_columns={"events": "day"},
        column_types={"events": {"kind": "categorical"}},
    )
    keys = [4, 0, 1, 2, 0, 3]
    cutoffs = np.array(["2024-01-05"] * 6, dtype="datetime64[ns]")
    X = object_X(keys, cutoffs)
    model = RelationalFeaturizer(
        database,
        entity="users",
        key=0,
        time=1,
        primitives=["mode", "first", "last"],
        conditional=False,
    ).fit(X)
    assert {"mode(events.kind)", "first(events.value)", "last(events.value)"} <= set(
        model.get_feature_names_out()
    )
    assert_matches_oracle(
        model,
        X,
        [(key,) for key in keys],
        list(cutoffs),
        oracle(export_tables(database), database.schema),
        expected,
    )


def test_extreme_times_distinguish_one_nanosecond():
    epoch = np.datetime64("2024-01-01", "ns")
    database = Database(
        {
            "accounts": {"id": [0, 1]},
            "events": {
                "id": np.arange(8),
                "account": [0, 0, 0, 0, 1, 1, 1, 1],
                "time": epoch + np.tile([2, 1, 2, 3], 2).astype("timedelta64[ns]"),
                "amount": [7.0, 1.0, 5.0, -9.0, 10.0, 2.0, 6.0, -8.0],
                "debit": [-7.0, -1.0, -5.0, 9.0, -10.0, -2.0, -6.0, 8.0],
            },
        },
        primary_keys={"accounts": "id", "events": "id"},
        relationships=[("events.account", "accounts.id")],
        time_columns={"events": "time"},
    )
    model = RelationalFeaturizer(
        database,
        entity="accounts",
        key=0,
        time=1,
        primitives=["first", "last"],
        conditional=False,
    ).fit(object_X([0], [epoch + np.timedelta64(3, "ns")]))
    values = model.transform(
        object_X(
            [1, 1], [epoch + np.timedelta64(3, "ns"), epoch + np.timedelta64(2, "ns")]
        )
    )
    names = list(model.get_feature_names_out())
    np.testing.assert_array_equal(
        values[:, names.index("first(events.amount)")], [2, 2]
    )
    np.testing.assert_array_equal(values[:, names.index("last(events.amount)")], [6, 2])
    np.testing.assert_array_equal(
        values[:, names.index("first(events.debit)")], [-2, -2]
    )
    np.testing.assert_array_equal(
        values[:, names.index("last(events.debit)")], [-10, -2]
    )


def test_sample_std_is_invariant_to_a_representable_offset():
    from statistics import stdev

    shift = 1e16
    levels = np.array([0.0, 2.0, 8.0, 8.0, 8.0, 8.0, 4.0])
    owners = np.array([0, 0, 1, 1, 1, 1, 2])
    X = np.array([[0], [1], [2], [3], [0]])
    expected = [stdev([0.0, 2.0]), 0.0, np.nan, np.nan, stdev([0.0, 2.0])]
    for offset in (0.0, shift):
        db = Database(
            {
                "owners": {"id": np.arange(4)},
                "events": {
                    "id": np.arange(7),
                    "owner": owners,
                    "value": levels + offset,
                },
            },
            primary_keys={"owners": "id", "events": "id"},
            relationships=[("events.owner", "owners.id")],
        )
        feature = RelationalFeaturizer(
            db, entity="owners", key=0, primitives=["std"], conditional=False
        )
        np.testing.assert_allclose(feature.fit_transform(X)[:, 0], expected, rtol=1e-14)


def test_sample_std_with_mixed_float64_scales():
    from statistics import stdev

    largest = float(np.finfo(np.float64).max)
    smallest = float(np.nextafter(0.0, 1.0))
    histories = [
        [-1e308, 1e308],
        [-1e155, 1e155],
        [-1e-200, 1e-200],
        [0.0, smallest],
        [1e308, np.nextafter(1e308, 0.0)],
        [1e16, 1e16 + 2.0],
        [1e308, 1e308],
        [-1e154, 1e154, -1e154, 1e154],  # only the sum of squares overflows
        [-largest, 0.0, largest],
        [-1e308, 1e-300, 1e308],
        [-largest, largest],
        [1e-200],
        [],
    ]
    values = np.array([x for history in histories for x in history])
    owners = np.repeat(np.arange(len(histories)), [len(h) for h in histories])
    db = Database(
        {
            "owners": {"id": np.arange(len(histories))},
            "events": {"id": np.arange(len(values)), "owner": owners, "value": values},
        },
        primary_keys={"owners": "id", "events": "id"},
        relationships=[("events.owner", "owners.id")],
    )
    feature = RelationalFeaturizer(
        db, entity="owners", key=0, primitives=["std"], conditional=False
    )
    query = np.array([*range(len(histories)), 0])
    actual = feature.fit_transform(query[:, None])[:, 0]
    expected = [stdev(map(float, h)) for h in histories[:-3]] + [np.inf, np.nan, np.nan]
    np.testing.assert_allclose(actual, np.asarray(expected)[query], rtol=1e-14, atol=0)


def test_group_mean_when_finite_readings_overflow_the_sum():
    from statistics import mean

    maximum = float(np.finfo(np.float64).max)
    histories = [
        [maximum, maximum],
        [-maximum, -maximum],
        [maximum, maximum, -maximum, -maximum, 1e-300],
        [1.0, np.nan, 3.0],
        [np.inf, 10.0],
        [-np.inf, 10.0],
        [],
    ]
    readings = [v for h in histories for v in h]
    owners = np.repeat(np.arange(len(histories)), [len(h) for h in histories])
    db = Database(
        {
            "owners": {"id": np.arange(len(histories))},
            "events": {
                "id": np.arange(len(readings)),
                "owner": owners,
                "value": np.asarray(readings),
            },
        },
        primary_keys={"owners": "id", "events": "id"},
        relationships=[("events.owner", "owners.id")],
    )
    ids = np.array([2, 0, 1, 2, 3, 4, 5, 6])
    expected = [
        mean(v for v in histories[i] if not np.isnan(v)) if histories[i] else np.nan
        for i in ids
    ]
    model = RelationalFeaturizer(db, entity="owners", key=0, primitives=["mean"])
    np.testing.assert_array_equal(model.fit_transform(ids[:, None])[:, 0], expected)
