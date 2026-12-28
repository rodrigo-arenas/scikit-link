"""Canonical expression names: round trips and parser error positions."""

import datetime as dt
import json
import re

import pytest
from hypothesis import given
from hypothesis import strategies as st

from sklink.database import ColumnSchema, Relationship, Schema, TableSchema
from sklink.exceptions import SchemaError
from sklink.expressions import (
    Aggregate,
    Attribute,
    Condition,
    Path,
    Window,
    expression_from_dict,
    make_hop,
    parse,
)
from sklink.primitives import Primitive, list_primitives, register_primitive

names = st.text(min_size=1, max_size=6)
OPERATORS = ["==", "!=", "in", "<", "<=", ">", ">=", "is_null", "not_null"]
EQUALITY_OPERATORS = ["==", "!=", "in", "is_null", "not_null"]
COLUMN_TYPES = {
    "num": "numeric",
    "cat": "categorical",
    "flag": "boolean",
    "when": "datetime",
}
PRIMITIVES = {
    "numeric": ["sum", "mean", "min", "max", "std", "median", "quantile"],
    "categorical": ["nunique", "mode", "entropy"],
    "boolean": ["any", "all", "mean"],
    "datetime": ["time_since_last", "time_since_first"],
}
VALUES = {
    "numeric": st.one_of(
        st.integers(min_value=-(2**70), max_value=2**70),
        st.floats(allow_nan=False),
    ),
    "categorical": st.text(max_size=8),
    "boolean": st.booleans(),
    "datetime": st.datetimes(timezones=st.none() | st.just(dt.UTC)),
}


@st.composite
def schemas(draw):
    """Entity -> child (two relationships) -> dimension, with arbitrary names."""
    entity, child, dimension = draw(
        st.lists(names, min_size=3, max_size=3, unique=True)
    )
    columns = draw(st.lists(names, min_size=4, max_size=4, unique_by=str.casefold))
    child_columns = dict(zip(columns, COLUMN_TYPES.values(), strict=True))
    keys = {"pid", "pid2", "did", "cid", "id"}
    child_columns = {
        (f"{c}_" if c.casefold() in keys else c): t for c, t in child_columns.items()
    }
    entity_column = draw(names.filter(lambda n: n != "id"))
    dimension_column = draw(names.filter(lambda n: n != "id"))
    when = next(c for c, t in child_columns.items() if t == "datetime")
    two_links = draw(st.booleans())
    tables = [
        TableSchema(
            entity,
            (
                ColumnSchema("id", "id", "int64"),
                ColumnSchema(entity_column, "numeric", "float64"),
            ),
            ("id",),
        ),
        TableSchema(
            child,
            (
                ColumnSchema("cid", "id", "int64"),
                ColumnSchema("pid", "id", "int64"),
                ColumnSchema("pid2", "id", "int64"),
                ColumnSchema("did", "id", "int64"),
                *(ColumnSchema(c, t, "x") for c, t in child_columns.items()),
            ),
            ("cid",),
            time_column=when,
        ),
        TableSchema(
            dimension,
            (
                ColumnSchema("id", "id", "int64"),
                ColumnSchema(dimension_column, "categorical", "string"),
            ),
            ("id",),
        ),
    ]
    relationships = [
        Relationship(f"{child}.pid", f"{entity}.id"),
        Relationship(f"{child}.did", f"{dimension}.id"),
    ]
    if two_links:
        relationships.append(Relationship(f"{child}.pid2", f"{entity}.id"))
    schema = Schema(tables, relationships)
    return schema, entity, child, dimension, child_columns, entity_column


@st.composite
def conditions(draw, columns):
    column, semantic = draw(st.sampled_from(sorted(columns.items())))
    # Order comparisons are invalid on categorical columns (validated by parse).
    allowed = OPERATORS if semantic != "categorical" else EQUALITY_OPERATORS
    op = draw(st.sampled_from(allowed))
    if op in {"is_null", "not_null"}:
        return Condition(column, op)
    if op == "in":
        values = draw(st.lists(VALUES[semantic], min_size=1, max_size=3))
        return Condition(column, op, tuple(values))
    return Condition(column, op, draw(VALUES[semantic]))


@st.composite
def lookup_conditions(draw, schema, child, dimension, entity, entity_column):
    """Conditions on the dimension row of a child row, or on its second entity
    (a qualified relationship segment) when the schema has two links."""
    targets = [(f"{child}.did->{dimension}", schema.table(dimension).columns[1].name)]
    if len(schema.relationships) == 3:
        targets.append((f"{child}.pid2->{entity}", entity_column))
    relationship, column = draw(st.sampled_from(targets))
    lookup = Path((make_hop(schema, child, relationship, "to_one"),))
    semantic = schema.table(lookup.last_table(child)).column(column).semantic_type
    condition = draw(conditions({column: semantic}))
    return Condition(condition.column, condition.op, condition.value, lookup)


@st.composite
def expressions(draw):
    schema, entity, child, dimension, columns, entity_column = draw(schemas())
    down = make_hop(schema, entity, f"{child}.pid->{entity}", "to_many")
    up = make_hop(schema, child, f"{child}.did->{dimension}", "to_one")
    kind = draw(st.sampled_from(["attribute", "rows", "column", "dimension"]))
    if kind == "attribute":
        return schema, entity, Attribute(Path(), entity_column)
    where = tuple(
        draw(
            st.lists(
                conditions(columns)
                | lookup_conditions(schema, child, dimension, entity, entity_column),
                max_size=3,
            )
        )
    )
    window = draw(
        st.none()
        | st.builds(
            Window,
            st.timedeltas(
                min_value=dt.timedelta(microseconds=1), max_value=dt.timedelta(days=999)
            ),
        )
    )
    if kind == "rows":
        primitive = draw(st.sampled_from(["count", "exists", "proportion"]))
        if primitive == "proportion" and not where:
            where = (Condition(next(iter(columns)), "not_null"),)
        return schema, entity, Aggregate(primitive, Path((down,)), None, where, window)
    if kind == "dimension":
        primitive = draw(st.sampled_from(PRIMITIVES["categorical"]))
        dim_column = schema.table(dimension).columns[1].name
        return schema, entity, Aggregate(primitive, Path((down, up)), dim_column)
    column, semantic = draw(st.sampled_from(sorted(columns.items())))
    primitive = draw(st.sampled_from(PRIMITIVES[semantic]))
    params = ()
    if primitive == "quantile":
        params = (("q", draw(st.floats(min_value=0, max_value=1))),)
    return (
        schema,
        entity,
        Aggregate(primitive, Path((down,)), column, where, window, params),
    )


@given(expressions())
def test_canonical_name_and_dict_round_trip(case):
    """Justification (persistent-format): canonical names and ``to_dict`` are the
    persisted, public form of expressions; escaping and ordering bugs only show
    with names and constants the example databases never contain, and lookup
    conditions with qualified segments do not occur in them either. Covers
    U-EXP-1, EXP-11, EXP-12, EXP-14."""
    schema, entity, expression = case
    name = expression.name
    parsed = parse(name, schema, entity=entity)
    assert parsed == expression
    assert parsed.name == name
    data = json.loads(json.dumps(expression.to_dict()))
    assert expression_from_dict(data) == expression


SCHEMA = Schema(
    [
        TableSchema(
            "customers",
            (ColumnSchema("id", "id", "int64"), ColumnSchema("age", "numeric", "f8")),
            ("id",),
        ),
        TableSchema(
            "orders",
            (
                ColumnSchema("order_id", "id", "int64"),
                ColumnSchema("customer_id", "id", "int64"),
                ColumnSchema("amount", "numeric", "float64"),
            ),
            ("order_id",),
        ),
    ],
    [Relationship("orders.customer_id", "customers.id")],
)
TIME_SCHEMA = Schema(
    [
        SCHEMA.table("customers"),
        TableSchema(
            "orders",
            (*SCHEMA.table("orders").columns, ColumnSchema("at", "datetime", "x")),
            ("order_id",),
            time_column="at",
        ),
    ],
    SCHEMA.relationships,
)


@pytest.mark.parametrize(
    "window",
    [
        dt.timedelta(microseconds=1),
        dt.timedelta(seconds=1.5),
        dt.timedelta(days=999, microseconds=1),
        dt.timedelta(hours=36),
        dt.timedelta(minutes=30),
    ],
)
def test_window_names_round_trip(window):
    """Justification (persistent-format): durations below 0.0001 s were written
    in exponent form (``1e-05s``) that the grammar cannot read; random windows
    almost never reach them. Minutes are spelled ``min``, and the earlier ``m``
    still reads. Covers U-EXP-1, EXP-12, EXP-15."""
    path = Path(
        (
            make_hop(
                TIME_SCHEMA, "customers", "orders.customer_id->customers", "to_many"
            ),
        )
    )
    expression = Aggregate("mean", path, "amount", window=Window(window))
    assert "e-" not in expression.name
    assert parse(expression.name, TIME_SCHEMA, entity="customers") == expression
    if window == dt.timedelta(minutes=30):
        # Minutes are written "min"; names written earlier with "m" still read.
        assert expression.name == "mean(orders.amount|30min)"
        legacy = parse("mean(orders.amount|30m)", TIME_SCHEMA, entity="customers")
        assert legacy == expression


PARSE_ERRORS = [
    ("mean(orders.amount", 18, "expected ')'"),
    ("count(orders[amount ~ 3])", 20, "expected a comparison operator"),
    ("count(orders[amount == ])", 23, "expected a value"),
    ("count(orders[amount == 'x)", 26, "unterminated string"),
    ("count(orders|x)", 13, "expected a duration such as 30d"),
    ("mean(`orders.amount)", 6, "unterminated quoted name"),
    ("count(orders) extra", 13, "unexpected text after the expression"),
    ("age extra", 3, "unexpected text"),
    ("count(<nowhere>)", 6, "unknown relationship"),
    ("count(orders[amount in (1, 2])", 28, "expected ')'"),
    ("quantile(orders.amount, q=)", 26, "expected a value"),
    ("count(1)", 6, "expected a name"),
    ("count(orders[customers. > 3])", 23, "expected a name"),
]


@pytest.mark.parametrize(("text", "position", "message"), PARSE_ERRORS)
def test_parser_reports_the_error_position(text, position, message):
    """Justification (error-message): users write names by hand in include and
    exclude; each grammar branch has its own message and position, and no full
    flow reaches them cheaply. Covers U-EXP-2."""
    with pytest.raises(ValueError, match="Cannot parse expression") as info:
        parse(text, SCHEMA, entity="customers")
    assert type(info.value) is ValueError
    assert f"at position {position}: {message}" in str(info.value)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("mean(orders.ghost)", "has no column 'ghost'"),
        ("count(products)", "No relationship leads from table 'customers'"),
        (
            "mean(orders.customer_id)",
            "Primitive 'mean' does not accept column orders.customer_id of type id. "
            "Accepted types: boolean, numeric.",
        ),
        (
            "any(orders.amount)",
            "Primitive 'any' does not accept column orders.amount of type numeric. "
            "Accepted types: boolean.",
        ),
        ("median(orders)", "needs a path and a column"),
        ("mean(orders.amount|30d)", "needs a time column on 'orders'"),
        ("quantile(orders.amount)", "needs parameters ['q']"),
        ("proportion(orders)", "needs at least one condition"),
        ("meen(orders.amount)", "Did you mean ['mean', 'median']"),
        ("count(orders[customer_id < 3])", "'<' needs an ordered column"),
        ("count(orders[ghost.age > 3])", "No relationship leads from table 'orders'"),
        ("count(orders[customers.ghost > 3])", "Table 'customers' has no column"),
        (
            "count(orders[customers.orders.amount > 3])",
            "lookup only follows many-to-one relationships; from 'customers' to "
            "'orders' is one-to-many",
        ),
        (
            "count(orders[customers.<orders.customer_id->customers>.amount > 3])",
            "'orders.customer_id->customers' is not one from 'customers'",
        ),
        (
            "count(orders[amount == 'x'])",
            "'==' on orders.amount (numeric) compares it with a constant",
        ),
    ],
)
def test_parser_schema_errors_name_the_object(text, message):
    """Justification (error-message): names that parse but do not match the
    schema must name the table, column or primitive at fault. Covers U-EXP-2."""
    with pytest.raises(ValueError, match=re.escape(message)) as info:
        parse(text, SCHEMA, entity="customers")
    if "Did you mean" not in message and "needs a path" not in message:
        assert isinstance(info.value, SchemaError)


@pytest.mark.parametrize("name", ["1st", "moyenne_é", "Mean", "with-dash", ""])
def test_primitive_names_the_parser_cannot_read_are_refused(name):
    """Justification (persistent-format): a primitive registered under a name
    outside ``[a-z_][a-z0-9_]*`` would write canonical names that never parse
    back; the example databases never register such names. Covers PRIM-10,
    EXP-12."""
    primitive = Primitive(name, frozenset({"rows"}), "numeric", "zero", True)
    with pytest.raises(ValueError, match="Primitive names are ASCII lowercase"):
        register_primitive(primitive, backends={"numpy": lambda *args: None})
    assert name not in list_primitives()


def test_equal_expressions_have_equal_names_and_types_count():
    """Justification (persistent-format): ``1``, ``1.0`` and ``true`` compare
    equal in Python but are three canonical names; equality, hashing and the
    order of ``in`` values must follow the name, or catalogs keyed by
    expression merge different names. Hand-written names hit it, example data
    does not. Covers EXP-01, EXP-11, EXP-12."""
    down = make_hop(SCHEMA, "customers", "orders.customer_id->customers", "to_many")
    path = Path((down,))
    constants = [1, 1.0, True, -0.0, 0.0]
    aggregates = [
        Aggregate("count", path, None, (Condition("amount", "==", v),))
        for v in constants
    ] + [Aggregate("quantile", path, "amount", params=(("q", v),)) for v in (1, 1.0)]
    names = [a.name for a in aggregates]
    assert len(set(names)) == len(names)
    assert len(set(aggregates)) == len(aggregates)
    for aggregate in aggregates:
        parsed = parse(aggregate.name, SCHEMA, entity="customers")
        assert parsed == aggregate
        assert hash(parsed) == hash(aggregate)
    forward = Condition("amount", "in", (1, 1.0, True))
    backward = Condition("amount", "in", (True, 1.0, 1))
    assert forward == backward
    assert len(forward.value) == 3
    first = Aggregate("count", path, None, (forward, Condition("amount", "==", 1)))
    second = Aggregate("count", path, None, (Condition("amount", "==", 1), backward))
    assert first.name == second.name
