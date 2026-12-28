"""Validation of expressions against a schema."""

import datetime as dt

from sklink.database import ColumnSchema, Schema
from sklink.exceptions import SchemaError
from sklink.expressions._ast import (
    Aggregate,
    Attribute,
    Condition,
    Expression,
    LeafSum,
    SampleFeature,
)
from sklink.primitives import get_primitive

__all__ = ["check_condition", "output_type", "validate_expression"]

_UNORDERED = frozenset({"categorical", "id", "text"})


def check_condition(condition: Condition, column: ColumnSchema, table: str) -> None:
    """Check that a condition's operator and constants suit the column's type.

    Raises
    ------
    SchemaError
        If an order comparison is applied to an unordered column, or a constant
        cannot be compared with the column's values. The message names the
        column and the operator, never the constant.
    """
    if condition.op in {"is_null", "not_null"}:
        return
    where = f"{table}.{column.name} ({column.semantic_type})"
    if column.semantic_type in _UNORDERED:
        if condition.op not in {"==", "!=", "in"}:
            raise SchemaError(
                f"Operator {condition.op!r} needs an ordered column; {where} is not."
            )
        return
    value = condition.value
    values = value if isinstance(value, tuple) else (value,)
    if column.semantic_type == "datetime":
        ok = all(isinstance(v, dt.datetime) for v in values)
    else:
        ok = all(isinstance(v, bool | int | float) for v in values)
    if not ok:
        raise SchemaError(
            f"Condition {condition.op!r} on {where} compares it with a constant of "
            "another type."
        )


def validate_expression(
    expression: Expression, schema: Schema, entity: str, *, temporal: bool = False
) -> None:
    """Check that an expression can be evaluated on a database with ``schema``.

    Raises
    ------
    SchemaError
        If a relationship, table or column is missing, a column type is not
        accepted by the primitive, or time is used without temporal mode.
    """
    if isinstance(expression, SampleFeature):
        return
    expression.path.validate(schema, entity)
    table = schema.table(expression.path.last_table(entity))
    if isinstance(expression, Attribute):
        table.column(expression.column)
        return
    if isinstance(expression, LeafSum):
        for term, _ in expression.terms:
            validate_expression(term, schema, entity, temporal=temporal)
        return
    assert isinstance(expression, Aggregate)
    primitive = get_primitive(expression.primitive)
    if primitive.takes_column:
        if expression.column is None:
            raise SchemaError(f"Primitive {primitive.name!r} needs a column.")
        column = table.column(expression.column)
        if column.semantic_type not in primitive.input_types:
            accepted = ", ".join(sorted(primitive.input_types))
            raise SchemaError(
                f"Primitive {primitive.name!r} does not accept column "
                f"{table.name}.{column.name} of type {column.semantic_type}."
                f" Accepted types: {accepted}."
            )
    elif expression.column is not None:
        raise SchemaError(
            f"Primitive {primitive.name!r} counts rows and takes no column."
        )
    if primitive.needs_where and not expression.where:
        raise SchemaError(f"Primitive {primitive.name!r} needs at least one condition.")
    for condition in expression.where:
        condition.lookup.validate(schema, table.name)
        target = schema.table(condition.table(table.name))
        check_condition(condition, target.column(condition.column), target.name)
    missing_params = set(primitive.params) - {k for k, _ in expression.params}
    if missing_params:
        raise SchemaError(
            f"Primitive {primitive.name!r} needs parameters {sorted(missing_params)}."
        )
    uses_time = primitive.requires_time or expression.window is not None
    if uses_time and (table.time_column is None or not temporal):
        raise SchemaError(
            f"{expression.name} needs a time column on {table.name!r} and temporal "
            "mode (time=...)."
        )


def output_type(
    expression: Expression, schema: Schema | None, entity: str | None
) -> str:
    """Semantic type of the value an expression produces."""
    if isinstance(expression, SampleFeature):
        return "numeric"
    assert schema is not None
    assert entity is not None
    table = schema.table(expression.path.last_table(entity))
    if isinstance(expression, Attribute):
        return table.column(expression.column).semantic_type
    if isinstance(expression, LeafSum):
        return "numeric"
    assert isinstance(expression, Aggregate)
    primitive = get_primitive(expression.primitive)
    input_type = (
        None
        if expression.column is None
        else table.column(expression.column).semantic_type
    )
    return primitive.result_type(input_type)
