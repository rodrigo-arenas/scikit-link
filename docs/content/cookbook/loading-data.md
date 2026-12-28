---
title: "Cookbook: loading relational data"
description: Load CSV, SQL, NumPy, Parquet and Polars tables into scikit-link. Audit entity joins against source rows and verify temporal features at a cutoff.
---

# Loading relational data

**Load each source table into a `Database`, then build `X` with one row for
each prediction you want to make.** In these recipes, `X` holds customer IDs
and the database links each customer to their support tickets. For help with
keys and relationships, see [Describe your database](../tutorials/describe-your-database).

| I have | Start here | Extra packages |
| --- | --- | --- |
| CSV files | [CSV](#from-csv-files) | `pandas` |
| Tables in SQL | [SQL](#from-a-sql-database) | `pandas` |
| NumPy arrays | [NumPy](#without-pandas) | None |
| One Parquet file per table | [Parquet](#from-a-folder-of-parquet-files) | `pandas` and `pyarrow` to run the example |
| Polars DataFrames | [Polars](#from-polars) | `polars` |

Install the packages for your recipe in the same environment as
[scikit-link](../getting-started/installation).

## Example tables

Run this setup once. The examples share the same customer IDs, ticket IDs and
relationship. The database uses each table's primary key to identify its
rows. The relationship pairs `tickets.customer_id` with the primary key in
`customers`.

```python
from sklink import Database

customers = {"customer_id": [1, 2, 3], "plan": ["free", "pro", "free"]}
tickets = {
    "ticket_id": [1, 2, 3, 4],
    "customer_id": [1, 1, 3, 3],
    "priority": ["high", "low", "low", "high"],
}
primary_keys = {"customers": "customer_id", "tickets": "ticket_id"}
relationships = [("tickets.customer_id", "customers.customer_id")]
```

## From CSV files

If you have files already, start at `pd.read_csv`. Use the same type for
keys on both sides of the relationship. For IDs with leading zeroes, use
`dtype={"customer_id": "string"}` on both reads to keep the zeroes. For adjacent large numeric IDs, see the
[CSV join audit](#audit-entity-joins).

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

with TemporaryDirectory() as folder:
    source = Path(folder)
    pd.DataFrame(customers).to_csv(source / "customers.csv", index=False)
    pd.DataFrame(tickets).to_csv(source / "tickets.csv", index=False)
    tables = {
        "customers": pd.read_csv(
            source / "customers.csv", dtype={"customer_id": "int64"}
        ),
        "tickets": pd.read_csv(
            source / "tickets.csv", dtype={"ticket_id": "int64", "customer_id": "int64"}
        ),
    }
db = Database(tables, primary_keys=primary_keys, relationships=relationships)
X = tables["customers"][["customer_id"]]
print(db.n_rows("tickets"), X.shape)
```

<!-- output -->
```text
4 (3, 1)
```

## From a SQL database

Read each table with `pandas.read_sql`. This example creates an in-memory
SQLite database. On your own connection, query the columns and rows you need,
keeping the keys that connect them.

```python
import sqlite3
from contextlib import closing

import pandas as pd

with closing(sqlite3.connect(":memory:")) as connection:
    pd.DataFrame(customers).to_sql("customers", connection, index=False)
    pd.DataFrame(tickets).to_sql("tickets", connection, index=False)
    tables_sql = {
        "customers": pd.read_sql("SELECT customer_id, plan FROM customers", connection),
        "tickets": pd.read_sql(
            "SELECT ticket_id, customer_id, priority FROM tickets", connection
        ),
    }

db_sql = Database(tables_sql, primary_keys=primary_keys, relationships=relationships)
X_sql = tables_sql["customers"][["customer_id"]]
print(db_sql.table_names)
```

<!-- output -->
```text
('customers', 'tickets')
```

## Without pandas

Pass each table as a dictionary of one-dimensional NumPy arrays. In `X`, use
a two-dimensional array and set `key=0` to read the customer ID from its
first column. The two output columns count tickets and sum their minutes.

```python
import numpy as np
from sklink.feature_extraction import RelationalFeaturizer

db_np = Database(
    {
        "customers": {"customer_id": np.array(customers["customer_id"])},
        "tickets": {
            "ticket_id": np.array(tickets["ticket_id"]),
            "customer_id": np.array(tickets["customer_id"]),
            "minutes": np.array([12.0, 30.0, 5.0, 45.0]),
        },
    },
    primary_keys=primary_keys,
    relationships=relationships,
)
X_np = np.array(customers["customer_id"]).reshape(-1, 1)
featurizer = RelationalFeaturizer(
    db_np, entity="customers", key=0, primitives=["count", "sum"]
)
print(featurizer.fit_transform(X_np))
```

<!-- output -->
```text
[[ 2. 42.]
 [ 0.  0.]
 [ 2. 50.]]
```

## Tell missing ticket durations from zero minutes

A total of zero minutes can hide three different histories. Use the customer
IDs, primary keys and relationship from [Example tables](#example-tables),
but give customer 1 no tickets, customer 2 a ticket with no recorded duration
and customer 3 a ticket that took zero minutes.

```python
import numpy as np
from sklink.feature_extraction import RelationalFeaturizer

duration_ids = np.array(customers["customer_id"])
duration_db = Database(
    {
        "customers": {"customer_id": duration_ids},
        "tickets": {
            "ticket_id": np.array([1, 2]),
            "customer_id": np.array([2, 3]),
            "minutes": np.array([np.nan, 0.0]),
        },
    },
    primary_keys=primary_keys,
    relationships=relationships,
)
duration_features = RelationalFeaturizer(
    duration_db, entity="customers", key=0, primitives=["count", "sum", "mean"]
)
values_by_customer = duration_features.fit_transform(duration_ids.reshape(-1, 1))
names = duration_features.get_feature_names_out().tolist()
columns = ["count(tickets)", "sum(tickets.minutes)", "mean(tickets.minutes)"]
summary = values_by_customer[:, [names.index(name) for name in columns]]
np.testing.assert_allclose(summary, [[0, 0, np.nan], [1, 0, np.nan], [1, 0, 0]])
```

| Customer history | `count(tickets)` | `sum(tickets.minutes)` | `mean(tickets.minutes)` |
| --- | ---: | ---: | ---: |
| 1. No tickets | 0 | 0 | Missing |
| 2. One ticket with missing minutes | 1 | 0 | Missing |
| 3. One ticket with zero minutes | 1 | 0 | 0 |

The count tells you whether a ticket exists. The mean stays missing
(`NaN`) when there are no recorded durations. If you replace missing means
with zero now, customers 2 and 3 look identical across all three features.

## From a folder of Parquet files

Use the CSV recipe to create `tables` and `db` for this example. If you
already have Parquet files and a schema, start at `Database.from_parquet_dir`.
It reads one `<table>.parquet` file for each table named in the schema.
In `Database(tables=...)`, a table can also be the path of a Parquet file:
scikit-link then reads it a few columns at a time, which keeps the memory low
for large tables.

```python
with TemporaryDirectory() as folder:
    source = Path(folder)
    for name, table in tables.items():
        table.to_parquet(source / f"{name}.parquet")
    schema_file = source / "schema.json"
    schema_file.write_text(db.schema.to_json(), encoding="utf-8")

    db_parquet = Database.from_parquet_dir(source, schema=schema_file)
    X_parquet = pd.read_parquet(source / "customers.parquet", columns=["customer_id"])
    print(db_parquet.n_rows("customers"))
```

<!-- output -->
```text
3
```

## From Polars

Pass Polars DataFrames directly to `Database`. A Polars DataFrame also works
as `X`.

```python
import polars as pl
from sklink.feature_extraction import RelationalFeaturizer

db_polars = Database(
    {"customers": pl.DataFrame(customers), "tickets": pl.DataFrame(tickets)},
    primary_keys=primary_keys,
    relationships=relationships,
)
X_polars = pl.DataFrame({"customer_id": customers["customer_id"]})
featurizer = RelationalFeaturizer(db_polars, entity="customers", key="customer_id")
print(featurizer.fit_transform(X_polars).shape)
```

<!-- output -->
```text
(3, 9)
```

## Keep extra columns in `X`

Start with `X` and `db` from the CSV recipe. Add features that are already
known for each sample, such as a survey score. By default, the featurizer
keeps these columns and reads their values directly from `X`. It leaves the
key and any declared cutoff out of the feature matrix.

```python
from sklink.feature_extraction import RelationalFeaturizer

X_extra = X.assign(nps_score=[9, 4, 7])
featurizer = RelationalFeaturizer(db, entity="customers", key="customer_id")
featurizer.fit(X_extra)
print(featurizer.get_feature_names_out()[:3])
```

<!-- output -->
```text
['nps_score' 'plan' 'count(tickets)']
```

## Find a join that passes validation but assigns the wrong history {#audit-entity-joins}

These two account IDs differ by one. They sit at the precision limit of a float64. Read both the primary key and the foreign key as text from the CSV files, before either can pass through a floating-point column. The example deliberately assigns one order to the wrong existing account during import. The source system's order ID gives us a second way to identify that order.

```python
from io import StringIO

import numpy as np
import pandas as pd

from sklink import Database, rebind
from sklink.feature_extraction import RelationalFeaturizer

a, b, empty = "9007199254740992", "9007199254740993", "9007199254740994"
customers_csv = StringIO(f"id\n{a}\n{b}\n{empty}\n")
orders_csv = StringIO(f"""order,buyer,placed
12,{a},2024-01-01
13,{b},2024-01-01
14,{b},2024-01-02
15,{b},2024-01-03
""")
customers = pd.read_csv(customers_csv, dtype={"id": "string"})
source = pd.read_csv(orders_csv, dtype={"buyer": "string"}, parse_dates=["placed"])
imported = source.copy()
imported.loc[imported["order"] == 13, "buyer"] = a
db = Database(
    {"customers": customers, "orders": imported},
    primary_keys={"customers": "id", "orders": "order"},
    relationships=[("orders.buyer", "customers.id")],
    time_columns={"orders": "placed"},
)
queries = pd.DataFrame({"id": [b, a, b, empty]})
counts = RelationalFeaturizer(
    db, entity="customers", key="id", include=["count(orders)"], passthrough=False
).fit(queries)
expected = queries["id"].map(source.groupby("buyer").size()).fillna(0)
observed = counts.transform(queries)[:, 0]
print(pd.DataFrame({"source": expected.astype(int), "observed": observed.astype(int)}))
```

<!-- output -->
```text
   source  observed
0       3         2
1       1         2
2       3         2
3       0         0
```

The repeated query for customer B exposes the same discrepancy twice. To trace it to the input, align the stored rows by the source order ID. A database can reorder rows by its primary key.

```python
stored = db.table("orders", output="pandas").set_index("order")
owners = source.set_index("order")["buyer"]
print(owners.index[owners.ne(stored["buyer"].reindex(owners.index))].tolist())
clean = db.with_tables(orders=source)
clean_counts = rebind(counts, clean).transform(queries)[:, 0]
np.testing.assert_array_equal(clean_counts, expected)
print(clean_counts.astype(int).tolist())
```

<!-- output -->
```text
[13]
[3, 1, 3, 0]
```

Use an independent identifier for this reconciliation. If the import already rounded an ID, consult an exact source export before rebuilding features or refitting a model. For composite keys compare the full tuple. See [database keys and validation](../tutorials/describe-your-database) for missing and unknown key policies.

## Check a prediction cutoff by deleting events {#audit-cutoff}

Fit the feature transformer on two customers, then query the same customer at two cutoffs. For each cutoff, evaluate the fitted transformer against a second database containing only the rows strictly before that instant. This checks events exactly at the cutoff as well as later events.

```python
as_of = pd.DataFrame(
    {
        "id": [b, b, empty],
        "at": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-03"]),
    }
)
training = pd.DataFrame({"id": [a, b], "at": pd.to_datetime(["2024-01-02"] * 2)})
temporal = RelationalFeaturizer(
    clean,
    entity="customers",
    key="id",
    time="at",
    include=["count(orders)"],
    passthrough=False,
).fit(training)
full = temporal.transform(as_of)[:, 0]
for cutoff, rows in as_of.groupby("at"):
    visible = source.loc[source["placed"] < cutoff]
    snapshot = clean.with_tables(orders=visible)
    physical = rebind(temporal, snapshot).transform(rows)[:, 0]
    np.testing.assert_array_equal(full[rows.index], physical)
print(full.astype(int).tolist())
```

<!-- output -->
```text
[1, 2, 0]
```

At the first cutoff, B's January 2 order is still invisible. At the second, its January 3 order is still invisible. A column updated after prediction on an already visible row needs its own availability check. The [temporal validation tutorial](../tutorials/time-and-cutoffs) explains label horizons, windows and time-based splits. The [pipeline recipes](./pipelines) show how to train an estimator on the resulting features.
