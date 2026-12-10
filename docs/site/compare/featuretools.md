---
title: "A Featuretools alternative for scikit-learn pipelines"
description: "Featuretools is no longer maintained. scikit-link computes relational features in each cross-validation fold, measured against DFS on the same splits."
date: 2026-11-28
---

<script setup>
import { data as featuretools } from '../../.vitepress/theme/featuretools.data'
</script>

# A Featuretools alternative for scikit-learn

**If you use Featuretools to aggregate related tables for a scikit-learn
model, scikit-link computes the same kind of features as a scikit-learn
transformer that is fitted inside each cross-validation fold. It also offers
trees and forests that learn the conditions inside aggregates, such as "orders
above 100 of type express", instead of choosing them from a fixed list.**

Featuretools introduced Deep Feature Synthesis: aggregations and
transformations stacked along the relationships of an `EntitySet`. scikit-link
keeps that idea and changes where it runs: inside the estimator, so that
`Pipeline`, `GridSearchCV` and `cross_val_score` handle it like any other
step.

## Featuretools is no longer maintained {#maintenance}

The [alteryx/featuretools](https://github.com/alteryx/featuretools)
repository was archived after a "no longer maintained" notice was committed
on 2026-12-08. Its last release, 1.31.0, came out on 2024-05-14, and it
does not run with pandas 3: with pandas 3.1.2, `EntitySet.add_dataframe`
raises a Woodwork error. The package still had 127,758 downloads in the
month before the notice ([pypistats](https://pypistats.org/packages/featuretools)).
Both facts were checked on 2026-12-09 with the GitHub and pypistats APIs.

## Measured on the same splits {#benchmark}

The benchmark harness runs Featuretools Deep Feature Synthesis (depth 2,
default primitives, `where` over the five most frequent values) and
`RelationalFeaturizer` with its defaults. Both feed the same LightGBM search
on RelBench's official rel-f1 splits and on five-fold cross-validation of
PKDD'99 loan default, with five seeds each. Both ran on one machine, so the
fit times and memory below compare with each other. Times
include feature computation. Memory is the peak resident memory over the fit
and the prediction, above its level at the start of each split; it is a lower
bound.

<BenchmarkBoard :boards="featuretools" resources />

On all three rel-f1 tasks, `RelationalFeaturizer` scores better: ROC AUC 0.882
against 0.792 on driver-top3 and 0.716 against 0.682 on driver-dnf, and a
mean absolute error of 4.046 against 4.400 on driver-position. Its pipeline
fitted in 7.4, 7.6 and 4.4 seconds, against 37 seconds, 3.5 minutes and 2.0
minutes for DFS. The DFS fit time includes building its `EntitySet` (about
0.4 s on these tables), while scikit-link's `Database` (about 0.3 s) is
built once before the timer; counting both the same way changes the
driver-top3 ratio from 5.1 to about 4.8 times. On rel-f1, DFS builds fewer
features (183 against about 700) and its peak memory is 1.6 to 2.5 times lower.

On PKDD'99 loan default (682 loans, about one million transactions), the
scores are close: ROC AUC 0.927 for `RelationalFeaturizer` against 0.916 for
DFS, a gap smaller than the spread between folds (standard deviation 0.045
and 0.043). scikit-link scored higher on 16 of the 25 splits and DFS on the
other 9. The cost differs more: the scikit-link pipeline fitted in 0.6
seconds and predicted in 0.1 seconds, against 3.5 minutes and 59 seconds
for DFS. The DFS fit includes building its `EntitySet` (about 3 s), while
scikit-link's `Database` (about 4 s) is built before the timer; counted the
same way, the fit takes about 4.6 seconds against 3.5 minutes. DFS again builds fewer features (182
against 276), but here its peak memory is higher (216 MB against 9 MB). The
hand-written aggregations of the [benchmarks page](../benchmarks) score
0.934 with LightGBM on the same splits, above both.

Open **How this run was made** under each board for the versions, the
hardware and the protocol. Home Credit is not in this comparison yet: its
data needs a Kaggle account.

## Side by side

| | Featuretools | scikit-link |
| --- | --- | --- |
| Describe the tables | `EntitySet`, `add_dataframe`, `add_relationship` | `Database(tables=..., primary_keys=..., relationships=...)` |
| Compute features | `ft.dfs(...)` returns a feature matrix | `RelationalFeaturizer(db, entity=..., key=...)`, a transformer |
| When categories and features are chosen | Once, on the data passed to `dfs` (often all of it), unless you split it yourself | In `fit`, from the training rows of each fold |
| Conditions inside aggregates | `where_primitives` on values you mark as interesting | Conditional means and sums by default (`conditional=True`), or learned by relational trees and forests |
| Point-in-time features | `cutoff_time` data frame, `training_window` | A cutoff column in `X` with `time=`, and `windows=["30D"]` |
| Models that read the tables | None; you pick a model for the matrix | Relational decision trees, random forests and gradient boosting |
| Catalog of primitives | Large, including transform primitives such as `month` | Aggregations; add transforms as columns, or register a primitive |

## The same feature in both

With `customers` and `orders` as pandas data frames and `y` one label per
customer, in Featuretools:

<!-- skip -->
```python
import featuretools as ft

es = ft.EntitySet(id="shop")
es = es.add_dataframe(
    dataframe_name="customers", dataframe=customers, index="customer_id"
)
es = es.add_dataframe(dataframe_name="orders", dataframe=orders, index="order_id")
es = es.add_relationship("customers", "customer_id", "orders", "customer_id")
matrix, definitions = ft.dfs(
    entityset=es, target_dataframe_name="customers", agg_primitives=["count", "mean"]
)
```

scikit-link, fitted inside a pipeline:

<!-- skip -->
```python
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklink import Database
from sklink.feature_extraction import RelationalFeaturizer

db = Database(
    tables={"customers": customers, "orders": orders},
    primary_keys={"customers": "customer_id", "orders": "order_id"},
    relationships=[("orders.customer_id", "customers.customer_id")],
)
model = make_pipeline(
    RelationalFeaturizer(
        db, entity="customers", key="customer_id", primitives=["count", "mean"]
    ),
    HistGradientBoostingClassifier(),
)
model.fit(customers[["customer_id"]], y)
```

## When Featuretools is the better fit

Choose Featuretools when you need its catalog of transform primitives, such as
date parts, or features computed once for a whole dataset outside a
scikit-learn workflow.

## Move your code

The [migration guide](https://scikit-link.rodrigo-arenas.com/stable/guides/migrate-from-featuretools)
maps each Featuretools step to scikit-link on the same data, including where
primitives, cutoff times, training windows and saved feature definitions. The
[comparison](./) covers getML, skrub and relational deep learning too.
