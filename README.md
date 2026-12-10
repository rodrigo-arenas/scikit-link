<h1 align="center">
  <picture><img src="https://raw.githubusercontent.com/rodrigo-arenas/scikit-link/main/docs/content/public/brand/atlas-latente.svg" width="36%" align="middle" alt=""></picture>
  <picture><img src="https://raw.githubusercontent.com/rodrigo-arenas/scikit-link/main/docs/content/public/brand/scikit-link-wordmark.svg" width="45%" align="middle" alt="scikit-link"></picture>
</h1>

<p align="center">
  <a href="https://pypi.org/project/scikit-link/"><img src="https://img.shields.io/pypi/v/scikit-link?color=e8704e" alt="PyPI version"></a>
  <a href="https://pypi.org/project/scikit-link/"><img src="https://img.shields.io/pypi/pyversions/scikit-link" alt="Python versions"></a>
  <a href="https://github.com/rodrigo-arenas/scikit-link/actions/workflows/ci.yml"><img src="https://github.com/rodrigo-arenas/scikit-link/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://scikit-link.rodrigo-arenas.com/stable/"><img src="https://img.shields.io/badge/docs-stable-2f6f5e" alt="Documentation"></a>
  <a href="https://github.com/rodrigo-arenas/scikit-link/blob/main/LICENSE"><img src="https://img.shields.io/pypi/l/scikit-link" alt="License: MIT"></a>
  <a href="https://github.com/astral-sh/ruff"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json" alt="Ruff"></a>
</p>

<p align="center"><strong>Machine learning on multiple related tables, with the scikit-learn API.</strong></p>

Plenty of data lives in several tables: a customer and their orders, a
patient and their visits, a machine and its sensor readings, an account and
its transactions. scikit-link learns from those related rows directly. Put
one entity key per row in `X`, describe the tables and their keys in a
`Database`, and fit estimators that follow the keys inside ordinary
scikit-learn pipelines and cross-validation.

**Coming from Featuretools?** Its repository was archived after a "no longer
maintained" notice committed on 2026-12-08. On RelBench rel-f1 driver-top3, with the same splits and the same
LightGBM search, `RelationalFeaturizer` scored 0.882 ROC AUC against 0.792 for
Featuretools DFS, and fitted in 7.4 seconds against 37
([measured comparison](https://scikit-link.rodrigo-arenas.com/compare/featuretools#benchmark),
[migration guide](https://scikit-link.rodrigo-arenas.com/stable/guides/migrate-from-featuretools)).

<p align="center">
  <a href="https://scikit-link.rodrigo-arenas.com/stable/getting-started/quickstart">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/rodrigo-arenas/scikit-link/main/docs/content/public/brand/scikit-link-demo-dark.gif">
      <img src="https://raw.githubusercontent.com/rodrigo-arenas/scikit-link/main/docs/content/public/brand/scikit-link-demo-light.gif" width="100%" alt="Animation with real output from the quickstart data: the tables and keys of a shop database; a relational decision tree whose splits read the orders, order items and products tables; customer 4 following its path to class 1; a random forest whose trees learn different relational splits and where 93 of 100 trees vote class 1 for that customer; gradient boosting adding trees one after another, with expression importances that recover the two conditions behind the label; and pip install scikit-link.">
    </picture>
  </a>
</p>

<p align="center">
  <a href="https://scikit-link.rodrigo-arenas.com/">Website</a> ·
  <a href="https://scikit-link.rodrigo-arenas.com/stable/getting-started/quickstart">Quickstart</a> ·
  <a href="https://scikit-link.rodrigo-arenas.com/stable/">Documentation</a> ·
  <a href="https://scikit-link.rodrigo-arenas.com/stable/case-studies/">Case studies</a> ·
  <a href="https://scikit-link.rodrigo-arenas.com/benchmarks">Benchmarks</a> ·
  <a href="https://scikit-link.rodrigo-arenas.com/compare/">Comparison</a> ·
  <a href="https://scikit-link.rodrigo-arenas.com/roadmap">Roadmap</a>
</p>

For what changed in each version, see the [release notes](https://scikit-link.rodrigo-arenas.com/stable/release-notes).

## Why scikit-link

- **No hand-written joins and group-bys.** The estimators compute aggregates
  of the related rows themselves, such as `count(orders[type == 'express'])`,
  and relational trees learn which rows to count and with which conditions.
- **No leakage.** Every fold of a cross-validation learns its features from
  its own training rows, and a cutoff date per row of `X` hides the rows that
  happened after it.
- **Rules you can read.** A relational tree prints its splits as questions
  about the related tables, and `explain` shows what one prediction used.
- **Everything you know from scikit-learn.** `fit`, `predict`, `Pipeline`,
  `GridSearchCV`, ensembles and threshold tuning work as usual, and
  `RelationalFeaturizer` feeds any scikit-learn model, XGBoost or LightGBM.

## Results on RelBench

On seven [RelBench](https://relbench.stanford.edu/) classification tasks,
`RelationalFeaturizer` with a tuned LightGBM, fitted on a CPU, adds 11 ROC AUC
points on average over LightGBM on the entity table alone, and lands within
3.1 points of the published RDL graph neural network on every task.

| Task (ROC AUC, test) | LightGBM, entity table | scikit-link + LightGBM | RDL, GNN |
|---|---|---|---|
| rel-f1 driver-top3 | 0.739 | **0.874** | 0.755 |
| rel-stack user-engagement | 0.634 | 0.905 | **0.906** |
| rel-trial study-outcome | **0.701** | 0.693 | 0.686 |
| rel-hm user-churn | 0.552 | 0.691 | **0.699** |
| rel-amazon user-churn | 0.522 | 0.673 | **0.704** |

The LightGBM and RDL columns are the scores reported in the RelBench paper.
scikit-link scores are the mean of 5 seeds on the official splits, trained on
the training table only. The [benchmarks page](https://scikit-link.rodrigo-arenas.com/benchmarks)
has every task, including where scikit-link loses, and the
[write-up](https://scikit-link.rodrigo-arenas.com/blog/gradient-boosting-vs-gnn-relbench)
compares it with newer graph models too.

## Install

scikit-link requires Python 3.12 or later. Install it from PyPI:

```bash
pip install "scikit-link[pandas]"
```

The extra installs pandas, which the examples use; `[polars]` and `[pyarrow]`
are the other table formats. Numba installs with the package and compiles the
tree loops, with the same models. The distribution is called `scikit-link` and
the import is `sklink`.

## Quickstart

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rodrigo-arenas/scikit-link/blob/v0.2.0/examples/quickstart.ipynb)

```python
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklink.datasets import make_relational_classification
from sklink.feature_extraction import RelationalFeaturizer
from sklink.inspection import export_text
from sklink.tree import RelationalDecisionTreeClassifier

# A Database of customers, orders, order items and products, and X with one
# row per customer. Build your own with sklink.Database(tables=...,
# primary_keys=..., relationships=[("orders.customer_id", "customers.customer_id")]).
db, X, likes_toys = make_relational_classification(
    1000, signal="multihop", random_state=0
)

# The label hides a rule across tables: customers who buy toys (order items
# and their products) and placed an express order above 100 (orders).
orders = db.table("orders")
big_express = orders.query("type == 'express' and amount > 100")["customer_id"]
y = (likes_toys & X["customer_id"].isin(big_express)).astype(int)

# 1. Relational features for any scikit-learn estimator.
pipe = make_pipeline(
    RelationalFeaturizer(db, entity="customers", key="customer_id"),
    HistGradientBoostingClassifier(),
)
print(f"accuracy {cross_val_score(pipe, X, y, cv=5).mean():.3f}")

# 2. A decision tree that learns conditions across tables.
tree = RelationalDecisionTreeClassifier(
    db, entity="customers", key="customer_id", max_depth=2, min_impurity_decrease=0.01
)
print(export_text(tree.fit(X, y)))
```

<!-- output -->
```text
accuracy 0.959
|--- exists(orders[amount > 100.55 & type == 'express']) <= 0.500
|   |--- class: 0
|--- exists(orders[amount > 100.55 & type == 'express']) >  0.500
|   |--- proportion(orders.order_items[products.category == 'toys']) <= 0.100
|   |   |--- class: 0
|   |--- proportion(orders.order_items[products.category == 'toys']) >  0.100
|   |   |--- class: 1
```

## What you can do

| Task | How it works |
|---|---|
| Turn related rows into features for any estimator | `RelationalFeaturizer` aggregates the related rows of each entity into columns, such as the number of visits or the mean transaction amount, one row per sample, for any scikit-learn model. |
| Classify or regress directly on related tables | Relational decision trees, random forests and gradient boosting learn which related rows to aggregate while they fit. A split can ask whether an entity has any related row above a learned threshold within a learned category. |
| Cluster entities or find anomalies, without labels | `RelationalKMeans` and `RelationalClusteringTree` group entities by their related rows; `RelationalIsolationForest` ranks the entities whose related rows look unlike anyone else's. |
| Prepare the tables with scikit-learn | `TransformedTablesEstimator` fits scikit-learn transformers, such as a text embedding or a scaler, on the related rows that the training samples reach, and the model learns from the transformed tables. |
| Predict at a point in time without leakage | Give each sample a cutoff date so only earlier rows are used, and validate on later periods with `TemporalCutoffSplit`. Every fold learns its categories and thresholds from its training samples only. |
| Explain a prediction | `sklink.inspection` traces the decision path of one sample, groups feature importances by table or column, and exports fitted rules as text or JSON. |
| Plot the schema and the model | `sklink.plotting` draws the tables and keys, a fitted tree, importances and the path of one prediction, as in the gallery below. |
| Use the tables you already have | A `Database` takes pandas, Polars or PyArrow tables, dictionaries of NumPy columns, or Parquet file paths, read a few columns at a time to keep memory low on large tables. Composite keys, several levels of relationships and dated rows are supported. |
| Add your own aggregations | Register a custom primitive, such as the spread between the largest and smallest value, and request it by name. |
| Save and deploy a model | `sklink.detach` drops the tables before pickling, and `sklink.rebind` attaches fresh tables to score new entities. |
| Fit faster | The tree loops are compiled with Numba, which installs with the package, and `n_jobs` grows forest trees in parallel, with the same fitted model. |

The examples use a small shop, with customers, orders, order items and
products, because it is easy to follow; the same code applies to any tables
linked by keys.

## Plot gallery

These four `sklink.plotting` displays use the customers and orders from
`sklink.datasets.load_shop()`. The target marks customers who placed at least
three orders. Select a figure for the full-size view or see how to create it
in the [plotting reference](https://scikit-link.rodrigo-arenas.com/stable/api/sklink.plotting).

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="https://raw.githubusercontent.com/rodrigo-arenas/scikit-link/main/docs/assets/readme/schema.png"><picture><img src="https://raw.githubusercontent.com/rodrigo-arenas/scikit-link/main/docs/assets/readme/schema.png" width="100%" alt="The customer primary key links 24 customers to 56 orders."></picture></a><br>
      <strong>Database schema</strong>
    </td>
    <td width="50%" valign="top">
      <a href="https://raw.githubusercontent.com/rodrigo-arenas/scikit-link/main/docs/assets/readme/tree.png"><picture><img src="https://raw.githubusercontent.com/rodrigo-arenas/scikit-link/main/docs/assets/readme/tree.png" width="100%" alt="The selected customer follows the branch for more than 2.5 orders."></picture></a><br>
      <strong>Decision tree</strong>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="https://raw.githubusercontent.com/rodrigo-arenas/scikit-link/main/docs/assets/readme/importance.png"><picture><img src="https://raw.githubusercontent.com/rodrigo-arenas/scikit-link/main/docs/assets/readme/importance.png" width="100%" alt="A flow diagram breaks down forest importance by table, column and aggregation."></picture></a><br>
      <strong>Feature importance</strong>
    </td>
    <td width="50%" valign="top">
      <a href="https://raw.githubusercontent.com/rodrigo-arenas/scikit-link/main/docs/assets/readme/explanation.png"><picture><img src="https://raw.githubusercontent.com/rodrigo-arenas/scikit-link/main/docs/assets/readme/explanation.png" width="100%" alt="Order count occurs on 10 of the 16 decision paths for this customer."></picture></a><br>
      <strong>One prediction</strong>
    </td>
  </tr>
</table>

## Learn by example

- [Churn from raw tables to a deployed model](https://scikit-link.rodrigo-arenas.com/stable/case-studies/subscription-churn):
  monthly cutoffs, temporal cross-validation, explanations and deployment.
- [scikit-learn ensembles and cost-based thresholds](https://scikit-link.rodrigo-arenas.com/stable/case-studies/scikit-learn-toolbox)
  on relational models.
- [Forecasts with calibrated prediction intervals](https://scikit-link.rodrigo-arenas.com/stable/case-studies/machine-condition-intervals)
  from sensor readings and repair logs.
- [Segments and anomalies without labels](https://scikit-link.rodrigo-arenas.com/stable/case-studies/segment-and-flag-accounts)
  from bank transactions.
- [Migrate from Featuretools](https://scikit-link.rodrigo-arenas.com/stable/guides/migrate-from-featuretools) if you
  use deep feature synthesis today.

## How it compares

| | scikit-link | Featuretools | getML community | skrub |
|---|---|---|---|---|
| scikit-learn estimator API | Yes | Partial | No | Yes |
| Learns conditions inside aggregations | Yes | No | No | No |
| Native trees, forests and gradient boosting on related tables | Yes | No | No | No |
| Install on Windows and macOS without Docker | Yes | Yes | No | Yes |
| Latest PyPI release, checked 2026-12-09 | 2026-11-30 | 2024-05-14 (archived) | 2025-05-16 | 2026-11-24 |

skrub and scikit-link are meant to work together. The
[comparison page](https://scikit-link.rodrigo-arenas.com/compare/) explains when
to use each one, and the [benchmarks](https://scikit-link.rodrigo-arenas.com/benchmarks)
compare scikit-link with gradient boosting on hand-built features, on the same
splits and tuning budget.

## When not to use scikit-link

- **Your data is already one row per sample.** Use scikit-learn directly;
  scikit-link adds nothing.
- **You know the one join and aggregation you need.** `pandas` `groupby` and
  `merge`, or skrub's `AggJoiner`, are simpler.
- **You need the best possible score.** On seven of the eight RelBench tasks
  in the benchmarks, the published RelGNN graph neural network scores higher
  than scikit-link's best run; the exception is rel-f1 driver-top3. On
  rel-trial study-outcome, LightGBM on the entity table alone also beats
  scikit-link's features (0.713 against 0.693 ROC AUC). See the
  [benchmarks](https://scikit-link.rodrigo-arenas.com/benchmarks).
- **Your tables are too large to read into Python.** Compute aggregates in
  your database first; scikit-link reads the tables you pass to it and does
  not manage databases.
- **You need a stable API today.** scikit-link is alpha (0.x); pin the version.

## Contribute

scikit-link is young, and contributions of every size help:

- **Share your schema.** Tell us about your tables and task in
  [GitHub Issues](https://github.com/rodrigo-arenas/scikit-link/issues);
  real use cases decide what comes next.
- **Report a bug or ask for a feature** in
  [Issues](https://github.com/rodrigo-arenas/scikit-link/issues).
- **Add an aggregation.** A new primitive is a small, self-contained first
  pull request; see [custom primitives](https://scikit-link.rodrigo-arenas.com/stable/tutorials/custom-primitives).
- **Add a benchmark** dataset or a documentation example.

[CONTRIBUTING.md](https://github.com/rodrigo-arenas/scikit-link/blob/main/CONTRIBUTING.md) covers the development setup, the checks
and the testing policy. Security reports follow [SECURITY.md](https://github.com/rodrigo-arenas/scikit-link/blob/main/SECURITY.md).
If scikit-link is useful to you, a star on GitHub helps others find it.

## Citing

If scikit-link helps your research, please cite it. GitHub's "Cite this
repository" button reads [CITATION.cff](https://github.com/rodrigo-arenas/scikit-link/blob/main/CITATION.cff); in BibTeX:

```bibtex
@software{arenas_scikit_link,
  author  = {Arenas, Rodrigo},
  title   = {scikit-link: Machine learning on multiple related tables, with the scikit-learn API},
  year    = {2026},
  url     = {https://github.com/rodrigo-arenas/scikit-link},
  license = {MIT}
}
```

## Related projects

Other open-source projects by the same author:

- [Sklearn-genetic-opt](https://github.com/rodrigo-arenas/Sklearn-genetic-opt):
  hyperparameter tuning and feature selection for scikit-learn, an
  alternative to `GridSearchCV` and `RandomizedSearchCV`.
- [Ciaren](https://github.com/ciaren-labs/Ciaren): a local-first visual ETL
  and data preparation tool that exports pandas or Polars code.
- [pyworkforce](https://github.com/rodrigo-arenas/pyworkforce): queuing,
  scheduling, rostering and optimization tools for workforce management.

## License

[MIT](https://github.com/rodrigo-arenas/scikit-link/blob/main/LICENSE)
