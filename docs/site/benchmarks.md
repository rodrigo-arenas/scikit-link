---
title: Benchmarks against flattened-table pipelines
description: "How scikit-link compares with gradient boosting on flattened tables and published RelBench results: datasets, baselines, splits and tuning budgets."
kicker: Benchmarks
pageClass: wide-page
aside: false
---

<script setup>
import { data as featuretools } from '../.vitepress/theme/featuretools.data'
</script>

# Benchmarks

**The benchmark harness compares scikit-link estimators with gradient-boosted
decision trees (GBDTs) on the entity table alone or with hand-built relational
features, and with scores published for the same RelBench tasks.** The boards report each method’s split and tuning budget. Published reference scores retain the training protocol of their source.

<BenchmarkBoard />

On rel-f1 driver-position, the test races are more recent than the training
races, and their finishing position numbers are lower on average. A constant
prediction, the median of the training labels, shows how much of the error
comes from that drift: a model that learns the older level can score worse
than it. Open **How this run was made** under each board for its protocol.

## Featuretools Deep Feature Synthesis on the same splits {#featuretools}

These boards compare Featuretools DFS with `RelationalFeaturizer`, both
followed by the same LightGBM search. The two methods ran one after the
other on one machine, so their fit times, peak memory and feature counts
compare, except that the DFS fit time includes building its `EntitySet`
(about 0.4 s on rel-f1 and 3 s on PKDD'99) while scikit-link's `Database`
(about 0.3 s and 4 s) is built before the timer. Their result files are in
`benchmarks/results/featuretools/`; scikit-link scores can differ slightly from the boards above, which ran on
another machine with the same time-limited search.

<BenchmarkBoard :boards="featuretools" resources />

## Published RelBench reference scores {#current-published-results-on-relbench}

The LightGBM, RDL and RelGNN scores below come from the RelBench and RelGNN
papers; the scikit-link column comes from the runs above. LightGBM uses the
entity table alone, while the graph models also use relationships between
rows. The scores reflect differences in both the input and the model.

<ReferenceResults />

The KumoRFM-2 paper also reports LightGBM with hand-built relational features.
On 12 RelBench v1 binary classification tasks, mean ROC AUC was 63.67% with
entity-table inputs and 75.62% with the hand-built features. See [Table 3 of
the KumoRFM-2 paper](https://arxiv.org/html/2604.12596).

## What scikit-link is compared with

| Family | What it is |
|---|---|
| Entity table + GBDT | Uses the main table as a baseline for measuring the value of related tables |
| Manual features + GBDT | Uses task-specific aggregations based on public solutions and published recipes, where available |
| Deep Feature Synthesis + GBDT | Depth-2 Featuretools features in the `dfs_*` methods, [published above](#featuretools) for rel-f1 and PKDD'99. They require a separate pandas 2 environment. See the [DFS setup](https://github.com/rodrigo-arenas/scikit-link/tree/main/benchmarks#dfs-featuretools) |
| AutoML (planned) | AutoGluon Tabular on the manual features, and TabPFN on small datasets |
| Simple baseline | A constant prediction, such as the median of the training labels for a regression task |
| Published results | Scores reported by papers and leaderboards on the same official RelBench splits, marked *reported* and not run by us |
| scikit-link | `RelationalFeaturizer` with tuned gradient boosting, and relational gradient boosting, random forests and decision trees |

## Datasets

| Dataset | Tables | Task | Metric | Status |
|---|---|---|---|---|
| PKDD'99 Financial (Berka) | 8 | Loan default | ROC AUC | Published |
| RelBench rel-f1 | 9 | Driver DNF, top 3 and position | Official task metric | Published |
| RelBench rel-event | 5 | User repeat | ROC AUC | Published |
| RelBench rel-amazon | 3 | User churn | ROC AUC | Published |
| RelBench rel-trial | 15 | Study outcome | ROC AUC | Published |
| RelBench rel-stack | 7 | User engagement | ROC AUC | Published |
| RelBench rel-hm | 3 | User churn | ROC AUC | Published |
| RelBench rel-avito | 8 | Supported classification and regression tasks | Official task metric | Pending |
| Home Credit Default Risk | 7 | Loan default | ROC AUC | Published |
| Elo Merchant Category Recommendation | 4 | Customer loyalty | RMSE | Published |

The board above shows each dataset and task once its run is published.
RelBench tasks use the official temporal splits. `rel-amazon` needs much
more memory than the other RelBench databases; user churn is published and
its other tasks are pending. PKDD'99, Home Credit and Elo
use cross-validation. For Home Credit and Elo it runs on the labeled Kaggle
training data, because Kaggle's leaderboard scores hidden labels on a
separate test set. Downloading them needs a Kaggle account. For data
access, follow the [benchmark setup instructions](https://github.com/rodrigo-arenas/scikit-link/tree/main/benchmarks#get-the-data).

## Rules for a fair comparison

1. **Use the same splits for every method.** The harness follows official
   splits where defined, time-based splits where required by the task, and
   k-fold cross-validation otherwise. K-fold splits are stratified for
   binary classification and group repeated entity keys. The defaults are
   five folds for cross-validation and five seeds.
2. **Fit preprocessing inside each training fold.** This includes category
   vocabularies and feature catalogs. The harness records corrections to
   public feature recipes in the result metadata.
3. **Tune on an inner validation split.** Refit the selected configuration
   on the outer training split, then score it on the outer test split. The
   same budget applies to gradient boosting, relational trees and forests.
4. **Measure the whole pipeline.** Fit and prediction times include feature
   computation. Search time is reported separately, and peak memory covers
   the fit when memory measurement is available.

## Reproduce

Run these commands from a clone of the repository. `--list` shows available
datasets, tasks and methods. The Home Credit command needs the dataset in
the benchmark cache; the RelBench command downloads the database once and runs one task.

```bash
uv run python -m benchmarks.run --list
uv run --group benchmarks python -m benchmarks.run home_credit
uv run --group benchmarks --with relbench python -m benchmarks.run rel-f1 --task driver-dnf --download
```

The runner writes JSON files to `benchmarks/results/`. The benchmark board
uses those files, which record the splits, tuning budget, versions and hardware.
