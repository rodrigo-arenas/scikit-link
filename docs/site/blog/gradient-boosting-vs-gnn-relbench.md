---
title: Gradient boosting vs graph neural networks on RelBench
description: Relational features and LightGBM on a CPU against the published graph neural network scores on seven RelBench classification tasks, with the wins and the losses.
date: 2026-12-09
---

# Gradient boosting vs graph neural networks on RelBench

**On seven RelBench classification tasks, scikit-link relational features
with a tuned LightGBM, fitted on a CPU, score within 3.1 ROC AUC points of the
published RDL graph neural network on every task, and beat it on two.** They
add 11 points on average over the LightGBM baseline that RelBench reports
with the entity table alone.

[RelBench](https://relbench.stanford.edu/) is a benchmark of real relational
databases, such as Formula 1 results, Stack Exchange posts and H&M purchases,
with fixed temporal train, validation and test splits. Its paper introduced
relational deep learning (RDL): a graph neural network that reads the rows
of every table through their keys. The paper also reports LightGBM on the
entity table alone, and that baseline loses by a wide margin.

That gap mixes two things: the model and the input. LightGBM there sees one
table, while the graph network sees all of them. This post keeps LightGBM and
changes the input: `RelationalFeaturizer` aggregates the related rows of each
entity into columns, inside the pipeline, and LightGBM learns from them.

## Results

ROC AUC on the official test tables. The scikit-link column is the mean of
5 seeds, fitted on the training table only and tuned on the validation table.
The other columns are copied from the RelBench and RelGNN papers.

| Task | LightGBM, entity table (reported) | scikit-link features + LightGBM | RDL, GNN (reported) | RelGNN (reported) |
|---|---|---|---|---|
| rel-f1 driver-top3 | 0.739 | **0.874** | 0.755 | 0.857 |
| rel-stack user-engagement | 0.634 | 0.905 | 0.906 | **0.908** |
| rel-trial study-outcome | 0.701 | 0.693 | 0.686 | **0.712** |
| rel-hm user-churn | 0.552 | 0.691 | 0.699 | **0.709** |
| rel-f1 driver-dnf | 0.686 | 0.710 | 0.726 | **0.753** |
| rel-event user-repeat | 0.680 | 0.750 | 0.769 | **0.796** |
| rel-amazon user-churn | 0.522 | 0.673 | 0.704 | **0.710** |

What the table shows:

- **Related tables matter more than the model family.** Relational features
  lift LightGBM on six of the seven tasks, by 11 points on average, and up
  to 27 points on rel-stack.
- **Gradient boosting on good features is close to the published GNN.** It
  beats RDL on driver-top3 and study-outcome, ties it on user-engagement,
  and trails it by 0.7 to 3.1 points on the other four.
- **The newer graph models still lead.** RelGNN is ahead on six of the seven
  tasks, by 1.8 to 4.6 points on five of them, with the largest gaps on
  rel-event user-repeat and rel-f1 driver-dnf.

## Why the features close most of the gap

A graph network learns which related rows to look at. Fixed aggregations,
such as the mean order amount, can miss that, because they summarize every
row the same way. `RelationalFeaturizer` searches aggregations with
conditions on the related rows, such as the count of a driver's past races
that ended in the top 3, and keeps the ones that help on the training
rows. Every statistic, from the category vocabularies to the thresholds, is
fitted on the training table only, and rows dated on or after each sample's
cutoff stay hidden. Those two rules are what keep a flattened-table pipeline
from leaking the future into validation.

## What it costs

The feature pipelines ran on a CPU, without a GPU. On rel-f1 a fit takes a
few seconds. On the larger databases, such as rel-hm with millions of
transactions, it takes from a few minutes to about 25 minutes. The
[benchmarks page](../benchmarks) lists the fit time and peak memory of every run.

## Caveats

- The graph network scores come from their papers and were not rerun here.
  Their training protocols are the ones their papers describe.
- The scikit-link pipelines tune LightGBM with 30 trials per task. The
  reported LightGBM baseline uses its paper's own budget.
- Seven of the twelve RelBench v1 classification tasks are covered so far.
  The other five have not been run yet.

## Reproduce it

The harness downloads RelBench, fits every method on the same splits and
writes one JSON file per task:

```shell
git clone https://github.com/rodrigo-arenas/scikit-link
cd scikit-link
uv sync --group benchmarks
uv run --group benchmarks --with relbench python -m benchmarks.run rel-f1 --download
```

See the [benchmarks page](../benchmarks) for every method, seed and protocol
note, including the native relational trees and boosting, and the
[benchmarks README](https://github.com/rodrigo-arenas/scikit-link/tree/main/benchmarks)
for the full set of options.

To try the same features on your own tables, start with the
[quickstart](https://scikit-link.rodrigo-arenas.com/stable/getting-started/quickstart).
