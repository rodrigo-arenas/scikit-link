---
title: scikit-link vs Featuretools, getML and skrub
description: How scikit-link relates to other Python tools for machine learning on multiple tables, and when to use each one.
date: 2026-11-27
pageClass: wide-page
aside: false
---

# scikit-link compared with other tools

**Use scikit-link to compute relational features inside a scikit-learn
pipeline or fit a decision tree that splits directly on related rows.
Both run on CPU.**

The matrix describes the latest release of scikit-link. See the
[installation guide](https://scikit-link.rodrigo-arenas.com/stable/getting-started/installation)
to try it.

## Capabilities by tool {#summary}

<CompareMatrix />

<llm-only>

| | scikit-link | Featuretools | getML community | skrub |
|---|---|---|---|---|
| scikit-learn estimator API | Yes | Partial | No | Yes |
| Learns conditions inside aggregations | Yes | No | No | No |
| Native relational trees and forests | Yes | No | No | No |
| Windows and macOS without Docker | Yes | Yes | No | Yes |
| PyPI release in the 12 months to 2026-12-09 | Yes | No | No | Yes |

</llm-only>

## Featuretools

Featuretools is no longer maintained: its repository was archived after a
notice committed on 2026-12-08, and its last release, 1.31.0, dates from
2024-05-14. The [Featuretools comparison](./featuretools#maintenance) cites
the sources and shows DFS and scikit-link measured on the same splits.
Latest PyPI releases on 2026-12-09: scikit-link 0.2.0 (2026-11-30), skrub
0.12.0 (2026-11-24), getML 1.5.1 (2025-05-16) and Featuretools 1.31.0
(2024-05-14).

Featuretools uses Deep Feature Synthesis to compose aggregations and
transformations as it follows relationships. It provides a catalog of
primitives and supports conditional aggregations over specified values.
See the [Featuretools guide to tuning DFS](https://featuretools.alteryx.com/en/stable/guides/tuning_dfs.html).

`RelationalFeaturizer` also follows relationships and can fit inside a
scikit-learn pipeline. A scikit-link tree or forest can search for split
conditions on related rows using the labels. See the
[Featuretools migration guide](https://scikit-link.rodrigo-arenas.com/stable/guides/migrate-from-featuretools)
for a side-by-side workflow, and
[scikit-link as a Featuretools alternative](./featuretools) for a summary.

## getML

getML offers its own engine and Python API for relational feature learning.
Community includes FastProp. Enterprise includes additional feature learners
such as Multirel and Relboost. See the [getML edition comparison](https://getml.com/latest/enterprise/feature-list/).
The Community engine runs in Docker on Windows and macOS. See the [getML
Docker installation guide](https://getml.com/latest/install/packages/docker/).

## skrub

skrub's `AggJoiner` aggregates an auxiliary dataframe before joining it to a
base dataframe. It is useful when you have a particular join and aggregation
in mind. DataOps lets you combine those steps with other dataframe operations
and validate the resulting plan. See the [skrub joining reference](https://skrub-data.org/stable/reference/joining.html)
and [DataOps guide](https://skrub-data.org/stable/data_ops.html).

## Relational deep learning

Graph neural networks and graph transformers learn representations of related
rows. Examples include [RelGNN](https://arxiv.org/abs/2502.06784) and
[RelGT](https://arxiv.org/abs/2505.10960). Pretrained relational foundation
models such as [KumoRFM-2](https://arxiv.org/abs/2604.12596) can also adapt to
new tasks. Compare scores on your task alongside hardware requirements and
the explanations you need for individual predictions. The
[benchmarks page](../benchmarks) lists published RelBench scores by task.

## Related reading

- [What is relational machine learning?](../relational-machine-learning)
- [Roadmap](../roadmap)
