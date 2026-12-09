"""sklink.plotting figures of how models fit: forests, split searches, temporal
cross-validation and the live progress of ``fit``.

The models are fitted once per module on a small seeded synthetic database.
Figures are checked through what they publish (the SVG parsed as XML, the HTML,
the text summary and the JSON data) against what the library computes on its
own: ``oob_score_``, ``score``, ``export_dict`` and the splitter's indices.
"""

import datetime as dt
import importlib.util
import json
import pickle
import re
import sys
import types
import warnings
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

# scikit-learn 1.10 accepts only subclasses of FitCallback as callbacks.
from sklink._compat import FitCallback  # noqa: PLC2701
from sklink.datasets import load_shop, make_relational_classification
from sklink.ensemble import (
    RelationalGradientBoostingClassifier,
    RelationalRandomForestClassifier,
    RelationalRandomForestRegressor,
)
from sklink.inspection import export_dict
from sklink.model_selection import TemporalCutoffSplit
from sklink.plotting import (
    CutoffSplitDisplay,
    ForestDisplay,
    LeafSupportDisplay,
    LiveFit,
    SearchDisplay,
)
from sklink.tree import (
    RelationalDecisionTreeClassifier,
    RelationalDecisionTreeRegressor,
)

RELATIONAL = {"entity": "customers", "key": 0}
SVG = "{http://www.w3.org/2000/svg}"
HAS_CALLBACKS = importlib.util.find_spec("sklearn.callback") is not None
needs_callbacks = pytest.mark.skipif(
    not HAS_CALLBACKS, reason="callbacks are new in scikit-learn 1.9"
)


@pytest.fixture(scope="module")
def data():
    db, X, y = make_relational_classification(260, signal="mixed", random_state=0)
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)
    return db, X_train, X_test, y_train, y_test


@pytest.fixture(scope="module")
def forest(data):
    db, X, _, y, _ = data
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # too few trees for OOB
        return RelationalRandomForestClassifier(
            db,
            **RELATIONAL,
            n_estimators=25,
            max_depth=4,
            oob_score=True,
            random_state=0,
        ).fit(X, y)


@pytest.fixture(scope="module")
def tree(data):
    db, X, _, y, _ = data
    # One learned condition per aggregate, the search these checks describe.
    return RelationalDecisionTreeClassifier(
        db,
        **RELATIONAL,
        max_depth=4,
        max_conditions=1,
        record_candidates=9,
        random_state=0,
    ).fit(X, y)


@pytest.fixture(scope="module")
def panel():
    """A population of 24 monthly cutoffs, 10 rows each."""
    cutoffs = np.arange("2024-01", "2026-01", dtype="datetime64[M]").astype(
        "datetime64[D]"
    )
    X = np.empty((240, 2), dtype=object)
    X[:, 0] = np.tile(np.arange(10), 24)
    X[:, 1] = np.repeat(cutoffs, 10)
    return X


def parse(display):
    return ET.fromstring(display.to_svg())


def classes(element):
    return set((element.get("class") or "").split())


def texts(root):
    return ["".join(t.itertext()) for t in root.iter(f"{SVG}text")]


# -- every figure -----------------------------------------------------------------
@pytest.fixture(scope="module")
def figures(data, forest, tree, panel):
    _, X, X_test, y, y_test = data
    return {
        "forest": ForestDisplay.from_estimator(
            forest, X, y, X_test=X_test, y_test=y_test
        ),
        "forest-bare": ForestDisplay.from_estimator(forest),
        "search": SearchDisplay.from_estimator(tree),
        "leaf-support": LeafSupportDisplay.from_estimator(tree, X_test),
        "cutoff": CutoffSplitDisplay.from_splitter(
            TemporalCutoffSplit(time=1, n_splits=3, label_horizon="40D"), panel
        ),
        "cutoff-kfold": CutoffSplitDisplay.from_splitter(KFold(3), panel, time=1),
    }


@pytest.mark.parametrize(
    "name",
    ["forest", "forest-bare", "search", "leaf-support", "cutoff", "cutoff-kfold"],
)
def test_figures_render_and_rebuild_from_their_json(figures, name):
    """Each figure is valid SVG, self-contained HTML and text, and ``to_dict``
    is JSON that draws the same figure again without the model."""
    display = figures[name]
    assert parse(display).tag == f"{SVG}svg"
    html = display.to_html()
    assert set(re.findall(r"https?://[^\s\"')]+", html)) <= {
        "http://www.w3.org/2000/svg"
    }
    assert display.to_text().strip()
    data = json.loads(json.dumps(display.to_dict()))
    assert data["kind"] == display._kind
    args = dict(data["data"])
    first = next(iter(args))
    rebuilt = type(display)(args.pop(first), **args)
    assert rebuilt.to_text() == display.to_text()
    assert rebuilt.to_dict() == data


# -- LeafSupportDisplay -----------------------------------------------------------
def test_leaf_support_matches_fitted_leaf_routes():
    shop = load_shop(output="numpy")
    bands = np.repeat(np.arange(3), 8)
    X = np.column_stack((bands, shop.X[:, 0]))
    y = np.array([f"{i} <{'信頼' * 20}>" for i in bands])
    weights = np.arange(24, dtype=float)
    flip = FunctionTransformer(lambda X: X[:, ::-1])
    model = RelationalDecisionTreeClassifier(
        shop.database,
        **RELATIONAL,
        max_depth=2,
        max_relationship_depth=0,
        random_state=0,
    )
    pipeline = Pipeline([("flip", flip), ("tree", model)]).fit(
        X, y, tree__sample_weight=weights
    )
    fitted_leaves = model.apply(X[weights > 0, ::-1])
    leaf_ids = np.unique(fitted_leaves).tolist()
    assert len(leaf_ids) == 3
    selected = leaf_ids[-1]
    row = X[1:][fitted_leaves == selected][:1]
    X_supplied = np.repeat(row, 5, axis=0)
    display = LeafSupportDisplay.from_estimator(pipeline, X_supplied, top=1)
    rows = display.to_dict()["data"]["leaves"]
    assert [r["id"] for r in rows] == leaf_ids
    assert [r["train_count"] for r in rows] == [
        np.count_nonzero(fitted_leaves == leaf) for leaf in leaf_ids
    ]
    assert [r["sample_count"] for r in rows] == [0, 0, 5]

    root = parse(display)
    shown = texts(root)
    assert "Training (23 rows)" in shown
    assert "Supplied X (5 rows)" in shown
    assert f"Leaf {selected}" in shown
    assert f"Leaf {leaf_ids[0]}" not in shown
    assert "Other leaves (2)" in shown
    assert "100.0%" in shown
    assert any(t.endswith("…") and "class" in t for t in shown)
    summary = display.to_text()
    assert model.predict(row[:, ::-1])[0] in summary
    assert "5/5 (100.0%)" in summary
    assert "0/5 (0.0%)" in summary
    share = np.count_nonzero(fitted_leaves == selected) / np.count_nonzero(weights)
    assert f"{(1 - share) * 100:+.1f} pp" in summary
    assert root.findtext(f"{SVG}desc") == summary
    first_group = next(
        g for g in root.iter(f"{SVG}g") if f"Leaf {selected}" in texts(g)
    )
    training, supplied = first_group.findall(f"{SVG}rect")
    assert training.get("x") == supplied.get("x")
    assert float(training.get("width")) / float(supplied.get("width")) == pytest.approx(
        share, abs=1e-4
    )
    # Excluding all rows of one leaf makes the largest change a decrease.
    without = X[1:][fitted_leaves != selected]
    shifted = LeafSupportDisplay.from_estimator(pipeline, without, top=1)
    assert f"Leaf {selected}" in texts(parse(shifted))


@pytest.mark.parametrize("class_id", [0, 1234567.0])
def test_leaf_support_of_a_stump_counts_each_population_row(class_id):
    shop = load_shop(output="numpy")
    model = RelationalDecisionTreeClassifier(
        shop.database, **RELATIONAL, random_state=0
    ).fit(shop.X, np.full(len(shop.X), class_id))
    X_supplied = shop.X[[0, 0, 1]]
    display = LeafSupportDisplay.from_estimator(model, X_supplied, top=None)
    assert display.to_dict()["data"]["leaves"] == [
        {
            "id": 0,
            "label": f"class {class_id}",
            "train_count": len(shop.X),
            "sample_count": 3,
        }
    ]
    assert f"{len(shop.X)}/{len(shop.X)} (100.0%)" in display.to_text()
    assert "3/3 (100.0%)" in display.to_text()
    assert "Other leaves" not in texts(parse(display))


# -- ForestDisplay ----------------------------------------------------------------
def test_forest_scores_match_the_forest(figures, forest, data):
    """The last out-of-bag score is the forest's ``oob_score_`` (every training
    sample has an out-of-bag tree by then), and the last test score is
    ``score`` on the test set."""
    _, _, X_test, _, y_test = data
    scores = figures["forest"].scores
    assert scores["metric"] == "accuracy"
    assert len(scores["oob"]) == len(scores["test"]) == len(forest.estimators_)
    assert scores["coverage"][-1] == 1.0
    assert scores["oob"][-1] == pytest.approx(forest.oob_score_)
    assert scores["test"][-1] == pytest.approx(forest.score(X_test, y_test))
    root = parse(figures["forest"])
    assert any(t.startswith("OOB ") for t in texts(root))
    assert any(t.startswith("test ") for t in texts(root))
    assert "out-of-bag accuracy" in figures["forest"].to_text()


def test_forest_matrix_counts_where_trees_ask_each_expression(figures, forest):
    """Each row of the matrix counts the trees that ask the expression, and
    marks the shallowest depth at which each tree asks it."""
    display = figures["forest-bare"]
    exported = export_dict(forest)
    expected = {}
    for i, estimator in enumerate(exported["estimators"]):
        nodes = {n["id"]: n for n in estimator["nodes"]}
        depth = {0: 0}
        for node_id in sorted(nodes):
            node = nodes[node_id]
            if not node["leaf"]:
                for child in (node["left"], node["right"]):
                    depth[child] = depth[node_id] + 1
                name = node["expression_name"]
                best = expected.setdefault(name, {})
                best[i] = min(best.get(i, depth[node_id]), depth[node_id])
    rows = display._usage()
    assert len(rows) == len(expected)
    for name, depths in rows:
        assert {i: d for i, d in enumerate(depths) if d is not None} == expected[name]
    root = parse(display)
    drawn = [g for g in root.iter(f"{SVG}g") if "row" in classes(g)]
    assert len(drawn) == min(display.top, len(rows))
    n = len(forest.estimators_)
    first = drawn[0]
    assert f"{sum(d is not None for d in rows[0][1])}/{n}" in texts(first)
    roots = sum(1 for c in first.iter(f"{SVG}circle") if "d0" in classes(c))
    assert roots == sum(d == 0 for d in rows[0][1])
    leaves = [c for c in root.iter(f"{SVG}circle") if "leaf" in classes(c)]
    assert len(leaves) == n
    assert "OOB" not in " ".join(texts(root))


def test_forest_regressor_scores_r2(data):
    db, X, X_test, y, y_test = data
    target = y + np.linspace(0, 1, len(y))
    forest = RelationalRandomForestRegressor(
        db, **RELATIONAL, n_estimators=12, max_depth=3, random_state=0
    ).fit(X, target)
    display = ForestDisplay.from_estimator(
        forest, X, target, X_test=X_test, y_test=y_test + 0.5
    )
    assert display.scores["metric"] == "R²"
    assert display.scores["test"][-1] == pytest.approx(
        forest.score(X_test, y_test + 0.5)
    )


def test_forest_display_draws_boosting_by_iteration(data):
    """A boosting model is drawn as a forest of its trees in fitting order,
    with its held-out score after each iteration from its staged predictions;
    for three classes, each iteration has three trees."""
    db, X, X_test, y, y_test = data
    labels = np.where(y == 1, 2, np.arange(len(y)) % 2)
    test_labels = np.where(y_test == 1, 2, np.arange(len(y_test)) % 2)
    model = RelationalGradientBoostingClassifier(
        db, **RELATIONAL, n_estimators=4, max_depth=2, random_state=0
    ).fit(X, labels)
    display = ForestDisplay.from_estimator(
        model, X, labels, X_test=X_test, y_test=test_labels
    )
    staged = [np.mean(p == test_labels) for p in model.staged_predict(X_test)]
    assert display.scores["unit"] == "iterations"
    assert display.scores["oob"] is None
    np.testing.assert_allclose(display.scores["test"], staged)
    text = display.to_text()
    assert text.splitlines()[0].startswith(
        "Relational gradient boosting classifier: 4 iterations, 12 trees"
    )
    assert "after 4 iterations" in text
    assert "Test accuracy by number of iterations" in display._repr_html_()
    again = ForestDisplay(**display.to_dict()["data"])
    assert again.to_text() == text
    longer = {**display.scores, "test": display.scores["test"] * 3}
    with pytest.raises(ValueError, match="the model has 4 iterations"):
        ForestDisplay(display.forest, scores=longer)


def test_forest_in_a_pipeline_and_wrong_training_data(forest, data):
    """A pipeline is unwrapped to its forest, and the steps before it transform
    the training and test data before they are scored."""
    from sklearn.preprocessing import FunctionTransformer

    _, X, X_test, y, y_test = data
    pipeline = Pipeline([("same", FunctionTransformer()), ("forest", forest)])
    display = ForestDisplay.from_estimator(
        pipeline, X, y, X_test=X_test, y_test=y_test, top=3
    )
    assert display.scores["oob"][-1] == pytest.approx(forest.oob_score_)
    assert display.scores["test"][-1] == pytest.approx(pipeline.score(X_test, y_test))
    assert len([g for g in parse(display).iter(f"{SVG}g") if "row" in classes(g)]) == 3
    with pytest.raises(ValueError, match="training data of the forest"):
        ForestDisplay.from_estimator(forest, X[:20], y[:20])  # rows, any table
    with pytest.raises(ValueError, match="top must be a positive int"):
        ForestDisplay(export_dict(forest), top=0)
    with pytest.raises(ValueError, match="for a fitted relational forest"):
        ForestDisplay({"nodes": []})


# -- SearchDisplay ----------------------------------------------------------------
def test_search_draws_every_recorded_candidate_chosen_first(figures, tree):
    """One row per recorded candidate, in the order of ``export_dict``, the
    node's own question ringed, filled dots for filtered aggregates, and the
    margin over the runner-up as the tree scored it."""
    display = figures["search"]
    candidates = export_dict(tree)["nodes"][0]["candidates"]
    root = parse(display)
    rows = [g for g in root.iter(f"{SVG}g") if "cand" in classes(g)]
    assert len(rows) == len(candidates) == 9
    assert "chosen" in classes(rows[0])
    for row, candidate in zip(rows, candidates, strict=True):
        title = row.find(f".//{SVG}text/{SVG}title").text
        assert title == candidate["expression"]
        dot = next(
            c for c in row.iter(f"{SVG}circle") if c.find(f"{SVG}title") is not None
        )
        filtered = "[" in candidate["expression"]
        assert ("conditioned" in classes(dot)) == filtered
    assert sum(1 for c in root.iter(f"{SVG}circle") if "ring" in classes(c)) == 2
    best, runner = candidates[0]["improvement"], candidates[1]["improvement"]
    margin = f"{(best / runner - 1) * 100:.0f}% more"
    assert margin in display.to_text()
    first_line = display.to_text().splitlines()[1]
    assert first_line.startswith(" *")
    assert candidates[0]["expression"] in first_line


def _one_node(*candidates):
    return {
        "nodes": [
            {
                "id": 0,
                "leaf": False,
                "left": 1,
                "right": 2,
                "n_samples": 10,
                "candidates": [
                    {
                        "expression": n,
                        "kind": "numeric",
                        "threshold": 1.0,
                        "improvement": g,
                    }
                    for n, g in candidates
                ],
            },
            {"id": 1, "leaf": True},
            {"id": 2, "leaf": True},
        ]
    }


def test_search_reads_quoted_names_and_near_ties():
    """Brackets and parentheses inside quoted names do not make a question a
    filtered aggregate, and a near tie is not rounded to "0% more"."""
    display = SearchDisplay(
        _one_node(
            ("mean(orders.`price[usd]`)", 1.004),
            ("`score(v2)`", 1.0),
            ("max(orders.amount[type == 'a'])", 0.5),
        )
    )
    assert display._kinds == {
        "mean(orders.`price[usd]`)": "aggregate",
        "`score(v2)`": "column",
        "max(orders.amount[type == 'a'])": "conditioned",
    }
    text = display.to_text()
    assert "0.4% more impurity decrease than the runner-up" in text
    assert "3 best questions recorded" in text


def test_search_without_any_decrease_draws_a_plain_axis():
    """Without any decrease the axis reads one ``0``; two decreases equal up to
    float rounding are a tie too."""
    display = SearchDisplay(_one_node(("x", 0.0), ("y", 0.0)))
    labels = [t.text for t in parse(display).iter(f"{SVG}text") if "lbl" in classes(t)]
    assert labels.count("0") == 1
    assert "A tie" in display.to_text()
    rounded = SearchDisplay(_one_node(("x", 0.1 + 0.2), ("y", 0.3)))
    assert "A tie" in rounded.to_text()


@pytest.mark.parametrize(
    ("second_gain", "finding"),
    [(10.0, "A tie in raw impurity decrease"), (12.0, "larger raw impurity decrease")],
)
def test_search_compares_recorded_gains_before_the_condition_penalty(
    second_gain, finding
):
    tree = _one_node(("x", 10.0), ("mean(orders.amount[type == 'a'])", second_gain))
    tree["params"] = {"condition_penalty": 0.2}
    display = SearchDisplay(tree)
    assert finding in display.to_text()
    assert finding in " ".join(texts(parse(display)))


def test_search_prints_distinguishing_filters_and_scores_in_the_figure():
    prefix = "mean(orders.amount[delivery_method == 'express' & destination == "
    display = SearchDisplay(
        _one_node((prefix + "'north'])", 3.125), (prefix + "'south'])", 3.12))
    )
    rows = [g for g in parse(display).iter(f"{SVG}g") if "cand" in classes(g)]
    for row, region, score in zip(
        rows, ["north", "south"], ["3.125", "3.12"], strict=True
    ):
        # A reader looking at a static export cannot rely on hover text.
        for title in row.iter(f"{SVG}title"):
            title.text = ""
        visible = "".join(row.itertext())
        assert region in visible
        assert score in visible


def test_search_keeps_the_gain_scale_for_small_regression_targets():
    X = np.array([[0, 0], [0, 0], [0, 1], [1, 0], [1, 1], [1, 1]])
    model = RelationalDecisionTreeRegressor(max_depth=1, random_state=0).fit(
        X, 1e-7 * X[:, 0]
    )
    display = SearchDisplay.from_estimator(model)
    gains = [c["improvement"] for c in export_dict(model)["nodes"][0]["candidates"]]
    root = parse(display)
    scores = [float(e.text) for e in root.iter(f"{SVG}text") if "score" in classes(e)]
    assert scores == pytest.approx(gains, rel=0.001, abs=0)
    assert "A tie" not in display.to_text()
    assert "1.5e-14" in display.to_text()
    ticks = [e.text for e in root.iter(f"{SVG}text") if "lbl" in classes(e)]
    assert any(t and "e-" in t for t in ticks)


def test_search_of_another_node_and_its_errors(tree, forest, data):
    exported = export_dict(tree)
    split = next(n for n in exported["nodes"][1:] if not n["leaf"])
    display = SearchDisplay(exported, node=split["id"])
    assert display.to_text().startswith(f"node {split['id']} (depth 1,")
    leaf = next(n for n in exported["nodes"] if n["leaf"])
    with pytest.raises(ValueError, match="split node"):
        SearchDisplay(exported, node=leaf["id"])
    with pytest.raises(TypeError, match=r"forest.estimators_\[0\]"):
        SearchDisplay.from_estimator(forest)
    with pytest.raises(ValueError, match="record_candidates > 0"):
        SearchDisplay.from_estimator(forest.estimators_[0])
    with pytest.raises(ValueError, match="node must be an int"):
        SearchDisplay(exported, node="0")
    # A boosting model records the questions of its trees like a forest.
    db, X, _, y, _ = data
    boosting = RelationalGradientBoostingClassifier(
        db, **RELATIONAL, n_estimators=2, max_depth=1, record_candidates=3
    ).fit(X, y)
    with pytest.raises(TypeError, match=r"model.estimators_\[0, 0\]"):
        SearchDisplay.from_estimator(boosting)
    second = SearchDisplay.from_estimator(boosting.estimators_[1, 0])
    assert second.to_text().splitlines()[0].endswith("3 best questions recorded")


# -- CutoffSplitDisplay -----------------------------------------------------------
def test_cutoff_split_counts_rows_and_leaves_out_the_label_horizon(figures, panel):
    """Train and test counts are those of the splitter; with a 40-day label
    horizon the month before each test block is left out, and no training
    cutoff sees the test period."""
    display = figures["cutoff"]
    cv = TemporalCutoffSplit(time=1, n_splits=3, label_horizon="40D")
    lines = display.to_text().splitlines()[1:]
    for line, (train, test) in zip(lines, cv.split(panel), strict=True):
        assert f"({len(train):,} rows) · test" in line
        assert line.endswith(f"({len(test):,} rows)")
    root = parse(display)
    for row in (g for g in root.iter(f"{SVG}g") if "row" in classes(g)):
        # The one monthly cutoff whose 40-day label reaches the test block.
        left_out = [r for r in row.iter(f"{SVG}rect") if "dr" in classes(r)]
        assert len(left_out) == 1
        assert "with its label horizon (40 days)" in left_out[0][0].text
    assert not [r for r in root.iter(f"{SVG}rect") if "lk" in classes(r)]
    assert "label horizon 40 days" in " ".join(texts(root))
    assert display.to_dict()["data"]["label_horizon"] == 40 * 86_400


def test_cutoff_split_shows_kfold_training_on_the_future(figures, panel):
    """With KFold, every training cutoff after the first test cutoff trains on
    the future; the counts are exact."""
    display = figures["cutoff-kfold"]
    cutoffs = panel[:, 1].astype("datetime64[D]")
    expected = []
    for train, test in KFold(3).split(panel):
        first_test = cutoffs[test].min()
        expected.append(int((cutoffs[train] >= first_test).sum()))
    assert [display._rows(s)[2] for s in display.splits] == expected
    assert any(expected)
    root = parse(display)
    assert [r for r in root.iter(f"{SVG}rect") if "lk" in classes(r)]
    assert root.find(f"{SVG}title").text.endswith("train on the future")
    assert "training rows see the test period" in display.to_text()


def test_cutoff_split_draws_many_cutoffs_as_bars():
    days = np.arange("2023-01-01", "2024-06-01", dtype="datetime64[D]")
    X = np.empty((days.size, 1), dtype=object)
    X[:, 0] = days
    display = CutoffSplitDisplay.from_splitter(
        TemporalCutoffSplit(time=0, n_splits=4, gap="7D"), X
    )
    root = parse(display)
    rects = [r for r in root.iter(f"{SVG}rect") if classes(r) & {"tr", "ts"}]
    assert len(rects) <= 4 * 2 + 2  # a bar per run, plus the legend
    assert "left out: gap 7 days" in " ".join(texts(root))


def test_cutoff_split_of_time_series_split_and_holes(panel):
    """TimeSeriesSplit's ``gap`` counts rows, not time: the rows it skips are
    unused cutoffs, not cutoffs left out for their label."""
    from sklearn.model_selection import TimeSeriesSplit

    display = CutoffSplitDisplay.from_splitter(
        TimeSeriesSplit(3, gap=20), panel, time=1
    )
    assert display.gap is None
    assert display.label_horizon is None
    for split, (train, test) in zip(
        display.splits, TimeSeriesSplit(3, gap=20).split(panel), strict=True
    ):
        assert sum(n for _, n in split["train"]) == len(train)
        assert sum(n for _, n in split["test"]) == len(test)
        assert "dropped" not in display._states(split)
    assert not [r for r in parse(display).iter(f"{SVG}rect") if "dr" in classes(r)]


def test_cutoff_split_row_counts_keep_clear_of_the_axis():
    """Long row counts widen the right column instead of covering markers."""
    cutoffs = [f"2024-{m:02d}-01" for m in range(1, 13)]
    splits = [{"train": [[i, 50_000] for i in range(1, 12)], "test": [[0, 50_000]]}]
    display = CutoffSplitDisplay(cutoffs, [50_000] * 12, splits)
    root = parse(display)
    right = max(
        float(r.get("x")) + float(r.get("width"))
        for r in root.iter(f"{SVG}rect")
        if classes(r) & {"tr", "ts", "lk"} and r.find(f"{SVG}title") is not None
    )
    summary = next(t for t in root.iter(f"{SVG}text") if "sum" in classes(t))
    longest = max(len(span.text) for span in summary)
    assert 860 - longest * 12 * 0.6 > right


@pytest.mark.parametrize(
    ("start", "periods", "freq", "label"),
    [
        ("2024-01-01", 24, "MS", "Jan 2024"),
        ("2000-01-01", 40, "YS", "2010"),
        ("2024-03-01 10:05", 12, "2min", "10:10"),
        ("2024-03-01 10:00:00", 8, "250ms", "10:00:01"),
    ],
)
def test_cutoff_split_axis_labels_fit_the_span(start, periods, freq, label):
    pd = pytest.importorskip("pandas")
    X = pd.DataFrame(
        {"cutoff": np.repeat(pd.date_range(start, periods=periods, freq=freq), 2)}
    )
    display = CutoffSplitDisplay.from_splitter(
        TemporalCutoffSplit(time="cutoff", n_splits=2), X
    )
    ticks = [t.text for t in parse(display).iter(f"{SVG}text") if "lbl" in classes(t)]
    assert label in ticks
    assert len(display.cutoffs) == periods


def test_cutoff_split_reads_timezones_in_utc():
    display = CutoffSplitDisplay(
        ["2024-01-01T00:00:00+01:00", "2024-01-01T00:30:00+00:00"], [1, 1], []
    )
    assert display._times[0] == np.datetime64("2023-12-31T23:00")


def test_cutoff_split_errors(panel):
    with pytest.raises(ValueError, match="pass time="):
        CutoffSplitDisplay.from_splitter(KFold(3), panel)
    with pytest.raises(ValueError, match="increasing order"):
        CutoffSplitDisplay(["2024-02-01", "2024-01-01"], [1, 1], [])
    with pytest.raises(ValueError, match="outside"):
        CutoffSplitDisplay(["2024-01-01"], [1], [{"train": [[3, 1]], "test": []}])


# -- LiveFit ----------------------------------------------------------------------
class _Stop(FitCallback):
    """A callback that asks to stop after ``n`` trees."""

    def __init__(self, n):
        self.n = n

    def setup(self, estimator, context):
        pass

    def teardown(self, estimator, context):
        pass

    def on_fit_task_begin(self, estimator, context):
        pass

    def on_fit_task_end(self, estimator, context):
        return context.task_name == "tree" and context.task_id + 1 >= self.n


@needs_callbacks
def test_live_fit_records_a_forest_and_its_oob_scores(data, capsys):
    """Each tree is counted as it ends; once the fit ends, the figure reads the
    forest, whose last out-of-bag score is its ``oob_score_``. The training
    data are not kept, so the fitted model pickles without them."""
    db, X, _, y, _ = data
    live = LiveFit(output="text")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        forest = (
            RelationalRandomForestClassifier(
                db,
                **RELATIONAL,
                n_estimators=25,
                max_depth=3,
                oob_score=True,
                random_state=0,
            )
            .set_callbacks(live)
            .fit(X, y)
        )
    record = live.record_
    assert record["status"] == "finished"
    assert record["unit"] == "tree"
    assert record["total"] == record["done"] == 25
    assert record["ends"] == sorted(record["ends"])
    assert len(record["ends"]) == 25
    assert record["summary"]["n_trees"] == 25
    # Every sample has an out-of-bag tree, as in oob_score_.
    assert record["scores"]["coverage"][-1] == 1.0
    assert record["scores"]["oob"][-1] == pytest.approx(forest.oob_score_)
    assert live._data is None
    assert len(pickle.dumps(live)) < 20_000
    err = capsys.readouterr().err
    assert err.endswith(live._progress() + "\n")
    assert "finished, 25 of 25 trees" in err
    root = parse(live)
    cells = [r for r in root.iter(f"{SVG}rect") if "cell" in classes(r)]
    assert len(cells) == 25
    assert all("done" in classes(c) for c in cells)
    assert json.loads(json.dumps(live.to_dict()))["data"]["record"]["done"] == 25


@needs_callbacks
def test_live_fit_counts_the_nodes_of_a_tree(data):
    db, X, _, y, _ = data
    live = LiveFit(output="none")
    tree = (
        RelationalDecisionTreeClassifier(db, **RELATIONAL, max_depth=3, random_state=0)
        .set_callbacks(live)
        .fit(X, y)
    )
    record = live.record_
    assert record["unit"] == "node"
    assert record["total"] is None
    assert record["done"] == tree.tree_.node_count
    assert record["summary"] == {
        "n_nodes": tree.tree_.node_count,
        "n_leaves": tree.get_n_leaves(),
        "depth": tree.get_depth(),
    }
    assert record["scores"] is None
    assert f"{tree.tree_.node_count} nodes" in live.to_text()


@needs_callbacks
def test_live_fit_shows_a_stop_and_a_failure(data):
    db, X, _, y, _ = data
    live = LiveFit(output="none", oob=False)
    forest = RelationalRandomForestClassifier(
        db, **RELATIONAL, n_estimators=10, max_depth=2, random_state=0
    )
    forest.set_callbacks(live, _Stop(4)).fit(X, y)
    assert live.record_["status"] == "stopped"
    assert live.record_["done"] == 4
    assert live.record_["scores"] is None
    assert "Stopped by a callback" in " ".join(texts(parse(live)))

    class Boom(_Stop):
        def on_fit_task_end(self, estimator, context):
            if context.task_name == "tree" and context.task_id == 2:
                raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        forest.set_callbacks(live, Boom(0)).fit(X, y)
    assert live.record_["status"] == "failed"
    assert live.to_text().startswith("RelationalRandomForestClassifier: failed")


@needs_callbacks
def test_live_fit_updates_one_output_per_jupyter_cell(data, monkeypatch):
    """In an IPython kernel the figure is displayed once per cell and then
    updated in place: fits run by one cell, as in a search, share one output,
    and the next cell gets its own."""
    from sklearn.model_selection import GridSearchCV

    class Handle:
        def __init__(self):
            self.updates = []

        def update(self, html):
            self.updates.append(html)

    class ZMQInteractiveShell:
        execution_count = 1

    shown = []

    def display(html, display_id=False):
        assert display_id is True
        shown.append((html, Handle()))
        return shown[-1][1]

    ipython = types.ModuleType("IPython")
    ipython.get_ipython = ZMQInteractiveShell
    display_module = types.ModuleType("IPython.display")
    display_module.HTML = lambda html: html
    display_module.display = display
    monkeypatch.setitem(sys.modules, "IPython", ipython)
    monkeypatch.setitem(sys.modules, "IPython.display", display_module)
    db, X, _, y, _ = data
    live = LiveFit(refresh=0)
    forest = RelationalRandomForestClassifier(
        db, **RELATIONAL, n_estimators=5, max_depth=2, random_state=0
    ).set_callbacks(live)
    forest.fit(X, y)
    assert len(shown) == 1
    html, handle = shown[0]
    assert "Fitting RelationalRandomForestClassifier" in html
    assert len(handle.updates) == 5 + 1  # one per tree, and the end
    assert "Fitted RelationalRandomForestClassifier" in handle.updates[-1]

    ZMQInteractiveShell.execution_count = 2
    GridSearchCV(forest, {"max_depth": [1, 2]}, cv=2).fit(X, y)
    assert len(shown) == 2  # five fits, one output
    # Each fit draws its start, its five trees and its end.
    assert len(shown[1][1].updates) == 5 * 7 - 1


@needs_callbacks
def test_live_fit_of_a_tree_stopped_by_a_callback(data):
    """A tree whose fit a callback stops reads "stopped", like a forest."""

    class NodeStop(_Stop):
        def on_fit_task_end(self, estimator, context):
            return context.task_name == "node" and context.task_id >= self.n

    db, X, _, y, _ = data
    live = LiveFit(output="none")
    tree = (
        RelationalDecisionTreeClassifier(db, **RELATIONAL, max_depth=4, random_state=0)
        .set_callbacks(live, NodeStop(2))
        .fit(X, y)
    )
    assert live.record_["status"] == "stopped"
    assert live.record_["done"] < tree.tree_.node_count
    assert live.to_text().startswith("RelationalDecisionTreeClassifier: stopped")


@needs_callbacks
def test_live_fit_set_on_a_pipeline_warns_and_records_nothing(data):
    db, X, _, y, _ = data
    live = LiveFit(output="none")
    pipeline = Pipeline(
        [("tree", RelationalDecisionTreeClassifier(db, **RELATIONAL, max_depth=2))]
    ).set_callbacks(live)
    with pytest.warns(UserWarning, match="not Pipeline: set it on the model"):
        pipeline.fit(X, y)
    assert live.record_["status"] is None
    assert live.record_["done"] == 0
    assert "set it on the model itself" in live.record_["error"]


@needs_callbacks
def test_live_fit_follows_boosting_iteration_by_iteration(data):
    """A boosting fit is counted by iteration, three trees each for three
    classes, and ends with its training and validation losses. Early
    stopping finishes the fit; a callback that ends it reads "stopped"."""

    class IterationStop(_Stop):
        def on_fit_task_end(self, estimator, context):
            return context.task_name == "iteration" and context.task_id >= self.n

    db, X, _, y, _ = data
    labels = np.where(y == 1, 2, np.arange(len(y)) % 2)
    live = LiveFit(output="none")
    model = (
        RelationalGradientBoostingClassifier(
            db,
            **RELATIONAL,
            n_estimators=30,
            max_depth=1,
            learning_rate=0.5,
            n_iter_no_change=2,
            random_state=0,
        )
        .set_callbacks(live)
        .fit(X, labels)
    )
    record = live.record_
    assert model.n_estimators_ < 30
    assert record["unit"] == "iteration"
    assert (record["total"], record["done"]) == (30, model.n_estimators_)
    assert record["status"] == "finished"
    summary = record["summary"]
    assert summary["n_trees"] == 3 * model.n_estimators_
    assert summary["loss_last"] == pytest.approx(model.train_score_[-1])
    assert summary["validation_last"] == pytest.approx(model.validation_score_[-1])
    text = live.to_text()
    assert f"{model.n_estimators_} iterations ({3 * model.n_estimators_} trees)" in text
    assert "validation loss" in text
    assert "Iterations fitted over time" in live._repr_html_()
    # With n_iter_no_change set too, early stopping has not ended this fit.
    live = LiveFit(output="none")
    model = (
        RelationalGradientBoostingClassifier(
            db,
            **RELATIONAL,
            n_estimators=10,
            max_depth=1,
            n_iter_no_change=50,
            random_state=0,
        )
        .set_callbacks(live, IterationStop(2))
        .fit(X, y)
    )
    assert model.n_estimators_ == 3
    assert live.record_["status"] == "stopped"


def test_live_fit_before_any_fit_and_its_errors():
    live = LiveFit()
    assert "no fit yet" in live.to_text()
    assert "set_callbacks" in " ".join(texts(parse(live)))
    with pytest.raises(ValueError, match="output must be"):
        LiveFit(output="html")
    with pytest.raises(ValueError, match="refresh must be"):
        LiveFit(refresh=-1)


@needs_callbacks
def test_live_fit_inside_a_pipeline(data):
    """A Pipeline or a search merges the forest's task tree into its own, so
    the forest's root task has a parent there; LiveFit still follows the
    forest's own trees, with their out-of-bag scores, and reads it when it
    ends. Searches take the same path: see
    test_live_fit_follows_one_fit_at_a_time."""
    db, X, _, y, _ = data
    live = LiveFit(output="none")
    forest = RelationalRandomForestClassifier(
        db, **RELATIONAL, n_estimators=4, max_depth=2, random_state=0
    ).set_callbacks(live)
    Pipeline([("forest", forest)]).fit(X, y)
    record = live.record_
    assert record["status"] == "finished"
    assert record["unit"] == "tree"
    assert record["total"] == record["done"] == 4
    assert record["scores"]["oob"]


@needs_callbacks
def test_live_fit_without_out_of_bag_samples_still_ends_the_fit(data, monkeypatch):
    """When no sample is ever out of bag, there is no score to draw; drawing
    the end of the fit, even in a notebook, never fails the fit."""
    db, X, _, y, _ = data
    monkeypatch.setattr("sklink.plotting._live.notebook_kind", lambda: "jupyter")
    shown = []
    display_module = types.ModuleType("IPython.display")
    display_module.HTML = lambda html: html
    display_module.display = lambda html, display_id=False: shown.append(html)
    monkeypatch.setitem(sys.modules, "IPython.display", display_module)
    live = LiveFit()
    forest = RelationalRandomForestClassifier(
        db,
        **RELATIONAL,
        n_estimators=3,
        max_depth=2,
        max_samples=5000,
        random_state=0,
    ).set_callbacks(live)
    forest.fit(X, y)
    assert live.record_["status"] == "finished"
    assert live.record_["error"] is None
    assert all(v is None for v in live.record_["scores"]["oob"])
    assert "Trees grown over time" in live.to_svg()


@needs_callbacks
def test_live_fit_pickles_without_the_training_data_mid_fit(data):
    """A model pickled while it fits (as joblib may do) carries the callback
    without the training data or the notebook handle."""
    db, X, _, y, _ = data
    live = LiveFit(output="none")
    sizes = []

    class Pickle(_Stop):
        def on_fit_task_end(self, estimator, context):
            if context.task_name == "tree" and context.task_id == 1:
                assert live._data is not None
                sizes.append(len(pickle.dumps(live)))
                sizes.append(pickle.loads(pickle.dumps(live))._data)

    RelationalRandomForestClassifier(
        db, **RELATIONAL, n_estimators=3, max_depth=2, random_state=0
    ).set_callbacks(live, Pickle(0)).fit(X, y)
    assert sizes[0] < 20_000
    assert sizes[1] is None


@needs_callbacks
def test_live_fit_line_fits_the_terminal(data, monkeypatch):
    """In a terminal, the line is rewritten in place and never wider than the
    console, which would wrap it and break the carriage return."""
    import io
    import os

    class Console(io.StringIO):
        def isatty(self):
            return True

    console = Console()
    monkeypatch.setattr(sys, "stderr", console)
    monkeypatch.setattr(
        "shutil.get_terminal_size", lambda fallback: os.terminal_size((40, 24))
    )
    db, X, _, y, _ = data
    live = LiveFit(output="text", refresh=0)
    RelationalRandomForestClassifier(
        db, **RELATIONAL, n_estimators=2, max_depth=2, random_state=0
    ).set_callbacks(live).fit(X, y)
    written = console.getvalue()
    assert written.endswith("\n")
    rows = written.rstrip("\n").split("\r")
    assert len(rows) > 2
    assert all(len(row) <= 39 for row in rows)
    assert rows[-1].rstrip().endswith("…")


def test_forest_with_many_trees_of_one_size_stays_in_its_panel():
    """Hundreds of trees with the same number of leaves are drawn as bars,
    inside the panel, instead of a stack of dots that leaves the figure."""
    stump = {
        "nodes": [
            {"id": 0, "leaf": False, "left": 1, "right": 2, "expression_name": "x"},
            {"id": 1, "leaf": True},
            {"id": 2, "leaf": True},
        ]
    }
    display = ForestDisplay({"estimators": [stump] * 300})
    root = parse(display)
    leaves = [e for e in root.iter() if "leaf" in classes(e)]
    assert len(leaves) == 1
    assert leaves[0].tag == f"{SVG}rect"
    assert float(leaves[0].get("y")) > 30
    assert "300/300" in texts(root)


def test_forest_text_of_a_flat_curve_and_of_many_expressions():
    """A score the last trees barely move reads as less than a point, not as
    "+0.0 points"; expressions past ``top`` are summed up in one line."""

    def stump(name):
        return {
            "nodes": [
                {
                    "id": 0,
                    "leaf": False,
                    "left": 1,
                    "right": 2,
                    "expression_name": name,
                },
                {"id": 1, "leaf": True},
                {"id": 2, "leaf": True},
            ]
        }

    flat = [0.8] * 11 + [0.8004]
    display = ForestDisplay(
        {"estimators": [stump(f"x_{i}") for i in range(12)]},
        scores={"metric": "accuracy", "oob": flat},
        top=3,
    )
    assert "the last 10 trees change it by less than 0.1 points" in display.to_text()
    assert "+9 more expressions, asked by as many trees or fewer" in texts(
        parse(display)
    )


def test_cutoff_split_keeps_nanosecond_cutoffs():
    times = ["2024-01-01T00:00:00.000000001", "2024-01-01T00:00:00.000000002"]
    display = CutoffSplitDisplay(times, [1, 1], [{"train": [[0, 1]], "test": [[1, 1]]}])
    assert display.to_dict()["data"]["cutoffs"] == times
    assert display._times[1] - display._times[0] == np.timedelta64(1, "ns")
    parse(display)


# -- round-trip checks of edge cases ------------------------------------------------
def test_forest_scores_on_part_of_the_samples_read_honestly():
    """Below full coverage the share is rounded down, never "100%", and the
    change of the out-of-bag score counts only from the tree after which
    every sample is scored; a fall reads as a loss."""
    stump = {
        "nodes": [
            {"id": 0, "leaf": False, "left": 1, "right": 2, "expression_name": "x"},
            {"id": 1, "leaf": True},
            {"id": 2, "leaf": True},
        ]
    }
    partial = ForestDisplay(
        {"estimators": [stump] * 3},
        scores={
            "metric": "accuracy",
            "oob": [0.5, 0.6, 0.7],
            "coverage": [0.4, 0.9, 0.995],
        },
    )
    text = partial.to_text()
    assert "after 3 trees, on 99.5% of the samples" in text
    assert "points" not in text  # no change across different samples
    full = ForestDisplay(
        {"estimators": [stump] * 4},
        scores={
            "metric": "R²",
            "oob": [0.1, 0.5, 0.4, 0.38],
            "coverage": [0.5, 1, 1, 1],
        },
    )
    assert "(the last 2 trees lose 0.120)" in full.to_text()
    one = ForestDisplay(
        {"estimators": [stump]}, scores={"oob": [0.5], "metric": "accuracy"}
    )
    assert "after 1 tree" in one.to_text()
    with pytest.raises(ValueError, match="one value per out-of-bag score"):
        ForestDisplay(
            {"estimators": [stump] * 2},
            scores={"metric": "accuracy", "oob": [0.5, 0.6], "coverage": [0.4]},
        )
    assert ForestDisplay({"estimators": [stump]}, top=np.int64(3)).top == 3


def test_forest_leaf_plot_places_a_tree_inside_its_bin():
    """When a bin holds several leaf counts, a tree, its tick and the median
    line fall in the same bin."""

    def chain(n):
        nodes = []
        for k in range(n - 1):
            nodes.append(
                {
                    "id": 2 * k,
                    "leaf": False,
                    "left": 2 * k + 1,
                    "right": 2 * k + 2,
                    "expression_name": "x",
                }
            )
            nodes.append({"id": 2 * k + 1, "leaf": True})
        nodes.append({"id": 2 * (n - 1), "leaf": True})
        return {"nodes": nodes}

    root = parse(ForestDisplay({"estimators": [chain(2), chain(150), chain(200)]}))
    dots = sorted(
        float(e.get("cx")) for e in root.iter(f"{SVG}circle") if "leaf" in classes(e)
    )
    median = [
        float(e.get("x1")) for e in root.iter(f"{SVG}line") if "med" in classes(e)
    ]
    assert median
    assert abs(median[0] - dots[1]) < 10


def test_cutoff_split_edge_times_and_wording():
    pd = pytest.importorskip("pandas")
    X = pd.DataFrame(
        {"t": pd.date_range("2024-01-01", periods=9, tz="America/New_York")}
    )
    display = CutoffSplitDisplay.from_splitter(
        TemporalCutoffSplit(time="t", n_splits=2), X
    )
    assert display.cutoffs[0] == "2024-01-01T05:00:00"
    with pytest.raises(ValueError, match="between 1678 and 2261"):
        CutoffSplitDisplay(["1500-01-01", "1500-02-01"], [1, 1], [])
    # A horizon of 1500 ns is not rounded to 2 us: no training cutoff leaks.
    times = np.datetime64("2024-01-01", "ns") + np.arange(0, 9600, 1600).astype(
        "timedelta64[ns]"
    )
    display = CutoffSplitDisplay.from_splitter(
        TemporalCutoffSplit(time="t", n_splits=2, label_horizon="1500ns", test_size=1),
        pd.DataFrame({"t": times}),
    )
    assert "see the test period" not in display.to_text()
    # One cutoff in both sets of a split: both counts in its note.
    both = CutoffSplitDisplay(
        ["2024-01-01", "2024-02-01"],
        [10, 5],
        [{"train": [[0, 7], [1, 5]], "test": [[0, 3]]}],
    )
    notes = [t.text for t in parse(both).iter(f"{SVG}title")]
    assert any("7 training rows and 3 test rows" in n for n in notes)
    assert "1 cross-validation split over 2 cutoffs" in both.to_svg()
    one = CutoffSplitDisplay(["2024-03-10"], [3], [{"train": [], "test": [[0, 3]]}])
    labels = [t.text for t in parse(one).iter(f"{SVG}text") if "lbl" in classes(t)]
    assert "Mar 10 2024" in labels
    kfold = CutoffSplitDisplay.from_splitter(
        KFold(4), pd.DataFrame({"t": pd.date_range("2024", periods=4)}), time="t"
    )
    assert "1 training row sees the test period" in kfold.to_text()


def test_cutoff_split_ticks_under_a_second():
    display = CutoffSplitDisplay(
        ["2024-03-10T13:17:23.123456789", "2024-03-10T13:17:23.623456789"],
        [1, 1],
        [{"train": [[0, 1]], "test": [[1, 1]]}],
    )
    labels = [t.text for t in parse(display).iter(f"{SVG}text") if "lbl" in classes(t)]
    assert "13:17:23.5" in labels


@needs_callbacks
def test_live_fit_never_fails_a_fit_without_stderr(data, monkeypatch):
    """Without stderr (pythonw, services), or when drawing fails, the fit
    still runs; a drawing error is recorded."""
    db, X, _, y, _ = data
    monkeypatch.setattr(sys, "stderr", None)
    live = LiveFit(oob=False)
    forest = RelationalRandomForestClassifier(
        db, **RELATIONAL, n_estimators=2, max_depth=2, random_state=0
    ).set_callbacks(live)
    forest.fit(X, y)
    assert live.record_["status"] == "finished"
    monkeypatch.setattr(LiveFit, "to_html", lambda self: 1 / 0)
    monkeypatch.setattr("sklink.plotting._live.notebook_kind", lambda: "jupyter")
    display_module = types.ModuleType("IPython.display")
    display_module.HTML = lambda html: html
    display_module.display = lambda html, display_id=False: None
    monkeypatch.setitem(sys.modules, "IPython.display", display_module)
    forest.fit(X, y)
    assert live.record_["status"] == "finished"
    assert live.record_["error"].startswith("ZeroDivisionError")


@needs_callbacks
def test_live_fit_follows_one_fit_at_a_time(data):
    """Set on a forest and on the Pipeline around it, it follows the forest;
    with a threading backend, a fit that starts while another runs is not
    recorded and the record stays that of one whole fit."""
    import joblib
    from sklearn.model_selection import GridSearchCV

    db, X, _, y, _ = data
    live = LiveFit(output="none", oob=False)
    forest = RelationalRandomForestClassifier(
        db, **RELATIONAL, n_estimators=3, max_depth=2, random_state=0
    ).set_callbacks(live)
    with pytest.warns(UserWarning, match="not Pipeline"):
        Pipeline([("forest", forest)]).set_callbacks(live).fit(X, y)
    assert live.record_["status"] == "finished"
    assert live.record_["done"] == live.record_["total"] == 3
    assert live.record_["error"] is None

    forest.set_params(n_estimators=6)
    ends = []

    class Watch(_Stop):
        def on_fit_task_end(self, estimator, context):
            return False

        def teardown(self, estimator, context):
            ends.append(dict(live.record_))

    forest.set_callbacks(live, Watch(0))
    with joblib.parallel_backend("threading", n_jobs=4):
        GridSearchCV(forest, {"max_depth": [2, 3]}, cv=3, n_jobs=4, refit=False).fit(
            X, y
        )
    assert live.record_["status"] == "finished"
    assert live.record_["done"] == 6
    assert all(e["status"] in ("running", "finished") for e in ends)


@needs_callbacks
def test_live_fit_fails_when_the_fit_raises_after_its_last_tree(data):
    class Late(_Stop):
        def on_fit_task_end(self, estimator, context):
            if context.parent is None:
                raise RuntimeError("late")

    db, X, _, y, _ = data
    live = LiveFit(output="none", oob=False)
    with pytest.raises(RuntimeError, match="late"):
        RelationalRandomForestClassifier(
            db, **RELATIONAL, n_estimators=2, max_depth=2, random_state=0
        ).set_callbacks(live, Late(0)).fit(X, y)
    assert live.record_["status"] == "failed"


def test_live_fit_estimates_and_draws_from_its_record():
    """The time left counts from the first tree; a record of many nodes is
    drawn with a few hundred steps; one tree reads in the singular."""
    live = LiveFit(output="none")
    live.record_.update(
        estimator="RelationalRandomForestClassifier",
        unit="tree",
        total=10,
        done=1,
        ends=[5.0],
        status="running",
        elapsed=5.0,
    )
    assert "left" not in live.to_text()
    live.record_.update(done=3, ends=[5.0, 6.0, 7.0], elapsed=7.0)
    assert "about 7.0 s left" in live.to_text()
    live.record_.update(
        estimator="RelationalDecisionTreeClassifier",
        unit="node",
        total=None,
        done=100_000,
        ends=[k / 1000 for k in range(1, 100_001)],
        status="finished",
        elapsed=100.0,
        summary={"n_nodes": 1, "n_leaves": 1, "depth": 0},
    )
    assert len(live.to_html()) < 200_000
    assert "1 node, 1 leaf, depth 0" in live.to_text()


@needs_callbacks
def test_live_fit_inside_an_except_block_still_finishes(data):
    """A fit run while another error is being handled, as in a fallback,
    is not taken for a failed fit."""
    db, X, _, y, _ = data
    live = LiveFit(output="none", oob=False)
    forest = RelationalRandomForestClassifier(
        db, **RELATIONAL, n_estimators=2, max_depth=2, random_state=0
    ).set_callbacks(live)
    try:
        raise KeyError("first try")
    except KeyError:
        forest.fit(X, y)
    assert live.record_["status"] == "finished"
    assert live.record_["summary"]["n_trees"] == 2


def test_forest_notes_fit_on_their_lines_and_agree():
    stump = {
        "nodes": [
            {"id": 0, "leaf": False, "left": 1, "right": 2, "expression_name": "x"},
            {"id": 1, "leaf": True},
            {"id": 2, "leaf": True},
        ]
    }
    two = ForestDisplay(
        {"estimators": [stump] * 2},
        scores={"metric": "accuracy", "test": [0.5, 0.527]},
    )
    assert "(the last tree adds 2.7 points)" in two.to_text()
    notes = ForestDisplay(
        {"estimators": [stump] * 40},
        scores={
            "metric": "accuracy",
            "oob": [0.8] * 40,
            "coverage": [0.5] * 13 + [1.0] * 27,
        },
    )
    shown = texts(parse(notes))
    assert "every sample scored after 14 trees" in shown
    assert "the last 10 trees change it by less than 0.1 points" in shown
    with pytest.raises(ValueError, match="finite shares"):
        ForestDisplay(
            {"estimators": [stump] * 2},
            scores={"metric": "accuracy", "oob": [0.5, 0.6], "coverage": [None, 1.0]},
        )


def test_cutoff_split_counts_whole_nanoseconds_to_the_end_of_time():
    """A horizon is kept to the nanosecond, through its JSON too; a horizon
    past the times numpy holds, and ticks under a microsecond, draw no
    nonsense."""
    pd = pytest.importorskip("pandas")
    h = np.timedelta64(4333844007883105, "ns")
    t0 = np.datetime64("2000-01-01", "ns")
    one = np.timedelta64(1, "ns")
    times = np.array([t0, t0 + one, t0 + h, t0 + h + one, t0 + 2 * h + 5 * one])
    display = CutoffSplitDisplay.from_splitter(
        TemporalCutoffSplit(time="t", n_splits=2, test_size=1, label_horizon=h),
        pd.DataFrame({"t": times}),
    )
    data = display.to_dict()["data"]
    assert data["label_horizon"] == "4333844007883105ns"
    again = CutoffSplitDisplay(data.pop("cutoffs"), **data)
    for shown in (display, again):
        assert shown._states(shown.splits[0])[:3] == ["train", "train", "dropped"]
    late = pd.DataFrame(
        {
            "t": np.array(
                ["2261-01-01", "2261-03-01", "2261-06-01"], dtype="datetime64[D]"
            )
        }
    )
    with pytest.raises(ValueError, match="before 2262"):
        CutoffSplitDisplay.from_splitter(
            TemporalCutoffSplit(time="t", n_splits=2, test_size=1),
            late,
            label_horizon="500D",
        )
    close = CutoffSplitDisplay(
        ["2024-03-10T13:17:23.475691397", "2024-03-10T13:17:23.475691732"],
        [1, 1],
        [{"train": [[0, 1]], "test": [[1, 1]]}],
    )
    grid = [e for e in parse(close).iter(f"{SVG}line") if "grid" in classes(e)]
    assert grid == []


def test_cutoff_split_long_horizons_are_exact_and_written_in_mixed_units():
    h = np.timedelta64(9007199254740993, "ns")  # past 2**53 ns
    t0 = np.datetime64("2000-01-01T00:00:00", "ns")
    display = CutoffSplitDisplay(
        [str(t0), str(t0 + h - np.timedelta64(1, "ns"))],
        [1, 1],
        [{"train": [[0, 1]], "test": [[1, 1]]}],
        label_horizon=h,
    )
    assert display._states(display.splits[0]) == ["leak", "test"]
    assert "1 training row sees the test period" in display.to_text()
    for huge in (np.timedelta64(110000, "D"), dt.timedelta(days=106752), 1e10):
        with pytest.raises(ValueError, match="under 292 years"):
            CutoffSplitDisplay(["1700-01-01"], [1], [], label_horizon=huge)
    for given, text in (
        ("104D1s", "104 days 1 s"),
        ("1D1ns", "1 day 1 ns"),
        ("1500ns", "1 us 500 ns"),
    ):
        heading = CutoffSplitDisplay(["2024-01-01"], [1], [], label_horizon=given)
        assert f"label horizon {text}" in heading.to_text()
    single = CutoffSplitDisplay(
        ["2024-03-10T13:17:23.475691397"], [1], [{"train": [], "test": [[0, 1]]}]
    )
    root = parse(single)
    grid = next(e for e in root.iter(f"{SVG}line") if "grid" in classes(e))
    square = next(e for e in root.iter(f"{SVG}rect") if "ts" in classes(e))
    centre = float(square.get("x")) + float(square.get("width")) / 2
    assert abs(float(grid.get("x1")) - centre) < 1
