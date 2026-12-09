"""scikit-learn's callbacks (``sklearn.callback``, new in 1.9) on trees and forests.

A tree's ``fit`` task has one subtask per node, whose task id is the node id;
a forest's has one subtask per tree, reported in the main process in tree order
whatever ``n_jobs``. As scikit-learn's protocol says, the context identifies a
task and ``metadata`` is training metadata (the sample weights of ``fit``), so
subtasks get none. A true return of ``on_fit_task_end`` stops the iterations:
the growth of a tree, or the growing of further trees, leaving a fitted model
that agrees with the full one as far as it got. Otherwise callbacks change
nothing that is learned, stay out of the fitted state that is pickled, follow
clones as scikit-learn's own estimators do, and reach the estimators through
meta-estimators. With scikit-learn 1.8 there is no callback API and the
estimators have no ``set_callbacks``.
"""

import importlib.util
import pickle
import re
import warnings

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from sklink import detach

# scikit-learn 1.10 accepts only subclasses of FitCallback as callbacks.
from sklink._compat import FitCallback  # noqa: PLC2701
from sklink.datasets import make_relational_classification
from sklink.ensemble import (
    RelationalRandomForestClassifier,
    RelationalRandomForestRegressor,
)
from sklink.inspection import export_dict
from sklink.tree import (
    RelationalDecisionTreeClassifier,
    RelationalDecisionTreeRegressor,
)

HAS_CALLBACKS = importlib.util.find_spec("sklearn.callback") is not None
needs_callbacks = pytest.mark.skipif(
    not HAS_CALLBACKS, reason="callbacks are new in scikit-learn 1.9"
)
ENTITY = {"entity": "customers", "key": 0}
# Classifiers and regressors share how they handle callbacks: one tree, one forest.
ESTIMATORS = (RelationalDecisionTreeClassifier, RelationalRandomForestRegressor)


class Recorder(FitCallback):
    """Keep every hook call: (hook, estimator, task name, task id, metadata)."""

    def __init__(self):
        self.events = []
        self.fitted = []

    def setup(self, estimator, context):
        self.events.append(("setup", type(estimator).__name__, None, None, None))

    def teardown(self, estimator, context):
        self.events.append(("teardown", type(estimator).__name__, None, None, None))

    def on_fit_task_begin(self, estimator, context, *, metadata=None):
        self.events.append(
            ("begin", context.estimator_name, context.task_name, context.task_id, None)
        )

    def on_fit_task_end(
        self,
        estimator,
        context,
        *,
        X=None,
        y=None,
        metadata=None,
        fitted_estimator=None,
    ):
        self.events.append(
            (
                "end",
                context.estimator_name,
                context.task_name,
                context.task_id,
                metadata,
            )
        )
        self.fitted.append((context.task_name, fitted_estimator))


class Stopper(Recorder):
    """Ask to stop at the end of the ``after``-th subtask named ``task_name``,
    and at every later one."""

    def __init__(self, task_name, after):
        super().__init__()
        self.task_name = task_name
        self.after = after
        self.seen = 0

    def on_fit_task_end(
        self,
        estimator,
        context,
        *,
        X=None,
        y=None,
        metadata=None,
        fitted_estimator=None,
    ):
        super().on_fit_task_end(
            estimator,
            context,
            X=X,
            y=y,
            metadata=metadata,
            fitted_estimator=fitted_estimator,
        )
        if context.task_name != self.task_name:
            return False
        self.seen += 1
        return self.seen >= self.after


class Propagated(Recorder):
    """The same, set on a meta-estimator and passed on to its sub-estimators."""

    max_propagation_depth = None


@pytest.fixture(scope="module")
def data():
    db, X, y = make_relational_classification(
        150, signal="mixed", flip_y=0.1, missing_rate=0.1, random_state=0
    )
    return db, X, y


def tree_events(events):
    """Node subtasks of a tree: begins and ends, in order."""
    return [e for e in events if e[2] == "node"]


@needs_callbacks
@pytest.mark.parametrize("max_leaf_nodes", [None, 6])
def test_tree_reports_every_node_as_a_subtask(data, max_leaf_nodes):
    """Node i is subtask i of fit: it begins once and ends once, after it began,
    with no metadata (the node itself is in tree_)."""
    db, X, y = data
    params = {"max_depth": 6, "max_leaf_nodes": max_leaf_nodes, "random_state": 0}
    recorder = Recorder()
    tree = RelationalDecisionTreeClassifier(db, **ENTITY, **params)
    weight = np.linspace(0.5, 1.5, len(y))
    tree.set_callbacks(recorder).fit(X, y, sample_weight=weight)
    structure = tree.tree_
    events = recorder.events
    name = "RelationalDecisionTreeClassifier"
    assert events[:2] == [
        ("setup", name, None, None, None),
        ("begin", name, "fit", 0, None),
    ]
    # The fit task alone gets training metadata: the sample weights of fit.
    assert events[-2][:4] == ("end", name, "fit", 0)
    np.testing.assert_array_equal(events[-2][4]["sample_weight"], weight)
    assert events[-1] == ("teardown", name, None, None, None)
    nodes = tree_events(events)
    begins = [e[3] for e in nodes if e[0] == "begin"]
    ends = [e[3] for e in nodes if e[0] == "end"]
    assert begins == list(range(structure.node_count))
    assert sorted(ends) == begins
    assert {e[4] for e in nodes} == {None}
    for node in begins:
        assert nodes.index(("end", name, "node", node, None)) > nodes.index(
            ("begin", name, "node", node, None)
        )
    if max_leaf_nodes is None:
        # Depth first: every node ends before the next one begins.
        assert [e[0] for e in nodes] == ["begin", "end"] * structure.node_count
    else:
        # Best first: a split node ends when it is split, before its children
        # begin; a leaf when it is final.
        for node in np.flatnonzero(structure.children_left != -1):
            child = int(structure.children_left[node])
            assert nodes.index(("end", name, "node", node, None)) < nodes.index(
                ("begin", name, "node", child, None)
            )
    # Only the root task ends with a fitted estimator, ready to predict.
    (task, fitted), *_ = [f for f in recorder.fitted if f[1] is not None]
    assert task == "fit"
    assert len([f for f in recorder.fitted if f[1] is not None]) == 1
    np.testing.assert_array_equal(fitted.predict_proba(X), tree.predict_proba(X))
    # Callbacks change nothing that is learned.
    plain = RelationalDecisionTreeClassifier(db, **ENTITY, **params)
    assert export_dict(plain.fit(X, y, sample_weight=weight)) == export_dict(tree)


@needs_callbacks
def test_forest_reports_trees_in_order_with_any_n_jobs(data):
    """One subtask per tree, ended in the main process in tree order, for one
    and two worker processes, and the same forest as without callbacks."""
    db, X, y = data
    params = {"n_estimators": 4, "max_depth": 4, "random_state": 0, **ENTITY}
    runs = {}
    for n_jobs in (1, 2):
        recorder = Recorder()
        forest = RelationalRandomForestClassifier(db, n_jobs=n_jobs, **params)
        forest.set_callbacks(recorder).fit(X, y)
        runs[n_jobs] = (recorder.events, forest)
    events, forest = runs[1]
    assert runs[2][0] == events
    name = "RelationalRandomForestClassifier"
    expected = [("setup", name, None, None, None), ("begin", name, "fit", 0, None)]
    for index in range(len(forest.estimators_)):
        expected.append(("begin", name, "tree", index, None))
        expected.append(("end", name, "tree", index, None))
    assert events[: len(expected)] == expected
    assert events[len(expected)][:4] == ("end", name, "fit", 0)
    assert events[len(expected) + 1 :] == [("teardown", name, None, None, None)]
    plain = export_dict(RelationalRandomForestClassifier(db, **params).fit(X, y))
    for _, fitted in runs.values():
        # Everything but the parameters, which differ by n_jobs.
        assert export_dict(fitted)["estimators"] == plain["estimators"]


def split_of(description, node):
    """What a node of an export asks, or None for a leaf."""
    entry = description["nodes"][node]
    if entry["leaf"]:
        return None
    keys = (
        "expression_name",
        "threshold",
        "left_categories",
        "missing_go_to_left",
        "improvement",
        "candidates",
    )
    return tuple(entry[k] for k in keys)


@needs_callbacks
@pytest.mark.parametrize("max_leaf_nodes", [None, 8])
@pytest.mark.parametrize("after", [1, 4])
def test_a_stop_request_ends_the_growth_of_a_tree(data, max_leaf_nodes, after):
    """A true return of on_fit_task_end for a node stops the growth: no node
    begins after it, every node that began ends, the nodes not yet split stay
    leaves, and the split nodes are those of the full tree. The tree is fitted:
    it predicts and exports."""
    db, X, y = data
    params = {"max_depth": 6, "max_leaf_nodes": max_leaf_nodes, "random_state": 0}
    full = RelationalDecisionTreeRegressor(db, **ENTITY, **params).fit(X, y)
    stopper = Stopper("node", after)
    tree = RelationalDecisionTreeRegressor(db, **ENTITY, **params)
    tree.set_callbacks(stopper).fit(X, y)
    nodes = tree_events(stopper.events)
    begins = [e[3] for e in nodes if e[0] == "begin"]
    ends = [e[3] for e in nodes if e[0] == "end"]
    stop = [i for i, e in enumerate(nodes) if e[0] == "end"][after - 1]
    assert all(e[0] == "end" for e in nodes[stop:])
    assert sorted(ends) == begins == list(range(len(begins)))
    name = "RelationalDecisionTreeRegressor"
    assert stopper.events[-2][:4] == ("end", name, "fit", 0)
    structure = tree.tree_
    assert structure.node_count < full.tree_.node_count
    assert np.all(np.diff(structure.candidates.offsets) <= 5)
    mine, theirs = export_dict(tree), export_dict(full)
    split = np.flatnonzero(structure.children_left != -1)
    assert len(split) >= 1
    for node in split:
        assert split_of(mine, node) == split_of(theirs, node)
    # Nodes that never began were not searched: they are leaves.
    assert all(structure.children_left[len(begins) :] == -1)
    if max_leaf_nodes is None:
        # Depth first, the stop comes at the end of node after - 1, which is
        # the last one searched; its children and the waiting nodes are leaves.
        assert len(begins) == after
    assert np.all(structure.children_left[tree.apply(X)] == -1)
    assert np.isfinite(tree.predict(X)).all()


@needs_callbacks
@pytest.mark.parametrize("n_jobs", [1, 2])
def test_a_stop_request_ends_the_growing_of_trees(data, n_jobs):
    """A true return of on_fit_task_end for a tree keeps the trees grown so far,
    those of the full forest, and grows no more; n_estimators is unchanged."""
    db, X, y = data
    params = {"n_estimators": 6, "max_depth": 3, "random_state": 0, **ENTITY}
    full = RelationalRandomForestClassifier(db, **params).fit(X, y)
    stopper = Stopper("tree", 2)
    forest = RelationalRandomForestClassifier(
        db, n_jobs=n_jobs, oob_score=True, **params
    )
    with warnings.catch_warnings():
        # Cancelling the trees being grown warns of nothing; two trees leave
        # some rows without an out-of-bag prediction.
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", "Some inputs do not have OOB", UserWarning)
        forest.set_callbacks(stopper).fit(X, y)
    trees = [e[3] for e in stopper.events if e[2] == "tree"]
    assert trees == [0, 0, 1, 1]
    assert forest.n_estimators == 6
    assert len(forest.estimators_) == len(forest.estimators_samples_) == 2
    assert export_dict(forest)["estimators"] == export_dict(full)["estimators"][:2]
    for mine, theirs in zip(
        forest.estimators_samples_, full.estimators_samples_, strict=False
    ):
        np.testing.assert_array_equal(mine, theirs)
    first_two = clone(full).set_params(n_estimators=2).fit(X, y)
    np.testing.assert_allclose(forest.predict_proba(X), first_two.predict_proba(X))
    assert forest.apply(X).shape == (len(y), 2)
    assert hasattr(forest, "oob_score_")


@needs_callbacks
@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_callbacks_stay_out_of_the_fitted_state(data, estimator):
    """As scikit-learn's estimators: clones share the callbacks, a fitted model
    with callbacks pickles and refits, and no callback context is left on it."""
    db, X, y = data
    params = {"n_estimators": 2} if "Forest" in estimator.__name__ else {}
    model = estimator(db, **ENTITY, max_depth=2, random_state=0, **params)
    recorder = Recorder()
    model.set_callbacks(recorder).fit(X, y)
    assert not [k for k in vars(model) if "ctx" in k or "teardown" in k]
    clone(model).fit(X, y)
    assert [e[0] for e in recorder.events].count("setup") == 2
    restored = pickle.loads(pickle.dumps(detach(model)))
    assert export_dict(restored) == export_dict(model)
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(restored.predict(X), model.predict(X))
    restored.fit(X, y)
    np.testing.assert_array_equal(restored.predict(X), model.predict(X))


@needs_callbacks
def test_meta_estimators_pass_callbacks_on(data):
    """An auto-propagated callback on a Pipeline or a search reaches the tree,
    whose node subtasks join the meta-estimator's task tree."""
    db, X, y = data
    tree = RelationalDecisionTreeClassifier(db, **ENTITY, max_depth=2, random_state=0)
    recorder = Propagated()
    pipeline = Pipeline([("tree", tree)]).set_callbacks(recorder).fit(X, y)
    nodes = tree_events(recorder.events)
    assert len(nodes) == 2 * pipeline[-1].tree_.node_count
    assert {e[1] for e in nodes} == {"RelationalDecisionTreeClassifier"}

    recorder = Propagated()
    search = GridSearchCV(tree, {"max_depth": [1, 2]}, cv=2)
    search.set_callbacks(recorder).fit(X, y)
    fits = [e for e in recorder.events if e[:3] == ("begin", e[1], "fit")]
    # The search itself, then 2 candidates x 2 folds and the refit.
    assert [e[1] for e in fits].count("RelationalDecisionTreeClassifier") == 5
    assert tree_events(recorder.events)


@needs_callbacks
@pytest.mark.parametrize(
    "estimator", [RelationalDecisionTreeClassifier, RelationalRandomForestClassifier]
)
def test_progress_bar(data, estimator, capsys):
    """scikit-learn's ProgressBar shows the fit of trees and forests."""
    pytest.importorskip("rich")
    from sklearn.callback import ProgressBar

    db, X, y = data
    params = {"n_estimators": 3, "n_jobs": 2} if "Forest" in estimator.__name__ else {}
    model = estimator(db, **ENTITY, max_depth=3, random_state=0, **params)
    model.set_callbacks(ProgressBar()).fit(X, y)
    out = capsys.readouterr().out
    assert re.search(rf"{estimator.__name__} - fit", out)
    assert re.search(r"100%", out)


@pytest.mark.skipif(HAS_CALLBACKS, reason="the fallback for scikit-learn 1.8")
@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_without_callback_api_there_is_no_set_callbacks(data, estimator):
    """scikit-learn 1.8: no set_callbacks (scikit-learn's own test of callback
    support), and fit works as before."""
    db, X, y = data
    model = estimator(db, **ENTITY, max_depth=2, random_state=0)
    assert not hasattr(model, "set_callbacks")
    model.fit(X, y)
    assert export_dict(model)
