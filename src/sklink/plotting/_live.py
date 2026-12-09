"""A fit callback that draws the progress of ``fit`` while it runs."""

import importlib
import math
import shutil
import statistics
import sys
import threading
import time
import warnings
from typing import Any, Literal

import numpy as np

from sklink._compat import FitCallback
from sklink.plotting._display import Display, Figure
from sklink.plotting._environment import notebook_kind
from sklink.plotting._forest import (
    forest_scores,
    last_score,
    panel_title,
    score_panel,
)
from sklink.plotting._svg import count, esc, fmt, tag, ticks, truncate

__all__ = ["LiveFit"]

_WIDTH = 880.0
_MARGIN = 20.0
_MAX_CELLS = 120

_SVG_CSS = (
    "{s} .head{{font-size:13px;font-family:var(--mono);fill:var(--ink)}}"
    "{s} .head .n{{fill:var(--ink);font-weight:600}}"
    "{s} .head .ok{{fill:var(--pattern);font-weight:600}}"
    "{s} .cell{{fill:var(--soft);stroke:var(--line)}}"
    "{s} .cell.done{{fill:var(--pattern);stroke:var(--pattern)}}"
    "{s} .cell.now{{fill:var(--paper);stroke:var(--sample);stroke-width:1.5}}"
    "{s} .bar{{fill:var(--soft)}}{s} .bar.done{{fill:var(--pattern)}}"
    "{s} .ptitle{{font-size:13px;font-weight:600;fill:var(--ink)}}"
    "{s} .grid{{stroke:var(--line)}}"
    "{s} .pace{{fill:none;stroke:var(--pattern);stroke-width:2;stroke-linejoin:round}}"
    "{s} .ahead{{fill:none;stroke:var(--muted);stroke-width:1.25;"
    "stroke-dasharray:4 4}}"
    "{s} .rest{{fill:var(--soft)}}"
    "{s} .now{{fill:var(--sample)}}"
    "{s} .area{{fill:var(--pattern-tint)}}"
    "{s} .oob{{fill:none;stroke:var(--pattern);stroke-width:2;stroke-linejoin:round}}"
    "{s} .test{{fill:none;stroke:var(--ink);stroke-width:1.25;stroke-dasharray:4 4}}"
    "{s} .end{{fill:var(--pattern)}}{s} .end.t{{fill:var(--ink)}}"
    "{s} .val{{font-size:12px;fill:var(--pattern);font-family:var(--mono)}}"
    "{s} .val.t{{fill:var(--ink)}}"
    "{s} .foot{{font-size:12px;fill:var(--text)}}"
    "{s} .foot .k{{font-weight:600;fill:var(--ink)}}"
    "{s} .foot .bad{{font-weight:600;fill:var(--ink)}}"
)

Output = Literal["auto", "text", "none"]


def _seconds(value: float) -> str:
    if 0 < value < 1:
        return f"{max(1, round(value * 1000))} ms"
    if value < 60:
        return f"{value:.1f} s"
    minutes, seconds = divmod(round(value), 60)
    if minutes < 60:
        return f"{minutes} min {seconds:02d} s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes:02d} min"


class LiveFit(Display, FitCallback):  # type: ignore[misc]
    """Draw the progress of ``fit`` while it runs, and the model when it ends.

    A callback for the experimental callbacks of scikit-learn 1.9 or later:
    pass it to ``set_callbacks`` of a relational tree, forest or gradient
    boosting model. While a forest fits, each tree is a cell that fills as
    the tree ends (each iteration, for boosting), with the
    time spent and an estimate of the time left. While a tree fits, the count
    of its nodes grows. In a notebook the figure updates in the output of the
    cell (the fits run by one cell, as in a search, share it); in a terminal
    one line updates in place.

    When the fit ends, the figure reads the fitted model: the number of
    trees, leaves and nodes and, for a forest grown with ``bootstrap=True``,
    the out-of-bag score after each tree, and for a boosting model its
    training (and validation) loss. The callback keeps the last fit,
    so it can be shown again, saved or turned into a dictionary like any
    display. It never stops a fit, and an error while drawing is recorded
    in ``record_["error"]`` instead of failing the fit.

    Parameters
    ----------
    oob : bool, default=True
        For a forest grown with ``bootstrap=True``, compute the out-of-bag
        score after each tree once the fit ends, on the training samples
        that have an out-of-bag tree (see :class:`ForestDisplay`). It
        predicts the training data with every tree, which takes about as long
        as ``oob_score=True``.
    refresh : float, default=0.25
        Least time, in seconds, between two updates of the figure.
    output : {"auto", "text", "none"}, default="auto"
        Where progress shows: ``"auto"`` updates the figure in a notebook and
        a line in a terminal, ``"text"`` always writes the line (to
        ``sys.stderr``; where it is not a console, as in a log, only the
        last line) and ``"none"`` only records the fit.

    Attributes
    ----------
    record_ : dict
        The last fit: ``"estimator"``, ``"unit"`` (``"tree"``,
        ``"iteration"`` or ``"node"``), ``"total"`` (``None`` when not known
        in advance), ``"done"``, ``"ends"`` (seconds from the start at which
        each subtask ended), ``"status"`` (``"running"``, ``"finished"``,
        ``"stopped"`` or ``"failed"``), ``"elapsed"``, ``"summary"``,
        ``"scores"`` and ``"error"``: the
        last error while drawing, or why the fit was not followed.

    See Also
    --------
    ForestDisplay : The fitted forest, with its scores by number of trees.

    Notes
    -----
    Trees of a forest are reported in order, in the main process, whatever
    ``n_jobs`` is; the trees of a forest report no nodes. It follows one fit
    at a time: a fit that starts while another one runs, as in a search
    with a threading backend, is not recorded. The callback is
    not propagated to the estimators inside a meta-estimator: set it on the
    relational model itself.

    Examples
    --------
    >>> from sklink.datasets import load_shop
    >>> from sklink.ensemble import RelationalRandomForestClassifier
    >>> from sklink.plotting import LiveFit
    >>> shop = load_shop()
    >>> forest = RelationalRandomForestClassifier(
    ...     shop.database, entity="customers", key=0, n_estimators=5,
    ...     max_depth=2, random_state=0,
    ... )
    >>> live = LiveFit(output="none")
    >>> forest = forest.set_callbacks(live).fit(shop.X, shop.y)  # doctest: +SKIP
    >>> print(live.record_["status"], live.record_["done"])  # doctest: +SKIP
    finished 5
    """

    _kind = "fit"

    def __init__(
        self, *, oob: bool = True, refresh: float = 0.25, output: Output = "auto"
    ) -> None:
        if output not in ("auto", "text", "none"):
            raise ValueError(
                f"output must be 'auto', 'text' or 'none', got {output!r}."
            )
        if (
            isinstance(refresh, bool)
            or not isinstance(refresh, int | float)
            or not refresh >= 0
        ):
            raise ValueError(f"refresh must be a number >= 0, got {refresh!r}.")
        self.oob = bool(oob)
        self.refresh = float(refresh)
        self.output = output
        self.record_: dict[str, Any] = _empty()
        # The notebook output, and the cell it belongs to: the fits run by
        # one cell (as in a search) update one output.
        self._handle: Any = None
        self._cell: Any = None
        self._lock = threading.Lock()
        self._reset_transient()

    def _reset_transient(self) -> None:
        self._start = 0.0
        self._last_draw = -math.inf
        self._owner: Any = None  # the estimator whose fit is recorded
        self._outer: BaseException | None = None
        self._quiet = False  # drawing failed: record the rest of the fit only
        self._line = 0  # length of the line in progress in a terminal
        self._data: tuple[Any, Any] | None = None
        self._root_ended = False
        self._root: Any = None

    def __getstate__(self) -> dict[str, Any]:
        # The training data and the notebook handle belong to one fit.
        state = self.__dict__.copy()
        for key in ("_handle", "_data", "_root", "_owner", "_outer"):
            state[key] = None
        del state["_lock"]
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._lock = threading.Lock()

    # -- callback protocol ------------------------------------------------------
    def setup(self, estimator: Any, context: Any) -> None:
        """Start recording a fit; called by scikit-learn before ``fit`` runs."""
        from sklink.inspection._common import BOOSTINGS, MODELS

        name = type(estimator).__name__
        if not isinstance(estimator, (*MODELS, *BOOSTINGS)):
            # A Pipeline or a search reports its steps and candidates, not
            # trees or nodes: there is nothing this figure can follow.
            message = (
                f"LiveFit follows relational trees, forests and gradient "
                f"boosting models, not {name}: set it on the model itself."
            )
            warnings.warn(message, UserWarning, stacklevel=2)
            with self._lock:
                if self._owner is None:
                    self.record_ = _empty()
                    self.record_["estimator"] = name
                    self.record_["error"] = message
            return
        with self._lock:
            if self._owner is not None:
                # Another fit is running on another thread: keep following it.
                return
            self._reset_transient()
            self._owner = estimator
            # An error being handled around the fit is not the fit's own.
            self._outer = sys.exc_info()[1]
            # The root task of the estimator. Inside a Pipeline or a search it
            # is merged into the task tree of the meta-estimator: it has a
            # parent there.
            self._root = context
        self._start = time.perf_counter()
        self.record_ = _empty()
        self.record_["estimator"] = name
        self.record_["status"] = "running"

    def on_fit_task_begin(
        self, estimator: Any, context: Any, *, X: Any = None, y: Any = None
    ) -> None:
        """Note the size of the fit when its root task begins."""
        if self._root is None or context is not self._root:
            return
        total = context.max_subtasks
        self.record_["total"] = None if total is None else int(total)
        self.record_["unit"] = _unit(estimator) if total else "node"
        if self.oob and X is not None and y is not None and total:
            self._data = (X, y)
        self._safe_draw(force=True)

    def on_fit_task_end(self, estimator: Any, context: Any) -> bool:
        """Count a tree or a node as it ends; never asks to stop."""
        if self._root is None:
            return False
        if context is self._root:
            self._root_ended = True
            return False
        if context.parent is not self._root:
            return False
        task = context.task_name
        self.record_["unit"] = task if task in ("tree", "iteration") else "node"
        self.record_["done"] += 1
        elapsed = round(time.perf_counter() - self._start, 4)
        self.record_["ends"].append(elapsed)
        self.record_["elapsed"] = elapsed
        self._safe_draw()
        return False

    def teardown(self, estimator: Any, context: Any) -> None:
        """Read the fitted model and draw the final figure.

        Errors here are recorded in ``record_["error"]`` and never raised:
        scikit-learn raises the errors of ``teardown``, and the figure must
        not fail a fit that succeeded.
        """
        if estimator is not self._owner:
            return
        record = self.record_
        record["elapsed"] = round(time.perf_counter() - self._start, 4)
        # scikit-learn calls teardown while the error of a failed fit, if
        # any, is being handled.
        error = sys.exc_info()[1]
        failed = (
            error is not None and error is not self._outer
        ) or not self._root_ended
        record["status"] = "failed" if failed else "finished"
        try:
            if not failed:
                summary = record["summary"] = _summary(estimator)
                if "n_iterations" in summary:
                    # Early stopping is part of the fit; only a callback
                    # stops a boosting model before n_estimators otherwise.
                    total = record["total"]
                    stopped = (
                        total is not None
                        and summary["n_iterations"] < total
                        and not _early_stopped(estimator)
                    )
                elif "n_trees" in summary:
                    total = record["total"]
                    stopped = total is not None and summary["n_trees"] < total
                else:
                    # A stopped tree keeps the nodes it had created; fewer of
                    # them ended as tasks.
                    stopped = summary["n_nodes"] > record["done"]
                if stopped:
                    record["status"] = "stopped"
                if self._data is not None and getattr(estimator, "bootstrap", False):
                    record["scores"] = forest_scores(estimator, *self._data)
            self._quiet = False  # try the final figure even so
            self._draw(force=True, final=True)
        except Exception as error:  # the figure never fails a fit
            record["error"] = f"{type(error).__name__}: {error}"
        finally:
            self._data = None
            with self._lock:
                self._root = None
                self._owner = None
                self._outer = None

    def _safe_draw(self, *, force: bool = False) -> None:
        """Draw while the fit runs; an error is recorded, not raised."""
        if self._quiet:
            return
        try:
            self._draw(force=force)
        except Exception as error:  # the figure never fails a fit
            self.record_["error"] = f"{type(error).__name__}: {error}"
            self._quiet = True

    # -- live output ------------------------------------------------------------
    def _draw(self, *, force: bool = False, final: bool = False) -> None:
        if self.output == "none":
            return
        now = time.perf_counter()
        if not force and now - self._last_draw < self.refresh:
            return
        self._last_draw = now
        self.record_["elapsed"] = round(now - self._start, 4)
        kind = notebook_kind() if self.output == "auto" else None
        if kind == "jupyter":
            ipython = importlib.import_module("IPython.display")
            html = ipython.HTML(self.to_html())
            shell = getattr(sys.modules.get("IPython"), "get_ipython", None)
            cell = getattr(shell() if shell else None, "execution_count", None)
            if self._handle is None or cell != self._cell:
                self._handle = ipython.display(html, display_id=True)
                self._cell = cell
            else:
                self._handle.update(html)
            return
        if kind == "marimo":
            marimo = importlib.import_module("marimo")
            marimo.output.replace(marimo.Html(self.to_html()))
            return
        stream = sys.stderr
        if stream is None:  # pythonw and some services have no stderr
            return
        tty = getattr(stream, "isatty", lambda: False)()
        line = self._progress()
        if tty:
            # A line longer than the console wraps, and a carriage return
            # then goes back to the start of its last row only.
            width = shutil.get_terminal_size((80, 24)).columns - 1
            line = truncate(line, max(20, width))
        if final:
            stream.write(self._over(line) + "\n")
            self._line = 0
        elif tty:
            stream.write(self._over(line))
            self._line = len(line)
        if final or tty:
            stream.flush()

    def _over(self, line: str) -> str:
        """Return ``line`` written over the line in progress, if there is one."""
        if not self._line:
            return line
        # Spaces, not an escape sequence, clear the rest: every console
        # understands them.
        return "\r" + line + " " * max(0, self._line - len(line))

    # -- reading ----------------------------------------------------------------
    def _view(self) -> dict[str, Any]:
        return {"record": self.record_}

    def _summary(self) -> str:
        record = self.record_
        if record["status"] is None:
            return "no fit yet"
        return f"{record['status']}, {_amount(record)}"

    def _remaining(self) -> float | None:
        record = self.record_
        total, done, ends = record["total"], record["done"], record["ends"]
        if not total or done < 2 or done >= total or record["status"] != "running":
            return None
        # The rate after the first tree: the time before it (reading the
        # data, starting workers) is spent once.
        per = (float(ends[-1]) - float(ends[0])) / (int(done) - 1)
        return per * (int(total) - int(done))

    def _progress(self) -> str:
        record = self.record_
        name = record["estimator"] or "estimator"
        amount = _amount(record)
        status = record["status"]
        if status == "running":
            text = f"Fitting {name}: {amount}, {_seconds(record['elapsed'])}"
            left = self._remaining()
            if left is not None:
                text += f", about {_seconds(left)} left"
            return text
        if status is None:
            return "LiveFit: no fit yet. Pass it to set_callbacks of a model and fit."
        text = f"{name}: {status}, {amount} in {_seconds(record['elapsed'])}"
        scores = record.get("scores")
        if scores and scores.get("oob"):
            last = next((v for v in reversed(scores["oob"]) if v is not None), None)
            if last is not None:
                text += f", out-of-bag {scores['metric']} {fmt(last)}"
        return text

    def to_text(self) -> str:
        """Return a plain-text summary of the last fit."""
        lines = [self._progress()]
        summary = self.record_.get("summary") or {}
        if summary:
            lines.append("  " + _summary_text(summary))
        return "\n".join(lines)

    # -- drawing ----------------------------------------------------------------
    def _figure(self, uid: str) -> Figure:
        record = self.record_
        status = record["status"]
        parts: list[str] = []
        y = 4.0
        parts.append(self._header(y))
        y += 22
        total, done = record["total"], record["done"]
        if total:
            parts.append(self._cells(y, total, done, status == "running"))
            y += 30
        scores = record.get("scores")
        if scores and (last_score(scores["oob"]) or last_score(scores["test"])):
            parts.append(score_panel(scores, _MARGIN, y, _WIDTH - 2 * _MARGIN))
            y += 236
        elif record["ends"]:
            parts.append(self._pace(y))
            y += 200
        summary = record.get("summary") or {}
        if status in ("finished", "stopped", "failed"):
            y += 10
            parts.append(self._footer(y, status, summary))
            y += 14
        name = record["estimator"] or "a model"
        titles = {
            None: "Waiting for a fit",
            "running": f"Fitting {name}",
            "finished": f"Fitted {name}",
            "stopped": f"Stopped {name}",
            "failed": f"Fit of {name} failed",
        }
        return Figure(
            width=_WIDTH,
            height=y + 8,
            body="".join(parts),
            label=self._progress(),
            kicker="Live fit",
            title=titles.get(status, "Fit"),
            subtitle="",
            svg_css=_SVG_CSS,
        )

    def _header(self, y: float) -> str:
        record = self.record_
        status = record["status"]
        if status is None:
            return tag(
                "text",
                {"class_": "lbl", "x": _MARGIN, "y": y + 12},
                "Pass this callback to set_callbacks of a relational tree or "
                "forest, then fit it.",
            )
        unit, done, total = record["unit"] or "subtask", record["done"], record["total"]
        count_text = tag(
            "tspan", {"class_": "n" if status == "running" else "ok"}, str(done)
        )
        rest = f" / {_plural(total, unit)}" if total else f" {unit}{'s' * (done != 1)}"
        rest += f" · {_seconds(record['elapsed'])}"
        left = self._remaining()
        if left is not None:
            rest += f" · about {_seconds(left)} left"
        return tag(
            "text", {"class_": "head", "x": _MARGIN, "y": y + 12}, count_text, esc(rest)
        )

    def _cells(self, y: float, total: int, done: int, running: bool) -> str:
        width = _WIDTH - 2 * _MARGIN
        if total > _MAX_CELLS:
            share = done / total
            return tag(
                "rect",
                {
                    "class_": "bar",
                    "x": _MARGIN,
                    "y": y,
                    "width": width,
                    "height": 14,
                    "rx": 3,
                },
            ) + tag(
                "rect",
                {
                    "class_": "bar done",
                    "x": _MARGIN,
                    "y": y,
                    "width": round(width * share, 1),
                    "height": 14,
                    "rx": 3,
                },
            )
        gap = 3.0 if total <= 60 else 1.5
        side = (width - gap * (total - 1)) / total
        parts = []
        for i in range(total):
            cls = (
                "cell done"
                if i < done
                else "cell now"
                if i == done and running
                else "cell"
            )
            parts.append(
                tag(
                    "rect",
                    {
                        "class_": cls,
                        "x": round(_MARGIN + i * (side + gap), 2),
                        "y": y,
                        "width": round(side, 2),
                        "height": 14,
                        "rx": 2,
                    },
                    tag("title", None, f"{self.record_['unit'] or 'tree'} {i}"),
                )
            )
        return tag("g", {"class_": "cells"}, *parts)

    def _pace(self, y: float) -> str:
        """Subtasks done over time, with the projected end while running."""
        record = self.record_
        ends = record["ends"]
        unit, total = record["unit"] or "tree", record["total"]
        per = [b - a for a, b in zip([0.0, *ends[:-1]], ends, strict=True)]
        note = f"median {_seconds(statistics.median(per))} per {unit}"
        verb = "fitted" if unit == "iteration" else "grown"
        parts = [
            panel_title(_MARGIN, y, f"{unit.capitalize()}s {verb} over time", note)
        ]
        px, pw = _MARGIN + 40, _WIDTH - 2 * _MARGIN - 40 - 20
        py, ph = y + 50, 118.0
        left = self._remaining()
        horizon = max(record["elapsed"], ends[-1]) + (left or 0.0)
        horizon = max(horizon, 1e-6)
        top = max(total or 0, record["done"], 1)

        def sx(t: float) -> float:
            return float(px + t / horizon * pw)

        def sy(k: float) -> float:
            return float(py + ph - k / top * ph)

        if left is not None:
            parts.append(
                tag(
                    "rect",
                    {
                        "class_": "rest",
                        "x": round(sx(ends[-1]), 1),
                        "y": py,
                        "width": round(px + pw - sx(ends[-1]), 1),
                        "height": ph,
                    },
                )
            )
        for k in ticks(0, top, 3):
            if k == int(k):
                parts.append(
                    tag(
                        "line",
                        {
                            "class_": "grid",
                            "x1": px,
                            "x2": px + pw,
                            "y1": round(sy(k), 1),
                            "y2": round(sy(k), 1),
                        },
                    )
                )
                parts.append(
                    tag(
                        "text",
                        {
                            "class_": "lbl",
                            "x": px - 8,
                            "y": round(sy(k) + 4, 1),
                            "text_anchor": "end",
                        },
                        count(k),
                    )
                )
        points = [(sx(0), sy(0))]
        # At most a few hundred steps: a deep tree has many thousands of
        # nodes, and the figure is sent again at each update.
        stride = max(1, math.ceil(len(ends) / 400))
        shown = list(range(stride - 1, len(ends), stride))
        if shown[-1] != len(ends) - 1:
            shown.append(len(ends) - 1)
        before = 0
        for i in shown:
            points.append((sx(ends[i]), sy(before)))
            points.append((sx(ends[i]), sy(i + 1)))
            before = i + 1
        path = "M" + "L".join(f"{a:.1f} {b:.1f}" for a, b in points)
        parts.append(tag("path", {"class_": "pace", "d": path}))
        if left is not None:
            ex, ey = points[-1]
            parts.append(
                tag(
                    "path",
                    {
                        "class_": "ahead",
                        "d": f"M{ex:.1f} {ey:.1f}L{sx(horizon):.1f} {sy(top):.1f}",
                    },
                )
            )
            parts.append(
                tag(
                    "circle",
                    {"class_": "now", "cx": round(ex, 1), "cy": round(ey, 1), "r": 3.5},
                )
            )
        for t in ticks(0, horizon, 4):
            parts.append(
                tag(
                    "text",
                    {
                        "class_": "lbl",
                        "x": round(sx(t), 1),
                        "y": py + ph + 16,
                        "text_anchor": "middle",
                    },
                    _seconds(t),
                )
            )
        return tag("g", {"class_": "pace-panel"}, *parts)

    def _footer(self, y: float, status: str, summary: dict[str, Any]) -> str:
        record = self.record_
        lead = {
            "finished": "Finished",
            "stopped": "Stopped by a callback",
            "failed": "Failed",
        }[status]
        rest = f" after {_seconds(record['elapsed'])}"
        if summary:
            rest += " · " + _summary_text(summary)
        return tag(
            "text",
            {"class_": "foot", "x": _MARGIN, "y": round(y + 12, 1)},
            tag("tspan", {"class_": "bad" if status == "failed" else "k"}, esc(lead)),
            esc(rest),
        )


def _empty() -> dict[str, Any]:
    return {
        "estimator": None,
        "unit": None,
        "total": None,
        "done": 0,
        "ends": [],
        "status": None,
        "elapsed": 0.0,
        "summary": None,
        "scores": None,
        "error": None,
    }


def _unit(estimator: Any) -> str:
    """Name the subtasks of a fit: trees of a forest, boosting iterations."""
    return "iteration" if hasattr(estimator, "learning_rate") else "tree"


def _early_stopped(estimator: Any) -> bool:
    """Whether early stopping ended a boosting fit at its last iteration.

    Replays the rule of the fit on ``validation_score_``: the fit stops once
    the validation loss has not improved by ``tol`` over the last
    ``n_iter_no_change`` iterations. A fit that a callback ended sooner, with
    ``n_iter_no_change`` set, did not meet it.
    """
    scores = getattr(estimator, "validation_score_", None)
    if estimator.n_iter_no_change is None or scores is None or not len(scores):
        return False
    history = np.full(int(estimator.n_iter_no_change), np.inf)
    tol = float(estimator.tol)
    for score in scores:
        if not np.any(score + tol < history):
            return True
        history = np.roll(history, -1)
        history[-1] = score
    return False


def _summary(estimator: Any) -> dict[str, Any]:
    """Size of a fitted relational tree, forest or gradient boosting model."""
    if hasattr(estimator, "train_score_"):
        trees = list(estimator.estimators_.ravel())
        leaves = [t.tree_.n_leaves for t in trees]
        losses = [float(v) for v in estimator.train_score_]
        summary = {
            "n_iterations": int(estimator.n_estimators_),
            "n_trees": len(trees),
            "leaves_median": statistics.median(leaves) if leaves else 0,
            "depth_max": max((t.tree_.max_depth for t in trees), default=0),
            "loss_first": losses[0] if losses else None,
            "loss_last": losses[-1] if losses else None,
        }
        validation = getattr(estimator, "validation_score_", None)
        if validation is not None and len(validation):
            summary["validation_last"] = float(validation[-1])
        return summary
    if hasattr(estimator, "estimators_"):
        trees = estimator.estimators_
        leaves = [t.tree_.n_leaves for t in trees]
        return {
            "n_trees": len(trees),
            "leaves_median": statistics.median(leaves) if leaves else 0,
            "depth_max": max((t.tree_.max_depth for t in trees), default=0),
        }
    tree = estimator.tree_
    return {
        "n_nodes": int(tree.node_count),
        "n_leaves": int(tree.n_leaves),
        "depth": int(tree.max_depth),
    }


def _plural(n: int, word: str) -> str:
    return f"{count(n)} {word}{'s' * (n != 1)}"


def _amount(record: dict[str, Any]) -> str:
    """How much of a fit is done: "3 of 10 trees", "1 node"."""
    unit = record["unit"] or "subtask"
    done, total = record["done"], record["total"]
    if total:
        return f"{count(done)} of {_plural(total, unit)}"
    return _plural(done, unit)


def _summary_text(summary: dict[str, Any]) -> str:
    if "n_iterations" in summary:
        leaves = summary["leaves_median"]
        text = _plural(summary["n_iterations"], "iteration")
        if summary["n_trees"] != summary["n_iterations"]:
            text += f" ({_plural(summary['n_trees'], 'tree')})"
        text += (
            f", median {fmt(leaves)} lea{'f' if leaves == 1 else 'ves'}, "
            f"depth up to {summary['depth_max']}"
        )
        if summary.get("loss_first") is not None:
            text += (
                f"; training loss {fmt(summary['loss_first'])} to "
                f"{fmt(summary['loss_last'])}"
            )
        if summary.get("validation_last") is not None:
            text += f", validation loss {fmt(summary['validation_last'])}"
        return text
    if "n_trees" in summary:
        leaves = summary["leaves_median"]
        return (
            f"{_plural(summary['n_trees'], 'tree')}, median {fmt(leaves)} "
            f"lea{'f' if leaves == 1 else 'ves'}, depth up to {summary['depth_max']}"
        )
    return (
        f"{_plural(summary['n_nodes'], 'node')}, "
        f"{count(summary['n_leaves'])} lea{'f' if summary['n_leaves'] == 1 else 'ves'}"
        f", depth {summary['depth']}"
    )
