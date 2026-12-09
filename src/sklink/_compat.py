"""The single place for code that depends on the version of a dependency.

Only public scikit-learn API is used here, as everywhere else. Each version branch
states the minimum version at which it can be removed.
"""

import os
from collections.abc import Callable
from typing import Any, cast

from sklearn import get_config
from sklearn.utils.metadata_routing import MetadataRouter

__all__ = [
    "CALLBACK_FRAME_PREFIXES",
    "HAS_CALLBACKS",
    "CallbackSupportMixin",
    "FitCallback",
    "callback_metadata",
    "with_callbacks",
]

# Callbacks (``sklearn.callback``) are experimental and new in scikit-learn 1.9.
# On 1.8 the estimators have no ``set_callbacks``: scikit-learn tells whether an
# estimator supports callbacks by that method, so a method that could only raise
# would misreport it. The fit code calls the same protocol on every version; on
# 1.8 it does nothing. Remove the fallback when the minimum is 1.9.
try:
    import sklearn.callback
    from sklearn.callback import CallbackSupportMixin, FitCallback
    from sklearn.callback import with_callbacks as sklearn_with_callbacks

    HAS_CALLBACKS = True
    # ``with_callbacks`` adds frames of scikit-learn between the user's call to
    # ``fit`` and sklink; warnings skip them to point at the user's code.
    CALLBACK_FRAME_PREFIXES: tuple[str, ...] = (
        os.path.dirname(os.path.abspath(sklearn.callback.__file__)) + os.sep,
    )

    def with_callbacks[F: Callable[..., Any]](method: F) -> F:
        """Tear the callbacks of ``fit`` down when it ends, even on error."""
        return cast(F, sklearn_with_callbacks(method))

except ImportError:  # scikit-learn 1.8
    HAS_CALLBACKS = False
    CALLBACK_FRAME_PREFIXES = ()

    class _NullContext:
        """Stands for a callback context when scikit-learn has no callbacks."""

        def subcontext(self, *args: Any, **kwargs: Any) -> "_NullContext":
            return self

        def call_on_fit_task_begin(self, **kwargs: Any) -> "_NullContext":
            return self

        def call_on_fit_task_end(self, **kwargs: Any) -> bool:
            return False

    class FitCallback:  # type: ignore[no-redef]
        """Base of the callbacks, which no estimator calls without callbacks."""

    class CallbackSupportMixin:  # type: ignore[no-redef]
        """Callback protocol of the estimators, without callbacks."""

        def _init_callback_context(self, *args: Any, **kwargs: Any) -> Any:
            return _NullContext()

    def with_callbacks[F: Callable[..., Any]](method: F) -> F:
        """Return ``method`` unchanged: there are no callbacks to tear down."""
        return method


def callback_metadata(estimator: Any, sample_weight: Any, hook: str) -> Any:
    """Return the training metadata that ``hook`` of the callbacks receives.

    From scikit-learn 1.10, with metadata routing enabled, the callbacks are a
    routing child of the estimator and receive only the metadata they request.
    Before 1.10 they receive all of it. Remove that branch when the minimum is 1.10.
    """
    if sample_weight is None:
        return None
    metadata = {"sample_weight": sample_weight}
    if not get_config()["enable_metadata_routing"]:
        return metadata
    routing = estimator.get_metadata_routing()
    if not isinstance(routing, MetadataRouter):
        return metadata
    routed = routing.route_params(params=metadata, caller="fit")
    return routed["callback"][hook] if "callback" in routed else metadata
