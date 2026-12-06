import pandas as pd


def _gca():
    import matplotlib.pyplot as plt
    return plt.gca()


def _estimator_type(estimator):
    """Returns 'classifier', 'regressor' or None for the given estimator.

    scikit-learn >= 1.6 describes estimators with tags instead of the
    ``_estimator_type`` attribute (which later versions removed), so ask
    scikit-learn first and fall back to the attribute for other libraries.
    """
    try:
        from sklearn.base import is_classifier as _skl_is_classifier
        from sklearn.base import is_regressor as _skl_is_regressor
        if _skl_is_classifier(estimator):
            return "classifier"
        if _skl_is_regressor(estimator):
            return "regressor"
    except Exception:
        pass
    return getattr(estimator, "_estimator_type", None)


def is_classifier(estimator):
    """Returns True if the given estimator is (probably) a classifier."""
    return _estimator_type(estimator) == "classifier"


def is_regressor(estimator):
    """Returns True if the given estimator is (probably) a regressor."""
    return _estimator_type(estimator) == "regressor"


def is_categorical_dtype(dtype):
    """Returns True for columns holding strings or other Python objects.

    pandas >= 3 stores text with a dedicated string dtype rather than
    ``object``, so both are treated as categorical.
    """
    return (pd.api.types.is_object_dtype(dtype) or
            pd.api.types.is_string_dtype(dtype))
