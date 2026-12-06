"""Exercise each public function of ml_insights on small synthetic data.

These check that every entry point runs with current versions of numpy,
pandas, scikit-learn and matplotlib, and that results are sensible (e.g.
classifiers yield probabilities, not 0/1 labels).
"""
import matplotlib
matplotlib.use("Agg")  # no display needed

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import log_loss

import ml_insights as mli
from ml_insights.utils import is_classifier, is_regressor


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    n = 600
    X = pd.DataFrame({
        "x1": rng.normal(size=n),
        "x2": rng.uniform(0, 10, size=n),
        "x3": rng.integers(0, 5, size=n).astype(float),
    })
    logit = 1.5 * X["x1"] - 0.3 * X["x2"] + 0.5 * X["x3"]
    y_class = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int)
    y_reg = logit.to_numpy() + rng.normal(scale=0.5, size=n)
    return X, y_class, y_reg


@pytest.fixture(scope="module")
def classifier(data):
    X, y_class, _ = data
    return RandomForestClassifier(n_estimators=30, max_depth=4,
                                  random_state=0).fit(X, y_class)


@pytest.fixture(scope="module")
def regressor(data):
    X, _, y_reg = data
    return RandomForestRegressor(n_estimators=30, max_depth=4,
                                 random_state=0).fit(X, y_reg)


def test_estimator_type_detection(classifier, regressor):
    assert is_classifier(classifier) and not is_regressor(classifier)
    assert is_regressor(regressor) and not is_classifier(regressor)


# ModelXRay and explain_prediction_difference* are deprecated (removal in
# 2.0.0); these tests check they still work and that they warn.

def test_model_xray_classifier(classifier, data):
    X, _, _ = data
    with pytest.warns(FutureWarning, match="ModelXRay is deprecated"):
        xray = mli.ModelXRay(classifier, X.iloc[:200], resolution=20)
    # classifiers must be evaluated with predict_proba (probabilities)
    preds = np.concatenate([np.ravel(r[1]) for r in xray.results.values()])
    assert preds.min() >= 0 and preds.max() <= 1
    assert not np.all(np.isin(preds, [0, 1]))
    xray.feature_effect_summary()
    xray.feature_dependence_plots(num_pts=3)
    xray.explain_prediction_difference(0, 1, verbose=False)


def test_model_xray_regressor(regressor, data):
    X, _, _ = data
    with pytest.warns(FutureWarning, match="ModelXRay is deprecated"):
        xray = mli.ModelXRay(regressor, X.iloc[:200], resolution=20)
    xray.feature_effect_summary()
    xray.feature_dependence_plots(num_pts=3)


def test_explain_prediction_difference(classifier, data):
    X, _, _ = data
    with pytest.warns(FutureWarning, match="explain_prediction_difference is deprecated"):
        mli.explain_prediction_difference(classifier, X.iloc[0], X.iloc[1],
                                          verbose=False)


def test_ice_plot_and_range_dict(classifier, data):
    X, _, _ = data
    rd = mli.get_range_dict(X, max_pts=20)
    assert set(rd) == set(X.columns)
    mli.ice_plot(classifier, X.iloc[:5], X.columns, rd)


def test_get_range_dict_strings():
    df = pd.DataFrame({"s": list("abcab"), "n": [1.0, 2.0, 3.0, 4.0, 5.0]})
    rd = mli.get_range_dict(df, max_pts=10)
    assert list(rd["s"]) == ["a", "b", "c"]
    assert list(rd["n"]) == [1.0, 2.0, 3.0, 4.0, 5.0]


def test_plots(data, classifier):
    X, y_class, _ = data
    probs = classifier.predict_proba(X)[:, 1]
    mli.plot_pr_curve(y_class, probs)
    mli.plot_pr_curves([y_class, y_class], [probs, probs])
    mli.histogram_pair(X["x1"].to_numpy(), y_class, bins=np.linspace(-3, 3, 13))
    mli.plot_reliability_diagram(y_class, probs)


def test_cv_predictions_and_foldnums(data):
    X, y_class, _ = data
    folds = mli.get_stratified_foldnums(y_class, 5)
    assert len(folds) == len(y_class) and len(np.unique(folds)) == 5
    model = RandomForestClassifier(n_estimators=20, max_depth=3, random_state=0)
    preds = mli.cv_predictions(model, X, y_class, num_cv_folds=5)
    assert preds.shape[0] == len(y_class)
    assert log_loss(y_class, preds) < 0.693  # better than a coin flip


def test_cv_model(data):
    X, y_class, _ = data
    folds = mli.get_stratified_foldnums(y_class, 3)
    cvm = mli.CVModel(RandomForestClassifier(n_estimators=10, max_depth=3,
                                             random_state=0))
    cvm.fit(X, y_class, folds)
    probs = cvm.predict_proba(X, folds)
    assert probs.shape == (len(y_class), 2)
    assert probs.min() >= 0 and probs.max() <= 1
    results = cvm.grid_search(X, y_class, folds, {"max_depth": [2, 3]},
                              log_loss, verbose=False)
    assert len(results) == 2 and all("score" in r for r in results)


def test_spline_calib(data, classifier):
    X, y_class, _ = data
    probs = classifier.predict_proba(X)[:, 1]
    sc = mli.SplineCalib()
    sc.fit(probs, y_class)
    calibrated = sc.calibrate(probs)
    assert calibrated.shape == probs.shape
    assert calibrated.min() >= 0 and calibrated.max() <= 1


def test_xgboost_reason_codes(data):
    xgb = pytest.importorskip("xgboost")
    X, y_class, _ = data
    model = xgb.XGBClassifier(n_estimators=20, max_depth=3).fit(X, y_class)
    reason_map = {"A": ["x1"], "B": ["x2", "x3"]}

    scores = mli.get_reason_score_matrix(model, X.iloc[:10])
    assert list(scores.columns) == ["x1", "x2", "x3", "Intercept"]

    consolidated = mli.consolidate_reason_scores(scores, reason_map)
    assert list(consolidated.columns) == ["A", "B"]
    codes = mli.get_reason_codes(consolidated, thresh=0.0)
    assert len(codes) == 10

    reasons = mli.predict_reason_strings(model, X.iloc[:10], reason_map, 0.0)
    assert len(reasons) == 10

    folds = mli.get_stratified_foldnums(y_class, 3)
    cvm = mli.CVModel(xgb.XGBClassifier(n_estimators=10, max_depth=2))
    cvm.fit(X, y_class, folds)
    cv_reasons = mli.predict_reasons_cv(cvm, X, folds, reason_map, 0.0)
    assert len(cv_reasons) == len(y_class)

    with pytest.warns(FutureWarning, match="explain_prediction_difference_xgboost is deprecated"):
        mli.explain_prediction_difference_xgboost(model, X.iloc[[0]], X.iloc[[1]],
                                                  verbose=False)
