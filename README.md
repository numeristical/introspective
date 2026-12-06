## ML Insights


Welcome to ML-Insights!

This package contains tools to calibrate and understand machine learning models:

- **SplineCalib**: spline-based probability calibration
- **Model evaluation and interpretation**: ICE plots, reliability diagrams, cross-validated predictions, and SHAP-based reason codes for xgboost models

## Probability Calibration

For probability calibration, use the SplineCalib class.  Detailed documentation is available here:
[https://ml-insights.readthedocs.io](https://ml-insights.readthedocs.io)

    >>> import ml_insights as mli
    >>> sc = mli.SplineCalib()
    >>> sc.fit(preds_calib, y_calib)
    >>> calibrated = sc.calibrate(preds_test)
    >>> mli.plot_reliability_diagram(y_test, calibrated)

`SplineCalib` is also available on its own in the [splinecalib](https://github.com/numeristical/splinecalib) package.

Find more detailed examples here:
[https://github.com/numeristical/introspective/tree/master/examples](https://github.com/numeristical/introspective/tree/master/examples)

## Model Interpretation

To see how a model's prediction changes as one feature varies (holding everything else constant), use individual conditional expectation (ICE) plots:

    >>> range_dict = mli.get_range_dict(X_test)
    >>> mli.ice_plot(model, X_test.sample(3), X_test.columns, range_dict)

**Deprecated:** `ModelXRay`, `explain_prediction_difference` and `explain_prediction_difference_xgboost` still work but issue a `FutureWarning`, and will be removed in ml_insights 2.0.0. Use `ice_plot` instead of `ModelXRay`.

## Other Documentation

[https://ml-insights.readthedocs.io](https://ml-insights.readthedocs.io)

Disclaimer
==========

We have tested this tool to the best of our ability, but understand that it may have bugs.  It was developed on Python 3.  Use at your own risk, but feel free to report any bugs to our github. <https://github.com/numeristical/introspective>

Installation
=============

    $ pip install ml_insights


Source
======

Find the latest version on github: https://github.com/numeristical/introspective

Feel free to fork and contribute!

License
=======

Free software: [MIT license](LICENSE)

Developed By
============

- Brian Lucena
- Ramesh Sampath

References
==========

Lucena, B. 2018. Spline-Based Probability Calibration. https://arxiv.org/abs/1809.07751

Alex Goldstein, Adam Kapelner, Justin Bleich, and Emil Pitkin. 2014. Peeking Inside the Black Box: Visualizing Statistical Learning With Plots of Individual Conditional Expectation. Journal of Computational and Graphical Statistics (March 2014)

Development
===========

```bash
pip install ".[xgboost]" --group test   # install, plus xgboost and test dependencies
pytest                                   # run the test suite
python -m build                          # build an sdist and wheel into dist/
```

The SHAP reason-code functions (`get_reason_score_matrix`, `predict_reason_strings`, etc.) need xgboost: install with `pip install "ml_insights[xgboost]"`.

Releasing
---------

Releases are built and published by GitHub Actions (`.github/workflows/release.yml`); nothing is uploaded from a local machine.

1. Update `__version__` in `ml_insights/__init__.py` and merge to `master`.
2. Tag the merged commit and push the tag:
   ```bash
   git tag v1.2.0
   git push origin v1.2.0
   ```
3. The workflow checks that the tag matches `__version__`, builds the sdist and wheel, tests the wheel, uploads to PyPI via trusted publishing, and creates a GitHub Release.
