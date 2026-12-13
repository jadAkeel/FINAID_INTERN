# Changelog

## Unreleased

- Use the default L2 penalty for logistic regression so the same estimators
  run on both the original scikit-learn version and versions without the
  `penalty` argument.
- Separate candidate selection, artifact checks and reporting in the adaptive
  experiment. Both comparison arms now share the monthly coverage settings.
- Encode undefined research metrics as JSON `null`. Reject non-finite
  numbers in ordinary JSON writes before replacing an existing report.
- Reject incomplete evaluation windows, missing provenance and inconsistent
  monthly counts before reporting accuracy.
- Return a failure status from `check-project` when a required integrity
  check fails. The JSON report keeps the same fields.
- Share YAML loading across the forecasting pipelines and keep calibration
  test outputs in a temporary directory.
- Reconcile the development and final results with the saved reports, and
  document the graduated monthly selection rule.

### Earlier changes

- added the Local / Indicator-Specific Logistic Regression research branch
  (`local_logistic_selector`): per-indicator local logistic models,
  Global/Local fixed and sample-size-aware shrinkage, and an
  `indicator_id x feature` interaction model, each scored through the
  unchanged graph, 48-month prior and top-15 selector; rejected, with the
  Global Logistic baseline retained and no production change;
- promoted the Regime Adaptive Bidirectional Selector as the explicit active
  product model while preserving the Uptrend Selector as the reproducible
  baseline;
- separated the small production CLI from lazily loaded research commands;
- added causal feature families, calibration and signal-ceiling audits,
  bounded regime experiments, and their regression tests;
- added a comprehensive experiment registry so negative, rejected, and
  quarantined results remain discoverable without crowding the main README;
- consolidated delivery instructions around `python -m forecast_select` and
  restored package, test, lint, and Git ignore configuration;
- updated GitHub Actions to its Node 24-compatible releases and made the
  correlation graph compatible with read-only arrays returned by pandas 3;
- excluded generated run folders, Python caches, and reproducible research
  caches from the delivery repository.

## 1.0.0

- introduced the leakage-safe forecasting package and command-line interface;
- registered the Uptrend Selector baseline and its non-locked evidence;
- preserved the locked evaluation boundary and added GitHub continuous
  integration.
