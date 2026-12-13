# Forecast Select | FINAID

Which 15 to 20 of 50 indicators should a model forecast each month, and how
often does it get their direction right? Forecast Select ranks anonymous
monthly series, predicts whether each selected value will rise, and checks
those predictions against the following month's observations.

The main result was a trade-off. The adaptive model can predict falls and
vary the number of calls. The simpler Uptrend baseline had the higher hit
rate on the final 48 months.

[Sample forecasts](reports/regime_adaptive_next_three_forecast.json) ·
[Evaluation protocol](research/final_locked_evaluation/PROTOCOL.md) ·
[Model code](src/forecast_select/regime_adaptive.py) ·
[Tests](tests)

## Results on held-out months

The final evaluation covered June 2022 through May 2026. Each call counts
once. A model that makes more calls can have more hits and lower accuracy.

| Selection rule | Correct calls | Accuracy |
| --- | ---: | ---: |
| Uptrend baseline, 15 Up calls each month | 445 / 720 | 61.81% |
| Adaptive selector, 15 to 20 calls each month | 492 / 807 | 60.97% |
| Trailing Up frequency, 15 calls each month | 436 / 720 | 60.56% |

The adaptive selector made just one Down call in this period and missed it.
The evidence for predicting falls remains limited. The project keeps the
adaptive model as the default to support both directions. It missed the
predefined research criteria for replacing the baseline on performance.

The [final results](research/final_locked_evaluation/metrics/locked_result.json)
were recorded on September 23, 2026. Any model designed after that date needs
fresh observations for an independent test. The workbook contains revised
values without release histories, so the study can only approximate what
would have been known at the time.

## How a forecast works

1. **Set the cutoff.** At month `t`, the model sees observations through
   `t-1`. The latest training example starts at `t-2` because its outcome
   needs the next observation.
2. **Rank indicators.** A logistic model combines recent changes and
   cross-series features. The selector adjusts scores using correlations,
   historical Up frequency and relative strength within groups.
3. **Choose coverage and direction.** An estimate of the share of indicators
   likely to rise sets the monthly count. A separate downside model can
   change a selected direction. An unchanged value counts as Down.

For example, the [sample report](reports/regime_adaptive_next_three_forecast.json)
uses a workbook ending in May 2026. Its features stop in April. The model
ranks X41 first for June with an Up prediction. The score is for ranking
and has no established interpretation as the chance of a correct call.

## What happened with Amazon Chronos-2?

I tested a zero-shot Chronos-2 forecast and a blend with the adaptive model.
The tuning procedure gave Chronos 25% of the blend. To compare them fairly,
both selectors had to make the same number of calls in each month.

On validation, the blend got 379 of 675 calls right, compared with 395 for
the adaptive model. It also lost 12 hits on confirmation. Better probability
calibration across the full panel did not improve the selected calls, so
Chronos stayed experimental.

[Experiment design](docs/experiments/chronos2_zero_shot.md) ·
[Matched results](research/chronos_zero_shot/metrics/matched_coverage.csv) ·
[Evaluation code](src/forecast_select/chronos_evaluation.py)

## Run locally

Use Python 3.11 or newer in a virtual environment. Run these commands from
the repository root. The default workflow uses the included workbook and
saved models. It requires no API keys or Chronos download.

```shell
python -m pip install -e ".[dev]"
python -m forecast_select check-project
python -m forecast_select show-results
python -m forecast_select forecast-next-three
```

`show-results` reports the 147 development months. The separate final
evaluation appears above. `forecast-next-three` regenerates the June, July
and August 2026 example in `reports/regime_adaptive_next_three_forecast.json`.
Only the first month uses the evaluated horizon. The other two are
experimental, with a separate fit for each horizon.

Keep the [workbook](docs/data.md) unchanged for reproduction. The pipeline
checks its SHA-256 against the saved artifacts. Appending rows requires a
new data version and matching artifacts. This repository has no live feed.

## Review the implementation

| Question | Start here |
| --- | --- |
| How do the commands fit together? | [CLI](src/forecast_select/cli.py) and [forecast generation](src/forecast_select/future_regime_forecast.py) |
| How is future information excluded? | [Training cutoffs](src/forecast_select/validation.py) and [leakage tests](tests/leakage) |
| Where do the reported numbers come from? | [Development results](reports/model_performance.json) and [methodology](docs/methodology.md) |
| Which alternatives were rejected? | [Research outcomes](docs/RESEARCH_OUTCOMES.md) and [experiment registry](docs/EXPERIMENT_REGISTRY.md) |

## Verification

```shell
python -m ruff check src tests research
python -m pytest
python -m pytest research/down_v3/audit/test_reconciliation.py
```

See the [reproduction checklist](docs/FINAL_DELIVERY.md) for the commands
that rebuild the model artifacts.
