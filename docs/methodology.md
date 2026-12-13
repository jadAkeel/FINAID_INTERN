# Forecast Select methodology

## Active model decision

The default selector supports both Up and Down calls. It made
[395 correct calls out of 675](../reports/model_performance.json) on validation
(58.52%) and missed the research criteria for promotion. The project retained
it for its ability to issue Down calls.

The [final evaluation](../research/final_locked_evaluation/PROTOCOL.md) used
origins 268 through 315 once, on September 23, 2026. The adaptive selector
scored 492/807 and the Uptrend baseline scored 445/720. The training and
selection routines still exclude this window. Future experiments need a fresh
holdout for an independent result.

## Target

For indicator `Xi` at origin `t`, the target is `Up` when
`value(t+1) > value(t)`. A smaller or equal value is recorded as `Down`.
Unavailable future values remain unscored.

## Causal information boundary

The project uses a one-month observation lag:

- features at `t` use observations through `t-1`;
- a target at origin `s` needs the value at `s+1`;
- training labels and rolling indicator history therefore stop at `t-2`.

## Uptrend baseline

### Logistic model

One regularized Logistic model is trained across all eligible indicators. Its
inputs include:

- indicator identity;
- lagged changes and directions;
- Momentum over 3, 6, 9, and 12 months;
- rolling level, volatility, dispersion, and robust distance features;
- cross-sectional rank and breadth;
- rolling PCA factors and loadings;
- peer-correlation consensus;
- rolling market-regime summaries.

The model is global: it learns from all indicators while retaining each
indicator's identity.

### Signed correlation propagation

A signed graph is estimated from historical indicator changes through origin
119 and then frozen. Positive and negative correlations propagate the Logistic
probabilities with a fixed blend weight of `0.35`.

## Monthly selection

The graph probability is blended equally with each indicator's trailing
48-label Up rate. Only labels available through `t-2` are used. The 15 highest
scores are selected each month.

### Baseline results

The model reproduced 926 correct calls out of 1,500 (`61.73%`) on Selection
origins 120 through 219. All selected calls are Up. The preserved locked
evaluation is not used to tune or promote the model.

## Experimental Downside Risk Gate

The risk gate defines a sudden drop as a negative monthly return that is both
below the indicator's causal trailing 5th percentile and more than two robust
MAD-scaled deviations below its trailing median. `X16` is excluded because its
history contains inconsistent scales.

A class-balanced Logistic model estimates this event from past-only
volatility, drawdown, momentum, breadth, dispersion, rolling correlation,
asset-group returns, and the newest shock outcome whose target is available.
The estimated risk can penalize the Uptrend Selector's ranking, but it never
flips a call to Down.

The penalty grid is evaluated on Discovery 120-219. The selected penalty is
then frozen for Confirmation 220-266. The initial experiment selected zero
penalty and is retained only as negative evidence; it is not part of the
active model.

## Experimental Directional Downside Selector

Unlike the risk gate, this model directly targets `Down = 1 - y_true`. It uses
global and per-indicator regularized Logistic models, a causal empirical prior
for rise-then-stall exhaustion, and rolling lead-lag correlations learned from
anonymous peers. No economic meaning or hard-coded indicator group is assumed.

At each origin, the newest observation is `t-1` and the newest training label
is `t-2`. Global, local, and pattern probabilities are blended with parameters
selected only on Tuning 120-179. A Down call must beat both a probability
threshold and the competing Up score before all indicators are ranked and the
strongest 15 are selected.

The initial experiment improved Validation by five hits but produced no net
improvement on Confirmation. Its Confirmation Down precision was `6/12 = 50%`,
so it is retained as unpromoted evidence rather than replacing the active
model.

## Experimental Contextual Defensive Selector

This experiment uses market breadth calculated from observations through
`t-1`, averaged over three months. Within Discovery, a small registered grid
tests whether neutral indicator roles should be forced Up and replace the
lowest-scored selected row during low-breadth regimes.

The selected rule used a breadth threshold of `0.45` and roles `X44` and
`X49`. Discovery improved by eight hits, but Confirmation produced no net
change. The experiment is not promoted. The role labels describe observed
behavior only because the source workbook does not provide indicator names.

## Regime Adaptive Selector

The [configured policy](../configs/regime_adaptive_selector.yaml) uses a
walk-forward forecast of market breadth. At or below 0.52 the model makes
15 calls. At or above 0.68 it makes 20. Between the two it interpolates
linearly and rounds to the nearest integer. The older binary threshold of
0.65 belongs to a separate experiment. The breadth forecast uses features
through `t-1` and training labels through `t-2`.

Expansion-only ranks 16-20 remain Up because their admission is conditioned on
a broad-Up forecast. The path excludes `X16`, replaces the frozen graph with a
causal rolling 48-month signed graph, and adds a 12-month asset-group
relative-strength overlay whose labels stop at `t-2`. The fallback allows a Down call within the selected pool.

A separate fixed-coverage accuracy path searches Development origins 120-219
over causal group weights while enforcing exactly 15 calls per month. Caps
below the project's configured monthly minimum are rejected. The selected
policy uses group weight `0.25`; its point estimates remain below 65%, so this
fixed-coverage Up-only branch is not used by the active bidirectional model.
Confirmation and locked origins are not used for parameter selection.

The 2026-08-07 non-locked follow-up uses a provenance-keyed cache that separates
causal replay inputs from outcomes and rejects locked origin ranges. Threshold
screens use Tuning only; Validation is a gate; Confirmation is descriptive and
cannot make a policy promotion-eligible. Three bounded cap policies, three
single-family Uptrend ablations, and two Down challengers were evaluated. None
improved the 60.00% Validation reference under the temporal and block-bootstrap
gates, so optional model and correctness-meta-model searches were not run.

## Score and correctness semantics

The output fields intentionally separate three concepts:

- `p_up`: estimated Up-direction score; not proven calibrated;
- `selection_score`: ranking utility used to choose calls; not necessarily a
  probability or comparable across regimes;
- `directional_score`: strength of the chosen direction, retained under the
  compatibility alias `directional_confidence`; not a correctness probability.

No individual `correctness_probability` is released. Selected rows carry the
status `unavailable_no_valid_oof_individual_calibrator`, and both
`correctness_probability` and `correctness_lcb` are null. The previous copied
values are retained only in `legacy_correctness_probability` for auditability.

For monitoring, `cohort_correctness_probability` is the Laplace-smoothed
marginal historical hit rate `(hits + 1) / (calls + 2)` over prior selected
calls. Labels stop at `origin - 2`, at least 12 prior selection months are
required, and `cohort_correctness_lcb` is a one-sided 95% Wilson lower bound.
These cohort fields are not individualized and cannot justify threshold-based
abstention.

The three-month forecast JSON includes separate historical reliability
evidence for the frozen one-month policy. It reports selected-call accuracy on
Validation origins 180–219 and the 5th and 95th percentiles of a deterministic
six-month moving-block bootstrap over months. These are descriptive cohort
statistics on a previously viewed window. They do not calibrate individual
calls, justify dropping below the required 15–20 calls, or validate the
experimental second and third horizons.

The reliability summary refuses to report a rate computed on a partial window:
every month in 180–219 must be present with 15–20 selected calls. When that
history is unavailable the forecast still ships, and the field carries
`available: false` with the reason instead of a number. An unavailable summary
is the absence of evidence, never a reliability claim.
