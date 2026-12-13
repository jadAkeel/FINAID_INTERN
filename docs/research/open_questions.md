# Open questions about the Uptrend baseline

## Would a rolling correlation graph improve selection?

The [baseline configuration](../../configs/uptrend_model.yaml) uses a graph
estimated on the first 119 monthly rows with weight 0.35. The logistic model
refits every month, while the graph stays fixed. The original implementation
in `1da8a6f` does not explain why that choice was made.

The adaptive selector uses a rolling 48-month graph through `t-1` with
shrinkage for sparsely observed pairs. Several other components changed at
the same time. A useful comparison would hold those components fixed and
vary only the graph. This question concerns the score adjustment. Peer and
PCA features already use rolling windows.

## How much weight should historical Up frequency receive?

The baseline averages its graph-adjusted score with the fraction of Up
moves in up to 48 available labels, requiring at least 24. For example,
X40 rose in 34 of the 48 observations available at origin 120. This
estimates how often X40 rose. It says little on its own about how often
the model made a correct call on X40.

A controlled comparison could vary the prior weight across 0%, 10%, 20%,
30%, 50%, 70% and 100%, keeping the same candidate pool and monthly count.
A separate study could test shorter windows, recency weighting or shrinkage.
Each comparison should report paired differences by month and distinguish
the chance of a rise from the value of selecting an indicator.

Choose any weight on tuning data only. A time-varying rule may use earlier
out-of-sample predictions whose outcomes were available by the forecast
date. The historical windows have already been examined, so an independent
test would require new observations.

These questions were recorded on September 27 and 28, 2026. Neither proposal
changes the registered model.
