from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class ValidationLayout:
    n_rows: int
    feature_warmup_end: int
    initial_estimation_end: int
    development_origins: tuple[int, ...]
    audit_origins: tuple[int, ...]
    production_origin: int


def make_layout(n_rows: int, audit_size: int = 48) -> ValidationLayout:
    if n_rows < audit_size + 20:
        raise ValueError("Not enough rows for a locked audit")
    # Positions are 1-based: the last raw row is production origin n_rows,
    # so the last evaluable origin is n_rows - 1.
    audit_start = n_rows - audit_size
    audit_end = n_rows - 1
    initial_end = min(119, audit_start - 1)
    dev_start = 120
    if dev_start >= audit_start:
        raise ValueError("Not enough rows for the development origins")
    return ValidationLayout(
        n_rows=n_rows,
        feature_warmup_end=12,
        initial_estimation_end=initial_end,
        development_origins=tuple(range(dev_start, audit_start)),
        audit_origins=tuple(range(audit_start, audit_end + 1)),
        production_origin=n_rows,
    )


def origin_rows(frame: pd.DataFrame, origins: tuple[int, ...]) -> pd.DataFrame:
    return frame[frame["origin_position"].isin(origins)].copy()


def latest_available_target_origin(forecast_origin: int, availability_lag: int = 1) -> int:
    """Return the newest origin whose t-to-t+1 label is known at forecast time."""
    if forecast_origin < 1:
        raise ValueError("forecast_origin must be positive")
    if availability_lag < 0:
        raise ValueError("availability_lag must be non-negative")
    return forecast_origin - availability_lag - 1


def causal_training_rows(frame: pd.DataFrame, forecast_origin: int, availability_lag: int = 1) -> pd.DataFrame:
    """Select rows whose targets were available at the forecast origin."""
    latest = latest_available_target_origin(forecast_origin, availability_lag)
    return frame[frame["origin_position"].le(latest)].copy()


def assert_no_same_month_training(train: pd.DataFrame, origin: int) -> None:
    if not train.empty and int(train["origin_position"].max()) >= origin:
        raise AssertionError("Training rows include the forecast origin or future")


def assert_target_history_available(train: pd.DataFrame, forecast_origin: int, availability_lag: int = 1) -> None:
    latest = latest_available_target_origin(forecast_origin, availability_lag)
    if not train.empty and int(train["origin_position"].max()) > latest:
        raise AssertionError("Training targets are not available at the forecast origin")


def assert_target_alignment(targets: pd.DataFrame, frame: pd.DataFrame) -> None:
    check = targets.dropna(subset=["y_true"]).sample(min(200, len(targets.dropna(subset=["y_true"]))), random_state=7)
    for row in check.itertuples(index=False):
        current = frame.loc[frame["position"].eq(row.origin_position), row.indicator_id].iloc[0]
        future = frame.loc[frame["position"].eq(row.origin_position + 1), row.indicator_id].iloc[0]
        expected = int(future > current)
        if int(row.y_true) != expected:
            raise AssertionError("Target alignment mismatch")


def validate_selected_calls(selected: pd.DataFrame, origins: set[int]) -> None:
    """Require a complete evaluation window before counting correct calls."""
    if set(selected["origin_position"]) != origins:
        raise ValueError("Selected calls must cover every month in the window")
    if not selected["y_true"].isin([0, 1]).all():
        raise ValueError("Selected calls require binary outcomes")
    if not selected["predicted_direction"].isin(["Up", "Down"]).all():
        raise ValueError("Selected calls require an Up or Down direction")
    counts = selected.groupby("origin_position")["origin_position"].transform("size")
    if not counts.between(15, 20).all():
        raise ValueError("Monthly coverage must stay within 15–20")

    # Older reliability summaries contain only the direction and outcome.
    if "indicator_id" in selected and (
        selected["indicator_id"].isna().any()
        or selected.duplicated(["origin_position", "indicator_id"]).any()
    ):
        raise ValueError("Selected indicators must be unique within each month")
    if "regime_cap" in selected and not counts.eq(selected["regime_cap"]).fillna(False).all():
        raise ValueError("Selected count does not match the monthly cap")
