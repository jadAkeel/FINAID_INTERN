import json

import pandas as pd
import pytest

from forecast_select.io import atomic_write_json, atomic_write_metrics, load_workbook


def test_load_workbook_can_stop_before_locked_rows(tmp_path):
    path = tmp_path / "monthly.xlsx"
    frame = pd.DataFrame({
        "Dates": pd.date_range("2020-01-31", periods=8, freq="ME"),
        "X1": range(8),
        "X2": range(10, 18),
    })
    frame.to_excel(path, sheet_name="Sheet1", index=False)
    loaded = load_workbook(path, maximum_position=5)
    assert loaded["position"].tolist() == [1, 2, 3, 4, 5]
    assert loaded["Dates"].max() == frame.loc[4, "Dates"]


def test_load_workbook_rejects_nonpositive_maximum_position(tmp_path):
    with pytest.raises(ValueError, match="must be positive"):
        load_workbook(tmp_path / "unused.xlsx", maximum_position=0)


@pytest.mark.parametrize("indicators", [{}, {"X1": [float("inf")]}])
def test_workbook_requires_indicators_with_finite_observations(tmp_path, indicators):
    path = tmp_path / "monthly.xlsx"
    pd.DataFrame({"Dates": ["2026-05-29"], **indicators}).to_excel(path, index=False)
    with pytest.raises(ValueError, match="Indicator columns|Infinite values"):
        load_workbook(path)


def test_undefined_metrics_are_null_and_invalid_writes_preserve_previous_file(tmp_path):
    output = tmp_path / "summary.json"
    atomic_write_metrics({"windows": [{"accuracy": 0.0, "precision": float("nan")}]}, output)
    expected = {"windows": [{"accuracy": 0.0, "precision": None}]}
    assert json.loads(output.read_text(encoding="utf-8")) == expected
    with pytest.raises(ValueError):
        atomic_write_json({"score": float("inf")}, output)
    assert json.loads(output.read_text(encoding="utf-8")) == expected
    assert list(tmp_path.iterdir()) == [output]
