import json
from pathlib import Path

from forecast_select import cli


def test_build_model_uses_promoted_active_model(monkeypatch, capsys):
    monkeypatch.setattr(
        cli,
        "build_active_model",
        lambda root: Path(root) / "artifacts/active/regime_adaptive_predictions.parquet",
    )

    assert cli.main(["build-model"]) == 0
    assert "regime_adaptive_predictions.parquet" in capsys.readouterr().out


def test_default_forecast_command_uses_regime_adaptive_writer(
    monkeypatch,
    capsys,
):
    monkeypatch.setattr(
        cli,
        "write_regime_adaptive_next_three_forecast",
        lambda root: Path(root) / "reports/regime_adaptive_next_three_forecast.json",
    )

    assert cli.main(["forecast-next-three"]) == 0
    assert "regime_adaptive_next_three_forecast.json" in capsys.readouterr().out


def test_check_project_reports_integrity_failure(tmp_path, monkeypatch, capsys):
    report = tmp_path / "project_status.json"
    report.write_text(json.dumps({
        "active_model_ready": True,
        "uptrend_baseline_ready": True,
        "registered_result_matches": True,
        "locked_evaluation_preserved": False,
    }), encoding="utf-8")
    monkeypatch.setattr(cli, "check_project", lambda root: report)

    assert cli.main(["check-project"]) == 1
    output = capsys.readouterr()
    assert str(report) in output.out
    assert "locked_evaluation_preserved" in output.err
