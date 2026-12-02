# =============================================================================
# 파일명: test_cli.py
# 경로: tests/test_cli.py
# 목적: A/B 검정, 예측 및 모델 모니터링 CLI의 인수와 결과를 검증함
# 작성자: AI전략팀
# 작성일: 2026-11-28
# 수정일: 2026-11-28
# =============================================================================

"""합성 입력으로 분석 명령의 정상 결과와 오류를 검증함"""

import re
import sys
from pathlib import Path

import pandas as pd
import pytest

from data_analytics import cli


@pytest.mark.parametrize(
    ("alpha_arguments", "expected_interval"),
    [
        ((), "95% 신뢰구간 (CI): [+0.49%p, +2.31%p]"),
        (("--alpha", "0.10"), "90% 신뢰구간 (CI): [+0.64%p, +2.16%p]"),
        (("--alpha", "0.025"), "97.5% 신뢰구간 (CI): [+0.36%p, +2.44%p]"),
    ],
    ids=["default", "non-default", "fractional-level"],
)
def test_ab_test_cli_reports_confidence_level(
    alpha_arguments: tuple[str, ...],
    expected_interval: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    command = [
        "data-analytics",
        "ab-test",
        "--size-a=5000",
        "--conv-a=250",
        "--size-b=5000",
        "--conv-b=320",
        *alpha_arguments,
    ]
    monkeypatch.setattr(sys, "argv", command)

    cli.main()

    assert expected_interval in capsys.readouterr().out


@pytest.mark.parametrize("alpha", ["0", "1", "nan", "invalid"])
def test_ab_test_cli_rejects_invalid_alpha(
    alpha: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(sys, "argv", ["data-analytics", "ab-test", "--alpha", alpha])

    with pytest.raises(SystemExit) as error:
        cli.main()

    assert error.value.code == 2
    output = capsys.readouterr()
    assert output.out == ""
    assert "argument --alpha: must be strictly between 0 and 1" in output.err


@pytest.mark.parametrize(
    ("period_arguments", "expected_periods"),
    [((), 3), (("--periods", "2"), 2)],
    ids=["default", "explicit"],
)
def test_forecast_cli_reports_requested_periods(
    period_arguments: tuple[str, ...],
    expected_periods: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    transactions = pd.DataFrame(
        {
            "transaction_date": pd.date_range("2025-01-01", periods=12, freq="MS"),
            "amount": range(1_000_000, 2_200_000, 100_000),
            "user_id": "sample-1",
        }
    )
    transactions.to_csv(tmp_path / "transactions.csv", index=False)
    (tmp_path / "user_signups.csv").touch()
    (tmp_path / "funnel_events.csv").touch()
    monkeypatch.setattr(cli, "SAMPLES_DATA_DIR", tmp_path)
    monkeypatch.setattr(sys, "argv", ["data-analytics", "forecast", *period_arguments])

    cli.main()

    output = capsys.readouterr().out
    assert f"[향후 {expected_periods}개월 MRR 매출 예측치" in output
    forecast_months = re.findall(r"^\|\s*(\d{4}-\d{2})\s*\|", output, re.MULTILINE)
    assert len(forecast_months) == expected_periods


@pytest.mark.parametrize(
    "period_arguments",
    [("--periods", "0"), ("-p", "-1"), ("--periods", "2.5")],
    ids=["zero", "negative-alias", "fractional"],
)
def test_forecast_cli_rejects_invalid_periods(
    period_arguments: tuple[str, ...],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli, "ensure_samples", lambda: pytest.fail("입력 검증 전에 샘플 데이터를 읽었음"))
    monkeypatch.setattr(sys, "argv", ["data-analytics", "forecast", *period_arguments])

    with pytest.raises(SystemExit) as error:
        cli.main()

    assert error.value.code == 2
    output = capsys.readouterr()
    assert output.out == ""
    assert "--periods" in output.err
    assert "must be a positive integer" in output.err


@pytest.fixture
def model_monitor_csvs(tmp_path: Path) -> tuple[Path, Path]:
    reference = tmp_path / "reference.csv"
    current = tmp_path / "current.csv"
    reference.write_text("label,score,extra\n0,0,a\n1,0.8,b\n0,0.2,c\n1,1,d\n", encoding="utf-8")
    current.write_text("label,score,extra\n0,1,a\n1,0.2,b\n0,0.8,c\n1,0,d\n", encoding="utf-8")
    return reference, current


def test_model_monitor_compares_csv_windows(
    model_monitor_csvs: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    reference, current = model_monitor_csvs
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "data-analytics",
            "model-monitor",
            str(reference),
            str(current),
            "--actual-col",
            "label",
            "--probability-col",
            "score",
            "--min-current-samples",
            "4",
        ],
    )

    cli.main()

    output = capsys.readouterr()
    rows = [
        tuple(cell.strip() for cell in line.split("|")[1:-1])
        for line in output.out.splitlines()
        if line.startswith("|")
    ]
    assert ("표본 수", "4", "4") in rows
    assert ("ROC AUC", "1.0000", "0.0000") in rows
    assert ("Brier score", "0.0200", "0.8200") in rows
    assert ("ECE (기대 보정 오차)", "0.1000", "0.9000") in rows
    assert ("MCE (최대 보정 오차)", "0.2000", "1.0000") in rows
    assert "상태 WARNING" in output.out
    assert "ROC AUC가 기준 기간보다 1.0000 하락했습니다." in output.out
    assert output.err == ""


def test_model_monitor_reports_insufficient_data_and_unavailable_metrics(
    model_monitor_csvs: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    reference, current = model_monitor_csvs
    reference.write_text("actual,probability\n0,0.1\n0,0.2\n", encoding="utf-8")
    current.write_text("actual,probability\n0,0.2\n0,0.3\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["data-analytics", "model-monitor", str(reference), str(current)])

    cli.main()

    output = capsys.readouterr().out
    assert re.search(r"\|\s*ROC AUC\s*\|\s*N/A\s*\|\s*N/A\s*\|", output)
    assert "상태 INSUFFICIENT_DATA" in output
    assert "현재 기간 표본 수 2개가 최소 기준 100개보다 적습니다." in output


@pytest.mark.parametrize(
    ("contents", "expected_error"),
    [
        ("label,other\n0,0.2\n", "label, score 열을 읽지 못했습니다"),
        ("label,score\n0,raw-value\n", "숫자 값을 확인하세요"),
        ("label,score\n0,1.1\n", "probability values must be between 0 and 1"),
    ],
    ids=["missing-column", "non-numeric", "out-of-range"],
)
def test_model_monitor_rejects_invalid_csv(
    model_monitor_csvs: tuple[Path, Path],
    contents: str,
    expected_error: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    reference, current = model_monitor_csvs
    current.write_text(contents, encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "data-analytics",
            "model-monitor",
            str(reference),
            str(current),
            "--actual-col=label",
            "--probability-col=score",
        ],
    )

    with pytest.raises(SystemExit) as error:
        cli.main()

    assert error.value.code == 1
    output = capsys.readouterr()
    assert output.out == ""
    assert expected_error in output.err
    assert "raw-value" not in output.err
