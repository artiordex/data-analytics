# =============================================================================
# 파일명: visualizer.py
# 경로: src/data_analytics/visualizer.py
# 목적: 한글 폰트 지원 차트 시각화 및 스타일링 유틸리티를 제공함
# 작성자: AI전략팀
# 작성일: 2026-09-30
# 수정일: 2026-11-29
# =============================================================================

"""Seaborn·Matplotlib 및 한글 글꼴을 지원하는 시각화 모듈"""

from __future__ import annotations

import logging
import os
import secrets
import stat
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import ticker

from data_analytics._numeric_validation import (
    is_finite_number,
    validate_finite_numeric_series,
    validate_nonnegative_integer_series,
    validate_real_numeric_series,
)
from data_analytics.config import FIGURES_DIR, setup_korean_font

logger = logging.getLogger("data_analytics.visualizer")


class Visualizer:
    """Seaborn 및 Matplotlib 기반으로 한글 폰트를 지원하는 고품질 비즈니스 분석 시각화 차트를 생성함"""

    def __init__(self, output_dir: Path | None = None):
        """그림 출력 디렉터리를 설정하고 없으면 생성함

        `output_dir`는 `Path` 또는 `None`이어야 하며 `None`이면 기본 그림 디렉터리를 사용함
        상대 경로는 절대 경로로 바꾸지 않고 저장 결과에도 같은 상대 표현을 유지함 현재 작업 디렉터리가 바뀌면 대상도 달라질 수 있음
        다른 자료형은 `TypeError`로 거부하며 디렉터리 생성의 경로·권한 오류는 생성자 호출자에게 전파함
        """
        if output_dir is not None and not isinstance(output_dir, Path):
            raise TypeError("output_dir must be a pathlib.Path or None.")
        self.output_dir = FIGURES_DIR if output_dir is None else output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        setup_korean_font()

    def save_current_figure(self, filename: str) -> Path:
        """활성 그림을 같은 디렉터리의 임시 파일에 저장한 뒤 교체하고 경로를 반환함

        그림 저장이 성공하기 전에는 기존 대상 파일을 바꾸지 않으며 동일 대상의 동시 저장은 마지막 성공 교체가 남음
        저장 성공 또는 실패 후 활성 figure를 닫고 실패한 임시 파일은 삭제를 시도함
        """
        target_path = self.output_dir / filename
        figure = plt.gcf()
        temporary_path: Path | None = None
        try:
            destination_path = target_path.resolve()
            try:
                previous_mode = stat.S_IMODE(destination_path.stat().st_mode)
            except FileNotFoundError:
                previous_mode = None

            for _ in range(10):
                candidate = destination_path.with_name(
                    f".{destination_path.stem}.{secrets.token_hex(8)}{destination_path.suffix}"
                )
                try:
                    descriptor = os.open(candidate, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666)
                except FileExistsError:
                    continue
                temporary_path = candidate
                os.close(descriptor)
                break
            if temporary_path is None:
                raise FileExistsError(f"Could not reserve a temporary figure path for {target_path}.")

            figure.savefig(temporary_path, bbox_inches="tight")
            if previous_mode is not None:
                os.chmod(temporary_path, previous_mode)
            os.replace(temporary_path, destination_path)
        except BaseException as exc:
            if temporary_path is not None:
                try:
                    temporary_path.unlink(missing_ok=True)
                except OSError as cleanup_error:
                    exc.add_note(f"Could not remove temporary figure {temporary_path}: {cleanup_error}")
            raise
        finally:
            plt.close(figure)

        logger.info(f"Saved figure: {target_path}")
        return target_path

    def plot_mrr_trend(
        self,
        mrr_df: pd.DataFrame,
        filename: str = "mrr_growth_trend.png",
        title: str = "월간 반복 매출(MRR) 및 결제 사용자 추이",
    ) -> Path:
        """월별 MRR과 유료 사용자 수 추이를 그림

        `period`, `mrr`, `paying_users` 열과 한 행 이상의 결과를 요구함
        열 이름은 중복될 수 없음
        `period`는 결측 없는 datetime 계열이어야 하며 MRR은 유한한 실수, 사용자 수는 유한한 비음수 정수여야 함
        잘못된 입력은 그림 생성 전에 `ValueError`로 거부하며 음수 MRR은 환불 등 입력 의미를 유지함
        """
        if not mrr_df.columns.is_unique:
            raise ValueError("mrr_df column names must be unique.")
        required_columns = ("period", "mrr", "paying_users")
        missing_columns = [column for column in required_columns if column not in mrr_df.columns]
        if missing_columns:
            missing_names = ", ".join(missing_columns)
            raise ValueError(f"mrr_df must include required columns: {missing_names}.")
        if mrr_df.empty:
            raise ValueError("mrr_df must contain at least one monthly result.")
        if not pd.api.types.is_datetime64_any_dtype(mrr_df["period"].dtype):
            raise ValueError("mrr_df['period'] must contain datetime values.")
        if mrr_df["period"].isna().any():
            raise ValueError("mrr_df['period'] must not contain missing dates.")
        validate_finite_numeric_series(mrr_df["mrr"], parameter_name="mrr_df['mrr']")
        validate_nonnegative_integer_series(mrr_df["paying_users"], parameter_name="mrr_df['paying_users']")

        fig, ax1 = plt.subplots(figsize=(12, 6))

        # x축 날짜 형식 지정
        periods = mrr_df["period"].dt.strftime("%Y-%m")
        x = np.arange(len(periods))

        # MRR 막대 차트
        bars = ax1.bar(x, mrr_df["mrr"] / 10_000, width=0.55, color="#2b5c8f", alpha=0.85, label="MRR (만원)")
        ax1.set_ylabel("월간 반복 매출 (만원)", color="#2b5c8f", fontsize=11, fontweight="bold")
        ax1.set_xticks(x)
        ax1.set_xticklabels(periods, rotation=35, ha="right")
        ax1.yaxis.set_major_formatter(ticker.FuncFormatter(lambda val, _: f"{val:,.0f}"))
        ax1.grid(axis="y", linestyle="--", alpha=0.4)

        # 막대에 값 표시
        for bar in bars:
            height = bar.get_height()
            ax1.annotate(
                f"{height:,.0f}만",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
                color="#1a365d",
            )

        # 보조축에 유료 사용자 수 선 그래프 표시
        ax2 = ax1.twinx()
        ax2.plot(x, mrr_df["paying_users"], color="#e67e22", marker="o", linewidth=2.5, label="유료 고객 수 (명)")
        ax2.set_ylabel("유료 고객 수 (명)", color="#e67e22", fontsize=11, fontweight="bold")
        ax2.yaxis.set_major_formatter(ticker.FuncFormatter(lambda val, _: f"{val:,.0f}"))
        ax2.grid(False)

        # 제목과 통합 범례
        plt.title(title, fontsize=14, fontweight="bold", pad=15)
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=True)

        return self.save_current_figure(filename)

    def plot_cohort_heatmap(
        self,
        retention_matrix: pd.DataFrame,
        filename: str = "cohort_retention_heatmap.png",
        title: str = "월별 코호트 잔존율 (Cohort Retention Rate, %)",
    ) -> Path:
        """0부터 100까지의 잔존율과 관측되지 않은 월 결측 셀을 그린 히트맵을 저장함

        행과 열이 각각 하나 이상 있어야 하며 모든 셀을 결측으로 둘 수 없음
        결측 셀은 아직 관측하지 않은 코호트 나이로 간주해 0으로 바꾸지 않음
        비수치, 무한대 또는 0부터 100 범위를 벗어난 셀은 그림 생성 전에 `ValueError`로 거부함
        """
        if retention_matrix.empty or retention_matrix.shape[1] == 0:
            raise ValueError("retention_matrix must include at least one cohort and one cohort age.")

        for column in retention_matrix.columns:
            validate_real_numeric_series(
                retention_matrix[column],
                parameter_name=f"retention_matrix[{column!r}]",
            )
        try:
            values = retention_matrix.to_numpy(dtype=float, na_value=np.nan)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("retention_matrix must contain real numeric values.") from exc

        missing_mask = np.isnan(values)
        finite_mask = np.isfinite(values)
        if ((~finite_mask) & (~missing_mask)).any():
            raise ValueError("retention_matrix must contain finite retention rates or missing values.")
        if not finite_mask.any():
            raise ValueError("retention_matrix must contain at least one finite retention rate.")
        if ((values[finite_mask] < 0) | (values[finite_mask] > 100)).any():
            raise ValueError("retention_matrix rates must be between 0 and 100.")

        fig, ax = plt.subplots(figsize=(11, 7))

        # 코호트 레이블 형식 지정
        y_labels = [str(idx) for idx in retention_matrix.index]

        # Seaborn 히트맵 사용
        sns.heatmap(
            retention_matrix,
            annot=True,
            fmt=".1f",
            cmap="YlGnBu",
            vmin=0,
            vmax=100,
            cbar_kws={"label": "잔존율 (%)"},
            linewidths=0.5,
            linecolor="white",
            ax=ax,
        )

        ax.set_yticklabels(y_labels, rotation=0)
        ax.set_title(title, fontsize=14, fontweight="bold", pad=15)
        ax.set_xlabel("경과 개월수 (Month)", fontsize=11, fontweight="bold")
        ax.set_ylabel("가입 코호트 (Cohort)", fontsize=11, fontweight="bold")

        return self.save_current_figure(filename)

    def plot_funnel(
        self,
        funnel_df: pd.DataFrame,
        filename: str = "funnel_conversion.png",
        title: str = "서비스 전환 퍼널 및 이탈 분석 (Funnel Conversion)",
    ) -> Path:
        """가로형 전환 퍼널 그래프를 그림

        `stage`, `users`, `overall_conversion_pct`, `step_conversion_pct` 열을 요구함
        사용자는 결측 없는 유한한 비음수 정수여야 하며 비유한 전환율은 `N/A`로 표시함
        필수 입력 오류는 그림 생성 전에 `ValueError`로 거부함
        """
        required_columns = ("stage", "users", "overall_conversion_pct", "step_conversion_pct")
        missing_columns = [column for column in required_columns if column not in funnel_df.columns]
        if missing_columns:
            missing_names = ", ".join(missing_columns)
            raise ValueError(f"funnel_df must include required columns: {missing_names}.")
        validate_nonnegative_integer_series(funnel_df["users"], parameter_name="funnel_df['users']")
        for column in ("overall_conversion_pct", "step_conversion_pct"):
            validate_real_numeric_series(funnel_df[column], parameter_name=f"funnel_df[{column!r}]")

        fig, ax = plt.subplots(figsize=(10, 6))

        stages = funnel_df["stage"].tolist()
        users = funnel_df["users"].tolist()
        overall_pct = funnel_df["overall_conversion_pct"].tolist()
        step_pct = funnel_df["step_conversion_pct"].tolist()
        has_baseline = bool(users) and users[0] > 0

        y_pos = np.arange(len(stages))[::-1]
        colors = sns.color_palette("mako", len(stages))

        bars = ax.barh(y_pos, users, color=colors, height=0.55, edgecolor="none")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(stages, fontsize=11, fontweight="bold")
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda val, _: f"{val:,.0f}"))
        ax.set_xlabel("도달 사용자 수 (명)", fontsize=11)
        ax.grid(axis="x", linestyle="--", alpha=0.5)

        def format_rate(value: object) -> str:
            return f"{value:.1f}%" if is_finite_number(value) else "N/A"

        def format_overall_rate(value: float) -> str:
            return format_rate(value) if has_baseline else "N/A"

        for i, (bar, user_cnt, opct, spct) in enumerate(zip(bars, users, overall_pct, step_pct)):
            width = bar.get_width()
            pct_label = (
                f"{user_cnt:,}명 ({format_overall_rate(opct)})"
                if i == 0
                else f"{user_cnt:,}명 (단계: {format_rate(spct)}, 전체: {format_overall_rate(opct)})"
            )
            ax.text(
                width + (max(users) * 0.015),
                bar.get_y() + bar.get_height() / 2,
                pct_label,
                va="center",
                ha="left",
                fontsize=10,
                fontweight="bold",
                color="#2c3e50",
            )

        ax.set_xlim(0, max(max(users, default=0) * 1.35, 1))
        plt.title(title, fontsize=14, fontweight="bold", pad=15)

        return self.save_current_figure(filename)

    def plot_channel_distribution(
        self,
        df: pd.DataFrame,
        channel_col: str = "channel",
        filename: str = "acquisition_channel_dist.png",
        title: str = "고객 획득 채널별 유입 비중",
    ) -> Path:
        """결측 채널 값을 제외한 고객 획득 채널 비중을 도넛 차트로 저장함

        열 이름은 고유해야 하며 `channel_col`이 있어야 함
        전체 행 또는 결측을 제외한 관측 채널이 없으면 그림 생성 전에 `ValueError`를 발생시킴
        일부 결측 채널은 집계에서 제외하며 나머지 관측 채널 비중은 결측이 아닌 행을 분모로 계산함
        """
        if not df.columns.is_unique:
            raise ValueError("df column names must be unique.")
        if channel_col not in df.columns:
            raise ValueError(f"df must include channel column {channel_col!r}.")
        if df.empty:
            raise ValueError("df must contain at least one user row.")

        counts = df[channel_col].value_counts()
        if counts.empty:
            raise ValueError(f"df[{channel_col!r}] must contain at least one non-missing channel.")

        fig, ax = plt.subplots(figsize=(8, 6))
        colors = sns.color_palette("Blues_r", len(counts))

        wedges, texts, autotexts = ax.pie(
            counts,
            labels=counts.index,
            autopct="%1.1f%%",
            startangle=140,
            colors=colors,
            pctdistance=0.75,
            wedgeprops=dict(width=0.45, edgecolor="white", linewidth=2),
        )
        for autotext in autotexts:
            autotext.set_color("black")
            autotext.set_fontweight("bold")

        plt.title(title, fontsize=13, fontweight="bold", pad=15)
        return self.save_current_figure(filename)
