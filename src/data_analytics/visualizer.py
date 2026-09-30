# =============================================================================
# 파일명: visualizer.py
# 경로: src/data_analytics/visualizer.py
# 목적: 한글 폰트 지원 차트 시각화 및 스타일링 유틸리티를 제공함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""Visualizer Module with Seaborn, Matplotlib, and Korean Font Support."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import ticker

from data_analytics.config import FIGURES_DIR, setup_korean_font

logger = logging.getLogger("data_analytics.visualizer")


class Visualizer:
    """Seaborn 및 Matplotlib 기반으로 한글 폰트를 지원하는 고품질 비즈니스 분석 시각화 차트를 생성함."""

    def __init__(self, output_dir: Path | None = None):
        self.output_dir = output_dir or FIGURES_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)
        setup_korean_font()

    def save_current_figure(self, filename: str) -> Path:
        """Save active figure with high DPI and return resolved path."""
        target_path = self.output_dir / filename
        plt.savefig(target_path, bbox_inches="tight")
        plt.close()
        logger.info(f"Saved figure: {target_path}")
        return target_path

    def plot_mrr_trend(
        self,
        mrr_df: pd.DataFrame,
        filename: str = "mrr_growth_trend.png",
        title: str = "월간 반복 매출(MRR) 및 결제 사용자 추이",
    ) -> Path:
        """Plot dual-axis MRR bar chart with Paying Users line overlay."""
        fig, ax1 = plt.subplots(figsize=(12, 6))

        # Format dates for x-axis
        periods = mrr_df["period"].dt.strftime("%Y-%m")
        x = np.arange(len(periods))

        # Bar chart for MRR
        bars = ax1.bar(x, mrr_df["mrr"] / 10_000, width=0.55, color="#2b5c8f", alpha=0.85, label="MRR (만원)")
        ax1.set_ylabel("월간 반복 매출 (만원)", color="#2b5c8f", fontsize=11, fontweight="bold")
        ax1.set_xticks(x)
        ax1.set_xticklabels(periods, rotation=35, ha="right")
        ax1.yaxis.set_major_formatter(ticker.FuncFormatter(lambda val, _: f"{val:,.0f}"))
        ax1.grid(axis="y", linestyle="--", alpha=0.4)

        # Value labels on bars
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

        # Line chart for Paying Users on secondary axis
        ax2 = ax1.twinx()
        ax2.plot(x, mrr_df["paying_users"], color="#e67e22", marker="o", linewidth=2.5, label="유료 고객 수 (명)")
        ax2.set_ylabel("유료 고객 수 (명)", color="#e67e22", fontsize=11, fontweight="bold")
        ax2.yaxis.set_major_formatter(ticker.FuncFormatter(lambda val, _: f"{val:,.0f}"))
        ax2.grid(False)

        # Title and combined legend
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
        """Plot triangular cohort retention heatmap with custom color gradients."""
        fig, ax = plt.subplots(figsize=(11, 7))

        # Format cohort labels
        y_labels = [str(idx) for idx in retention_matrix.index]

        # Use Seaborn heatmap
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
        """Plot horizontal conversion funnel chart."""
        fig, ax = plt.subplots(figsize=(10, 6))

        stages = funnel_df["stage"].tolist()
        users = funnel_df["users"].tolist()
        overall_pct = funnel_df["overall_conversion_pct"].tolist()
        step_pct = funnel_df["step_conversion_pct"].tolist()

        y_pos = np.arange(len(stages))[::-1]
        colors = sns.color_palette("mako", len(stages))

        bars = ax.barh(y_pos, users, color=colors, height=0.55, edgecolor="none")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(stages, fontsize=11, fontweight="bold")
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda val, _: f"{val:,.0f}"))
        ax.set_xlabel("도달 사용자 수 (명)", fontsize=11)
        ax.grid(axis="x", linestyle="--", alpha=0.5)

        for i, (bar, user_cnt, opct, spct) in enumerate(zip(bars, users, overall_pct, step_pct)):
            width = bar.get_width()
            pct_label = f"{user_cnt:,}명 ({opct}%)" if i == 0 else f"{user_cnt:,}명 (단계: {spct}%, 전체: {opct}%)"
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

        ax.set_xlim(0, max(users) * 1.35)
        plt.title(title, fontsize=14, fontweight="bold", pad=15)

        return self.save_current_figure(filename)

    def plot_channel_distribution(
        self,
        df: pd.DataFrame,
        channel_col: str = "channel",
        filename: str = "acquisition_channel_dist.png",
        title: str = "고객 획득 채널별 유입 비중",
    ) -> Path:
        """Plot acquisition channel donut/bar breakdown."""
        fig, ax = plt.subplots(figsize=(8, 6))
        counts = df[channel_col].value_counts()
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
