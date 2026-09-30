# =============================================================================
# 파일명: reports.py
# 경로: src/data_analytics/reports.py
# 목적: 분석 결과 종합 보고서 및 요약 차트를 생성함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""Automated Business Analytics & Executive Report Generator."""

from __future__ import annotations

import logging
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd
from tabulate import tabulate

from data_analytics.config import NAS_STORAGE_DIR, REPORTS_DIR

logger = logging.getLogger("data_analytics.reports")


class ReportGenerator:
    """분석 산출물을 바탕으로 정형화된 Markdown 및 요약 리포트를 발행함."""

    def __init__(self, output_dir: Path | None = None):
        self.output_dir = output_dir or REPORTS_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_executive_report(
        self,
        mrr_df: pd.DataFrame,
        retention_matrix: pd.DataFrame,
        funnel_df: pd.DataFrame,
        figures: dict[str, Path],
        report_title: str = "2026년 스타트업 비즈니스 성장 및 핵심 지표 분석 보고서",
    ) -> tuple[Path, Path]:
        """Generate Markdown and HTML reports and optionally sync to Internal-NAS."""
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
        latest_mrr = mrr_df.iloc[-1]["mrr"]
        latest_arr = latest_mrr * 12
        latest_users = int(mrr_df.iloc[-1]["paying_users"])
        latest_arpu = mrr_df.iloc[-1]["arpu"]
        mom_growth = mrr_df.iloc[-1]["mrr_growth_pct"]

        # 1. Build Markdown Content
        md_lines = [
            f"# 📊 {report_title}",
            f"> **작성 일시**: {now_str} | **분석 엔진**: `data-analytics` (Pandas, Seaborn, Polars, DuckDB)",
            "",
            "---",
            "",
            "## 1. 핵심 경영 지표 요약 (Executive Summary)",
            "",
            "| 지표 (KPI) | 현재 수치 | 전월 대비 증감 (MoM) | 연간 환산 (ARR) |",
            "| :--- | :---: | :---: | :---: |",
            f"| **월간 반복 매출 (MRR)** | **{latest_mrr:,.0f} 원** | **{'+' if mom_growth >= 0 else ''}{mom_growth:.1f}%** | **{latest_arr:,.0f} 원** |",
            f"| **유료 구독 고객 수** | **{latest_users:,} 명** | - | - |",
            f"| **고객당 평균 매출 (ARPU)** | **{latest_arpu:,.0f} 원** | - | - |",
            "",
            "---",
            "",
            "## 2. 월별 매출 성장 및 고객 추이 (MRR & Customer Growth)",
            "",
        ]

        if "mrr_chart" in figures:
            fig_rel = figures["mrr_chart"].name
            md_lines.append(f"![MRR 성장 추이]({fig_rel})\n")

        # Table of recent 6 months MRR
        recent_mrr = mrr_df.tail(6).copy()
        recent_mrr["period_str"] = recent_mrr["period"].dt.strftime("%Y-%m")
        recent_mrr["mrr_fmt"] = recent_mrr["mrr"].apply(lambda v: f"{v:,.0f} 원")
        recent_mrr["users_fmt"] = recent_mrr["paying_users"].apply(lambda v: f"{v:,} 명")
        recent_mrr["arpu_fmt"] = recent_mrr["arpu"].apply(lambda v: f"{v:,.0f} 원")
        recent_mrr["growth_fmt"] = recent_mrr["mrr_growth_pct"].apply(lambda v: f"{v:+.1f}%" if pd.notnull(v) else "-")

        table_df = recent_mrr[["period_str", "mrr_fmt", "growth_fmt", "users_fmt", "arpu_fmt"]]
        table_df.columns = ["기준월", "MRR 매출", "전월대비 성장률", "유료 고객수", "ARPU"]
        md_lines.append(tabulate(table_df, headers="keys", tablefmt="github", showindex=False))
        md_lines.extend(
            [
                "",
                "---",
                "",
                "## 3. 사용자 잔존율 및 코호트 분석 (Cohort Retention Analysis)",
                "",
            ]
        )

        if "cohort_chart" in figures:
            fig_rel = figures["cohort_chart"].name
            md_lines.append(f"![코호트 잔존율]({fig_rel})\n")

        md_lines.extend(
            [
                "* **코호트 인사이트**: 초기 가입 후 1개월 차(Month 1) 잔존율 유지 여부가 LTV와 장기 성장의 핵심 지표입니다.",
                "",
                "---",
                "",
                "## 4. 전환 퍼널 및 사용자 이탈 분석 (Funnel Conversion)",
                "",
            ]
        )

        if "funnel_chart" in figures:
            fig_rel = figures["funnel_chart"].name
            md_lines.append(f"![전환 퍼널]({fig_rel})\n")

        funnel_table = funnel_df.copy()
        funnel_table["users_fmt"] = funnel_table["users"].apply(lambda v: f"{v:,} 명")
        funnel_table["overall_fmt"] = funnel_table["overall_conversion_pct"].apply(lambda v: f"{v:.1f}%")
        funnel_table["step_fmt"] = funnel_table["step_conversion_pct"].apply(lambda v: f"{v:.1f}%")
        f_display = funnel_table[["stage", "users_fmt", "step_fmt", "overall_fmt"]]
        f_display.columns = ["전환 단계", "도달 사용자", "단계별 전환율", "최종 전환율"]
        md_lines.append(tabulate(f_display, headers="keys", tablefmt="github", showindex=False))

        md_content = "\n".join(md_lines)

        # Write Markdown file
        md_file = self.output_dir / "business_analytics_report.md"
        md_file.write_text(md_content, encoding="utf-8")

        # 2. Build Modern HTML Version
        html_file = self.output_dir / "business_analytics_report.html"
        html_content = f"""<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="UTF-8">
  <title>{report_title}</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <style>
    @import url('https://cdn.jsdelivr.net/gh/orioncactus/pretendard/dist/web/static/pretendard.css');
    body {{ font-family: 'Pretendard', sans-serif; }}
  </style>
</head>
<body class="bg-slate-50 text-slate-800 p-8 max-w-5xl mx-auto space-y-8">
  <header class="border-b pb-4">
    <div class="flex justify-between items-center">
      <h1 class="text-2xl font-bold text-slate-900">{report_title}</h1>
      <span class="text-xs px-2.5 py-1 rounded bg-blue-100 text-blue-700 font-semibold">자동 생성 리포트</span>
    </div>
    <p class="text-sm text-slate-500 mt-1">작성 일시: {now_str} | 엔진: data-analytics (Pandas, Seaborn, Polars, DuckDB)</p>
  </header>

  <!-- KPI Cards -->
  <section class="grid grid-cols-1 md:grid-cols-3 gap-4">
    <div class="bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
      <div class="text-xs font-semibold text-slate-500 uppercase">월간 반복 매출 (MRR)</div>
      <div class="text-3xl font-extrabold text-blue-700 mt-1">{latest_mrr:,.0f} 원</div>
      <div class="text-xs text-emerald-600 font-semibold mt-2">전월 대비 {"+" if mom_growth >= 0 else ""}{mom_growth:.1f}% (ARR: {latest_arr:,.0f}원)</div>
    </div>
    <div class="bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
      <div class="text-xs font-semibold text-slate-500 uppercase">유료 구독 고객 수</div>
      <div class="text-3xl font-extrabold text-slate-900 mt-1">{latest_users:,} 명</div>
      <div class="text-xs text-slate-500 mt-2">활성 비즈니스 고객 기준</div>
    </div>
    <div class="bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
      <div class="text-xs font-semibold text-slate-500 uppercase">고객당 평균 매출 (ARPU)</div>
      <div class="text-3xl font-extrabold text-amber-600 mt-1">{latest_arpu:,.0f} 원</div>
      <div class="text-xs text-slate-500 mt-2">월별 고객당 결제 기여액</div>
    </div>
  </section>

  <!-- Charts & Visuals -->
  <section class="space-y-6">
    <div class="bg-white p-6 rounded-xl border border-slate-200 shadow-sm">
      <h2 class="text-lg font-bold text-slate-900 mb-4">1. 매출 성장 및 고객 추이</h2>
      <img src="{figures.get("mrr_chart", Path("")).name}" class="w-full rounded-lg border" alt="MRR Trend">
    </div>
    <div class="bg-white p-6 rounded-xl border border-slate-200 shadow-sm">
      <h2 class="text-lg font-bold text-slate-900 mb-4">2. 월별 코호트 잔존율 (Cohort Retention)</h2>
      <img src="{figures.get("cohort_chart", Path("")).name}" class="w-full rounded-lg border" alt="Cohort Heatmap">
    </div>
    <div class="bg-white p-6 rounded-xl border border-slate-200 shadow-sm">
      <h2 class="text-lg font-bold text-slate-900 mb-4">3. 사용자 전환 퍼널 (Funnel Drop-off)</h2>
      <img src="{figures.get("funnel_chart", Path("")).name}" class="w-full rounded-lg border" alt="Funnel">
    </div>
  </section>
</body>
</html>"""
        html_file.write_text(html_content, encoding="utf-8")

        # 3. Synchronize with Internal-NAS if available
        nas_dept = NAS_STORAGE_DIR / "departments" / "경영기획팀"
        if nas_dept.exists():
            try:
                shutil.copy(md_file, nas_dept / "2026_스타트업_경영지표_분석보고서.md")
                shutil.copy(html_file, nas_dept / "2026_스타트업_경영지표_분석보고서.html")
                for fig in figures.values():
                    shutil.copy(fig, nas_dept / fig.name)
                logger.info(f"Synchronized reports and figures to Internal-NAS: {nas_dept}")
            except Exception as e:
                logger.warning(f"Failed to sync to NAS: {e}")

        return md_file, html_file
