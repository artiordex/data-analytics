# =============================================================================
# 파일명: reports.py
# 경로: src/data_analytics/reports.py
# 목적: 분석 결과 종합 보고서 및 요약 차트를 생성함
# 작성자: AI전략팀
# 작성일: 2026-09-30
# 수정일: 2026-11-29
# =============================================================================

"""비즈니스 분석 및 경영진 보고서 자동 생성기"""

from __future__ import annotations

import logging
import os
import re
import shutil
import unicodedata
from collections.abc import Mapping
from datetime import datetime
from html import escape as html_escape
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
from tabulate import tabulate

from data_analytics.config import NAS_STORAGE_DIR, REPORTS_DIR
from data_analytics._numeric_validation import (
    is_finite_number,
    validate_finite_numeric_series,
    validate_nonnegative_integer_series,
    validate_real_numeric_series,
)

logger = logging.getLogger("data_analytics.reports")

_MARKDOWN_SPECIAL_CHARS = re.compile(r"([\\`*_{}\[\]()#+\-.!|])")
_REPORT_IMAGE_SUFFIXES = frozenset({".gif", ".jpeg", ".jpg", ".png", ".svg", ".webp"})
_LOCAL_REPORT_FILENAMES = ("business_analytics_report.md", "business_analytics_report.html")
_NAS_REPORT_FILENAMES = (
    "2026_스타트업_경영지표_분석보고서.md",
    "2026_스타트업_경영지표_분석보고서.html",
)


def _escape_markdown_text(value: str) -> str:
    """Markdown 인라인 문법과 HTML 마크업으로 해석되지 않도록 문자열을 이스케이프함"""
    return html_escape(_MARKDOWN_SPECIAL_CHARS.sub(r"\\\1", value))


def _format_markdown_stage(value: object) -> str:
    """퍼널 단계를 한 줄 셀 문자열로 만들고 Markdown 문자를 이스케이프함"""
    if value is None:
        return ""
    single_line_value = " ".join(str(value).splitlines())
    return _escape_markdown_text(single_line_value)


class ReportGenerator:
    """분석 산출물을 바탕으로 정형화된 Markdown 및 요약 리포트를 발행함"""

    def __init__(self, output_dir: Path | None = None):
        """보고서 출력 디렉터리를 설정하고 없으면 생성함

        `output_dir`는 `Path` 또는 `None`이어야 하며 `None`이면 기본 보고서 디렉터리를 사용함
        상대 `output_dir`는 절대 경로로 바꾸지 않고 반환 경로에도 같은 상대 표현을 유지함 생성과 보고서 생성 사이에 현재 작업 디렉터리가 바뀌면 실제 대상 디렉터리도 달라질 수 있음
        다른 자료형은 `TypeError`로 거부하며 디렉터리 생성의 경로·권한 오류는 생성자 호출자에게 전파함
        """
        if output_dir is not None and not isinstance(output_dir, Path):
            raise TypeError("output_dir must be a pathlib.Path or None.")
        self.output_dir = REPORTS_DIR if output_dir is None else output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_executive_report(
        self,
        mrr_df: pd.DataFrame,
        retention_matrix: pd.DataFrame,
        funnel_df: pd.DataFrame,
        figures: dict[str, Path],
        report_title: str = "2026년 스타트업 비즈니스 성장 및 핵심 지표 분석 보고서",
    ) -> tuple[Path, Path]:
        """월별 MRR 지표, 코호트와 퍼널 분석을 Markdown 및 HTML 보고서로 발행함

        `mrr_df`는 `period`, `mrr`, `paying_users`, `arpu`, `mrr_growth_pct` 열을 가진 월 단위 결과여야 함
        `period`는 결측이 없는 datetime 계열이어야 하고 나머지 열은 불리언·복소수를 제외한 수치형이어야 함
        `mrr`는 모든 행에서 유한해야 하고 `paying_users`는 결측 없는 유한한 0 이상의 정수여야 함
        `arpu`와 `mrr_growth_pct`는 비유한 값일 수 있으며 Markdown과 HTML에서 `N/A`로 표시함
        `funnel_df`는 `stage`, `users`, `overall_conversion_pct`, `step_conversion_pct` 열을 포함해야 함
        퍼널 사용자 수는 결측 없는 유한한 0 이상의 정수이며 전환율의 비유한 값은 `N/A`로 표시함
        필수 열이 빠지면 파일 생성 전에 누락된 열 이름을 포함한 `ValueError`를 발생시킴
        ARR 환산과 MoM 표시는 월별 입력을 전제로 함
        `mrr_df`에는 최소 한 행이 필요하며 비어 있으면 보고서 파일을 쓰기 전에 `ValueError`를 발생시킴
        `report_title`은 한 줄 문자열이어야 하며 줄바꿈이나 다른 자료형은 파일을 쓰기 전에 `ValueError`로 거부함 Markdown 문법 문자는 이스케이프하고 HTML 텍스트에는 HTML escape를 적용함
        ARR은 마지막 MRR에 12를 곱해 산출하고 결과가 비유한 경우 Markdown과 HTML 모두 `N/A`로 표시함
        코호트 행렬 자체는 직접 소비하지 않으며 코호트 시각화는 `figures`의 `cohort_chart` 경로로 포함함 보고서 안의 로컬 이미지 링크는 보고서 디렉터리 기준 상대 경로임
        퍼널 기준 사용자 수가 0이면 전체 전환율을 `N/A`로 표시하고 비유한 단계별 전환율도 `N/A`로 표시함
        `figures`는 Markdown·HTML에서 참조하는 `mrr_chart`, `cohort_chart`, `funnel_chart` 키와 대소문자·Unicode 정규화 차이를 포함해 충돌하지 않는 파일 이름의 기존 이미지 `Path` 값을 포함해야 함 모든 값의 확장자는 PNG, JPEG, GIF, SVG, WebP 중 하나여야 하며 로컬·NAS 보고서 파일과 경로 대상이 겹칠 수 없음
        Markdown과 HTML 내용을 모두 구성한 뒤 로컬 파일을 순서대로 기록함 로컬 기록 오류는 호출자에게 전파하며 앞서 기록한 파일을 롤백하지 않고 현재 파일이 일부 기록된 상태로 남을 수 있음 경로 검증 뒤 다른 프로세스가 출력 디렉터리를 바꾸는 경쟁 상황은 잠그지 않음
        검증 시 NAS 디렉터리가 있고 경로 해석에 성공하면 해석한 경로에 보고서 두 파일을 기록한 뒤 그림을 복사함 이 과정의 예외는 경고만 남기고 로컬 보고서 경로를 반환함 실패 시 현재 기록 중인 NAS 파일이 일부 남을 수 있고 앞서 기록하거나 복사한 NAS 파일은 롤백하지 않음
        """
        if not isinstance(report_title, str):
            raise ValueError("report_title must be a string.")
        if "\n" in report_title or "\r" in report_title:
            raise ValueError("report_title must be a single line.")

        markdown_report_title = _escape_markdown_text(report_title)
        html_report_title = html_escape(report_title)

        required_mrr_columns = ("period", "mrr", "paying_users", "arpu", "mrr_growth_pct")
        missing_mrr_columns = [column for column in required_mrr_columns if column not in mrr_df.columns]
        if missing_mrr_columns:
            missing_columns = ", ".join(missing_mrr_columns)
            raise ValueError(f"mrr_df must include required columns: {missing_columns}.")
        if mrr_df.empty:
            raise ValueError("mrr_df must contain at least one monthly MRR row.")
        if not pd.api.types.is_datetime64_any_dtype(mrr_df["period"].dtype):
            raise ValueError("mrr_df['period'] must contain datetime values.")
        if mrr_df["period"].isna().any():
            raise ValueError("mrr_df['period'] must not contain missing dates.")
        for column in ("mrr", "paying_users", "arpu", "mrr_growth_pct"):
            validate_real_numeric_series(mrr_df[column], parameter_name=f"mrr_df[{column!r}]")
        validate_finite_numeric_series(mrr_df["mrr"], parameter_name="mrr_df['mrr']")
        validate_nonnegative_integer_series(mrr_df["paying_users"], parameter_name="mrr_df['paying_users']")
        required_funnel_columns = ("stage", "users", "overall_conversion_pct", "step_conversion_pct")
        missing_funnel_columns = [column for column in required_funnel_columns if column not in funnel_df.columns]
        if missing_funnel_columns:
            missing_columns = ", ".join(missing_funnel_columns)
            raise ValueError(f"funnel_df must include required columns: {missing_columns}.")
        validate_nonnegative_integer_series(funnel_df["users"], parameter_name="funnel_df['users']")
        for column in ("overall_conversion_pct", "step_conversion_pct"):
            validate_real_numeric_series(funnel_df[column], parameter_name=f"funnel_df[{column!r}]")
        if not isinstance(figures, Mapping):
            raise ValueError("figures must be a mapping of figure names to Path values.")
        if any(not isinstance(name, str) for name in figures):
            raise ValueError("figures keys must be strings.")
        required_figure_names = ("mrr_chart", "cohort_chart", "funnel_chart")
        missing_figure_names = [name for name in required_figure_names if name not in figures]
        if missing_figure_names:
            missing_names = ", ".join(missing_figure_names)
            raise ValueError(f"figures must include required paths: {missing_names}.")
        for name, figure_path in figures.items():
            if not isinstance(figure_path, Path):
                raise ValueError(f"figures[{name!r}] must be a pathlib.Path.")
            if not figure_path.is_file():
                raise ValueError(f"figures[{name!r}] must point to an existing file.")
            if figure_path.suffix.lower() not in _REPORT_IMAGE_SUFFIXES:
                supported_suffixes = ", ".join(sorted(_REPORT_IMAGE_SUFFIXES))
                raise ValueError(f"figures[{name!r}] must use a supported image extension: {supported_suffixes}.")
        local_report_targets = tuple(self.output_dir / name for name in _LOCAL_REPORT_FILENAMES)
        md_file, html_file = local_report_targets
        nas_dept = NAS_STORAGE_DIR / "departments" / "경영기획팀"
        nas_sync_dir: Path | None = None
        if nas_dept.exists():
            try:
                nas_sync_dir = nas_dept.resolve(strict=True)
            except (OSError, RuntimeError) as exc:
                logger.warning(f"Failed to resolve NAS sync directory {nas_dept}: {exc}")
        nas_report_targets = tuple((nas_sync_dir or nas_dept) / name for name in _NAS_REPORT_FILENAMES)
        nas_md_file, nas_html_file = nas_report_targets
        report_targets = (*local_report_targets, *(nas_report_targets if nas_sync_dir is not None else ()))
        resolved_figure_paths: dict[str, Path] = {}
        for name, figure_path in figures.items():
            try:
                resolved_figure_path = figure_path.resolve(strict=True)
            except (OSError, RuntimeError) as exc:
                raise ValueError(f"figures[{name!r}] must resolve to an existing image file.") from exc
            resolved_figure_paths[name] = resolved_figure_path
            for report_target in report_targets:
                try:
                    resolved_report_target = report_target.resolve()
                except (OSError, RuntimeError) as exc:
                    raise ValueError("report output paths must resolve safely.") from exc
                if resolved_figure_path == resolved_report_target:
                    raise ValueError(f"figures[{name!r}] must not resolve to a report output path.")
                if report_target.is_file():
                    try:
                        aliases_report_target = os.path.samefile(figure_path, report_target)
                    except OSError as exc:
                        raise ValueError(f"figures[{name!r}] cannot be compared with report output paths.") from exc
                    if aliases_report_target:
                        raise ValueError(f"figures[{name!r}] must not alias a report output file.")
        figure_names = [unicodedata.normalize("NFC", figure_path.name).casefold() for figure_path in figures.values()]
        if len(figure_names) != len(set(figure_names)):
            raise ValueError("figures paths must have unique file names regardless of case or Unicode normalization.")
        nas_report_names = {unicodedata.normalize("NFC", name).casefold() for name in _NAS_REPORT_FILENAMES}
        if nas_report_names.intersection(figure_names):
            raise ValueError("figure file names must not collide with NAS report file names.")
        figure_hrefs = {
            name: quote(Path(os.path.relpath(resolved_figure_paths[name], self.output_dir.resolve())).as_posix(), safe="/-._~")
            for name in ("mrr_chart", "cohort_chart", "funnel_chart")
        }
        nas_figure_hrefs = {name: quote(figures[name].name, safe="-._~") for name in figure_hrefs}

        now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
        latest_mrr = mrr_df.iloc[-1]["mrr"]
        with np.errstate(over="ignore", invalid="ignore"):
            latest_arr = latest_mrr * 12
        latest_arr_fmt = f"{latest_arr:,.0f} 원" if is_finite_number(latest_arr) else "N/A"
        latest_users = int(mrr_df.iloc[-1]["paying_users"])
        latest_arpu = mrr_df.iloc[-1]["arpu"]
        latest_arpu_fmt = f"{latest_arpu:,.0f} 원" if is_finite_number(latest_arpu) else "N/A"
        mom_growth = mrr_df.iloc[-1]["mrr_growth_pct"]
        mom_growth_fmt = f"{mom_growth:+.1f}%" if is_finite_number(mom_growth) else "N/A"
        mrr_chart_href = figure_hrefs["mrr_chart"]
        cohort_chart_href = figure_hrefs["cohort_chart"]
        funnel_chart_href = figure_hrefs["funnel_chart"]

        # Markdown 본문 생성
        md_lines = [
            f"# {markdown_report_title}",
            f"> **작성 일시**: {now_str} | **분석 엔진**: `data-analytics` (Pandas, Seaborn, Polars, DuckDB)",
            "",
            "---",
            "",
            "## 1. 핵심 경영 지표 요약 (Executive Summary)",
            "",
            "| 지표 (KPI) | 현재 수치 | 전월 대비 증감 (MoM) | 연간 환산 (ARR) |",
            "| :--- | :---: | :---: | :---: |",
            f"| **월간 반복 매출 (MRR)** | **{latest_mrr:,.0f} 원** | **{mom_growth_fmt}** | **{latest_arr_fmt}** |",
            f"| **유료 구독 고객 수** | **{latest_users:,} 명** | - | - |",
            f"| **고객당 평균 매출 (ARPU)** | **{latest_arpu_fmt}** | - | - |",
            "",
            "---",
            "",
            "## 2. 월별 매출 성장 및 고객 추이 (MRR & Customer Growth)",
            "",
        ]

        md_lines.append(f"![MRR 성장 추이](<{mrr_chart_href}>)\n")

        # 최근 6개월 MRR 표
        recent_mrr = mrr_df.tail(6).copy()
        recent_mrr["period_str"] = recent_mrr["period"].dt.strftime("%Y-%m")
        recent_mrr["mrr_fmt"] = recent_mrr["mrr"].apply(lambda v: f"{v:,.0f} 원")
        recent_mrr["users_fmt"] = recent_mrr["paying_users"].apply(lambda v: f"{v:,} 명")
        recent_mrr["arpu_fmt"] = recent_mrr["arpu"].apply(
            lambda value: f"{value:,.0f} 원" if is_finite_number(value) else "N/A"
        )
        recent_mrr["growth_fmt"] = recent_mrr["mrr_growth_pct"].apply(
            lambda value: f"{value:+.1f}%" if is_finite_number(value) else "N/A"
        )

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

        md_lines.append(f"![코호트 잔존율](<{cohort_chart_href}>)\n")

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

        md_lines.append(f"![전환 퍼널](<{funnel_chart_href}>)\n")

        funnel_table = funnel_df.copy()
        has_baseline = not funnel_table.empty and funnel_table["users"].iloc[0] > 0
        funnel_table["stage"] = funnel_table["stage"].map(_format_markdown_stage)
        funnel_table["users_fmt"] = funnel_table["users"].apply(lambda v: f"{v:,} 명")
        funnel_table["overall_fmt"] = funnel_table["overall_conversion_pct"].apply(
            lambda value: f"{value:.1f}%" if has_baseline and is_finite_number(value) else "N/A"
        )
        funnel_table["step_fmt"] = funnel_table["step_conversion_pct"].apply(
            lambda value: f"{value:.1f}%" if is_finite_number(value) else "N/A"
        )
        f_display = funnel_table[["stage", "users_fmt", "step_fmt", "overall_fmt"]]
        f_display.columns = ["전환 단계", "도달 사용자", "단계별 전환율", "최종 전환율"]
        md_lines.append(tabulate(f_display, headers="keys", tablefmt="github", showindex=False))

        md_content = "\n".join(md_lines)

        # 최신 HTML 보고서 생성
        html_content = f"""<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="UTF-8">
  <title>{html_report_title}</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <style>
    @import url('https://cdn.jsdelivr.net/gh/orioncactus/pretendard/dist/web/static/pretendard.css');
    body {{ font-family: 'Pretendard', sans-serif; }}
  </style>
</head>
<body class="bg-slate-50 text-slate-800 p-8 max-w-5xl mx-auto space-y-8">
  <header class="border-b pb-4">
    <div class="flex justify-between items-center">
      <h1 class="text-2xl font-bold text-slate-900">{html_report_title}</h1>
      <span class="text-xs px-2.5 py-1 rounded bg-blue-100 text-blue-700 font-semibold">자동 생성 리포트</span>
    </div>
    <p class="text-sm text-slate-500 mt-1">작성 일시: {now_str} | 엔진: data-analytics (Pandas, Seaborn, Polars, DuckDB)</p>
  </header>

  <!-- KPI Cards -->
  <section class="grid grid-cols-1 md:grid-cols-3 gap-4">
    <div class="bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
      <div class="text-xs font-semibold text-slate-500 uppercase">월간 반복 매출 (MRR)</div>
      <div class="text-3xl font-extrabold text-blue-700 mt-1">{latest_mrr:,.0f} 원</div>
      <div class="text-xs text-emerald-600 font-semibold mt-2">전월 대비 {mom_growth_fmt} (ARR: {latest_arr_fmt})</div>
    </div>
    <div class="bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
      <div class="text-xs font-semibold text-slate-500 uppercase">유료 구독 고객 수</div>
      <div class="text-3xl font-extrabold text-slate-900 mt-1">{latest_users:,} 명</div>
      <div class="text-xs text-slate-500 mt-2">활성 비즈니스 고객 기준</div>
    </div>
    <div class="bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
      <div class="text-xs font-semibold text-slate-500 uppercase">고객당 평균 매출 (ARPU)</div>
      <div class="text-3xl font-extrabold text-amber-600 mt-1">{latest_arpu_fmt}</div>
      <div class="text-xs text-slate-500 mt-2">월별 고객당 결제 기여액</div>
    </div>
  </section>

  <!-- Charts & Visuals -->
  <section class="space-y-6">
    <div class="bg-white p-6 rounded-xl border border-slate-200 shadow-sm">
      <h2 class="text-lg font-bold text-slate-900 mb-4">1. 매출 성장 및 고객 추이</h2>
      <img src="{mrr_chart_href}" class="w-full rounded-lg border" alt="MRR Trend">
    </div>
    <div class="bg-white p-6 rounded-xl border border-slate-200 shadow-sm">
      <h2 class="text-lg font-bold text-slate-900 mb-4">2. 월별 코호트 잔존율 (Cohort Retention)</h2>
      <img src="{cohort_chart_href}" class="w-full rounded-lg border" alt="Cohort Heatmap">
    </div>
    <div class="bg-white p-6 rounded-xl border border-slate-200 shadow-sm">
      <h2 class="text-lg font-bold text-slate-900 mb-4">3. 사용자 전환 퍼널 (Funnel Drop-off)</h2>
      <img src="{funnel_chart_href}" class="w-full rounded-lg border" alt="Funnel">
    </div>
  </section>
</body>
</html>"""
        # 두 문서 본문을 모두 구성한 뒤 저장 단계에 진입함
        md_file.write_text(md_content, encoding="utf-8")
        html_file.write_text(html_content, encoding="utf-8")

        # 사용 가능하면 내부 NAS와 동기화
        if nas_sync_dir is not None:
            try:
                nas_md_content = md_content
                nas_html_content = html_content
                for name, local_href in figure_hrefs.items():
                    nas_href = nas_figure_hrefs[name]
                    nas_md_content = nas_md_content.replace(f"(<{local_href}>)", f"({nas_href})")
                    nas_html_content = nas_html_content.replace(f'src="{local_href}"', f'src="{nas_href}"')
                nas_md_file.write_text(nas_md_content, encoding="utf-8")
                nas_html_file.write_text(nas_html_content, encoding="utf-8")
                for fig in figures.values():
                    shutil.copy(fig, nas_sync_dir / fig.name)
                logger.info(f"Synchronized reports and figures to Internal-NAS: {nas_sync_dir}")
            except Exception as e:
                logger.warning(f"Failed to sync to NAS: {e}")

        return md_file, html_file
