# =============================================================================
# 파일명: config.py
# 경로: src/data_analytics/config.py
# 목적: 데이터 분석 환경 설정 및 한글 폰트 적용을 관리함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""Configuration and Korean Font Setup for Data Analytics."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import seaborn as sns
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
load_dotenv(PROJECT_ROOT / ".env")

logger = logging.getLogger("data_analytics")
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s [%(levelname)s] %(message)s")

# Paths
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SAMPLES_DATA_DIR = DATA_DIR / "samples"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
REPORTS_DIR = OUTPUTS_DIR / "reports"

# Ecosystem paths
NAS_STORAGE_DIR = Path(os.getenv("NAS_STORAGE_PATH", str(PROJECT_ROOT.parent / "internal-nas" / "storage"))).resolve()

for directory in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, SAMPLES_DATA_DIR, OUTPUTS_DIR, FIGURES_DIR, REPORTS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


def setup_korean_font() -> str:
    """Configure Matplotlib and Seaborn with a clean Korean font and unicode minus."""
    # List of preferred Korean fonts
    candidates = [
        "Malgun Gothic",
        "맑은 고딕",
        "NanumGothic",
        "나눔고딕",
        "Noto Sans CJK KR",
        "AppleGothic",
        "Batang",
    ]

    # Check installed system fonts
    available_fonts = {f.name for f in fm.fontManager.ttflist}

    # Also check local font paths (WSL2 Malgun Gothic or ~/.local/share/fonts)
    local_font_paths = [
        Path.home() / ".local" / "share" / "fonts" / "malgun.ttf",
        Path("/mnt/c/Windows/Fonts/malgun.ttf"),
        Path("/usr/share/fonts/truetype/nanum/NanumGothic.ttf"),
    ]

    for p in local_font_paths:
        if p.exists():
            try:
                fm.fontManager.addfont(str(p))
                available_fonts.add(fm.FontProperties(fname=str(p)).get_name())
            except Exception:
                pass

    chosen_font: str | None = None
    for cand in candidates:
        if cand in available_fonts:
            chosen_font = cand
            break

    if not chosen_font:
        chosen_font = "DejaVu Sans"
        logger.warning("Korean font not found. Fallback to DejaVu Sans.")
    else:
        logger.debug(f"Configured Korean font: {chosen_font}")

    # Set Matplotlib and Seaborn styling
    plt.rcParams["font.family"] = chosen_font
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = int(os.getenv("DEFAULT_DPI", "300"))
    plt.rcParams["savefig.dpi"] = int(os.getenv("DEFAULT_DPI", "300"))
    plt.rcParams["savefig.bbox"] = "tight"

    # Modern startup-grade visual theme
    sns.set_theme(
        style="whitegrid",
        palette="crest",
        rc={
            "font.family": chosen_font,
            "axes.unicode_minus": False,
            "grid.alpha": 0.4,
            "grid.linestyle": "--",
        },
    )

    return chosen_font


# Execute font setup on import
CURRENT_FONT = setup_korean_font()
