"""Data Analytics Package.

Core modules:
- DataLoader: Fast multi-format loading with Pandas, Polars, DuckDB, and NAS integration
- Visualizer: Publication-grade Seaborn and Matplotlib visualization with Korean font support
- MetricsCalculator: Startup MRR, cohort retention, and conversion funnel analytics
- ReportGenerator: Automated executive Markdown & HTML business reports
"""

from data_analytics.config import (
    DATA_DIR,
    FIGURES_DIR,
    NAS_STORAGE_DIR,
    OUTPUTS_DIR,
    RAW_DATA_DIR,
    REPORTS_DIR,
    SAMPLES_DATA_DIR,
    setup_korean_font,
)
from data_analytics.loader import DataLoader
from data_analytics.metrics import MetricsCalculator
from data_analytics.reports import ReportGenerator
from data_analytics.visualizer import Visualizer

__version__ = "0.1.0"
__all__ = [
    "DataLoader",
    "Visualizer",
    "MetricsCalculator",
    "ReportGenerator",
    "setup_korean_font",
    "DATA_DIR",
    "RAW_DATA_DIR",
    "SAMPLES_DATA_DIR",
    "OUTPUTS_DIR",
    "FIGURES_DIR",
    "REPORTS_DIR",
    "NAS_STORAGE_DIR",
]
