"""Data Analytics Package (Pure Data Analysis & Machine Learning).

Core modules:
- DataLoader: Fast multi-format loading with Pandas, Polars, DuckDB, and NAS integration
- MetricsCalculator: Startup MRR, cohort retention, and conversion funnel analytics
- RFMAnalyzer: Customer RFM scoring, segmentation, and lifetime value insights
- ABTestingEngine: Hypothesis testing, conversion rate lift, and sample size power calculator
- ChurnPredictor: Machine learning customer churn risk scoring and behavioral driver ranking
- TimeSeriesForecaster: Statistical time-series decomposition and Holt-Winters forecasting
- DataProfiler: Statistical distribution health, skewness, and multivariate anomaly detection
- Visualizer: Seaborn and Matplotlib visualization with Korean font support
- ReportGenerator: Automated executive Markdown & HTML business reports
"""

from data_analytics.ab_test import ABTestingEngine, ABTestResult
from data_analytics.churn_model import ChurnPredictor, ChurnModelEvaluation
from data_analytics.config import (
    CURRENT_FONT,
    DATA_DIR,
    FIGURES_DIR,
    NAS_STORAGE_DIR,
    OUTPUTS_DIR,
    RAW_DATA_DIR,
    REPORTS_DIR,
    SAMPLES_DATA_DIR,
    setup_korean_font,
)
from data_analytics.forecasting import ForecastResult, TimeSeriesForecaster
from data_analytics.loader import DataLoader
from data_analytics.metrics import MetricsCalculator
from data_analytics.profiling import DataProfiler, ProfileReport
from data_analytics.reports import ReportGenerator
from data_analytics.rfm import RFMAnalyzer
from data_analytics.visualizer import Visualizer

__version__ = "0.2.0"
__all__ = [
    "DataLoader",
    "MetricsCalculator",
    "RFMAnalyzer",
    "ABTestingEngine",
    "ABTestResult",
    "ChurnPredictor",
    "ChurnModelEvaluation",
    "TimeSeriesForecaster",
    "ForecastResult",
    "DataProfiler",
    "ProfileReport",
    "Visualizer",
    "ReportGenerator",
    "setup_korean_font",
    "CURRENT_FONT",
    "DATA_DIR",
    "RAW_DATA_DIR",
    "SAMPLES_DATA_DIR",
    "OUTPUTS_DIR",
    "FIGURES_DIR",
    "REPORTS_DIR",
    "NAS_STORAGE_DIR",
]
