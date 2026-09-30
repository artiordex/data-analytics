# =============================================================================
# 파일명: loader.py
# 경로: src/data_analytics/loader.py
# 목적: Pandas, Polars, DuckDB 연계 다중 소스 데이터 로더를 제공함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""Multi-Source Data Loader with Pandas, Polars, DuckDB, and Company NAS Integration."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Literal

import duckdb
import pandas as pd
import polars as pl

from data_analytics.config import NAS_STORAGE_DIR, SAMPLES_DATA_DIR

logger = logging.getLogger("data_analytics.loader")


class DataLoader:
    """Pandas, Polars, DuckDB를 활용하여 합성 비즈니스 데이터 및 다중 소스 파일을 로드함."""

    @staticmethod
    def read_csv(
        file_path: str | Path,
        engine: Literal["pandas", "polars"] = "pandas",
        **kwargs: Any,
    ) -> pd.DataFrame | pl.DataFrame:
        """Load a CSV file using either Pandas or Polars."""
        p = Path(file_path)
        if not p.exists():
            raise FileNotFoundError(f"File not found: {p}")

        if engine == "polars":
            return pl.read_csv(p, **kwargs)
        return pd.read_csv(p, **kwargs)

    @staticmethod
    def read_parquet(
        file_path: str | Path,
        engine: Literal["pandas", "polars"] = "pandas",
        **kwargs: Any,
    ) -> pd.DataFrame | pl.DataFrame:
        """Load a Parquet file using either Pandas or Polars."""
        p = Path(file_path)
        if not p.exists():
            raise FileNotFoundError(f"File not found: {p}")

        if engine == "polars":
            return pl.read_parquet(p, **kwargs)
        return pd.read_parquet(p, **kwargs)

    @staticmethod
    def read_excel(
        file_path: str | Path,
        sheet_name: str | int = 0,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Load an Excel workbook sheet into a Pandas DataFrame."""
        p = Path(file_path)
        if not p.exists():
            raise FileNotFoundError(f"File not found: {p}")
        return pd.read_excel(p, sheet_name=sheet_name, **kwargs)

    @staticmethod
    def query_duckdb(
        query: str,
        tables: dict[str, pd.DataFrame | pl.DataFrame] | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Execute a DuckDB SQL query directly over in-memory DataFrames or files."""
        if tables:
            con = duckdb.connect()
            try:
                for name, df in tables.items():
                    con.register(name, df if isinstance(df, pd.DataFrame) else df.to_pandas())
                return con.execute(query).df()
            finally:
                con.close()
        return duckdb.sql(query).df()

    @classmethod
    def load_sample_users(cls, engine: Literal["pandas", "polars"] = "pandas") -> pd.DataFrame | pl.DataFrame:
        """Convenience loader for the sample user signups dataset."""
        parquet_path = SAMPLES_DATA_DIR / "user_signups.parquet"
        csv_path = SAMPLES_DATA_DIR / "user_signups.csv"
        target = parquet_path if parquet_path.exists() else csv_path
        if not target.exists():
            from data_analytics.generator import generate_datasets

            generate_datasets()
        return (
            cls.read_parquet(parquet_path, engine=engine)
            if parquet_path.exists()
            else cls.read_csv(csv_path, engine=engine)
        )

    @classmethod
    def load_sample_transactions(cls, engine: Literal["pandas", "polars"] = "pandas") -> pd.DataFrame | pl.DataFrame:
        """Convenience loader for the sample transactions dataset."""
        parquet_path = SAMPLES_DATA_DIR / "transactions.parquet"
        csv_path = SAMPLES_DATA_DIR / "transactions.csv"
        target = parquet_path if parquet_path.exists() else csv_path
        if not target.exists():
            from data_analytics.generator import generate_datasets

            generate_datasets()
        return (
            cls.read_parquet(parquet_path, engine=engine)
            if parquet_path.exists()
            else cls.read_csv(csv_path, engine=engine)
        )

    @classmethod
    def load_sample_funnel(cls, engine: Literal["pandas", "polars"] = "pandas") -> pd.DataFrame | pl.DataFrame:
        """Convenience loader for the sample funnel events dataset."""
        csv_path = SAMPLES_DATA_DIR / "funnel_events.csv"
        if not csv_path.exists():
            from data_analytics.generator import generate_datasets

            generate_datasets()
        return cls.read_csv(csv_path, engine=engine)

    @classmethod
    def list_nas_files(cls, extension: str | None = None) -> list[Path]:
        """List files available in the company Internal-NAS storage."""
        if not NAS_STORAGE_DIR.exists():
            return []

        pattern = f"**/*{extension}" if extension else "**/*"
        files = [
            f
            for f in NAS_STORAGE_DIR.glob(pattern)
            if f.is_file() and not f.name.startswith(".") and ".meta" not in f.parts and ".backups" not in f.parts
        ]
        return sorted(files)

    @classmethod
    def load_from_nas(
        cls,
        relative_path: str,
        engine: Literal["pandas", "polars"] = "pandas",
    ) -> pd.DataFrame | pl.DataFrame:
        """Load a dataset stored in the company Internal-NAS."""
        full_path = (NAS_STORAGE_DIR / relative_path.lstrip("/")).resolve()
        if not full_path.is_relative_to(NAS_STORAGE_DIR):
            raise ValueError(f"Path traversal detected: {relative_path}")

        suffix = full_path.suffix.lower()
        if suffix in [".csv", ".tsv"]:
            return cls.read_csv(full_path, engine=engine)
        elif suffix in [".parquet", ".pq"]:
            return cls.read_parquet(full_path, engine=engine)
        elif suffix in [".xlsx", ".xls"]:
            return cls.read_excel(full_path)
        else:
            raise ValueError(f"Unsupported file format: {suffix}")

    @staticmethod
    def dataset_overview(df: pd.DataFrame) -> dict[str, Any]:
        """Return comprehensive metadata and health indicators for a DataFrame."""
        total_rows = len(df)
        total_cols = len(df.columns)
        memory_mb = df.memory_usage(deep=True).sum() / (1024 * 1024)

        col_stats = []
        for col in df.columns:
            n_null = df[col].isnull().sum()
            col_stats.append(
                {
                    "column": str(col),
                    "dtype": str(df[col].dtype),
                    "null_count": int(n_null),
                    "null_pct": round((n_null / total_rows) * 100.0, 2) if total_rows > 0 else 0.0,
                    "n_unique": int(df[col].nunique()),
                }
            )

        return {
            "total_rows": total_rows,
            "total_columns": total_cols,
            "memory_mb": round(memory_mb, 2),
            "columns": col_stats,
        }
