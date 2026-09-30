# =============================================================================
# 파일명: exporter.py
# 경로: src/data_analytics/exporter.py
# 목적: 다중 포맷(CSV, Parquet, JSON 등) 데이터 내보내기 및 상호 운용성을 지원함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""다중 형식 데이터 내보내기 및 상호운용 엔진

데이터프레임을 Parquet, Arrow IPC(Feather), JSONL, Gzip CSV, DuckDB 데이터베이스 파일로 내보내 서비스 간 공유를 지원함
"""

from __future__ import annotations

import gzip
import logging
from pathlib import Path

import duckdb
import pandas as pd
import pyarrow as pa
from pyarrow import feather

from data_analytics.config import OUTPUTS_DIR

logger = logging.getLogger("data_analytics.exporter")


class DataExporter:
    """데이터프레임을 Parquet, Feather, CSV, JSONL, DuckDB 등 다중 포맷으로 직렬화하여 내보냄"""

    @classmethod
    def export_all_formats(
        cls,
        df: pd.DataFrame,
        base_name: str,
        output_dir: str | Path | None = None,
    ) -> dict[str, Path]:
        """데이터프레임을 Parquet, Arrow IPC, JSONL, Gzip CSV 형식으로 한 번에 내보냄"""
        out_dir = Path(output_dir) if output_dir else (OUTPUTS_DIR / "exports")
        out_dir.mkdir(parents=True, exist_ok=True)

        results: dict[str, Path] = {}

        # Parquet(Snappy 압축)
        pq_path = out_dir / f"{base_name}.parquet"
        df.to_parquet(pq_path, index=False, compression="snappy")
        results["parquet"] = pq_path

        # Arrow IPC/Feather 형식
        feather_path = out_dir / f"{base_name}.arrow"
        table = pa.Table.from_pandas(df)
        feather.write_feather(table, feather_path, compression="lz4")
        results["arrow_ipc"] = feather_path

        # JSON Lines 형식
        jsonl_path = out_dir / f"{base_name}.jsonl"
        df.to_json(jsonl_path, orient="records", lines=True, date_format="iso")
        results["jsonl"] = jsonl_path

        # Gzip 압축 CSV
        csv_gz_path = out_dir / f"{base_name}.csv.gz"
        with gzip.open(csv_gz_path, "wt", encoding="utf-8") as f:
            df.to_csv(f, index=False)
        results["csv_gz"] = csv_gz_path

        return results

    @classmethod
    def export_to_duckdb_file(
        cls,
        tables: dict[str, pd.DataFrame],
        db_path: str | Path | None = None,
    ) -> Path:
        """하나 이상의 데이터프레임을 독립형 DuckDB 데이터베이스 파일로 저장함"""
        target_path = Path(db_path) if db_path else (OUTPUTS_DIR / "exports" / "analytics_store.duckdb")
        target_path.parent.mkdir(parents=True, exist_ok=True)

        con = duckdb.connect(str(target_path))
        try:
            for table_name, df in tables.items():
                con.register("temp_df", df)
                con.execute(f"CREATE OR REPLACE TABLE {table_name} AS SELECT * FROM temp_df;")
                con.unregister("temp_df")
        finally:
            con.close()

        return target_path
