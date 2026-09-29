"""Multi-Format Data Exporter & Interoperability Engine.

Exports dataframes into Parquet, Arrow IPC (Feather), JSONL, Gzipped CSV,
and embedded DuckDB database files for cross-service sharing.
"""

from __future__ import annotations

import gzip
import logging
from pathlib import Path
from typing import Dict, List, Optional, Union

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.feather as feather

from data_analytics.config import OUTPUTS_DIR

logger = logging.getLogger("data_analytics.exporter")


class DataExporter:
    """Standardized multi-format dataset serialization engine."""

    @classmethod
    def export_all_formats(
        cls,
        df: pd.DataFrame,
        base_name: str,
        output_dir: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Path]:
        """Exports DataFrame into Parquet, Arrow IPC, JSONL, and Gzipped CSV simultaneously."""
        out_dir = Path(output_dir) if output_dir else (OUTPUTS_DIR / "exports")
        out_dir.mkdir(parents=True, exist_ok=True)

        results: Dict[str, Path] = {}

        # 1. Parquet (Snappy compression)
        pq_path = out_dir / f"{base_name}.parquet"
        df.to_parquet(pq_path, index=False, compression="snappy")
        results["parquet"] = pq_path

        # 2. Arrow IPC / Feather
        feather_path = out_dir / f"{base_name}.arrow"
        table = pa.Table.from_pandas(df)
        feather.write_feather(table, feather_path, compression="lz4")
        results["arrow_ipc"] = feather_path

        # 3. JSON Lines
        jsonl_path = out_dir / f"{base_name}.jsonl"
        df.to_json(jsonl_path, orient="records", lines=True, date_format="iso")
        results["jsonl"] = jsonl_path

        # 4. Gzipped CSV
        csv_gz_path = out_dir / f"{base_name}.csv.gz"
        with gzip.open(csv_gz_path, "wt", encoding="utf-8") as f:
            df.to_csv(f, index=False)
        results["csv_gz"] = csv_gz_path

        return results

    @classmethod
    def export_to_duckdb_file(
        cls,
        tables: Dict[str, pd.DataFrame],
        db_path: Optional[Union[str, Path]] = None,
    ) -> Path:
        """Saves one or more DataFrames into a standalone persistent DuckDB database file."""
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
