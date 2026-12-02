# =============================================================================
# 파일명: exporter.py
# 경로: src/data_analytics/exporter.py
# 목적: 다중 포맷(CSV, Parquet, JSON 등) 데이터 내보내기 및 상호 운용성을 지원함
# 작성자: AI전략팀
# 작성일: 2026-09-30
# 수정일: 2026-11-29
# =============================================================================

"""다중 형식 데이터 내보내기 및 상호운용 엔진

데이터프레임을 Parquet, Arrow IPC(Feather), JSONL, Gzip CSV, DuckDB 데이터베이스 파일로 내보내 서비스 간 공유를 지원함
"""

from __future__ import annotations

import errno
import gzip
import logging
import os
import shutil
import tempfile
from collections.abc import Iterable
from pathlib import Path

import duckdb
import pandas as pd
import pyarrow as pa
from pyarrow import feather

from data_analytics.config import OUTPUTS_DIR

logger = logging.getLogger("data_analytics.exporter")


def _remove_incomplete_outputs(paths: Iterable[tuple[Path, int, int]], error: BaseException) -> None:
    """실패한 내보내기가 만든 불완전 파일을 제거하고 정리 오류를 원인에 기록함"""
    for path, device, inode in paths:
        try:
            current_stat = path.lstat()
            if (current_stat.st_dev, current_stat.st_ino) == (device, inode):
                path.unlink()
        except FileNotFoundError:
            pass
        except OSError as cleanup_error:
            error.add_note(f"Could not remove incomplete export {path!s} ({cleanup_error})")


def _publish_without_overwrite(staged_outputs: dict[Path, Path]) -> None:
    """준비 파일을 파일별로 게시하고 대상 이름이 있으면 교체하지 않음"""
    published: list[tuple[Path, int, int]] = []
    hardlink_unavailable = {
        code
        for code in (
            errno.EACCES,
            errno.EPERM,
            getattr(errno, "ENOSYS", None),
            getattr(errno, "ENOTSUP", None),
            getattr(errno, "EOPNOTSUPP", None),
        )
        if code is not None
    }
    try:
        for staged_path, target_path in staged_outputs.items():
            staged_stat = staged_path.stat()
            try:
                os.link(staged_path, target_path)
            except OSError as link_error:
                if link_error.errno not in hardlink_unavailable:
                    raise
                flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
                with staged_path.open("rb") as staged_file:
                    descriptor = os.open(target_path, flags, 0o666)
                    target_stat = None
                    try:
                        target_stat = os.fstat(descriptor)
                        published.append((target_path, target_stat.st_dev, target_stat.st_ino))
                        target_file = os.fdopen(descriptor, "wb")
                    except BaseException as exc:
                        try:
                            os.close(descriptor)
                        except OSError as close_error:
                            exc.add_note(f"Could not close export file descriptor ({close_error})")
                        if target_stat is None:
                            exc.add_note(
                                f"Could not verify export output identity; the path was left untouched: {target_path}"
                            )
                        raise
                    with target_file:
                        shutil.copyfileobj(staged_file, target_file)
                continue
            published.append((target_path, staged_stat.st_dev, staged_stat.st_ino))
    except BaseException as exc:
        _remove_incomplete_outputs(published, exc)
        raise


def _quote_duckdb_identifier(identifier: str) -> str:
    """DuckDB SQL 식별자를 이름 그대로 인용함"""
    if not isinstance(identifier, str) or not identifier or "\x00" in identifier:
        raise ValueError("DuckDB table names must be non-empty strings without NUL characters.")
    escaped_identifier = identifier.replace('"', '""')
    return f'"{escaped_identifier}"'


class DataExporter:
    """데이터프레임을 Parquet, Feather, CSV, JSONL, DuckDB 등 다중 포맷으로 직렬화하여 내보냄"""

    @staticmethod
    def get_format_output_paths(
        base_name: str,
        output_dir: str | Path | None = None,
    ) -> dict[str, Path]:
        """다중 포맷 내보내기의 대상 경로를 만들며 디렉터리나 파일은 생성하지 않음

        `base_name`은 비어 있지 않고 `/`, `\\`, `:`, NUL 문자가 없는 파일명 접두어임 점 경로도 허용하지 않음
        `output_dir`가 None 또는 빈 문자열이면 기본 exports 디렉터리를 사용함
        상대 `output_dir`는 현재 작업 디렉터리 기준으로 유지하며 반환 경로를 resolve하지 않음
        반환 딕셔너리 키 순서는 `parquet`, `arrow_ipc`, `jsonl`, `csv_gz`임
        """
        if (
            not isinstance(base_name, str)
            or not base_name
            or base_name in {".", ".."}
            or any(separator in base_name for separator in ("/", "\\", ":", "\x00"))
        ):
            raise ValueError("base_name must be a non-empty file name without path separators.")
        out_dir = Path(output_dir) if output_dir else (OUTPUTS_DIR / "exports")
        return {
            "parquet": out_dir / f"{base_name}.parquet",
            "arrow_ipc": out_dir / f"{base_name}.arrow",
            "jsonl": out_dir / f"{base_name}.jsonl",
            "csv_gz": out_dir / f"{base_name}.csv.gz",
        }

    @staticmethod
    def export_to_csv(df: pd.DataFrame, file_path: str | Path) -> Path:
        """데이터프레임을 새 UTF-8 CSV 파일로 저장하고 경로를 반환함

        상대 `file_path`는 현재 작업 디렉터리 기준으로 해석함 상위 디렉터리는 이미 존재해야 하며 만들지 않음
        파일 또는 심볼릭 링크가 이미 있으면 덮어쓰지 않고 `FileExistsError`를 발생시킴
        성공하면 절대 경로로 바꾸지 않은 `Path(file_path)`를 반환함 결측값은 빈 필드로 저장함
        CSV 직렬화가 실패하면 이번 호출이 만든 파일만 식별 정보가 일치할 때 제거하며 정리 실패는 원래 예외에 노트로 남김
        파일 생성 직후 식별 정보 조회가 실패하면 경로를 안전하게 확인할 수 없어 삭제하지 않고 원래 예외에 경로를 노트로 남김
        """
        target_path = Path(file_path)
        csv_file = target_path.open("x", encoding="utf-8", newline="")
        try:
            created_stat = os.fstat(csv_file.fileno())
        except BaseException as exc:
            try:
                csv_file.close()
            except OSError as close_error:
                exc.add_note(f"Could not close export file ({close_error})")
            exc.add_note(f"Could not verify CSV output identity; the path was left untouched: {target_path}")
            raise
        try:
            with csv_file:
                df.to_csv(csv_file, index=False, na_rep="")
        except BaseException as exc:
            _remove_incomplete_outputs(((target_path, created_stat.st_dev, created_stat.st_ino),), exc)
            raise
        return target_path

    @classmethod
    def export_all_formats(
        cls,
        df: pd.DataFrame,
        base_name: str,
        output_dir: str | Path | None = None,
        *,
        overwrite: bool = True,
    ) -> dict[str, Path]:
        """데이터프레임을 Parquet, Arrow IPC, JSONL, Gzip CSV 형식으로 한 번에 내보냄

        `base_name`은 경로 구분자가 없는 파일명 접두어임
        `output_dir`가 None 또는 빈 문자열이면 기본 exports 디렉터리를 사용하고 필요한 상위 디렉터리를 생성함 상대 경로는 현재 작업 디렉터리 기준으로 사용하며 반환 경로를 resolve하지 않음
        Parquet은 Snappy 압축과 인덱스 제외를 사용함 Arrow IPC는 LZ4 압축과 PyArrow 기본 인덱스 보존 규칙을 사용함 RangeIndex는 pandas 메타데이터로 기록하고 다른 인덱스는 열로 기록함
        JSONL은 레코드 객체를 행마다 한 줄로 저장하고 날짜를 ISO 형식으로 직렬화하며 결측값은 JSON null로 표현함 datetime.date 값은 자정 시각을 붙여 기록함 timezone-aware datetime은 UTC `Z` 표기로 기록하고 원래 timezone 이름이나 offset을 보존하지 않음 timezone-naive datetime에는 timezone 표기를 추가하지 않음 날짜 단위 기본값은 밀리초이고 비ASCII 문자는 ASCII escape로 기록함 부동소수점 수는 Pandas 기본값인 소수점 이하 10자리 정밀도로 기록함
        Gzip CSV는 UTF-8 텍스트로 저장하고 결측값을 빈 필드로 표현함
        성공하면 `parquet`, `arrow_ipc`, `jsonl`, `csv_gz` 키 순서의 출력 경로 딕셔너리를 반환함 각 키의 접미사는 `.parquet`, `.arrow`, `.jsonl`, `.csv.gz`임
        `overwrite`의 기본값은 True이며 이 모드에서는 각 형식을 순서대로 대상 경로에 기록함 기존 파일을 덮어쓰며 실패 시 앞서 기록한 파일이나 현재 일부 기록된 파일이 남을 수 있음
        `overwrite`가 False면 대상 파일 중 하나라도 이미 있으면 `FileExistsError`를 발생시킴
        이 모드에서는 준비 파일을 만든 뒤 형식별로 게시하며 다른 no-overwrite 호출의 기존 파일을 교체하지 않음 하드링크를 지원하면 파일별로 원자적으로 게시하고 지원하지 않으면 배타 파일 생성 후 복사해 복사 중 부분 내용이 보일 수 있음
        여러 파일의 묶음 게시 전체는 원자적이지 않으며 직렬화 또는 게시가 실패하면 이번 호출이 게시한 파일의 정리를 시도함 정리 실패는 원래 예외 노트에 기록함
        복사 대상 파일의 식별 정보 조회가 실패하면 경로를 안전하게 확인할 수 없어 삭제하지 않고 예외 노트에 경로를 남김
        게시가 끝난 뒤 임시 디렉터리 정리가 실패하면 결과 경로를 반환하고 경고 로그에 정리 경로를 남김
        """
        if not isinstance(overwrite, bool):
            raise ValueError("overwrite must be a boolean.")
        out_dir = Path(output_dir) if output_dir else (OUTPUTS_DIR / "exports")
        output_paths = cls.get_format_output_paths(base_name, out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        if not overwrite:
            existing_path = next(
                (path for path in output_paths.values() if path.exists() or path.is_symlink()),
                None,
            )
            if existing_path is not None:
                raise FileExistsError(f"Export output already exists: {existing_path}")

        results: dict[str, Path] = {}
        staging = tempfile.TemporaryDirectory(prefix=f".{base_name}.", dir=out_dir) if not overwrite else None
        staging_dir = Path(staging.name) if staging is not None else None
        try:
            # Parquet(Snappy 압축)
            pq_path = output_paths["parquet"]
            pq_write_path = staging_dir / pq_path.name if staging_dir is not None else pq_path
            df.to_parquet(pq_write_path, index=False, compression="snappy")
            results["parquet"] = pq_path

            # Arrow IPC/Feather 형식
            feather_path = output_paths["arrow_ipc"]
            feather_write_path = staging_dir / feather_path.name if staging_dir is not None else feather_path
            table = pa.Table.from_pandas(df)
            feather.write_feather(table, feather_write_path, compression="lz4")
            results["arrow_ipc"] = feather_path

            # JSON Lines 형식
            jsonl_path = output_paths["jsonl"]
            jsonl_write_path = staging_dir / jsonl_path.name if staging_dir is not None else jsonl_path
            df.to_json(jsonl_write_path, orient="records", lines=True, date_format="iso")
            results["jsonl"] = jsonl_path

            # Gzip 압축 CSV
            csv_gz_path = output_paths["csv_gz"]
            csv_gz_write_path = staging_dir / csv_gz_path.name if staging_dir is not None else csv_gz_path
            with gzip.open(csv_gz_write_path, "wt", encoding="utf-8") as f:
                df.to_csv(f, index=False, na_rep="")
            results["csv_gz"] = csv_gz_path

            if staging_dir is not None:
                _publish_without_overwrite(
                    {
                        pq_write_path: pq_path,
                        feather_write_path: feather_path,
                        jsonl_write_path: jsonl_path,
                        csv_gz_write_path: csv_gz_path,
                    }
                )
        except BaseException as exc:
            if staging is not None:
                try:
                    staging.cleanup()
                except OSError as cleanup_error:
                    exc.add_note(f"Could not remove staged export files ({cleanup_error})")
            raise
        else:
            if staging is not None:
                try:
                    staging.cleanup()
                except OSError as cleanup_error:
                    logger.warning("Could not remove staged export files %s (%s)", staging.name, cleanup_error)

        return results

    @classmethod
    def export_to_duckdb_file(
        cls,
        tables: dict[str, pd.DataFrame],
        db_path: str | Path | None = None,
        *,
        overwrite: bool = True,
    ) -> Path:
        """하나 이상의 데이터프레임을 독립형 DuckDB 데이터베이스 파일로 저장함

        `tables`의 키는 DuckDB 테이블 이름으로 사용하며 공백과 예약어를 포함해 원래 이름을 보존함
        이름은 SQL 식별자로 인용하며 빈 문자열과 NUL 문자는 허용하지 않음
        `db_path`가 None 또는 빈 문자열이면 기본 exports 경로를 사용하고 상위 디렉터리를 생성함 상대 경로는 현재 작업 디렉터리 기준으로 사용하며 반환 경로를 resolve하지 않음
        `overwrite`의 기본값은 True이며 매핑에 포함된 테이블을 순서대로 교체하고 매핑에 없는 기존 테이블은 유지함 실패 시 일부 테이블 변경이 남을 수 있음
        `overwrite`가 False면 대상 파일이 있을 때 `FileExistsError`를 발생시킴
        이 모드에서는 다른 no-overwrite 호출의 기존 파일을 교체하지 않음 하드링크를 지원하면 완성 파일을 원자적으로 게시하고 지원하지 않으면 배타 파일 생성 후 복사해 복사 중 부분 내용이 보일 수 있음
        `overwrite`가 False이고 직렬화 또는 게시가 실패하면 이번 호출이 게시한 데이터베이스 파일의 정리를 시도함 정리 실패는 원래 예외 노트에 기록함
        복사 대상 파일의 식별 정보 조회가 실패하면 경로를 안전하게 확인할 수 없어 삭제하지 않고 예외 노트에 경로를 남김
        게시가 끝난 뒤 임시 디렉터리 정리가 실패하면 결과 경로를 반환하고 경고 로그에 정리 경로를 남김
        성공하면 절대 경로로 바꾸지 않은 `Path`를 반환함
        """
        if not isinstance(overwrite, bool):
            raise ValueError("overwrite must be a boolean.")
        quoted_tables = [(_quote_duckdb_identifier(name), df) for name, df in tables.items()]
        target_path = Path(db_path) if db_path else (OUTPUTS_DIR / "exports" / "analytics_store.duckdb")
        target_path.parent.mkdir(parents=True, exist_ok=True)
        if not overwrite and (target_path.exists() or target_path.is_symlink()):
            raise FileExistsError(f"Export output already exists: {target_path}")

        staging = tempfile.TemporaryDirectory(prefix=f".{target_path.name}.", dir=target_path.parent) if not overwrite else None
        write_path = Path(staging.name) / target_path.name if staging is not None else target_path
        try:
            con = duckdb.connect(str(write_path))
            try:
                for quoted_table_name, df in quoted_tables:
                    con.register("temp_df", df)
                    con.execute(f"CREATE OR REPLACE TABLE {quoted_table_name} AS SELECT * FROM temp_df;")
                    con.unregister("temp_df")
            finally:
                con.close()
            if staging is not None:
                _publish_without_overwrite({write_path: target_path})
        except BaseException as exc:
            if staging is not None:
                try:
                    staging.cleanup()
                except OSError as cleanup_error:
                    exc.add_note(f"Could not remove staged DuckDB export ({cleanup_error})")
            raise
        else:
            if staging is not None:
                try:
                    staging.cleanup()
                except OSError as cleanup_error:
                    logger.warning("Could not remove staged DuckDB export %s (%s)", staging.name, cleanup_error)

        return target_path
