# 📊 data-analytics (스타트업 비즈니스 데이터 분석 플랫폼)

> **Pandas, NumPy, Seaborn, Polars, DuckDB** 기반의 스타트업 핵심 지표(MRR, 코호트 잔존율, 전환 퍼널) 분석 및 자동 경영 리포트 생성 플랫폼

---

## 🌟 주요 특징 (Core Features)

1. **모던 고성능 데이터 스택**:
   - **Pandas 2.x & NumPy**: 데이터 전처리, 시계열 집계, 통계 분석
   - **Polars 1.x**: 대용량 데이터 초고속 병렬 처리 (Arrow 기반)
   - **DuckDB**: 별도 서버 설치 없이 SQL로 CSV/Parquet를 즉시 인메모리 OLAP 쿼리
   - **Seaborn & Matplotlib**: 한글 폰트(`맑은 고딕 / Malgun Gothic`) 및 유니코드 마이너스 자동 설정으로 깨짐 없는 고해상도(300 DPI) 차트 생성

2. **스타트업 핵심 경영 지표 (KPI Engine)**:
   - **MRR & ARR**: 월간/연간 반복 매출, 유료 고객 수, ARPU(고객당 평균 결제액), MoM 성장률
   - **코호트 잔존율(Cohort Retention)**: 월별 유입 고객의 N개월 후 리텐션 삼각 히트맵
   - **전환 퍼널(Funnel Conversion)**: 방문 → 가입 → 온보딩 → 활성 → 유료 단계별 이탈률 분석
   - **이상치 감지(Anomaly Detection)**: IQR 및 Z-score 기반 비정상 결제/사용 감지

3. **사내 인프라(Internal-NAS & DB) 연계**:
   - 사내 NAS 스토리지(`internal-nas/storage`)의 CSV/엑셀 문서를 직접 읽고 분석
   - 분석 결과 리포트(Markdown 및 모던 HTML 대시보드)를 `경영기획팀` NAS 폴더에 자동 동기화

---

## 📁 프로젝트 구조

```
data-analytics/
├── pyproject.toml              # uv 의존성 및 패키지 정의
├── README.md                   # 프로젝트 문서
├── .env.example                # 환경 설정 템플릿
├── data/
│   ├── raw/                    # 원시 데이터셋
│   ├── processed/              # 전처리된 Parquet 데이터
│   └── samples/                # 샘플 비즈니스 데이터셋
├── notebooks/                  # 대화형 주피터 노트북
│   └── 01_startup_growth_eda.ipynb
├── src/data_analytics/
│   ├── __init__.py
│   ├── config.py               # 한글 폰트 및 경로 설정
│   ├── loader.py               # Pandas, Polars, DuckDB, NAS 데이터 로더
│   ├── metrics.py              # MRR, 코호트, 퍼널 산출 엔진
│   ├── visualizer.py           # Seaborn 고품질 시각화 차트 생성
│   ├── reports.py              # Executive 마크다운 & HTML 리포트 생성기
│   └── cli.py                  # CLI 엔트리포인트
├── outputs/
│   ├── figures/                # 생성된 차트 이미지 (PNG)
│   └── reports/                # 최종 분석 보고서 (MD, HTML)
├── scripts/
│   └── generate_sample_data.py # 실감형 스타트업 데이터셋 생성기
└── tests/
    └── test_analytics.py       # 단위 테스트 스위트
```

---

## 🚀 빠른 시작 (Quick Start)

### 1) 의존성 설치 (uv 가상환경)
```bash
cd /home/kreverse/projects/data-analytics
uv sync
```

### 2) 원클릭 엔드투엔드 분석 파이프라인 실행
```bash
uv run data-analytics demo
```
* 샘플 데이터셋 자동 생성 (결제 트랜잭션 8,000건, 유저 2,500명)
* MRR, 코호트 잔존율, 퍼널 계산
* 고해상도 시각화 차트 4종 생성 (`outputs/figures/`)
* Executive 경영진 보고서 생성 (`outputs/reports/`) 및 NAS 자동 동기화

### 3) DuckDB SQL 쿼리 실행
```bash
# 별도 DB 없이 로컬 파일이나 데이터프레임을 SQL로 즉시 쿼리
uv run data-analytics query "SELECT plan, count(*), sum(amount) FROM 'data/samples/transactions.parquet' GROUP BY plan"
```

### 4) 데이터셋 건전성 및 결측치 요약
```bash
uv run data-analytics stats data/samples/transactions.csv
```

### 5) 주피터 노트북 실행
```bash
uv run jupyter lab
```
* `notebooks/01_startup_growth_eda.ipynb` 오픈 후 단계별 실행.

---

## 🧪 테스트 실행

```bash
uv run pytest tests/
```
