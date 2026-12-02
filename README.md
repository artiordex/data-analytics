<!--
=============================================================================
파일명: README.md
경로: README.md
목적: 데이터 분석 패키지의 구조와 사용·검증 방법을 안내함
작성자: AI전략팀
작성일: 2026-09-29
수정일: 2026-12-02
=============================================================================
-->

# 📊 data-analytics (스타트업 고성능 순수 데이터 분석 & 계량경제학 플랫폼)

> **Pandas, NumPy, Polars, DuckDB, Lifelines, LightGBM, XGBoost, Optuna, Pingouin, Numba, Pandera, Statsmodels, SciPy** 기반의  
> 실리콘밸리 & 국내 유니콘 스타트업 수준 **도구변수 2SLS(가격 탄력성 내생성 제거), 인과 매개효과 분석(NDE/NIE), 선언적 데이터 품질 단언(벤포드 법칙), 합성 대조군(SCM), 업리프트 모델링(HTE), 시점 정합성 피처 스토어(ASOF Join), BTYD 계량경제 CLV, 순차 A/B 검정(mSPRT), 톰슨 샘플링 MAB, 마르코프 MTA, 데이터 드리프트(PSI), 시계열 계량경제학(그랜저/ARIMA), 몬테카를로 재무 리스크(VaR), 경영진 의사결정 브리프, 고성능 OLAP 벤치마크, 배치 오케스트레이션 파이프라인, 멀티포맷 데이터 레이크** 순수 데이터 분석 플랫폼

---

## 🌟 주요 특징 및 기술 스택 (Technology Architecture)

1. **도구변수 & 2단계 최소자승법 (Instrumental Variables & 2SLS Causal Pricing)**:
   - **내생성(Endogeneity) & 누락 변수 편향(OVB) 제거**: 가격과 미관측 수요 충격이 동시 변동할 때 단순 OLS의 편향을 공급단 비용 충격 도구변수($Z$)로 보정
   - **1단계 도구변수 진단**은 $F$-통계량과 부분 $R^2$를 산출하며 반올림 전 $F < 10$이면 약한 도구변수 경고를 표시함
   - **Durbin-Wu-Hausman 내생성 검정**: 단순 OLS 일치성 검정 및 2SLS 채택 당위성 검증

2. **인과 매개효과 분석 (Causal Mediation & Mechanism Analysis)**:
   - **경로 분해 (Path Analysis)**: 총 인과 효과(Total Effect)를 직접 효과(Natural Direct Effect, NDE)와 매개체 경유 간접 효과(Natural Indirect Effect, NIE)로 수학적 분해
   - **매개 비율 (Proportion Mediated, PM)**: 온보딩 기능 개선이 초대한 팀원 수(매개체)를 거쳐 매출로 이어지는 기여율 정량화
   - **Sobel 점근 검정 & 95% 부트스트랩 신뢰구간**: 매개 경로의 통계적 유의성 확증

3. **선언적 데이터 품질 & 단언 프레임워크 (Data Quality & Contract Suite)**:
   - **Great Expectations 스타일 체이닝 단언**: 컬럼 존재, Null 허용률, Primary Key 고유성, 수치 범위, 범주형 허용 집합 자동 감사
   - **벤포드 법칙(Benford's Law) 이상 탐지**: 결제 트랜잭션의 선두 자릿수(1~9) 분포에 대한 카이제곱 적합도 검정으로 비정상 거래/조작/구독 고정가 패턴 진단
   - `outputs/reports/quality_report_*.json` 감사 보고서 자동 발행

4. **인과추론 & 준실험 평가 (Causal Inference & Quasi-Experimentation)**:
   - **합성 대조군 기법 (Synthetic Control Method, SCM)**: 볼록 최적화($w_j \ge 0, \sum w_j = 1$)로 대조군 시장을 합성(Synthetic Seoul)하고 공간적 위약(In-Space Placebo) 순열 검정 수행
   - **분절 시계열 분석 (Interrupted Time Series, ITSA)**: 개입 전후 즉각적 수준 변동($\beta_2$)과 월간 추세 가속도($\beta_3$) OLS 분절 모델링
   - **이중차분법 (DiD)** & **성향점수 매칭 (PSM)**: 1:1 Nearest-Neighbor Caliper 매칭, ATT, 공변량 균형도(SMD)

5. **업리프트 모델링 & 이질적 처치 효과 (HTE & Uplift Modeling)**:
   - **S/T/X-Learner (Künzel et al. 2019)**: LightGBM 기반 불균형 처치 집단 CATE 추정
   - **고객 행동 4분면 코호트 분할**: Persuadables, Sure Things, Lost Causes, Sleeping Dogs
   - **Qini Curve & AUUC**: 누적 순수 이득(Cumulative Qini Gain) 및 10분위수별 리프트 산출

6. **시점 정합성 피처 스토어 (Point-in-Time Correct Feature Store)**:
   - **DuckDB / Polars 벡터화 ASOF JOIN**: 비동기 피처 스냅샷을 관측 시점($T$) 이전 최신값에만 정확히 매칭 (Lookahead Bias / Label Leakage 0건 보장)

7. **경영진 의사결정 전략 인텔리전스 브리프 (Executive Analytics Brief)**:
   - Top-Line MRR, MoM, NRR, 15개월 지출 가정 CAC, LTV/CAC 배수, Payback, VaR 95%, 드리프트, MTA 채널을 종합한 Markdown 보고서 자동 발행

8. **초고속 OLAP 연산 벤치마크 (DuckDB vs Polars vs Pandas)**:
   - 대용량(10만~100만 행) 다중 키 GroupBy 집계, 복합 술어 필터/스캔 처리량(Throughput: 최대 5,400만 rows/s) 정량 벤치마크

9. **BTYD 계량경제학적 CLV 모형 (BG/NBD & Gamma-Gamma)**:
   - 고객 생존 확률($P(\text{Alive})$) 및 할인 현금흐름(DCF) 기반 개별 고객 미래 잔존 CLV MLE 추정

10. **순차 검정 & 멀티암드 밴딧 (Sequential Testing & MAB)**:
    - **mSPRT 혼합 순차 확률비 검정**: 연속 피킹 제1종 오류 차단 및 실시간 조기 종료
    - **베이지안 톰슨 샘플링 (Thompson Sampling MAB)**: 적응형 트래픽 라우팅

11. **시계열 계량경제학 & 선행성 분석 (ADF, KPSS, Granger, Auto-ARIMA)**:
    - 정상성 이중 검정, 그랜저 인과성 선행 시차 F-검정, Auto-ARIMA 최적 차수 그리드 서치

12. **배치 오케스트레이션 & 멀티포맷 데이터 레이크**:
    - `BatchAnalyticsPipeline` (계약 검증 ➔ 레이크 파티셔닝 ➔ 모델 스코어링 ➔ 매니페스트)
    - `DataExporter` (Snappy Parquet, Arrow IPC Feather, JSONL, Gzip CSV, Embedded DuckDB)

---

## 📁 프로젝트 구조

```
data-analytics/
├── pyproject.toml              # uv 의존성 및 패키지 정의
├── README.md                   # 프로젝트 아키텍처 및 CLI 가이드
├── .github/workflows/ci.yml    # GitHub Actions CI 파이프라인
├── data/
│   ├── raw/                    # 원시 데이터셋
│   ├── processed/              # 전처리된 Parquet 데이터 및 파티셔닝 레이크
│   │   ├── feature_store/      # 피처 뷰 스냅샷 Parquet
│   │   └── partitioned_transactions/year=2025/month=01/
│   └── samples/                # 샘플 비즈니스 데이터셋 (Parquet & CSV)
├── src/data_analytics/
│   ├── __init__.py             # 패키지 공개 API 익스포트 (v0.11.0)
│   ├── py.typed                # PEP 561 타입 마커
│   ├── sensitivity.py          # 로젠바움 감도 한계(Gamma) & Cinelli-Hazlett 누락변수 편향(OVB)
│   ├── doubly_robust.py        # 이중 로버스트(AIPW) & 역확률 가중(IPTW) 인과 추정
│   ├── bsts.py                 # 베이지안 구조적 시계열(BSTS) & 반사실적 인과 효과
│   ├── competing_risks.py      # 경쟁 위험 Aalen-Johansen CIF & 원인특이적 Cox 회귀
│   ├── cohort_clv.py           # 계약형 코호트 유지율 매트릭스, NRR & SaaS 스코어카드
│   ├── instrumental_vars.py    # 도구변수 & 2단계 최소자승법 (2SLS)
│   ├── mediation.py            # 인과 매개효과 분석 (NDE / NIE / Sobel)
│   ├── data_quality.py         # 선언적 데이터 품질 & 벤포드 법칙 단언 스위트
│   ├── uplift.py               # HTE & 업리프트 모델링 (S/T/X-Learners, Qini)
│   ├── feature_store.py        # 시점 정합성 피처 스토어 (DuckDB ASOF Join)
│   ├── synthetic_control.py    # 합성 대조군(SCM) 볼록 최적화 & 분절 시계열(ITSA)
│   ├── executive_brief.py      # 경영진 전략 의사결정 브리프 생성기
│   ├── experiment_diagnostics.py # SRM 배정비율 진단 및 CUPED 효과 보정
│   ├── benchmark.py            # OLAP 벤치마크 (DuckDB vs Polars vs Pandas)
│   ├── causal.py               # 이중차분법(DiD) 및 성향점수 매칭(PSM)
│   ├── clv_btyd.py             # BG/NBD 및 Gamma-Gamma 비계약 CLV 모델
│   ├── sequential_test.py      # mSPRT 연속 피킹 순차 검정 및 톰슨 샘플링 MAB
│   ├── ts_econometrics.py      # ADF/KPSS 정상성, 그랜저 인과성, Auto-ARIMA
│   ├── pipeline.py             # 배치 오케스트레이션 파이프라인 매니페스트
│   ├── exporter.py             # Parquet, Arrow, JSONL, DuckDB 다중 포맷 익스포터
│   ├── attribution.py          # 마르코프 연쇄 멀티터치 기여도(MTA)
│   ├── drift.py                # 인구 안정성 지수(PSI) 및 KS 드리프트 감지
│   ├── model_monitoring.py     # 라벨 유입 후 분류·회귀 성능 및 확률 보정 감시
│   ├── clustering.py           # K-Means 실루엣 최적화, GMM, PCA 군집화
│   ├── semantic_layer.py       # DuckDB 시맨틱 MRR 분해, 유닛이코노믹스, 파티셔닝
│   ├── accelerator.py          # Numba JIT 몬테카를로 VaR/CVaR 가속기
│   ├── advanced_stats.py       # Pingouin 베이지안 t-검정, Two-Way ANOVA, 편상관
│   ├── boosting_model.py       # LightGBM/XGBoost CLV 회귀 및 불균형 이탈 분류
│   ├── tuner.py                # Optuna 베이지안 하이퍼파라미터 튜닝
│   ├── survival.py             # Lifelines 카플란-마이어 및 콕스 비례위험 회귀
│   ├── contracts.py            # Pandera 데이터 계약 (Data Contracts)
│   ├── generator.py            # 비즈니스 KPI 및 대용량 클릭스트림 이벤트 생성기
│   ├── rfm.py                  # RFM 고객 세분화 및 LTV 기여도
│   ├── ab_test.py              # A/B 가설 검정 및 검정력 계산기
│   ├── churn_model.py          # Random Forest 이탈 예측
│   ├── forecasting.py          # Holt-Winters 시계열 매출 예측
│   ├── forecast_validation.py  # 롤링 오리진 백테스트 및 계절 순진 기준 비교
│   ├── profiling.py            # 다변량 이상치(Isolation Forest), 왜도/첨도 진단
│   ├── metrics.py              # MRR, 코호트, 퍼널 산출기
│   ├── loader.py               # Pandas, Polars, DuckDB, NAS 로더
│   ├── visualizer.py           # Seaborn 차트 생성기
│   ├── reports.py              # 리포트 생성기
│   └── cli.py                  # CLI 통합 콘솔 엔트리포인트 (56개 명령)
└── tests/
    ├── test_sensitivity.py         # 로젠바움 한계 및 Cinelli-Hazlett OVB 단위 테스트
    ├── test_instrumental_vars.py   # 도구변수 2SLS 단위 테스트
    ├── test_mediation.py           # 인과 매개효과 단위 테스트
    ├── test_data_quality.py        # 데이터 품질 및 벤포드 법칙 단위 테스트
    ├── test_uplift.py              # S/T/X-Learner 및 Qini 점수 단위 테스트
    ├── test_feature_store.py       # 시점 정합성 ASOF Join 단위 테스트
    ├── test_synthetic_control.py   # SCM 및 ITSA 단위 테스트
    ├── test_executive_brief.py     # 경영진 브리프 단위 테스트
    ├── test_benchmark.py           # OLAP 벤치마크 단위 테스트
    ├── test_causal.py              # DiD 및 PSM 인과추론 단위 테스트
    ├── test_btyd.py                # BTYD BG/NBD 및 Gamma-Gamma 단위 테스트
    ├── test_attribution.py         # 마르코프 기여도 단위 테스트
    ├── test_drift.py               # PSI 데이터 드리프트 단위 테스트
    ├── test_clustering.py          # K-Means 및 GMM 단위 테스트
    ├── test_semantic.py            # DuckDB 시맨틱 레이어 단위 테스트
    ├── test_orchestration_and_econometrics.py # 파이프라인, 순차검정, 시계열, 익스포터
    ├── test_advanced_algorithms.py # 생존분석, 부스팅, Optuna, Pingouin, Numba 테스트
    ├── test_pure_analytics.py      # RFM, AB Test, Churn, Forecast, Profiling 테스트
    └── test_analytics.py           # 코어 메트릭스 및 이벤트 생성기 테스트
```

### Python API 예시

```python
from data_analytics import (
    ExperimentDiagnosticsEngine,
    ForecastValidationEngine,
    ModelMonitoringEngine,
    TimeSeriesEconometricsEngine,
)

# 실험 배정 비율 확인과 사전 기간 지표 CUPED 보정
srm = ExperimentDiagnosticsEngine.test_sample_ratio_mismatch({"control": 510, "treatment": 490})
cuped = ExperimentDiagnosticsEngine.cuped_adjustment(outcomes, pre_period_metric, treatment)

# 임의 예측기를 확장 창 롤링 백테스트와 계절 순진 예측 기준에 비교
backtest = ForecastValidationEngine.rolling_origin_backtest(
    revenue, forecast_function, initial_train_size=24, horizon=3, seasonal_period=12
)
# 예측 선행 기간별 건수와 모델·계절 순진 기준의 MAE 및 RMSE를 확인함
horizon_metrics = backtest.metrics_by_horizon()
# 예측 구간을 반환하는 모형의 선행 기간별 평가 건수와 적중률을 함께 확인함
horizon_interval_metrics = backtest.metrics_by_horizon(include_intervals=True)

# 직접 API는 입력 Series의 결측 행을 제외하고 정상성·그랜저 검정에 사용함
stationarity = TimeSeriesEconometricsEngine.test_stationarity(total_mrr)
granger = TimeSeriesEconometricsEngine.test_granger_causality(new_mrr, total_mrr, max_lags=3)
arima = TimeSeriesEconometricsEngine.fit_auto_arima(total_mrr, forecast_steps=6)

# 라벨이 도착한 기준·현재 구간의 분류 성능과 calibration 비교
monitoring = ModelMonitoringEngine.compare_binary_windows(
    reference_predictions,
    current_predictions,
    actual_col="actual",
    probability_col="probability",
)
```

`ReportGenerator`의 `output_dir`는 `Path` 또는 `None`을 받으며 `None`이면 기본 보고서 디렉터리를 사용함 다른 자료형은 `TypeError`를 발생시키고 경로·권한 오류는 생성자 호출자에게 전파함 상대 경로는 절대 경로로 바꾸지 않고 반환 경로에도 상대 표현을 유지하며 생성과 보고서 생성 사이에 현재 작업 디렉터리가 바뀌면 출력 대상도 달라질 수 있음
`Visualizer`의 `output_dir`도 `Path` 또는 `None`을 받으며 `None`이면 기본 그림 디렉터리를 사용함 다른 자료형은 `TypeError`를 발생시키고 경로·권한 오류는 생성자 호출자에게 전파함 상대 경로와 저장 결과는 절대 경로로 바꾸지 않음 현재 작업 디렉터리가 바뀌면 저장 대상도 달라질 수 있음
`BatchAnalyticsPipeline` 생성자와 `ExecutiveBriefEngine.generate_brief`의 `output_dir`도 `Path` 또는 `None`을 받으며 `None`만 기본 경로로 선택함 다른 자료형은 `TypeError`를 발생시키고 디렉터리 생성의 경로·권한 오류는 호출자에게 전파함
`ExecutiveBriefEngine.generate_brief`는 출력 디렉터리를 먼저 만들고 분석 후 Markdown을 기록함 분석 오류에서는 빈 디렉터리가 남을 수 있고 파일 기록 오류는 호출자에게 전파하며 보고서가 기록된 뒤에만 스냅샷을 반환함 파일 쓰기가 실패하면 현재 보고서 파일이 일부 기록된 상태일 수 있음
`SemanticMetricsEngine.calculate_unit_economics`는 `UnitEconomicsResult.realized_ltv`에 거래 금액 합계를 고유 고객 수로 나눈 뒤 원 단위 반올림한 값을 반환함 LTV/CAC와 CAC 회수 기간도 이 LTV를 사용하며 Executive Brief와 배치 파이프라인은 같은 필드를 표시함 기존 `total_revenue`는 총액을 별도로 원 단위 반올림함 직접 생성한 결과 객체에서 새 `realized_ltv` 필드를 생략하면 `None`임
`calculate_unit_economics`, `query_mrr_decomposition`, `partition_parquet_dataset`의 `transactions` 인수는 pandas 데이터프레임이어야 하며 다른 자료형은 `TypeError`를 발생시킴 거래 데이터프레임과 Parquet 경로를 함께 지정하면 `ValueError`를 발생시킴 단위 경제성 입력의 필수 고객 ID·금액 열이 없거나 금액을 집계할 수 없으면 `SemanticInputError`를 발생시킴 MRR 분해 입력의 `transaction_date`, `user_id`, `amount` 열 누락이나 날짜 변환 실패도 `SemanticInputError`를 발생시키며 Parquet 파일 읽기 오류는 DuckDB에서 호출자에게 전달함
프레임 대신 `parquet_path`, `tx_parquet` 또는 `source_parquet`로 읽을 때 경로는 문자열·`Path`·`None`을 받으며 `None`이나 빈 문자열은 기본 샘플 Parquet를 선택하고 다른 자료형은 `TypeError`를 발생시킴 MRR 및 유닛 경제성 API에서 `generate_if_missing=True`일 때 기본 샘플 경로의 부재만 샘플 생성을 실행하며 명시한 사용자 경로가 없으면 샘플 생성 없이 DuckDB 읽기 오류를 전달함
기본 샘플 생성기는 여러 파일을 순서대로 기록함 생성 도중 오류가 나면 DuckDB 질의 전에 생성기 예외를 그대로 전달하고 일부 샘플 파일은 남을 수 있음
`SemanticMetricsEngine.partition_parquet_dataset`는 `target_dir`에 문자열·경로형 객체·`None`을 받고 다른 자료형은 출력 경로를 만들기 전에 `TypeError`를 발생시킴 `None`과 빈 문자열은 프로젝트 기본 `data/processed/partitioned_transactions` 경로를 선택함 입력 경로의 `transaction_date`를 날짜로 변환해 연·월 파티션을 기록하고 DuckDB COPY의 `OVERWRITE_OR_IGNORE` 옵션에 따라 기존 목적 디렉터리를 덮어씀 이어쓰기는 수행하지 않음 null 날짜는 `year=__HIVE_DEFAULT_PARTITION__/month=__HIVE_DEFAULT_PARTITION__` 경로에 포함하며 잘못된 비-null 날짜는 변환 오류가 남 입력에 이미 대소문자만 다른 경우까지 포함해 `year` 또는 `month` 열이 있으면 날짜 기반 계산 열을 파티션 키로 사용하고 동명 원본 열도 보존하며 DuckDB 중복 열 이름 규칙에 따라 접미사가 붙음 기존 입력에 `year_1` 등 접미사 이름이 겹치면 DuckDB가 구별을 위해 추가 접미사를 붙일 수 있음 기본 `WRITE_PARTITION_COLUMNS=false`에 따라 `year`·`month` 값은 Parquet 파일 안이 아니라 Hive 경로에 저장되고 Hive partitioning으로 읽을 때 해당 경로 값이 열로 복원됨 Hive 처리를 끄면 각 파일에 파티션 값 열은 없음 올바른 열을 가진 빈 입력은 미리 만든 목적 디렉터리만 반환함 목적 디렉터리를 먼저 만들기 때문에 이후의 Parquet 읽기·스키마·날짜·쓰기 오류에서 빈 디렉터리나 일부 파티션이 남을 수 있으며 실패 결과를 롤백하지 않음 상대 `target_dir`를 주면 반환 경로도 상대 경로임
`semantic` CLI는 MRR 단계의 `OSError`·`ValueError`와 단위 경제성 단계의 `SemanticInputError`를 표준 오류에 안내하고 실패 코드 1로 끝냄 그 밖의 DuckDB·파일시스템 예외는 각 단계에서 처리하지 않으므로 그대로 호출자에게 전파됨 파티션 단계의 오류도 명령에서 잡지 않으며 목적 경로가 만들어진 뒤 실패하면 API 계약대로 디렉터리나 일부 결과가 남을 수 있음
`semantic` CLI는 샘플 거래를 한 번 읽어 MRR 분해, 단위 경제성, 파티션 작업에 같은 pandas 프레임을 전달함 단계가 실패해도 이미 출력한 콘솔 내용은 되돌리지 않으며 앞 단계가 만든 파일도 롤백하지 않음
DuckDB `strftime`의 `%m`은 월을 두 자리로 0 채움하므로 일반 경로는 `year=2025/month=01`부터 `month=12`까지이며 null 입력은 두 파티션 값 모두 `__HIVE_DEFAULT_PARTITION__`로 표시됨 Hive key를 파일 열로 복원하려면 Hive partitioning을 활성화해 읽어야 함
`calculate_unit_economics`의 `marketing_spend_monthly_est`는 Python 또는 NumPy 정수·실수형 유한 비음수 값이어야 하며 불리언·문자열·음수·NaN·무한대는 집계 전에 `ValueError`로 거부함 지출액으로 유한한 CAC나 하위 지표를 표현할 수 없는 경우도 `ValueError`를 발생시킴 `UnitEconomicsResult.estimated_cac`는 소수 둘째 자리로 반환하고 결과 표의 CAC는 원 단위로 표시 반올림하며 LTV/CAC 및 payback 계산은 반올림 전 추정 CAC를 사용함 0원은 허용하며 기존 CAC·LTV/CAC·회수 기간 계산식을 그대로 적용함
0원 지출에서 `UnitEconomicsResult`의 기존 LTV/CAC 및 payback 수치 필드는 0을 유지하지만 단위 경제성 표에서는 CAC가 0이므로 해당 비율과 기간을 `산출 불가`로 표시함 Executive Brief와 `semantic` CLI는 기본 월 지출 추정값 1,500만 원을 사용하며 0원 지출을 입력하는 경로는 제공하지 않음
CLI `brief`는 입력 계약 오류와 파일 처리 `OSError`를 각각 표준 오류에 `brief ... 오류` 형식으로 표시하고 실패 코드로 끝남
`ExecutiveBriefEngine`과 CLI `brief`는 내장 샘플 거래에서 MRR, 성장률, 고객 수, realized LTV를 계산함 CAC는 기본 월 지출 추정값 1,500만 원의 15개월분을 샘플 거래의 고유 고객 수로 나눈 가정 기반 추정치이며 샘플 거래에서 관측한 마케팅 비용이 아님 보고서의 CAC 표시는 원 단위 반올림이며 LTV/CAC와 회수 기간은 반올림 전 추정 CAC 및 샘플 기반 LTV로 계산함 NRR, VaR, 드리프트, 채널 기여, Magic Number, Rule of 40, Quick Ratio, 생존·경쟁 위험, 탄력성, 데이터 품질 및 인과 효과는 입력 거래에서 계산하지 않은 고정 데모 기준값임 성장률·LTV/CAC·회수 기간 상태는 계산값과 참고 기준으로 선택하고 NRR 상태는 고정 데모값에 기준을 적용하며 나머지 상태·사업 설명은 고정 예시 문구임 첫 두 권고는 샘플 기반 LTV와 가정 기반 CAC에서 계산한 지표에 따라 선택되는 참고 문구이며 실제 비용 검토를 대체하지 않음 뒤의 세 권고는 고정 예시 문구임 보고서는 이 차이를 표시값·참고용 분석 영역·데모 권고 예시로 나타내며 CLI도 같은 출처 안내를 표시함
`ExecutiveKPISnapshot`은 공개 데이터클래스임 직접 생성할 때 필수 필드 값은 호출자가 제공하며 생략 가능한 기본값 필드만 고정 데모값을 사용함 위 출처 설명은 `generate_brief`가 구성한 객체에 적용하고 직접 제공한 값의 출처를 검증하지 않음
`BatchAnalyticsPipeline`은 생성 시 `output_dir`를 만들므로 `run(dry_run=True)`도 계산 산출물과 매니페스트는 저장하지 않지만 빈 출력 디렉터리를 남길 수 있음
`ReportGenerator.generate_executive_report`는 `period`, `mrr`, `paying_users`, `arpu`, `mrr_growth_pct` 열을 가진 한 행 이상인 월별 MRR 결과를 받음 `period`는 결측이 없는 datetime 계열, 나머지 열은 불리언·복소수가 아닌 수치형이어야 함 MRR은 모두 유한해야 하고 유료 사용자 수는 결측 없는 유한한 0 이상의 정수여야 함 ARPU와 성장률은 비유한 값일 수 있으며 `N/A`로 표시함 필수 열이나 값 자료형·범위가 잘못되거나 `calculate_mrr`의 빈 결과를 전달하면 파일을 쓰기 전에 `ValueError`를 발생시킴 마지막 MRR의 12배로 ARR을 표시하며 결과가 유한하지 않으면 Markdown과 HTML 모두 `N/A`를 표시함 두 형식의 MoM 비유한 값도 같은 `N/A` 규칙을 사용함
보고서 생성기는 Markdown과 HTML 본문을 모두 준비한 뒤 파일을 순서대로 기록함 입력·본문 구성 오류는 둘 중 어느 파일도 갱신하기 전에 발생하지만 로컬 파일 기록 오류는 호출자에게 전파하며 현재 쓰기 중인 파일이 일부 남을 수 있고 앞서 기록한 파일을 롤백하지 않음 두 파일 갱신은 원자적이지 않음 경로 검증 뒤 다른 프로세스가 출력 디렉터리를 바꾸는 경쟁 상황은 잠그지 않음
`ReportGenerator.generate_executive_report`의 `figures`에는 `mrr_chart`, `cohort_chart`, `funnel_chart`의 기존 파일을 가리키는 `Path`가 필요함 모든 추가 값도 `Path`이며 기존 파일이어야 하고 확장자는 PNG, JPEG, GIF, SVG, WebP 중 하나여야 함 누락 키·잘못된 경로·지원하지 않는 확장자·대소문자 및 Unicode 정규화 차이까지 포함한 파일 이름 충돌·NAS 보고서 이름과의 충돌·로컬 및 검증 시점에 경로 해석된 NAS 보고서 대상과 같은 파일을 가리키는 경로는 보고서 파일 쓰기 전에 `ValueError`로 거부함 확장자만 검사하며 파일 내용이 실제 이미지인지 확인하지 않음 추가 키는 허용하며 NAS 동기화가 설정된 경우 함께 복사함 Markdown·HTML 로컬 이미지 링크는 보고서 디렉터리에서 그림까지의 URL 인코딩된 상대 경로를 사용함 NAS 보고서는 그림을 같은 디렉터리에 복사하므로 링크를 파일 이름으로 다시 씀 NAS 동기화는 보고서 두 파일을 먼저 기록한 뒤 그림을 복사함 이 과정의 예외는 경고를 기록하고 로컬 보고서 경로를 반환하며 실패 시 현재 쓰기 중인 NAS 파일이 일부 남을 수 있고 앞서 기록·복사한 파일은 롤백하지 않음
`report_title`은 줄바꿈 없는 문자열이어야 하며 다른 자료형과 여러 줄 제목은 파일 쓰기 전에 `ValueError`로 거부함 보고서 본문에서는 Markdown 문법 문자와 HTML 텍스트를 각각 해당 문맥에 맞게 이스케이프함
보고서의 `funnel_df`에는 `stage`, `users`, `overall_conversion_pct`, `step_conversion_pct` 열이 필요하며 `users`는 결측 없는 유한한 0 이상의 정수여야 함 누락 열·잘못된 사용자 수·비수치 전환율은 파일 쓰기 전에 `ValueError`를 발생시킴 첫 단계 사용자 수가 0이면 전체 전환율을 `N/A`로 표시하고 비유한 단계별 전환율도 `N/A`로 표시함 `stage`는 문자열로 표시하고 `None`은 빈 셀로 유지하며 줄바꿈을 공백으로 바꾸고 Markdown 표 문법과 HTML 마크업을 이스케이프함 코호트 행렬은 보고서에서 직접 읽지 않고 `figures`에 제공한 코호트 차트 파일을 포함함
`Visualizer.plot_funnel`도 같은 필수 퍼널 열과 사용자 수 규칙을 그림 생성 전에 검사하며 결측 또는 비유한 전체·단계 전환율은 `N/A`로 표시함
`MetricsCalculator.calculate_cohort_retention`은 결측 사용자 ID 행을 제외하고 식별된 사용자의 날짜가 유효하지 않으면 `ValueError`를 발생시킴 식별된 사용자가 없으면 `cohort` 월 인덱스와 정수형 `cohort_index` 열 인덱스를 가진 빈 행렬을 반환함
`Visualizer.plot_cohort_heatmap`은 코호트와 경과 월이 각각 하나 이상 있고 유한한 잔존율이 하나 이상 있는 실수형 행렬을 받음 잔존율은 0부터 100까지여야 하며 결측은 미관측 코호트 나이로 보존하고 0으로 대체하지 않음 빈 행렬, 전부 결측인 행렬, 무한대 또는 범위 밖 값은 그림 생성 전에 `ValueError`를 발생시킴
`Visualizer.plot_mrr_trend`는 중복 열 이름이 없는 `period`, `mrr`, `paying_users` 열과 한 행 이상의 월별 결과를 받음 `period`는 결측 없는 datetime 계열, MRR은 유한한 실수, 유료 사용자 수는 결측 없는 유한한 0 이상의 정수여야 함 입력 오류나 `calculate_mrr`의 빈 결과는 그림 생성 전에 `ValueError`를 발생시킴 MRR은 음수도 허용해 환불 등의 입력 의미를 유지함
`Visualizer.save_current_figure`는 같은 디렉터리에 그림을 완성한 임시 파일을 만든 뒤 기존 파일을 교체함 그림 작성이나 교체에 실패하면 기존 대상은 유지하고 임시 파일 삭제를 시도하며 figure는 성공·실패 모두 닫음 기존 파일 권한은 유지하고 대상이 없으면 현재 프로세스의 umask를 따름 같은 파일의 동시 저장은 마지막 성공 교체가 남지만 여러 그림의 일괄 저장은 원자적이지 않음
`Visualizer.plot_channel_distribution`은 고유 열 이름과 선택한 채널 열, 한 행 이상의 데이터를 요구하며 결측 채널만 있는 경우 그림 생성 전에 `ValueError`를 발생시킴 부분 결측은 집계에서 제외하고 관측 채널 사이의 비중으로 그림 각을 정함 CLI `demo`는 이 차트를 다른 차트보다 먼저 그려 입력 오류를 보고서 산출물 생성 전에 전달하지만 이후 여러 차트 게시 묶음은 원자적이지 않음
CLI `demo`는 계산 오류를 `demo ... 오류` 형식으로 표준 오류에 표시하고 실패 코드로 끝남 월별 MRR 결과가 비거나 코호트 식별 사용자 또는 지정 퍼널 단계 사용자가 없으면 보고서를 생성하지 않음 독립 `MetricsCalculator` 메서드의 빈 결과 및 0명 단계 계약은 유지함

---

## 터미널 CLI 명령어 가이드 (56개 명령)

```bash
cd data-analytics

# 1. 도구변수 2단계 최소자승법 (2SLS) 가격 탄력성 인과 추정
uv run data-analytics iv

# 2. 인과 매개효과 분석 (직접 효과 NDE & 간접 매개 효과 NIE 분해)
uv run data-analytics mediation

# 3. 선언적 데이터 품질 단언 및 벤포드 법칙 감사
uv run data-analytics quality

# 4. 경영진 의사결정 전략 인텔리전스 브리프
uv run data-analytics brief

# 5. 업리프트 모델링 & HTE 코호트 타겟팅 (S/T/X-Learner)
uv run data-analytics uplift --meta-learner x-learner

# 6. 시점 정합성 피처 스토어 ASOF 결합 (라벨 누수 0건)
uv run data-analytics feature-store

# 7. 합성 대조군(SCM) & 분절 시계열(ITSA) 거시 정책 평가
uv run data-analytics synth-control

# 8. 초고속 OLAP 엔진 성능 벤치마크 (DuckDB vs Polars vs Pandas)
uv run data-analytics benchmark --rows 100000

# 9. 대용량 클릭스트림 텔레메트리 이벤트 데이터 생성
uv run data-analytics generate-events --count 50000

공개 API `generate_high_volume_event_stream`는 0 이상의 정수 `n_events`를 받으며 0은 열 스키마를 가진 빈 Parquet를 생성함 `random_state`는 0부터 2³²−1까지의 정수이고 지역 NumPy RNG 시드로 사용해 프로세스 전역 난수 상태를 변경하지 않음 `output_path`는 `Path` 또는 `None`이어야 함 CLI `generate-events --count`도 0 이상을 받음
인수 검증과 RNG 초기화는 디렉터리 생성 전에 수행하므로 잘못된 인수는 파일시스템을 변경하지 않음 유효한 큰 입력의 메모리 할당 실패는 출력 부모 디렉터리를 만든 뒤 발생할 수 있음
이벤트 생성 API는 출력 부모 디렉터리를 먼저 만들고 기존 Parquet 경로에 저장함 쓰기 오류는 호출자에게 전달되며 실패 시 빈 디렉터리나 부분 파일이 남을 수 있고 롤백하지 않음 상대 `output_path`는 반환할 때 절대 경로로 바꾸지 않음
CLI `generate-events`는 공개 API의 기본 시드 42와 기본 출력 경로를 사용하므로 같은 행 수로 반복하면 같은 생성 스트림을 같은 파일 경로에 다시 씀
생성 행은 Python 목록·NumPy 배열·DataFrame으로 메모리에 한 번에 구성하며 고정된 최대 행 수나 chunk 처리는 없음 큰 요청은 환경 메모리에 따라 할당 오류가 호출자에게 전달될 수 있음

# 10. 인과추론 & 준실험 평가 (DiD & PSM)
uv run data-analytics causal
# signup_offset_days는 샘플 가입일에서 DiD 기준일인 2025년 7월 1일을 뺀 일수임
# --did-covariate COLUMN을 반복 지정하면 입력 순서대로 DiD 공변량에 추가함
uv run data-analytics causal --did-covariate signup_offset_days
uv run data-analytics causal --analysis did --input-did-csv did-observations.csv \
    --export-did-estimate-csv did-observations-estimate.csv
uv run data-analytics causal --input-did-csv did-custom-columns.csv \
    --input-did-cols outcome treated after --did-covariate baseline
uv run data-analytics causal --output-did-groups-csv did-groups.csv
uv run data-analytics causal --export-did-estimate-csv did-estimate.csv
uv run data-analytics causal --analysis psm --input-psm-csv psm-observations.csv \
    --save-psm-matching-csv psm-observations-matching.csv
uv run data-analytics causal --analysis psm --input-psm-csv psm-observations.csv --psm-pairs-csv psm-pairs.csv
uv run data-analytics causal --analysis psm --input-psm-csv psm-observations.csv --psm-reuse-csv psm-control-counts.csv
uv run data-analytics causal --analysis psm --input-psm-csv psm-observations.csv --psm-ess
uv run data-analytics causal --analysis psm --psm-kish-summary-csv psm-control-reuse-summary.csv
uv run data-analytics causal --analysis psm --input-psm-csv psm-observations.csv --psm-unmatched-csv psm-unmatched.csv
uv run data-analytics causal --analysis psm --new-psm-input-counts-csv psm-input-counts.csv
uv run data-analytics causal --analysis psm --input-psm-csv psm-observations.csv \
    --psm-distance-grid 0 0.05 0.10 --psm-grid-csv psm-caliper-coverage.csv
uv run data-analytics causal --analysis psm --input-psm-csv psm-observations.csv --psm-overlap-interval
uv run data-analytics causal --analysis psm --psm-view-support-coverage
uv run data-analytics causal --analysis psm --view-psm-matched-support-interval
uv run data-analytics causal --analysis psm --list-psm-matched-support-coverage
uv run data-analytics causal --analysis psm --generate-psm-matched-support-coverage-csv psm-matched-support-coverage.csv
uv run data-analytics causal --analysis psm --print-psm-support-comparison
uv run data-analytics causal --analysis psm --tabulate-psm-support-coverage
uv run data-analytics causal --analysis psm --before-after-psm-support-csv psm-support-comparison.csv
uv run data-analytics causal --analysis psm --keep-psm-support-coverage-comparison-csv psm-coverage-comparison.csv
uv run data-analytics causal --analysis psm --matched-psm-support-interval-csv psm-matched-support-interval.csv
uv run data-analytics causal --analysis psm --input-psm-csv psm-observations.csv --psm-interval-csv psm-support-interval.csv
uv run data-analytics causal --analysis psm --csv-psm-support-coverage psm-support-coverage.csv
uv run data-analytics causal --analysis psm --input-psm-csv psm-observations.csv --psm-fitted-distribution
uv run data-analytics causal --analysis psm --input-psm-csv psm-observations.csv --psm-quantiles-csv psm-score-distribution.csv
uv run data-analytics causal --analysis psm --input-psm-csv psm-observations.csv \
    --psm-fitted-distribution --psm-matched-distribution
uv run data-analytics causal --analysis psm --psm-before-after-distribution
uv run data-analytics causal --analysis psm --persist-psm-distribution-comparison-csv psm-distribution-comparison.csv
uv run data-analytics causal --analysis psm --input-psm-csv psm-observations.csv \
    --psm-after-matching-quantiles-csv psm-matched-score-distribution.csv
uv run data-analytics causal --analysis psm --input-psm-csv psm-observations.csv \
    --psm-within-pair-distance-summary
uv run data-analytics causal --analysis psm --input-psm-csv psm-observations.csv \
    --report-psm-distance-summary-csv psm-distance-summary.csv
uv run data-analytics causal --input-did-csv did-observations.csv --input-psm-csv psm-custom-columns.csv \
    --input-psm-cols outcome treated --input-psm-covariate baseline --input-psm-covariate tenure
# --psm-caliper는 성향점수 차이의 허용 최댓값이며 유한한 0 이상 실수를 받음
uv run data-analytics causal --psm-caliper 0.05
# --psm-no-caliper는 거리 제한을 해제함 두 옵션 중 하나만 지정하며 둘 다 생략하면 0.10을 사용함
uv run data-analytics causal --psm-no-caliper
# --psm-smd-threshold는 매칭 후 균형 판정의 SMD 절댓값 상한임 기본값은 0.10임
# 두 숫자 옵션은 명시적인 0을 받음 0이 아닌 입력이 실수 변환에서 0이 되면 입력 오류를 표시함
uv run data-analytics causal --psm-smd-threshold 0.07505
uv run data-analytics causal --write-psm-balance-csv psm-balance.csv
uv run data-analytics causal --save-psm-matching-csv psm-matching.csv

공개 `CausalInferenceEngine.propensity_score_matching`은 비어 있지 않은 중복 없는 피처 열 이름 목록과 outcome·treatment·공변량 간 서로 다른 열을 요구함 필수 열은 프레임에서 유일해야 하고 공변량은 실수형 또는 boolean dtype이어야 하며 결측 제거 뒤 유한해야 함 결측 제거 뒤 처치값 0과 1이 모두 남아야 함 입력 위반은 모델 적합 전에 `ValueError`로 거부함
Python 인자 `caliper`는 유한한 0 이상의 `int`·`float` 또는 NumPy 정수·부동소수점 스칼라를 받음 불리언은 거부함 기본값은 0.05이며 `None`이면 거리 제한을 적용하지 않음 제한값의 상한은 두지 않음
Python 키워드 인자 `smd_balance_threshold`는 매칭 후 공변량 균형 판정의 SMD 절댓값 상한이며, 유한한 0 이상 값을 받음 기본값은 0.10이고 채택된 매칭 쌍의 선택에는 `caliper`를 사용함

# 11. BTYD 계량경제학적 고객 생애 가치 모델링 (BG/NBD & Gamma-Gamma)
uv run data-analytics btyd

# 12. mSPRT 연속 피킹 순차 검정 & 베이지안 톰슨 샘플링 MAB
uv run data-analytics sequential

# 13. 시계열 계량경제학 정상성 검정(ADF/KPSS) & 그랜저 인과성 & Auto-ARIMA
uv run data-analytics timeseries
uv run data-analytics timeseries --max-lags 2 --forecast-steps 6 --p-range 0 3 --d-range 0 1 --q-range 0 2

# 14. 엔드투엔드 배치 데이터 파이프라인 오케스트레이션 실행
uv run data-analytics pipeline
# 기존 샘플로 계산하고 산출물 저장을 생략함 출력 디렉터리는 생성자에서 만들어질 수 있음
uv run data-analytics pipeline --dry-run

# 15. 멀티포맷 데이터 레이크 직렬화 (Parquet, Arrow, JSONL, Gzip CSV, DuckDB)
# 출력 디렉터리를 자동 생성함 기본 덮어쓰기 모드는 결과 형식을 순서대로 기록하며 실패 시 앞서 기록한 파일이나 현재 일부 기록 중인 파일이 남을 수 있음
uv run data-analytics export

# no-overwrite 모드는 기존 산출물을 거부하고 동시 실행 간 덮어쓰기를 막으며 실패 시 이번 호출의 게시 파일을 정리하려 시도함 전체 게시 묶음은 원자적이지 않음
# 하드링크 미지원 파일시스템에서는 복사 중 파일 일부가 보일 수 있음
# 복사 대상 식별 정보를 읽지 못하면 안전한 삭제를 생략하고 경로를 원래 예외 노트에 남김
# CLI는 다섯 목적지를 샘플 계산 전에 확인하고 네 포맷 게시 뒤 DuckDB를 저장함 DuckDB 단계 실패 시 앞서 게시한 네 파일은 식별 정보가 일치할 때 정리를 시도함
# 게시된 산출물을 유지한 채 임시 디렉터리 정리만 실패하면 API는 결과 경로를 반환하고 정리 경로를 경고 로그에 남김
# 기존 경로 충돌은 `export 출력 오류`로 표시하고 그 밖의 예외는 정리 시도 뒤 원래 예외와 traceback을 유지함 정리 실패는 예외 노트에 남김
# `export` 결과 표의 `포맷 (Format)`은 Python API 반환 키이며 `상대 경로`는 해당 키가 가리키는 파일 경로임
# CLI는 출력 경로 옵션 없이 `outputs/exports` 아래 네 멀티포맷 파일과 `analytics_store.duckdb`를 저장하고 `--no-overwrite`를 다섯 경로 모두에 적용함
uv run data-analytics export --no-overwrite

# 16. 마르코프 연쇄 멀티터치 마케팅 기여도 분석 (Removal Effects)
uv run data-analytics attribution

# 17. 데이터 분포 드리프트 & 품질 감시 (PSI & KS-Test)
uv run data-analytics drift
uv run data-analytics drift reference.csv current.csv --features amount plan --output-csv drift-summary.csv

# 18. 비지도 고객 행동 군집화 (K-Means & GMM & PCA)
uv run data-analytics cluster

# 19. DuckDB 시맨틱 MRR 분해 & 유닛 이코노믹스 & 파티셔닝
uv run data-analytics semantic

# 20. 생존 분석 (카플란-마이어 잔존율 & 콕스 비례위험 회귀)
uv run data-analytics survival

# 21. 그래디언트 부스팅 모델 벤치마크 (LightGBM vs XGBoost)
uv run data-analytics boost

# 22. Optuna 베이지안 하이퍼파라미터 자동 튜닝
uv run data-analytics tune --algorithm lightgbm --trials 15

# 23. 과학적 행동 통계 & 베이지안 가설 검정 (BF10 & ANOVA)
uv run data-analytics bayes

# 24. Numba JIT 10만 회 몬테카를로 재무 리스크 (VaR / CVaR) 가속기
uv run data-analytics monte-carlo --sims 100000 --mrr 20000000

# 25. Pandera 데이터 계약 무결성 검증
uv run data-analytics validate

# 26. RFM 고객 세분화 및 등급별 전략 분석
uv run data-analytics rfm

# 27. 전환율과 연속형 지표의 A/B 검정을 실행함
uv run data-analytics ab-test --size-a 5000 --conv-a 250 --size-b 5000 --conv-b 320
uv run data-analytics ab-test --type continuous --file metrics.csv \
  --a-col control_duration --b-col treatment_duration

# 28. 고객 이탈 확률 머신러닝 모델 평가
uv run data-analytics churn

# 29. 시계열 매출 예측 (Holt-Winters)
uv run data-analytics forecast --periods 30 --decomposition-period 6 --full-precision \
  --output-forecast-csv revenue-forecast.csv \
  --output-decomposition-csv revenue-decomposition.csv

# 30. 고차원 다변량 데이터 프로파일링 및 이상치 탐지
uv run data-analytics profile

# 31. 기술 통계 및 분산 분석 요약
uv run data-analytics stats

# 32. DuckDB 인메모리 OLAP SQL 즉시 실행
uv run data-analytics query "SELECT channel, count(*) as cnt, round(avg(total_spend), 0) as avg_spend FROM read_parquet('data/samples/transactions.parquet') GROUP BY channel ORDER BY avg_spend DESC"

# 33. 다원인 경쟁 위험 생존 분석 (Aalen-Johansen CIF & 원인특이적 Cox)
uv run data-analytics competing-risks

# 34. 계약형 코호트 NRR & 벤처 SaaS 건전성 스코어카드
uv run data-analytics cohort-clv

# 35. 베이지안 구조적 시계열(BSTS) & 반사실적 인과 효과
uv run data-analytics bsts

# 36. 이중 로버스트(AIPW) & 역확률 가중(IPTW) 선택 편향 보정
uv run data-analytics doubly-robust
uv run data-analytics doubly-robust --balance --max-abs-smd 0.1
uv run data-analytics doubly-robust --overlap-comparison
uv run data-analytics doubly-robust --write-distribution-comparison-csv propensity-distribution-comparison.csv
uv run data-analytics doubly-robust --support-interval --post-clip-support-interval
uv run data-analytics doubly-robust --view-support-comparison
uv run data-analytics doubly-robust --group-support-coverage
uv run data-analytics doubly-robust --display-clip-rates
uv run data-analytics doubly-robust --write-support-interval-csv propensity-support.csv
uv run data-analytics doubly-robust --export-clipped-support-interval-csv clipped-propensity-support.csv
uv run data-analytics doubly-robust --store-support-comparison-csv support-comparison.csv
uv run data-analytics doubly-robust --write-group-support-coverage-csv support-coverage.csv
uv run data-analytics doubly-robust --write-iptw-ess-csv iptw-ess.csv
uv run data-analytics doubly-robust --write-balance-csv iptw-balance.csv
uv run data-analytics doubly-robust --max-abs-smd 0.1 --write-assessment-csv iptw-assessment.csv
uv run data-analytics doubly-robust --write-welch-test-csv welch-test.csv
uv run data-analytics doubly-robust --aipw-significance
uv run data-analytics doubly-robust --save-aipw-significance-csv aipw-significance.csv
uv run data-analytics doubly-robust --save-aipw-significance-csv aipw-with-conditions.csv --with-aipw-conditions
uv run data-analytics doubly-robust --write-propensity-clip-rates-csv propensity-clip-rates.csv
uv run data-analytics doubly-robust observations.csv \
  --treatment-col assigned --outcome-col post_ltv --covariate-cols prior_ltv tenure_months \
  --clip-bounds 0.05 0.95 --raw-overlap --support-interval --show-clip-counts --iptw-ess --balance \
  --output-csv aipw-estimates.csv \
  --write-overlap-csv propensity-overlap.csv --write-clip-counts-csv propensity-clipping.csv \
  --write-raw-overlap-csv propensity-raw-overlap.csv

# 37. 로젠바움 감도 한계 & Cinelli-Hazlett 누락변수 편향(OVB)
uv run data-analytics sensitivity

# 38. 통합 분석 데모 실행
uv run data-analytics demo

# 39. B2B SaaS 고객 건강 점수 & 이탈 조기 경보
uv run data-analytics churn-alert

# 40. 다변량 이상 탐지 (Isolation Forest + LOF + Mahalanobis 앙상블)
uv run data-analytics anomaly-triage

# 41. 베이지안 A/B 테스트 (Beta-Binomial + ROPE + EOL + K-암 톰슨 샘플링)
uv run data-analytics bayesian-ab

# 42. 시장 규모 분석: TAM / SAM / SOM + HHI 경쟁 집중도 + Rogers 확산 곡선
uv run data-analytics market-sizing

# 43. 가격 탄력성 & 수요 충격 시뮬레이션 (log-log OLS + 수익 최적화)
uv run data-analytics price-elasticity

# 44. SaaS 퍼널 전환율 분석 (단계별 이탈 + 병목 진단)
uv run data-analytics funnel

# 45. 제품 분석: DAU/MAU 스티키니스 + Feature S-커브 + Power User
uv run data-analytics product

# 46. 네트워크 효과 & 바이럴 성장 (K-Factor + Bass 확산 + Metcalfe)
uv run data-analytics network-effects

# 47. 리텐션 경제학: GRR/NRR 코호트 + MRR 워터폴 + 이탈 ROI
uv run data-analytics retention-economics

# 48. 시나리오 플래닝: Bear/Base/Bull 몬테카를로 ARR + 토네이도 민감도
uv run data-analytics scenario-planning

# 49. 기준·현재 구간의 이진 분류 성능과 확률 보정을 비교함
uv run data-analytics model-monitor reference.csv current.csv \
  --actual-col label --probability-col score --threshold 0.6 \
  --reference-actual-col actual_label --reference-probability-col predicted_probability \
  --calibration-bins 8 --show-calibration-bins --delta-table \
  --roc-auc-drop-threshold 0.04 --brier-score-increase-threshold 0.03 --ece-increase-threshold 0.03 \
  --write-calibration-csv model-calibration.csv --write-status-csv model-status.csv \
  --write-changes-csv model-changes.csv

# 50. 두 비율 A/B 검정에 필요한 그룹당 표본 수를 계산함
uv run data-analytics ab-sample-size --baseline-rate 0.05 --relative-effect 0.10 \
  --alpha 0.05 --power 0.80

# 51. 기준·현재 구간의 회귀 성능을 비교함
uv run data-analytics regression-monitor reference.csv current.csv \
  --actual-col observed --prediction-col forecast --min-current-samples 80 \
  --mae-increase-threshold-pct 15 --rmse-increase-threshold-pct 25 --show-relative-changes \
  --output-csv regression-windows.csv --write-status-csv regression-status.csv \
  --write-changes-csv regression-changes.csv

# 52. 단일 CSV의 그룹별 분류 성능을 평가함
uv run data-analytics model-monitor-by-group scored.csv \
  --group-col segment --actual-col label --probability-col score --min-group-samples 20 \
  --include-mce --output-csv classification-by-group.csv \
  --show-calibration-bins --write-calibration-csv calibration-by-group.csv

# 53. 단일 CSV의 그룹별 회귀 성능을 평가함
uv run data-analytics regression-monitor-by-group forecasts.csv \
  --group-col segment --actual-col observed --prediction-col forecast --min-group-samples 20

# 54. 월별 예측을 계절 순진 기준과 비교하고 모형의 구간 적중률을 확인함
uv run data-analytics forecast-backtest monthly.csv \
  --date-col period --value-col mrr --initial-train-size 24 --horizon 3 --step 1 --seasonal-period 12 \
  --include-intervals --full-precision --show-horizon-metrics --show-fold-metrics \
  --output-predictions-csv forecast-predictions.csv \
  --write-fold-metrics-csv forecast-fold-metrics.csv \
  --include-fold-interval-counts --include-fold-target-months \
  --write-horizon-metrics-csv forecast-horizon-metrics.csv \
  --write-summary-csv forecast-summary.csv

# ARIMA별 탐색 범위와 선택형 fold 진단이 필요한 경우 별도로 실행함
uv run data-analytics forecast-backtest monthly.csv \
  --date-col period --value-col mrr --model arima \
  --p-range 0 3 --d-range 0 1 --q-range 0 2 \
  --initial-train-size 24 --horizon 3 --step 1 --seasonal-period 12 \
  --show-arima-diagnostics \
  --output-predictions-csv forecast-arima-predictions.csv \
  --include-prediction-arima-diagnostics \
  --write-fold-metrics-csv forecast-arima-fold-metrics.csv \
  --include-fold-arima-diagnostics

# 55. 실험 관측 건수와 계획 배정 비율의 불일치를 진단함
uv run data-analytics ab-srm --observed control=560 treatment=440 \
  --expected control=55 treatment=45 --alpha 0.001

# 56. 실험 전 지표를 사용해 CUPED 효과를 계산함
uv run data-analytics ab-cuped experiment.csv \
  --outcome-col post_metric --pre-period-col pre_metric --treatment-col treatment --alpha 0.05

```

Python API의 `DataExporter.export_to_duckdb_file`는 기본 경로 또는 지정 경로의 상위 디렉터리를 만들고 성공 시 입력 경로를 절대 경로로 바꾸지 않은 `Path`를 반환함 기본 `overwrite=True`는 입력 매핑의 테이블을 차례로 교체하며 포함하지 않은 기존 테이블은 유지함 여러 테이블 중 저장에 실패하면 앞선 변경이 남을 수 있음
`overwrite=False`는 기존 데이터베이스 파일 또는 심볼릭 링크를 거부하고 임시 데이터베이스를 준비해 게시함 하드링크를 사용할 수 없으면 배타 파일 생성 후 복사하므로 복사 중 일부가 보일 수 있으며 게시 실패 시 이번 호출 파일 정리를 시도함 복사 대상 식별 정보를 읽지 못하면 안전한 삭제를 생략하고 경로를 원래 예외 노트에 남김

`DataExporter.get_format_output_paths`와 `DataExporter.export_all_formats`의 `base_name`은 비어 있거나 `.`·`..`이거나 경로 구분자, 콜론, NUL 문자를 포함할 수 없음 `output_dir`를 생략하거나 빈 문자열로 지정하면 프로젝트의 기본 `outputs/exports`를 사용하며 상대 경로는 현재 작업 디렉터리 기준으로 해석하고 반환 경로를 절대 경로로 바꾸지 않음
`DataExporter.export_all_formats`는 `parquet`, `arrow_ipc`, `jsonl`, `csv_gz` 순으로 해당 파일의 `Path`를 반환함 파일 접미사는 각각 `.parquet`, `.arrow`, `.jsonl`, `.csv.gz`이며 CLI는 기본 출력 경로를 사용하고 표에는 프로젝트 루트 기준 상대 경로를 표시함
Parquet은 Snappy 압축과 인덱스 제외를 사용하고 JSONL과 Gzip CSV도 인덱스를 기록하지 않음 Arrow IPC는 LZ4 압축과 PyArrow 기본 인덱스 처리를 사용해 `RangeIndex`는 pandas 메타데이터로, 다른 인덱스는 열로 기록함 JSONL은 행별 레코드와 ISO 날짜를 사용하고 `datetime.date` 값은 자정 시각을 붙여 기록함 timezone-aware datetime은 UTC `Z` 표기로 기록하며 원래 timezone 이름·offset은 보존하지 않음 timezone-naive datetime에는 timezone 표기를 추가하지 않음 날짜 시간 정밀도는 밀리초이며 비ASCII 문자는 ASCII escape로 기록함 결측값은 JSON `null`이고 부동소수점 수는 Pandas 기본값인 소수점 이하 10자리 정밀도로 기록함 Gzip CSV는 UTF-8과 빈 필드 결측값을 사용함

전환율 `ab-test`에서는 각 그룹의 표본 수를 양수로 지정하고, 전환 수를 0 이상 해당 그룹의 표본 수 이하로 지정함

`ab-sample-size`는 양측 두 비율 검정에 필요한 표본 수를 그룹당 정수로 출력함
`--baseline-rate 0.05`는 기준 전환율 5%, `--relative-effect 0.10`은 기준 대비 10% 상승을 의미함
`--relative-effect`, `--alpha`, `--power`의 기본값은 각각 0.10, 0.05, 0.80임

`ab-srm`은 두 그룹 이상의 관측 건수를 `--observed`에 `그룹=건수` 형식으로 받아 배정 비율을 진단함
관측 건수는 사용자 등 실험의 노출 단위를 그룹별로 집계한 0 이상의 정수임
`--expected`를 생략하면 동일 배정을 가정함 계획 배정이 다르면 관측과 같은 그룹 이름에 양의 비중 또는 비례 가중치를 지정함
그룹별 관측·기대 건수와 카이제곱 통계량, 자유도, p값을 표시함 p값이 `--alpha`보다 작으면 불일치를 감지하며 기본 유의수준은 0.001임

`ab-cuped`는 무작위 배정 단위당 한 행인 CSV에서 결과값, 사전 지표, 배정 열을 읽음
기본 열 이름은 각각 `outcome`, `pre_period_metric`, `treatment`이며 배정값은 대조군 0 또는 처치군 1임
결과값이나 사전 지표가 유한하지 않은 행은 함께 제외함 각 그룹에 유효한 행이 두 개 이상 필요함
처치군에서 대조군을 뺀 보정 전·후 효과, 보정 효과의 Welch 신뢰구간, p값, 분산 감소율과 표본 수를 표시함 `--alpha`의 기본값은 0.05임

`causal --analysis did`와 `causal --analysis psm`은 선택한 분석 하나를 실행함 선택한 분석에 CSV를 지정하면 그 CSV로 분석함
`--analysis`를 생략하거나 `both`를 지정하면 DiD에 이어 PSM을 실행함 단독 실행에 다른 분석의 입력·설정·저장 옵션을 함께 지정하면 데이터를 읽기 전에 인수 오류를 표시함

`causal --input-did-csv PATH`는 DiD에 필요한 열을 갖춘 CSV를 읽으며 한 행은 결과 관측치 하나임
기본 열은 결과 `amount`, 처치 `treat`, 시기 `post`임 `--input-did-cols OUTCOME TREATMENT POST`로 입력 CSV의 열을 지정함 처치는 대조군 0과 처치군 1, 시기는 사전 0과 사후 1임
선택한 열 이름은 원본 헤더에 한 번씩 있어야 함 `--did-covariate`는 같은 열을 반복해서 지정할 수 있으며 요청 순서와 반복을 회귀에 반영함
결과·처치·시기 중 하나가 결측인 관측치는 제외함 남은 행의 결과와 선택한 공변량은 유한한 실수여야 하며 처치군과 대조군에서 사전·사후 관측치가 모두 필요함
CSV를 지정하면 입력 열에서 처치와 시기를 읽고 요청한 공변량도 그대로 사용함 화면과 저장하는 DiD 값은 결과 열의 단위를 사용하며 샘플의 단위는 원임

`causal --output-did-groups-csv PATH`는 결측 제거 후의 DiD 관측 수와 결과 평균을 새 CSV에 저장함
열은 `group`, `period`, `observation_count`, `mean_outcome` 순서임 처치군(`treated`) 사전(`pre`)·사후(`post`), 대조군(`control`) 사전·사후 순서로 기록함
Python에서는 `DiDResult.group_summary_df`에서 같은 표를 읽음 평균은 기존 결과의 단위와 정밀도를 사용하며 미제공 관측 수는 결측값임 CSV에서는 결측값을 빈 필드로 저장함

`causal --export-did-estimate-csv PATH`는 DiD 효과 추정치와 추론을 한 행으로 저장함 `used_fallback`이 `True`이면 집단 평균의 단순 이중차분 추정치임
열은 `treatment_effect_estimate`, `used_fallback`, `standard_error`, `t_stat`, `p_value`, `ci_95_lower`, `ci_95_upper`, `residual_degrees_of_freedom`, `is_statistically_significant`, `hypothesis_test_available`, `inference_available`, `hypothesis_test_unavailable_reason`, `confidence_interval_unavailable_reason` 순서임
검정 불가 시 표준오차·t 통계량·p값·유의성 판정을 빈 필드로 저장함 신뢰구간 불가 시 두 경계를 빈 필드로 저장하며 검정 결과가 있으면 함께 기록함
Python에서는 `DiDResult.estimate_summary_df`에서 같은 표를 읽음 추정치, 표준오차와 신뢰구간은 기존 결과의 정밀도와 단위를 사용함 계산된 t 통계량의 무한대는 그대로 기록함

`causal --input-psm-csv PATH`는 관측 대상당 한 행인 CSV를 읽음 기본 결과·처치 열은 `total_spend`와 `treated`이며 `--input-psm-cols OUTCOME TREATMENT`로 지정할 수 있음
처치 전에 측정한 공변량을 사용하며 기본 열은 `tx_count`와 `is_pro`임 `--input-psm-covariate COLUMN`을 지정하면 기본 목록을 대체하며 여러 번 지정해 공변량을 원하는 순서로 전달함
선택한 각 열은 원본 헤더에 한 번씩 있어야 하며 결과·처치·공변량은 서로 다른 열을 사용함 결측 행을 제외한 뒤 대조군 0과 처치군 1이 모두 필요하며 처치에 불리언도 사용할 수 있음 공변량은 유한한 실수 또는 불리언이어야 함
ATT의 화면 표시와 CSV 값은 결과 열의 단위를 사용하며 샘플의 단위는 원임 각 분석은 해당 CSV 경로를 생략하면 샘플 사용자·거래 데이터를 사용함 두 경로를 지정하면 각 분석에 해당 CSV를 사용함
채택 쌍이 0개여서 매칭 전 진단이 제공되는 경우에도 결측으로 제외한 행 수와 결측 제거 후 처치군·대조군 입력 행 수를 화면에 표시함
매칭 후 성향점수 분포·공통 구간·포함 비율, 채택 쌍 거리 요약 또는 매칭 전후 비교의 화면 표시나 CSV 저장만 요청해도 채택 쌍이 0개면 같은 입력 건수를 표시한 뒤 매칭 오류와 상태 코드 1을 반환함
Python에서는 성공 결과와 `PSMNoMatchedPairsError`의 `pre_match_counts_df`에서 같은 세 건수를 한 행으로 읽음
열은 `dropped_rows`, `n_treated_before_matching`, `n_control_before_matching` 순서이며 결측을 허용하는 `Int64`로 제공함 미제공 값은 `pd.NA`이며 0건은 0으로 표시함
`causal --new-psm-input-counts-csv PATH`는 같은 세 열을 한 행의 새 CSV로 저장함 미제공 값은 빈 필드임
이 저장 옵션만 지정한 경우에도 채택 쌍이 0개면 입력 건수 표를 저장한 뒤 매칭 오류와 상태 코드 1을 반환함 Python에서는 `include_pre_match_counts_on_failure=True`로 같은 진단 오류를 요청함

`causal --write-psm-balance-csv PATH`는 PSM의 반올림 전 SMD와 균형 판정을 공변량 요청 순서대로 새 CSV에 저장함
열은 `feature`, `smd_pre_matching`, `smd_post_matching`, `balanced`, `smd_balance_threshold` 순서임 유한하지 않은 SMD는 빈 필드임
Python에서는 적합 결과의 `covariate_balance_details_df`에서 같은 표를 읽음 반올림 전 SMD를 제공하지 않는 기존 결과에서는 `None`임

`causal --save-psm-matching-csv PATH`는 PSM의 처치군 평균 처치 효과(ATT)와 매칭 진단을 한 행으로 저장함 Python에서는 `PSMResult.matching_summary_df`에서 같은 표를 읽음
열은 `att`, `p_value`, `hypothesis_test_available`, `hypothesis_test_unavailable_reason`, `n_treated_before_matching`, `n_control_before_matching`, `n_treated_matched`, `n_control_matched`, `n_unique_matched_controls`, `control_rows_reused`, `applied_caliper`, `max_matched_distance`, `dropped_rows` 순서임
ATT와 p값은 기존 결과의 정밀도를 사용함 검정 불가 시 p값을 빈 필드로 남김 `control_rows_reused`가 `True`이면 p값은 쌍별 차이의 독립을 가정한 참고값임
화면과 CSV는 결과의 `hypothesis_test_available`을 사용함 검정 불가 사유가 없고 p값이 유한할 때만 참임 화면에서는 검정 불가 사유를 표시하며 사유가 없는 비유한 p값은 `계산 불가`로 표시함
매칭 전 건수는 결측 제거 후의 집단별 입력 행 수이며 `dropped_rows`는 결측으로 제외한 행 수임 매칭 후 건수에는 재사용된 대조군 행을 쌍마다 집계함 기존 결과의 미제공 진단과 거리 제한 미적용 값은 빈 필드임
채택 쌍이 0개면 `--write-psm-balance-csv`나 `--save-psm-matching-csv`만 요청한 경우에도 결측으로 제외한 행 수와 매칭 전 처치군·대조군 행 수를 표시한 뒤 매칭 오류와 상태 코드 1을 반환함 두 CSV는 매칭에 성공한 경우에 저장함

`causal --psm-pairs-csv PATH`는 실제 채택한 쌍을 처치군 입력 순서대로 저장함 열은 `treated_row_position`, `control_row_position`, `propensity_distance` 순서임 재사용된 대조군은 해당하는 쌍마다 나타나며 성향점수 거리는 반올림 없이 기록함
행 위치는 결측을 제외하기 전 PSM 입력 프레임에서 0부터 시작함 관측치 CSV에서는 읽힌 데이터 행의 순서이며 샘플에서는 사용자별 집계·결합을 마친 입력의 순서임
Python에서는 `CausalInferenceEngine.propensity_score_matching`에 `include_matched_pairs=True`를 넘겨 `PSMResult.matched_pairs_df`에서 같은 표를 읽음 옵션을 생략한 결과에는 `None`임

`causal --psm-reuse-csv PATH`는 채택한 쌍에서 매칭에 사용된 대조군 행마다 사용 횟수를 집계해 원본 행 위치 오름차순으로 저장함 열은 `control_row_position`, `match_count` 순서이며 한 번만 사용된 행도 포함함 행 위치 기준은 매칭 쌍 CSV와 같음
Python에서는 `include_matched_pairs=True`로 적합한 결과의 `PSMResult.control_match_counts_df`에서 같은 표를 읽음 쌍 표 없이 생성한 결과에서는 `None`임

`causal --psm-ess`는 두 번 이상 매칭된 대조군 행 수, 한 행의 최대 매칭 횟수와 대조군의 Kish 유효 표본 크기를 고유 대조군 수와 함께 표시함
채택한 쌍에서 각 대조군 행의 매칭 횟수를 가중치 `w`로 사용해 `(Σw)² / Σ(w²)`를 계산하며 사용 횟수가 고르면 유효 표본 크기는 고유 대조군 수와 같음
Python에서는 `include_matched_pairs=True`로 적합한 뒤 `PSMResult.control_reuse_summary`의 `n_unique_matched_controls`, `n_reused_controls`, `max_matches_per_control`, `kish_effective_sample_size`를 읽음 채택한 쌍 정보가 없으면 `None`임
`PSMControlReuseSummary.from_match_counts(counts)`는 이미 얻은 `control_match_counts_df` 표로 같은 요약을 계산함 표가 없거나 비어 있으면 `None`임
`PSMControlReuseSummary.to_frame()`은 이 네 값을 같은 순서의 열로 담은 한 행 표를 반환함
`causal --psm-kish-summary-csv PATH`는 경로만 지정해도 채택 쌍을 요청하고 같은 표를 새 CSV에 저장함 유효 표본 크기는 계산 정밀도를 사용함 화면에도 표시하려면 `--psm-ess`를 함께 지정함
대조군별 매칭 횟수 CSV를 함께 지정하면 그다음에 재사용 요약을 저장함 채택 쌍이 0개면 요청한 매칭 전 진단을 저장하고 기존 매칭 오류로 종료함
채택 쌍이 0개일 때 `--psm-pairs-csv`, `--psm-reuse-csv`, `--psm-ess`, `--psm-kish-summary-csv` 중 하나만 요청해도 결측 제외 행 수와 결측 제거 후 집단별 행 수를 표시한 뒤 매칭 오류로 종료함

`causal --psm-unmatched-csv PATH`는 결측 제거를 통과했으나 거리 제한에 걸린 처치군 행을 입력 순서대로 저장함 열은 `treated_row_position`, `nearest_control_distance` 순서임 행 위치는 결측 제거 전 PSM 입력의 0부터 시작하는 위치이며 거리는 가장 가까운 대조군과의 성향점수 거리임
거리 제한으로 제외된 행이 없으면 헤더만 저장함 채택한 쌍이 하나도 없으면 요청한 미매칭 CSV를 저장하고 매칭 오류와 저장 경로를 표시한 뒤 상태 코드 1로 종료함
Python에서는 `include_unmatched_treated=True`를 넘겨 `PSMResult.unmatched_treated_df`에서 같은 표를 읽음 채택한 쌍이 없으면 `ValueError`의 하위 유형인 `PSMNoMatchedPairsError.unmatched_treated_df`에서 읽음 옵션을 생략한 성공 결과에서는 `None`임

`causal --psm-distance-grid DISTANCE ...`는 한 번의 최근접 탐색에서 얻은 거리로 후보별 처치군 통과 건수와 비율을 비교함 후보는 유한한 0 이상이며 경계를 포함하고 요청 순서와 반복을 유지함 통과율의 분모는 결측 제거 후 처치군 수임
실제 매칭은 `--psm-caliper` 또는 `--psm-no-caliper` 설정을 사용함 실제 채택 쌍이 0개면 비교표와 매칭 오류를 표시한 뒤 상태 코드 1로 종료함
Python에서는 `caliper_candidates`에 시퀀스나 1차원 NumPy 배열을 넘겨 `PSMResult.caliper_coverage_df`에서 `caliper`, `n_treated_before_matching`, `n_treated_within_caliper`, `treated_coverage` 순서의 표를 읽음 비율은 0부터 1 사이이며 후보가 없으면 `None`임 채택 쌍이 0개면 `PSMNoMatchedPairsError.caliper_coverage_df`에서 읽음
엔진이 `PSMNoMatchedPairsError`를 발생시키면 `applied_caliper`에서 실제 적용한 제한값을 입력 자료형과 정밀도 그대로 읽을 수 있음
같은 오류의 `dropped_rows`는 결과·처치·공변량 열 중 하나라도 결측이어서 제외한 입력 행 수임 제외한 행이 없으면 0이고 오류를 직접 생성할 때 생략하면 `None`임
`--psm-grid-csv PATH`는 `--psm-distance-grid`와 함께 지정해 같은 표를 열 순서대로 저장함 후보의 순서와 반복을 유지하며 비율은 0부터 1 사이 값으로 기록함 채택 쌍이 0개여도 요청한 미매칭 CSV와 후보 비교 CSV를 순서대로 저장한 뒤 매칭 오류로 종료함

`causal --psm-within-pair-distance-summary`는 채택한 각 쌍의 성향점수 거리에서 쌍 수, 최솟값, 사분위수와 최댓값을 한 행으로 표시함
사분위수는 선형 보간으로 계산하며 화면과 Python 결과는 계산 정밀도를 보존함
Python에서는 `include_matched_distance_summary=True`를 지정해 `PSMResult.matched_distance_summary_df`에서 표를 읽음 옵션을 생략하면 `None`임
열은 `n_matched_pairs`, `min_distance`, `q25_distance`, `median_distance`, `q75_distance`, `max_distance` 순서임
`--report-psm-distance-summary-csv PATH`는 같은 표를 같은 열 순서와 계산 정밀도로 새 CSV에 저장함 화면에도 표시하려면 `--psm-within-pair-distance-summary`를 함께 지정함
거리 요약 CSV는 채택 쌍이 있는 경우에 생성함 채택 쌍이 0개면 요청한 매칭 전 진단을 저장하고 기존 매칭 오류와 상태 코드 1을 반환함

`causal --psm-overlap-interval`은 결측 제거 후 매칭 전 처치군·대조군의 성향점수 관측 범위가 겹치는 구간과 각 집단에서 구간에 드는 행 수를 표시함 양 끝을 포함하며 겹치는 범위가 없으면 구간은 없음이고 두 건수는 0임
`causal --analysis psm --psm-view-support-coverage`는 공통 구간과 집단별 포함 건수/전체 관측 수, 소수 둘째 자리 백분율을 표시함 이 옵션만 지정해도 공통 구간을 계산하며 비율이 결측이면 `계산 불가`로 표시함 채택 쌍이 0개여도 진단을 표시한 뒤 기존 매칭 오류로 종료함
Python에서는 `include_support_interval=True`로 적합해 `PSMResult.common_support`의 `bounds`, `treated_in_interval`, `control_in_interval`을 읽음 채택 쌍이 0개면 `PSMNoMatchedPairsError.common_support`에서 같은 진단을 읽으며 CLI는 요청한 진단을 표시하고 매칭 오류로 종료함
성공 결과와 `PSMNoMatchedPairsError`의 `common_support_coverage_df`는 공통 구간의 네 열 뒤에 `treated_observed_count`, `control_observed_count`, `treated_in_interval_rate`, `control_in_interval_rate`를 추가한 한 행 표임
비율은 결측 제거 후 매칭 전 집단별 관측 수를 분모로 쓰는 0~1 값임 분모가 0이면 해당 비율은 결측값이며 공통 구간 진단이나 집단 크기 기록이 없으면 `None`임
`--psm-interval-csv PATH`는 공통 구간 결과의 `to_frame()` 표를 새 CSV에 저장함 화면에도 표시하려면 `--psm-overlap-interval`을 함께 지정함
이중 강건 분석과 같은 `lower_bound`, `upper_bound`, `treated_in_interval`, `control_in_interval` 순서의 한 행을 저장함 구간이 없으면 경계는 빈 필드이고 두 건수는 0임
`--csv-psm-support-coverage PATH`는 경로만 지정해도 공통 구간을 계산해 `common_support_coverage_df`의 한 행을 새 CSV에 저장함 비율은 0~1 값이며 결측 경계와 비율은 빈 필드임 두 CSV를 요청하면 공통 구간 다음에 포함 비율표를 저장함
채택 쌍이 0개면 요청한 미매칭 표, 거리 제한 후보 비교표, 공통 구간과 포함 비율표를 같은 순서로 저장하고 기존 매칭 오류와 상태 코드 1을 반환함

`causal --analysis psm --view-psm-matched-support-interval`은 채택 쌍의 공통 구간과 집단별 포함 관측 수를 표시함 채택 쌍이 0개면 요청한 매칭 전 진단과 기존 매칭 오류를 표시함
Python에서 `include_matched_support_interval=True`를 지정하면 `PSMResult.matched_common_support`에 채택 쌍의 성향점수 공통 구간과 집단별 포함 수를 받음 반올림 전 점수를 사용하고 경계 양 끝을 포함하며 재사용된 대조군은 쌍마다 집계함
요청을 생략하면 `None`임 구간이 겹치지 않으면 `bounds`가 `None`이고 두 건수는 0임 `to_frame()`은 매칭 전 진단과 같은 네 열을 반환함
`PSMResult.matched_common_support_coverage_df`는 같은 구간을 매칭 전 포함 비율표와 같은 여덟 열로 반환함 각 비율의 분모는 해당 집단의 매칭 참여 건수이며 재사용된 대조군을 쌍마다 셈 분모가 0이면 비율은 결측값이며 진단이나 집단 크기 기록이 없으면 `None`임
`causal --analysis psm --list-psm-matched-support-coverage`는 옵션만으로 매칭 후 공통 구간을 요청하고 집단별 포함 건수/전체 건수와 소수 둘째 자리 백분율을 표시함 비율이 결측이면 `계산 불가`임 채택 쌍이 0개면 요청한 매칭 전 진단과 기존 매칭 오류를 표시함
`include_support_interval=True`와 `include_matched_support_interval=True`를 함께 지정하면 `PSMResult.common_support_comparison_df`에서 두 단계를 비교함 공통 구간의 네 열 앞에 `stage`를 두고 `before_matching`, `matched_pairs` 순으로 반환함 두 진단 중 하나라도 기록이 없으면 `None`임
같은 옵션으로 얻는 `PSMResult.common_support_coverage_comparison_df`는 `stage`와 기존 포함 비율표의 여덟 열을 같은 단계 순서로 반환함
각 집단의 분모는 매칭 전에는 결측 제거 후 관측 수이고 매칭 후에는 매칭 참여 건수임 재사용된 대조군은 쌍마다 세며 비율은 0~1 값임
분모가 0이면 해당 비율은 결측값임 어느 한 단계의 진단이나 집단 크기 기록이 없으면 `None`임
`causal --analysis psm --print-psm-support-comparison`은 두 진단을 함께 요청해 매칭 전과 채택 쌍의 구간 및 집단별 포함 건수를 한 표에 표시함 겹치는 구간이 없으면 `없음`과 0건을 표시하며 채택 쌍이 0개면 비교표 누락 안내와 기존 매칭 오류를 표시함
`causal --analysis psm --tabulate-psm-support-coverage`는 옵션 하나로 두 구간을 요청해 매칭 전과 채택 쌍의 집단별 포함 건수/전체 건수와 소수 둘째 자리 백분율을 비교함
겹치는 구간이 없으면 `없음`으로, 결측 비율은 `계산 불가`로 표시함 채택 쌍이 0개면 비교표 누락을 안내하고 요청한 매칭 전 진단과 기존 매칭 오류를 표시함
`--matched-psm-support-interval-csv PATH`는 경로만 지정해도 매칭 후 공통 구간을 계산하고 같은 네 열의 한 행을 새 CSV에 저장함 구간이 겹치지 않으면 경계는 빈 필드임 채택 쌍이 0개면 요청한 매칭 전 진단을 저장한 뒤 기존 매칭 오류와 상태 코드 1을 반환함
`--generate-psm-matched-support-coverage-csv PATH`는 경로만 지정해도 매칭 후 공통 구간을 요청하고 `matched_common_support_coverage_df`의 여덟 열을 새 CSV에 저장함 비율은 0~1 값이며 결측 경계와 비율은 빈 필드임 채택 쌍이 0개면 요청한 매칭 전 진단을 저장한 뒤 기존 매칭 오류로 종료함
`--before-after-psm-support-csv PATH`는 경로만 지정해도 두 공통 구간을 요청해 `common_support_comparison_df`의 두 행을 새 CSV에 저장함 겹치는 구간이 없는 단계는 경계가 빈 필드이고 포함 건수는 0임 채택 쌍이 0개면 요청한 매칭 전 진단을 저장한 뒤 기존 매칭 오류로 종료함
`--keep-psm-support-coverage-comparison-csv PATH`는 경로만 지정해도 두 공통 구간을 요청하고 `common_support_coverage_comparison_df`의 아홉 열을 새 CSV에 저장함 단계는 `before_matching`, `matched_pairs` 순서이고 비율은 0~1 값임
결측 경계와 비율은 빈 필드임 두 비교 CSV를 함께 요청하면 구간·건수 비교표 다음에 포함 비율 비교표를 저장함 채택 쌍이 0개면 요청한 매칭 전 진단을 저장한 뒤 기존 매칭 오류로 종료함

`causal --psm-fitted-distribution`은 결측 제거 후 매칭 전 성향점수를 처치군과 대조군 순서로 요약함
열은 이중 강건 분석의 분포 표와 같은 `Group`, `Count`, `Min_PS`, `Q25_PS`, `Median_PS`, `Q75_PS`, `Max_PS` 순서이며 점수 통계량은 소수점 넷째 자리로 반올림함
Python에서는 `include_propensity_distribution=True`를 지정해 `PSMResult.propensity_distribution_df`에서 표를 읽음 옵션을 생략하면 `None`임
채택 쌍이 0개면 `PSMNoMatchedPairsError.propensity_distribution_df`에서 표를 읽으며 CLI는 요청한 표를 표시한 뒤 매칭 오류와 상태 코드 1을 반환함
`--psm-quantiles-csv PATH`는 같은 분포 표를 새 CSV에 저장함 화면에도 표시하려면 `--psm-fitted-distribution`을 함께 지정함
채택 쌍이 0개여도 요청한 다른 진단에 이어 같은 열과 집단 순서로 분포 표를 저장한 뒤 매칭 오류로 종료함

`causal --psm-matched-distribution`은 채택한 쌍에 포함된 성향점수를 매칭 전 분포와 같은 열과 반올림 규칙으로 요약해 표시함
두 집단의 `Count`는 각각 채택 쌍 수임 같은 대조군 행을 여러 쌍에 사용하면 그 점수도 쌍마다 집계함
Python에서는 `include_matched_propensity_distribution=True`를 지정해 `PSMResult.matched_propensity_distribution_df`에서 표를 읽음 옵션을 생략하면 `None`임
`include_propensity_distribution=True`와 `include_matched_propensity_distribution=True`를 함께 지정하면 `PSMResult.propensity_distribution_comparison_df`에서 두 분포를 한 표로 읽음 기존 일곱 열 앞에 `stage`를 두고 `before_matching`, `matched_pairs` 순으로 담으며 각 단계의 관측 수와 요약값을 그대로 사용함 두 분포 중 하나라도 없으면 `None`임
`causal --analysis psm --psm-before-after-distribution`은 이 옵션만으로 두 분포를 요청하며 같은 비교표를 화면에 표시함 채택 쌍이 0개면 비교표 누락을 안내한 뒤 기존 매칭 오류로 종료함
`--psm-after-matching-quantiles-csv PATH`는 같은 표를 새 CSV에 저장함 화면에도 표시하려면 `--psm-matched-distribution`을 함께 지정함
`--persist-psm-distribution-comparison-csv PATH`는 경로만 지정해도 두 분포를 요청하고 `propensity_distribution_comparison_df`의 열 순서와 값으로 새 CSV를 저장함 화면에도 표시하려면 `--psm-before-after-distribution`을 함께 지정함
매칭 후 분포와 전후 비교 CSV는 채택 쌍이 있는 경우에 생성함 채택 쌍이 0개면 요청한 매칭 전 진단을 저장하고 기존 매칭 오류와 상태 코드 1을 반환함

여러 CSV를 함께 요청할 때는 서로 다른 새 경로를 지정함 선택한 분석이 성공하면 요청한 파일을 DiD 집단 요약, PSM 균형, DiD 추정치, PSM 매칭 요약, PSM 매칭 쌍, PSM 대조군별 매칭 횟수, PSM 대조군 재사용 요약, PSM 미매칭 처치군, PSM 매칭 전 입력 건수, PSM 거리 제한 후보 비교, PSM 매칭 전 공통 구간, PSM 매칭 전 공통 구간 포함 비율, PSM 매칭 전 집단별 성향점수 분포, PSM 매칭 후 공통 구간, PSM 매칭 후 공통 구간 포함 비율, PSM 전후 공통 구간 비교, PSM 전후 공통 구간 포함 비율 비교, PSM 매칭 후 집단별 성향점수 분포, PSM 전후 분포 비교, PSM 채택 쌍별 거리 요약 순서로 저장함

`doubly-robust`는 경로를 생략하면 합성 예제를 실행하고, CSV 경로를 지정하면 관측 대상당 한 행을 읽음
처치와 결과의 기본 열 이름은 `treatment`와 `subsequent_ltv`임 공변량 기본 열은 `prior_spend`, `tenure_months`, `weekly_active_days`, `support_tickets`이며 `--covariate-cols` 다음에 원하는 사전 공변량 열 이름을 나열할 수 있음
선택한 각 열 이름은 CSV 원본 헤더에 한 번씩 나타나야 함
`causal`과 `doubly-robust`는 헤더 확인 전에 얻은 파일 상태를 헤더나 본문 읽기가 실패한 뒤에도 대조함 읽는 동안 경로가 사라지거나 상태가 달라지면 파일 변경을 CSV 입력 오류로 표시함
처치 열은 대조군 0과 처치군 1을 모두 포함해야 함 결과와 공변량은 유한한 실수여야 함
결과값, 효과 추정치와 신뢰구간의 단위는 만 원임 CLI는 최종 진단과 시사점 앞에도 단위를 표시함
`--output-csv`는 단순 평균 차이, 회귀 보정, 정규화 IPTW, AIPW의 비교 결과를 새 CSV에 저장함
`estimator`, `estimate`, `ci_95_lower`, `ci_95_upper`, `p_value`, `amount_unit` 순으로 저장함 추정치와 신뢰구간은 만 원 단위이며 `amount_unit`은 `10000 KRW`임 계산되지 않은 신뢰구간이나 p값은 빈 필드로 저장함
Python에서는 적합 결과의 `comparison.to_frame(amount_unit=...)`으로 같은 표를 읽음 추정치와 신뢰구간은 결과값의 단위를 유지하며 지정한 이름을 `amount_unit` 열에 기록함 이름을 생략하면 해당 열은 결측값임
`DoublyRobustResult.aipw_significance`의 `p_value`, `ci_95`, `significance_level`에서 AIPW 유의성 판정에 쓰인 반올림 전 양측 p값, 95% 신뢰구간, 유의수준을 읽음
`is_statistically_significant`는 p값이 유의수준 0.05 미만이고 신뢰구간이 0을 제외할 때 참임 판정 수치가 기록되지 않은 결과의 `aipw_significance`는 `None`임
`AIPWSignificance.p_value_below_significance_level`과 `confidence_interval_excludes_zero`에서 각 조건의 충족 여부를 읽음 p값이 유의수준과 같거나 신뢰구간의 한쪽 끝이 0이면 해당 조건은 거짓임
`AIPWSignificance.to_frame(amount_unit=...)`은 판정 근거를 `p_value`, `ci_95_lower`, `ci_95_upper`, `significance_level`, `is_statistically_significant`, `amount_unit` 순서의 한 행으로 반환함
`to_frame(include_conditions=True)`를 사용하면 `p_value_below_significance_level`과 `confidence_interval_excludes_zero`를 같은 행의 마지막 두 불리언 열로 읽음
신뢰구간은 결과 변수의 단위를 사용하고 단위 이름을 생략하면 `amount_unit`은 결측값임 `--save-aipw-significance-csv PATH`는 같은 표에 단위 `10000 KRW`를 지정해 새 CSV에 저장함
저장 경로와 `--with-aipw-conditions`를 함께 지정하면 기존 여섯 열 뒤에 `p_value_below_significance_level`과 `confidence_interval_excludes_zero`를 `True` 또는 `False`로 저장함
`--aipw-significance`는 추정량 비교표 아래에 판정 근거를 표시함 양측 p값과 95% 신뢰구간은 반올림 전 값이며 신뢰구간 단위는 만 원임 유의수준과 판정도 함께 표시함
판정 근거 표 아래에는 양측 p값의 유의수준 미만 여부와 95% 신뢰구간의 0 제외 여부를 각각 `충족` 또는 `미충족`으로 표시함
판정 근거가 없는 결과에서 저장을 요청하면 저장 경로와 함께 오류를 표시함
단순 평균 차이의 Welch 검정이 불가하면 `DoublyRobustResult.naive_welch_test_unavailable`에서 원인을 읽음 p값이 유한하면 `None`임
`reason`이 `insufficient_group_size`이면 `undersized_groups`에 관측값이 두 개 미만인 집단의 이름과 관측 수를 `treated`, `control` 순서로 담음
두 집단이 최소 표본 수를 충족한 상태에서 p값이 유한하지 않으면 원인은 `nonfinite_p_value`이며 `undersized_groups`는 빈 튜플임
Python에서는 `DoublyRobustResult.naive_welch_test_df`에서 검정 요약을 한 행으로 읽음 `--write-welch-test-csv PATH`는 같은 표를 새 CSV에 저장함
열은 `treated_count`, `control_count`, `p_value`, `unavailable_reason` 순서임 p값이 유한하면 비교표의 p값을 기록하고 원인 필드를 비움 계산 불가이면 p값을 비우고 원인 코드를 기록함
`--clip-bounds LOWER UPPER`는 합성 예제와 CSV 분석에서 성향점수의 하한과 상한을 지정함 기본값은 `0.02 0.98`임
두 경계는 `0 <= LOWER <= UPPER <= 1`을 만족하는 유한한 값임 클리핑을 적용한 점수는 0보다 크고 1보다 작아야 하며 AIPW·IPTW 가중치 계산과 공통 지지 진단에 사용함
0이 아닌 경계값이 실수 변환에서 0이 되면 입력 오류를 표시함
Python에서는 `DoublyRobustResult.applied_clip_bounds`에서 실제 적용한 하한과 상한을 읽음 경계 기록이 없는 결과는 `None`을 반환함
`--raw-overlap`은 기본 공통 지지 표 다음에 클리핑 전 성향점수의 집단별 분포를 같은 열로 표시함 Python에서는 `fit(..., include_raw_overlap=True)`의 결과에서 `raw_propensity_overlap_df`를 읽음
`--overlap-comparison`은 기본 분포 표 자리에 클리핑 전후 분포 비교표를 표시함 이 옵션만 지정해도 클리핑 전 분포를 함께 기록하며 `--raw-overlap`을 함께 지정하면 클리핑 전 개별 표도 표시함
`DoublyRobustResult.propensity_overlap_comparison_df`는 두 분포의 집단별 관측 수와 점수 요약을 `stage` 열과 함께 한 표로 제공함 단계는 `raw`, `clipped` 순서이며 각 단계는 처치군, 대조군 순서임 클리핑 전 분포 기록이 없으면 `None`임
`--support-interval`은 반올림 전 성향점수에서 두 집단의 클리핑 전 관측 범위가 겹치는 구간과 집단별 포함 건수를 표시함 양 끝을 포함하며 공통 구간이 없으면 두 건수는 0임
Python에서는 `fit(..., include_support_interval=True)`의 결과에서 `raw_common_support`를 읽음 `bounds`에 구간의 양 끝을, `treated_in_interval`과 `control_in_interval`에 집단별 건수를 반환함
`--post-clip-support-interval`은 가중치 계산에 쓰는 클리핑 후 성향점수의 관측 범위가 겹치는 구간과 집단별 포함 건수를 표시함 같은 경계 포함 규칙을 적용함
Python에서는 `fit(..., include_clipped_support_interval=True)`의 결과에서 `clipped_common_support`를 읽음 옵션을 생략하면 `None`임
`--view-support-comparison`은 클리핑 전후 공통 구간과 처치군·대조군 포함 건수를 한 표에 표시함 공통 구간이 없는 단계는 `없음`과 두 건수 0으로 표시함
`--group-support-coverage`는 두 단계의 공통 구간과 각 집단의 포함 건수, 전체 관측 수 및 소수 둘째 자리 백분율을 표시함 비율이 결측이면 `계산 불가`로 표시함
Python에서 공통 구간을 표로 읽을 때는 `PropensityCommonSupport.to_frame()`을 사용함 이중 강건 분석과 PSM의 CSV는 같은 한 행 표를 사용함
`fit(..., include_support_interval=True, include_clipped_support_interval=True)`의 `common_support_comparison_df`는 공통 구간 표의 네 열 앞에 `stage`를 추가해 `raw`, `clipped` 순서의 두 행을 반환함
어느 한 단계의 진단 기록이 없으면 `None`임 공통 구간이 없는 단계는 경계를 비우고 집단별 포함 건수를 0으로 기록함
`common_support_coverage_df`는 같은 비교표 뒤에 `treated_observed_count`, `control_observed_count`, `treated_in_interval_rate`, `control_in_interval_rate`를 추가함
각 비율은 단계별 포함 건수를 해당 집단의 전체 관측 수로 나눈 0~1 값임 분모가 0이면 비율은 결측값이고 어느 한 단계의 진단 기록이 없으면 표는 `None`임
`--iptw-ess`는 클리핑 이후 성향점수로 만든 정규화 IPTW 가중치에서 집단별 Kish 유효 표본 크기 `(Σw)² / Σ(w²)`를 계산해 관측 수와 함께 표시함
Python에서는 `fit(..., include_iptw_ess=True)`의 결과에서 `iptw_effective_sample_sizes`의 `treated`와 `control` 값을 읽음
`DoublyRobustResult.iptw_effective_sample_sizes_df`는 같은 값과 집단별 관측 수를 CSV와 같은 형식으로 반환함 진단을 생략하면 `None`임
`--balance`는 공변량별로 정규화 IPTW 가중 전후의 표준화 평균 차이(SMD)를 표시함
각 SMD는 처치군에서 대조군을 뺀 평균 차이를 가중 전 두 집단의 모분산 평균의 제곱근으로 나눈 값임
기준 표준편차와 평균 차이가 모두 0이면 SMD는 0임 유한한 SMD를 구할 수 없으면 화면에 `계산 불가`로 표시함
Python에서는 `fit(..., include_iptw_balance=True)`의 결과에서 `iptw_covariate_balance_df`를 읽음
표는 공변량 요청 순서대로 `feature`, `smd_before_weighting`, `smd_after_weighting` 열에 반올림 전 값을 담으며 계산 불가는 `NaN`임
`--max-abs-smd LIMIT`는 유한한 비음수 상한을 받아 가중 후 SMD 절댓값의 기준 이하, 초과, 계산 불가 건수를 표시함 기준과 같은 값은 기준 이하에 포함하며 반올림 전 SMD로 비교함
명시적으로 0을 지정할 수 있으며 0이 아닌 상한이 실수 변환에서 0이 되면 입력 오류를 표시함
같은 공변량을 여러 번 요청하면 각각 집계함 `--balance`를 함께 지정하면 공변량별 표의 `가중 후 판정` 열에 집계와 같은 판정을 표시함
Python에서는 `fit(..., include_iptw_balance=True)`의 결과에서 `iptw_balance_counts(max_abs_smd=0.1)`을 호출함 결과의 `within_threshold`, `above_threshold`, `unavailable`로 각각의 건수를 읽으며 균형 진단을 요청하지 않은 결과에서는 `None`을 반환함
`assess_iptw_balance(max_abs_smd=0.1)`의 `counts`는 같은 집계이며 `within_threshold_by_covariate`는 표의 행 순서대로 기준 이하 `True`, 초과 `False`, 계산 불가 `None`을 담음
`--show-clip-counts`는 클리핑 전 성향점수가 하한 미만 또는 상한 초과인 관측 수를 처치군과 대조군별로 표시함
`--display-clip-rates`는 같은 집단 순서로 전체 관측 수와 하한 미만·상한 초과 비율을 표시함 화면에서 비율은 소수 둘째 자리 백분율이며 결측값은 `계산 불가`로 표시함
`--write-overlap-csv`는 클리핑 후 성향점수의 집단별 분포를 새 CSV에 저장함 열은 `Group`, `Count`, `Min_PS`, `Q25_PS`, `Median_PS`, `Q75_PS`, `Max_PS` 순서임
`--write-clip-counts-csv`는 저장 옵션만 지정해도 관측 수를 집계함 `group`, `lower_bound`, `upper_bound`, `below_lower_count`, `above_upper_count` 순으로 저장하며 `group`은 `treated` 또는 `control`임
CLI 화면과 CSV는 적합 결과의 `propensity_clip_counts_df`를 함께 사용함 경계 기록이 없는 기존 결과는 입력 경계 또는 기본 경계로 표를 구성함
`--write-propensity-clip-rates-csv PATH`는 저장 옵션만으로 관측 수를 집계해 `propensity_clip_rates_df`를 새 CSV에 저장함 건수 표의 다섯 열 뒤에 `observed_count`, `below_lower_rate`, `above_upper_rate`를 담음
행은 처치군·대조군 순서이고 비율은 0~1 값임 결측 경계와 계산 불가 비율은 빈 필드로 저장함
`--write-raw-overlap-csv`는 클리핑 전 성향점수의 집단별 분포를 새 CSV에 저장함 `--write-overlap-csv`와 열 순서가 같으며 저장 옵션만 지정해도 분포를 계산함
`--write-distribution-comparison-csv PATH`는 저장 경로만 지정해도 클리핑 전후 분포를 계산해 새 CSV에 저장함 개별 분포의 일곱 열 앞에 `stage`를 두고 `raw`, `clipped` 순으로 기록함 각 단계의 처치군·대조군 행과 값은 `--overlap-comparison` 화면과 같음
`--write-support-interval-csv`는 화면 표시 옵션을 생략해도 클리핑 전 공통 구간 진단을 계산함 `lower_bound`, `upper_bound`, `treated_in_interval`, `control_in_interval`을 한 행에 저장함
`--export-clipped-support-interval-csv PATH`는 저장 경로만 지정해도 클리핑 후 공통 구간을 계산해 같은 열의 한 행을 저장함 화면에도 표시하려면 `--post-clip-support-interval`을 함께 지정함
공통 구간이 없으면 두 경계는 빈 필드이며 집단별 포함 건수는 0임
`--store-support-comparison-csv PATH`는 저장 경로만으로 전후 공통 구간을 함께 계산해 `common_support_comparison_df`의 두 행을 새 CSV에 저장함 단계 열은 `raw`, `clipped` 순서이며 공통 구간이 없으면 경계는 빈 필드이고 포함 건수는 0임
`--write-group-support-coverage-csv PATH`는 저장 경로만으로 전후 공통 구간을 계산하고 `common_support_coverage_df`의 아홉 열을 새 CSV에 저장함 포함 비율은 0~1 값이며 결측 경계와 비율은 빈 필드임
`--write-iptw-ess-csv`는 집단별 관측 수와 Kish 유효 표본 크기를 `group`, `observed_count`, `effective_sample_size` 열로 저장함 적합 결과의 표를 `treated`, `control` 행 순서로 저장하며 저장 옵션만 지정해도 진단을 계산함
`--write-balance-csv`는 저장 옵션만 지정해도 정규화 IPTW 공변량 균형을 계산함 `feature`, `smd_before_weighting`, `smd_after_weighting` 열에 공변량 요청 순서대로 반올림 전 SMD를 저장함 계산 불가 셀은 빈 필드임
`--write-assessment-csv`는 `--max-abs-smd LIMIT`와 함께 지정함 공변량 균형 CSV의 세 열에 적용한 상한 `max_abs_smd`와 판정 `balance_status`를 붙여 같은 공변량 순서로 저장함
판정은 기준 이하 `within_threshold`, 초과 `above_threshold`, 계산 불가 `unavailable`임 계산 불가 SMD는 빈 필드로 저장함
Python에서 `iptw_balance_report(max_abs_smd=0.1)`을 호출하면 결과의 `assessment_df`에서 같은 판정 표를, `assessment`에서 행별 판정과 집계를 읽음 균형 진단을 요청하지 않은 적합 결과에서는 `None`을 반환함
여러 CSV를 요청할 때는 서로 다른 새 경로를 지정함
추정량 비교표, 클리핑 후 공통 지지 표, 클리핑 관측 수, 클리핑 전 분포, 클리핑 전후 분포 비교표, 클리핑 전·후 공통 구간, IPTW 유효 표본 크기, IPTW 공변량 균형, IPTW 공변량 판정, Welch 검정 요약, AIPW 유의성 판정 근거, 클리핑 비율, 공통 구간 비교표, 공통 구간 포함 비율 순서로 요청한 파일을 저장함
Python에서는 `DoublyRobustEngine.fit(..., include_clip_counts=True)`의 결과에서 `propensity_clip_counts`를 읽음 `treated`와 `control`의 값은 각각 (하한 미만 관측 수, 상한 초과 관측 수)임
`DoublyRobustResult.propensity_clip_counts_df`는 같은 건수와 적용 경계를 CSV와 같은 열 순서로 반환함 건수나 경계 기록이 없으면 `None`임
`DoublyRobustResult.propensity_clip_rates_df`는 건수 표 뒤에 `observed_count`, `below_lower_rate`, `above_upper_rate` 열을 더함 각 비율은 해당 집단의 전체 관측 수를 분모로 쓰는 0~1 값임
클리핑 건수 기록이 없으면 `None`임 경계 기록이 없으면 경계 열을, 집단의 관측 수가 0이면 비율 열을 비움
Python API는 원본 DataFrame에서 공변량 이름마다 한 열을 선택함 단일 열을 여러 번 요청하면 지정한 순서와 횟수를 따름
공변량 하나를 지정할 때는 `covariate_cols=["prior_spend"]`처럼 이름을 목록에 담아 전달함

`ab-test --type continuous`는 CSV의 두 숫자 열을 독립 표본으로 비교함
`--file`에 CSV 경로를 지정하고 `--a-col`과 `--b-col`로 그룹별 열을 선택함 기본 열은 `control`과 `treatment`임
결측값을 각 그룹에서 따로 제외하며 그룹마다 3개 이상의 유한한 숫자가 필요함
유의성 판정의 기준은 `--alpha`임 평균 차이와 95% 근사 신뢰구간은 입력 지표의 원래 단위로 표시함

`drift`에 기준·현재 CSV 경로를 함께 지정하면 두 파일의 피처별 분포 변화를 진단함
`--features`로 비교할 열을 지정하며 한 기간에라도 없는 열을 요청하면 입력 오류임 생략하면 두 파일의 공통 열을 비교함 각 비교 열에 두 기간 모두 결측값을 제외한 관측값이 필요함
CLI의 `--features`에서 같은 열 이름을 여러 번 지정하면 처음 지정한 순서로 한 번만 평가함 Python API의 `feature_cols`는 문자열 열 이름 iterable로 받고 단일 문자열·비문자 요소·반복할 수 없는 값은 입력 오류로 거부함 한쪽에만 있는 열을 제외하고 반복 이름은 요청 횟수만큼 평가하며 공통 열이 없으면 입력 오류임
비교할 열의 원본 헤더 이름이 중복되면 해당 기간과 열 이름을 입력 오류에 표시함
기준 CSV에서 읽은 각 열의 dtype을 기준으로 수치형 열에는 PSI와 KS 검정을, 범주형 열에는 PSI와 카이제곱 검정을 사용함 boolean dtype 열은 범주형으로 평가함
`--psi-bins`로 수치형 PSI의 백분위 구간 수를 양의 정수로 지정함 기본값은 10이며 중복 경계는 합침
구간 수보다 경계가 하나 더 필요함 NumPy가 표현할 수 있는 경계 배열 크기를 넘기면 구간 수 입력 오류를 표시함
백분위 경계 계산 중 메모리 할당에 실패하면 요청한 구간 수를 오류에 표시함
히스토그램 집계 중 메모리 할당에 실패하면 중복 경계를 합친 뒤의 구간 수를 오류에 표시함
기준 표본이 상수인 경우처럼 서로 다른 백분위 경계가 두 개 미만이면 수치형 PSI는 `0`임 KS 검정과 선택형 Wasserstein 거리는 두 표본의 분포 차이를 진단함
`--show-psi-bin-count`를 지정하면 표와 CSV의 `PSI Bin Count` 열에 중복 경계를 합친 뒤의 수치형 구간 수를 표시함 구간이 없으면 `0`이며 범주형 행은 빈 값임
`--psi-epsilon`으로 수치형 PSI의 평활화 값을 유한한 0 이상의 수로 지정함 기본값은 `1e-4`임
`--psi-epsilon 0`은 평활화를 생략함 한 기간에만 관측값이 있는 구간이 있으면 PSI는 무한대임
CLI는 0보다 큰 입력이 float 변환 중 0으로 언더플로되면 평활화를 조용히 끄지 않고 인수 오류로 거부함
Python PSI API에서 float64 범위를 넘는 Python 정수 평활화 값은 `np.longdouble`로 계산하며 설치된 NumPy 부동소수점 범위에도 표현할 수 없는 값은 `DriftInputError`로 거부함
피처 등급과 경고는 반올림 전 PSI로 정함 요약표의 `p-value`는 해당 검정의 진단 결과임
전체 데이터셋 상태는 `CRITICAL_DRIFT` 피처가 하나라도 있거나 `MODERATE_DRIFT` 피처가 기준 건수 이상이면 드리프트 감지로 표시함
기준 건수는 평가 피처 수를 3으로 나눈 몫과 1 중 큰 값임
수치형 피처에 양의 무한대나 음의 무한대가 있으면 해당 기간과 피처를 입력 오류에 표시함
결측으로 부동소수점형이 된 수치형 열의 원문이 정수와 결측으로만 구성되면 큰 정수를 결측 허용 정수형으로 복원함
기준 CSV에서 수치형인 피처의 현재 CSV 열이 문자열로 읽히면 정수와 결측만 있는 큰 부호 없는 정수 열을 `UInt64`로 복원함
기준·현재 CSV의 본문을 모두 읽은 뒤 비교에 넘기기 직전에 두 파일을 헤더 읽기 전에 확보한 상태와 다시 대조함
헤더, 본문 또는 정수 복원용 원문 읽기가 실패해도 처음 확인한 파일 상태와 대조함 경로가 사라지거나 상태가 달라지면 해당 기간과 경로를 파일 변경 오류에 표시함
인수 없이 실행하면 기존 샘플 거래에서 2025년과 2026년의 `amount`, `plan`을 비교함
`--output-csv`로 샘플 또는 두 CSV의 피처별 요약을 새 UTF-8 CSV에 저장함 엔진 결과의 열 순서와 정밀도를 보존하며 터미널 표도 출력함
`summary_dataframe`은 표시용 PSI의 내림차순으로 정렬하며 같은 점수는 피처 평가 순서를 따름 `feature_reports`와 상태별 피처 목록은 입력 피처 평가 순서를 유지함
`--wasserstein`을 지정하면 표와 CSV의 `Wasserstein Distance` 열에 수치형 피처의 원래 단위 거리를 표시함 범주형 행의 거리 칸은 비어 있음
Python의 `DataDriftDetector.calculate_wasserstein_distance(reference_series, current_series, feature_name)`은 두 수치형 Series의 1차원 Wasserstein 거리를 입력 피처 단위로 반환함

`model-monitor`는 두 CSV에서 실제값과 양성 클래스 확률 열을 읽음
기본 열 이름은 `actual`과 `probability`이며 실제값은 0 또는 1, 확률은 0 이상 1 이하의 유한한 값이어야 함 선택한 숫자 열의 빈 필드, `NaN`, 양·음의 무한대, 숫자가 아닌 텍스트와 범위 밖 값은 허용하지 않음
`--actual-col`과 `--probability-col`은 현재 CSV의 열을 지정하며 기준 CSV의 기본 열 이름으로도 사용함
기준 CSV의 열 이름이 다르면 `--reference-actual-col`과 `--reference-probability-col`로 필요한 열을 따로 지정함
`--threshold`는 두 구간의 공통 분류 임계값이며 불리언이 아닌 유한한 Python/NumPy 수치 스칼라(정수형 포함)로 0 이상 1 이하의 값을 받음 비실수 값은 거부하며 기본값은 0.5임
범위·유한성 검증 오류는 `threshold`와 대응하는 `--threshold` 이름을 함께 표시함
Precision·Recall·F1은 확률이 임계값 이상이면 양성으로 판정해 계산하며 ROC AUC·Brier score·보정 오차는 원래 확률에서 계산함
`--calibration-bins`는 0부터 1까지의 확률 범위를 같은 너비로 나누는 구간 수임 양의 정수를 받으며 기본값은 10임
`calibration_bins`는 양의 Python/NumPy 정수로 지정하며 불리언과 실수는 거부함 비교 API는 공통 `threshold`와 `calibration_bins` 설정을 구간 데이터 평가 전에 검사하므로 해당 설정 오류에는 기준·현재 데이터 구간 오류 문맥을 붙이지 않음 각 단일 구간 API도 직접 호출될 때 같은 설정을 검사함
0 이하의 구간 수 오류에는 `calibration_bins`와 대응하는 `--calibration-bins` 이름을 함께 표시함 문자열 형식 오류는 argparse가 직접 옵션 오류로 거부함
구간 번호는 0부터 시작하며 각 구간은 하한을 포함하고 상한을 제외함 확률 1은 마지막 구간에 포함하고 표와 Python API에는 표본이 있는 구간만 반환함
평균 예측 확률, 관측 양성 비율, 절대 보정 오차, ECE와 MCE는 %가 아닌 0부터 1까지의 비율 값임 터미널 표는 부동소수점 값을 소수점 이하 네 자리로 표시하고 CSV에는 표시용 반올림을 적용하지 않음
기준·현재 구간에 같은 설정을 적용해 ECE와 MCE를 계산함
`--show-calibration-bins`를 지정하면 두 기간에서 표본이 있는 확률 구간의 경계, 표본 수, 평균 양성 확률, 관측 양성 비율과 절대 보정 오차를 각각 표시함
`--write-calibration-csv`로 같은 구간의 원값을 새 UTF-8 CSV에 저장함 `window` 열은 기준·현재 구간을 `reference`와 `current`로 구분함
요약 CSV와 보정 CSV를 함께 지정하면 서로 다른 새 경로에 이 순서로 저장함
ECE는 구간별 절대 보정 오차를 표본 수로 가중해 평균한 값이며 MCE는 구간별 절대 보정 오차의 최댓값임
표는 기준·현재 구간의 ROC AUC, Brier score, ECE, MCE 등의 지표를 비교하며 단일 클래스에서 계산할 수 없는 항목은 `N/A`로 표시함
`--delta-table`을 지정하면 양성 비율, ROC AUC, Average precision, Brier score, Log loss, F1, ECE의 현재값에서 기준값을 뺀 부호 있는 차이를 표시함 양수는 증가, 음수는 감소를 뜻하며 터미널 값은 소수점 이하 네 자리임
양성 비율·확률 보정 값은 %가 아닌 0부터 1까지의 비율 단위이고 차이도 같은 단위임 양성 비율 차이 `+0.05`는 5%p 증가를 뜻하며 ECE 또는 MCE 임계값 `0.02`는 절대 오차 0.02임 ROC AUC·Brier score 등 다른 지표 차이도 백분율 변화율이 아닌 원래 지표 단위임
`--include-mce-delta`를 지정하면 요청한 지표 차이 표와 변화 CSV에 `maximum_calibration_error`의 차이를 마지막 행으로 추가함 CLI에서는 `--delta-table` 또는 `--write-changes-csv`도 지정해야 차이를 출력하며 옵션만 지정하면 추가 출력은 없음 Python API에서는 `compare_binary_windows`에 `include_mce_delta=True`를 전달하며 `metric_deltas` 딕셔너리의 마지막 키에 MCE 차이를 둠 요약 CSV의 MCE 열과 경고 상태는 이 옵션의 영향을 받지 않으며 MCE 증가 경고는 `--mce-increase-threshold`로 별도 제어함
한 구간의 클래스가 하나여서 ROC AUC와 Average precision을 계산할 수 없으면 해당 지표의 차이도 `N/A`로 표시함
Python API의 기간별 `roc_auc`·`average_precision` 및 `metric_deltas` 해당 키는 이 경우 `None`으로 반환하며 CLI 비교 표와 변화 CSV는 각각 `N/A`와 빈 필드로 나타냄 다른 비교 지표와 상태 판정은 계산을 계속함
현재 구간 표본 수가 기본 기준인 100개보다 적으면 계산 가능한 지표와 함께 `INSUFFICIENT_DATA` 및 표본 부족 안내를 표시하고 단일 클래스 여부와 관계없이 모든 성능 저하 경고 판정을 생략함
`--min-current-samples`에 양의 정수를 지정해 이 기준을 조정함 API는 양의 Python/NumPy 정수만 받고 불리언과 실수를 거부함
0 이하 또는 API 자료형 오류에는 `min_current_samples`와 CLI 옵션 `--min-current-samples`를 함께 표시함 비정수 문자열은 argparse가 옵션 입력 오류로 거부함
`--roc-auc-drop-threshold`, `--brier-score-increase-threshold`, `--ece-increase-threshold`로 각 지표의 경고 기준을 지정함
기본값은 각각 0.05, 0.02, 0.02이며 지표 단위의 변화 폭을 유한한 0 이상의 Python/NumPy 실수로 받음 불리언과 비실수 값은 거부함 ECE 임계값 0.02는 2% 증가가 아니라 절대 보정 오차 0.02임
현재 구간이 최소 표본 수를 충족할 때 ROC AUC가 하락하거나 Brier score·ECE가 증가하고 그 변화량이 해당 기준 이상이면 경고를 표시함 기준값이 0이어도 실제 하락 또는 증가가 있어야 경고함 단일 클래스 비교는 ROC AUC 하락 경고만 판정하지 않고 Brier score·ECE 및 기준이 지정된 MCE 경고는 계속 평가함
경고 메시지는 변화량을 기본 소수점 이하 네 자리로 표시하며 이 반올림 값이 0이 되거나 발동 임계값보다 작게 보이는 경우에는 경고 조건을 이해할 수 있도록 더 높은 정밀도로 표시함
`--mce-increase-threshold`는 MCE 증가 경고 기준을 지표 단위로 지정함 유한한 0 이상의 Python/NumPy 실수를 받으며 불리언과 비실수 값은 거부하고 기본값은 생략임
현재 구간이 최소 표본 수를 충족하고 MCE가 증가해 지정한 기준에 도달하면 경고함 기준값이 0이어도 실제 MCE 증가가 있어야 경고함 Python API의 인수는 `mce_increase_threshold`임

`regression-monitor`는 두 CSV에서 실제값과 예측값 열을 읽음 기본 열 이름은 `actual`과 `prediction`이며 각 기간에 비어 있지 않은 유한한 숫자 행이 필요함 선택한 숫자 열의 빈 필드, `NaN`, 양·음의 무한대와 숫자가 아닌 텍스트는 허용하지 않음
`--actual-col`과 `--prediction-col`은 현재 CSV의 열을 지정하며 기준 CSV의 기본 열 이름으로도 사용함
기준 CSV의 열 이름은 `--reference-actual-col`과 `--reference-prediction-col`로 따로 지정할 수 있음
두 구간의 표본 수, MAE, RMSE, MAPE, WAPE, R²를 표시함 MAPE와 WAPE의 단위는 %임
`--show-relative-changes`를 지정하면 경고 여부에 관계없이 기준 구간 대비 MAE·RMSE의 상대 변화율을 % 단위로 표시함 유한한 값은 기본적으로 소수점 이하 두 자리이며 반올림 결과가 0이 되는 비영 값은 방향과 크기를 보존하도록 원 정밀도로 표시함
기준 오차와 현재 오차가 모두 0이면 0.00%를 표시하고, 기준 오차가 0에서 양수로 증가하면 `∞`로 표시함
기준 오차가 0에서 증가하거나 상대 변화율 계산이 부동소수점 표현 범위를 넘으면 양의 무한대가 됨 Python API의 `relative_deltas_pct`와 변화 CSV에서는 `inf`로 유지하고 CLI 표와 경고 메시지에서는 `∞` 및 `∞%`로 표시함
MAPE는 각 구간에서 실제값이 0인 행을 제외해 계산하며, WAPE는 해당 행의 절대 오차도 분자에 포함함 한 구간의 실제값이 모두 0이면 그 구간의 두 지표는 Python API에서 `None`, 터미널에서 `N/A`, 요약 CSV에서 빈 필드로 표현함 두 지표는 MAE·RMSE 상대 변화율과 경고 판정에 사용하지 않음
표본이 하나이거나 실제값 분산이 0인 구간의 R²는 `N/A`로 표시함
그 구간의 Python API `r_squared`는 `None`이고 요약 CSV의 해당 기간 필드는 비어 있음 R² 미산출은 MAE·RMSE 상대 변화 CSV와 경고 판정에 영향을 주지 않으며 경고는 두 오차의 지정 기준으로 계속 평가함
현재 구간의 표본 수가 `--min-current-samples` 미만이면 `INSUFFICIENT_DATA`를 표시함 최소 표본 수는 양의 정수이며 기본값은 100임
표본 수 기준을 충족하면 MAE 또는 RMSE가 증가하고 상대 증가율이 각 기준 이상일 때 `WARNING`을 표시함
`--mae-increase-threshold-pct`와 `--rmse-increase-threshold-pct`는 상한 제한이 없는 유한한 0 이상의 백분율이며 기본값은 각각 20%임 Python API는 불리언을 제외한 Python/NumPy 정수·실수 스칼라를 받고 CLI는 입력 문자열을 실수형으로 읽음 음수·비유한 실수와 다른 API 자료형은 거부함
경고 메시지의 상대 증가율은 기본적으로 소수점 이하 한 자리로 표시하며 이 반올림 값이 0이 되거나 발동 임계값보다 작게 보이는 경우에는 경고 조건을 이해할 수 있도록 더 높은 정밀도로 표시함
`regression-monitor`의 숨김 별칭 `--r`은 이전 호출 호환을 위해 RMSE 증가 기준에 연결하며 새 호출에는 `--rmse-increase-threshold-pct`를 사용함
표본 기준 오류는 Python 인수명과 CLI 옵션 `--min-current-samples`를 표준오류에 표시하고 잘못된 증가 기준 오류도 Python 인수명과 정식 CLI 옵션명을 별도 줄에 표시함 `regression-monitor`의 숨김 호환 별칭 `--r`로 RMSE 기준을 지정해도 진단에는 정식 옵션 `--rmse-increase-threshold-pct`를 표시함
Python API의 `RegressionPerformanceComparison.relative_deltas_pct`는 `mae`, `rmse` 키에 `(현재 오차 - 기준 오차) / abs(기준 오차) * 100`을 반환함 기준 오차가 0이면 현재 오차도 0일 때 0, 현재 오차가 양수일 때 `inf`를 반환하며 양의 비영 기준 오차에서도 결과가 부동소수점 범위를 넘으면 `inf`가 될 수 있음
요약 CSV의 MAE·RMSE 등 기간 지표와 변화 CSV의 `relative_change_pct`는 엔진 원값을 반올림 없이 저장함 터미널 요약 표는 지표를 네 자리로, 경고 메시지는 상대 증가율을 기본 한 자리로 표시하며 경고 조건보다 작게 보일 때는 더 높은 정밀도를 사용함
현재 표본 수가 최소 기준보다 적어도 양쪽 기간의 지표와 상대 변화율은 유지하며 상태만 `INSUFFICIENT_DATA`로 설정하고 경고는 비움 CLI에서 `--show-relative-changes` 또는 변화 CSV를 요청하면 이 값도 표시·저장함

`model-monitor`와 `regression-monitor`에 `--output-csv`를 지정하면 기준·현재 구간의 요약을 새 UTF-8 CSV에 저장함
`window` 열의 `reference`, `current` 두 행에 `n_samples`와 요약 지표 원값을 기록함 지표 열에는 엔진의 영문 필드명을 쓰고 미산출 값은 빈 필드에 저장함
상태와 경고는 터미널에 표시함 이미 존재하는 출력 경로는 저장 오류로 처리함
`--write-status-csv`를 지정하면 `status`와 `alert` 열을 새 UTF-8 CSV에 저장함
경고마다 상태와 메시지를 한 행에 기록함 경고가 없으면 상태와 빈 경고 필드를 한 행에 저장함
`INSUFFICIENT_DATA`에서는 저하 경고 대신 표본 부족 안내를 `alert`에 기록함 단일 클래스 자체는 상태 경고가 아니며 표본 기준을 충족하면 다른 비교 가능한 지표에서 발생한 경고는 저장할 수 있음
`--write-changes-csv`를 지정하면 지표마다 한 행을 새 UTF-8 CSV에 저장함
분류는 `metric`과 `delta` 열에 지표 이름과 원래 단위의 부호 있는 현재값-기준값을 기록함 터미널 표시와 달리 CSV에는 네 자리 반올림을 적용하지 않음
회귀는 `metric`과 `relative_change_pct` 열에 MAE·RMSE의 기준 대비 상대 변화율을 % 단위로 기록함
미산출 값은 빈 필드로 저장하고 무한대는 `inf` 또는 `-inf`로 저장함 터미널 표 옵션과 별도로 요청할 수 있음
여러 CSV를 요청하면 요청된 비교 요약, 보정, 지표 변화, 상태 순서로 저장함
출력 경로는 입력을 읽기 전에 서로 중복되지 않고 아직 존재하지 않으며 상위 디렉터리가 있는지 확인함 경로가 중복되면 `CSV 저장` 오류로 종료함 기존 파일과 심볼릭 링크는 덮어쓰지 않음 여러 CSV 저장 전체는 원자적이지 않아 후속 파일 저장이 실패하면 먼저 저장된 파일은 유지되고 오류 출력에 완료 경로를 기록함
CSV에서 선택한 열을 읽거나 숫자로 변환할 수 없으면 파일 경로와 열 이름을 포함한 읽기 오류를 표준오류에 표시하고 기간(`reference` 또는 `current`) 문맥을 덧붙임
기간별 지표 평가 중 발생한 `TypeError`, `ValueError`, `OverflowError`는 원래 메시지와 기간 노트를 표준오류에 표시함
Python API의 `DataExporter.export_to_csv`는 상대 경로를 현재 작업 디렉터리 기준으로 해석하고 성공 시 입력 경로를 절대 경로로 바꾸지 않은 `Path`로 반환함 상위 디렉터리를 만들지 않으며 파일이나 심볼릭 링크가 이미 있으면 덮어쓰지 않고 `FileExistsError`를 발생시킴
CSV 직렬화가 실패하면 이번 호출이 만든 파일만 식별 정보가 일치할 때 제거함 정리에 실패하면 원래 예외에 관련 경로와 정리 오류를 노트로 남김
파일 생성 직후 식별 정보 조회가 실패하면 다른 경로를 잘못 지우지 않도록 삭제를 생략하고 원래 예외 노트에 경로를 남김

`model-monitor-by-group`은 `--group-col`의 값별로 단일 CSV의 분류 성능과 보정 오차를 평가함
그룹 열은 `001` 같은 문자 값을 보존하고 빈 값을 결측 그룹으로 표시함 CLI는 실제값과 확률 열도 문자열로 읽어 그룹 값과 함께 보존하며 기본 이름은 각각 `actual`과 `probability`임 표본 기준을 충족한 그룹의 지표를 계산할 때 측정값을 실수로 변환하고 표본 미달 그룹은 변환과 값 검사를 건너뜀
그룹 열에는 실제값·확률 열과 결과 열 이름을 피해서 별도의 열을 지정함
CLI는 그룹 열 이름이 실제값·확률 열과 같으면 거부하지만 Python의 `evaluate_binary_by_group`는 그룹 열 이름이 결과 열과 충돌하지 않는 한 같은 이름도 허용함
`--threshold`와 `--calibration-bins`는 `model-monitor`와 같은 기준을 사용함
`--min-group-samples`는 양의 정수이며 기본값은 30임 API는 양의 Python/NumPy 정수만 받고 불리언과 실수를 거부함 표본 수가 이보다 적은 그룹은 `INSUFFICIENT_DATA`로 표시하며 계산할 수 없는 지표는 `N/A`로 표시함
API 설정 검증 오류는 `threshold`, `calibration_bins`, `min_group_samples`, `group_col` 이름과 대응하는 CLI 옵션 `--threshold`, `--calibration-bins`, `--min-group-samples`, `--group-col`을 표준오류에 표시함 결과 또는 보정 구간 열과 충돌하는 그룹 열 입력에도 `--group-col`을 표시함 정수가 아닌 CLI 입력은 argparse가 거부함
표본 수 기준을 충족한 그룹에 한 클래스만 있으면 상태는 `OK`로 유지하고 `roc_auc`와 `average_precision`만 산출하지 않음 Python API는 결측값으로 반환하고 CLI 표는 `N/A`, CSV는 빈 필드로 표시함 다른 지표는 계속 계산함
`positive_rate`, ROC AUC, Average precision, Brier score, Precision, Recall, F1, ECE와 MCE는 %가 아닌 0부터 1까지의 비율 또는 점수임 `log_loss`는 0 이상이며 고정된 상한이 없음
그룹별 분류 지표의 부동소수점 값은 터미널 표에서 소수점 이하 네 자리로 표시하고 `--output-csv` 및 `--write-calibration-csv`에는 엔진 원값을 반올림 없이 저장함 미산출 지표는 Python API 결과의 결측값, 터미널의 `N/A`, CSV의 빈 필드로 나타남
Python API는 결측 그룹을 하나의 행으로 유지하고 범주형 그룹 열의 미관측 범주도 표본 수 0인 `INSUFFICIENT_DATA` 행으로 포함함 CLI 요약·보정 표에서는 결측 그룹을 `(결측)`으로, 실제 문자열 `(결측)`은 `'(결측)'`으로 표시해 구분하며 CSV에서는 결측 그룹을 빈 필드로 저장하고 실제 문자열 값은 그대로 저장함
`--include-mce`를 지정하면 그룹별 표와 CSV 끝에 최대 보정 오차 `maximum_calibration_error`를 추가함 Python API에서는 `evaluate_binary_by_group`에 `include_mce=True`를 전달함
`evaluate_binary_by_group_with_calibration`에서도 `include_mce=True`는 요약 결과에만 MCE 열을 추가하며 보정 표와 calibration CSV의 열은 바꾸지 않음
Python API의 `evaluate_binary_by_group` 결과 열은 `group_col`, `n_samples`, `status`, `positive_rate`, `roc_auc`, `average_precision`, `brier_score`, `log_loss`, `precision`, `recall`, `f1`, `expected_calibration_error` 순이며 `include_mce=True`이면 마지막에 `maximum_calibration_error`를 추가함
Python의 `ModelMonitoringEngine.evaluate_binary_by_group_with_calibration`은 같은 인수로 그룹별 요약과 보정 구간 표를 순서대로 반환함
표본 수가 부족한 그룹과 미관측 범주는 요약에 `INSUFFICIENT_DATA`로 남고 보정 구간 표에서는 제외함 보정 구간 표에는 요약에서 지표를 계산한 그룹을 요약 표와 같은 순서로 싣고 그룹 안에서는 구간 번호를 오름차순으로 반환함 보정할 구간이 없으면 API는 열만 있는 빈 표를 반환하고 CLI의 calibration CSV는 헤더만 기록함
보정 구간 표는 평가한 그룹의 `group_col` 값과 표본이 있는 확률 구간의 경계, 표본 수, 평균 예측 확률, 관측 양성 비율, 절대 보정 오차를 포함함
보정 표의 열은 `group_col`, `bin`, `lower_probability`, `upper_probability`, `count`, `mean_predicted_probability`, `observed_positive_rate`, `absolute_calibration_error` 순이며 그룹 열 이름은 나머지 보정 열과 겹칠 수 없음
`--write-calibration-csv`는 이 표를 새 UTF-8 CSV에 저장함 평가할 구간이 없으면 헤더를 저장함
`--show-calibration-bins`를 지정하면 그룹별 보정 구간 표를 터미널에 표시함 보정 수치는 터미널에서 소수점 이하 네 자리로 표시하고 API 및 CSV에는 원정밀도를 유지함 평가된 구간이 없으면 API와 CSV는 `group_col`, `bin`, `lower_probability`, `upper_probability`, `count`, `mean_predicted_probability`, `observed_positive_rate`, `absolute_calibration_error` 열 순서의 빈 결과 또는 헤더만 반환함 이 표도 결측 그룹과 실제 문자열 `(결측)`을 요약 표와 같은 방식으로 구분함 CSV와 함께 요청하면 같은 평가 결과를 사용함
보정 구간 출력을 요청할 때는 보정 표의 다른 열과 겹치지 않는 그룹 열 이름을 사용함 요약 CSV도 요청하면 요약부터 저장함

`regression-monitor-by-group`은 단일 CSV에서 그룹별 표본 수, 상태, MAE, RMSE, MAPE, WAPE, R²를 표시함
실제값과 예측값 열은 그룹 지표를 계산할 때 실수로 변환하며 기본 이름은 각각 `actual`과 `prediction`임 그룹 열과 최소 표본 수는 `model-monitor-by-group`과 같은 방식으로 지정하며 최소 표본 옵션 검증 오류에는 `min_group_samples`와 `--min-group-samples`를 표시함
CLI는 그룹 열 이름이 실제값·예측값 열과 같으면 거부하지만 Python API는 그룹 열 이름이 결과 열과 충돌하지 않는 한 같은 이름도 허용함
Python API의 `evaluate_regression_by_group` 결과 열은 `group_col`, `n_samples`, `status`, `mae`, `rmse`, `mape_pct`, `wape_pct`, `r_squared` 순임
결측 그룹 값과 빈 문자열 그룹은 하나로 묶고 터미널 표에서는 `(결측)`로 표시하며 실제 문자열 `(결측)`은 `'(결측)'`으로 감싸 구분함 Python API는 빈 문자열 외의 그룹 키를 문자열로 강제 변환하지 않으며 반환 열의 자료형은 행의 키와 결측값 조합에 따라 결정됨 CLI는 CSV 그룹 값을 문자열로 읽어 선행 0과 `NA`, `null` 같은 실제 문자열을 유지하고 빈 필드만 결측으로 해석함 CSV 결과는 결측 그룹을 빈 필드로 저장하고 실제 문자열은 그대로 저장함 표와 CSV는 엔진 결과의 행·열 순서를 그대로 사용함 Python API에 범주형 그룹 열을 전달하면 관측되지 않은 범주도 표본 수 0인 `INSUFFICIENT_DATA` 행으로 반환함
`mape_pct`와 `wape_pct`는 % 단위임 표본이 부족한 그룹은 `INSUFFICIENT_DATA` 상태로 남기며 계산할 수 없는 지표는 `N/A`로 표시함
`mape_pct`는 실제값이 0인 행을 제외한 평균 절대 백분율 오차이며 `wape_pct`는 모든 행의 절대 오차 합을 실제값 절댓값 합으로 나눈 백분율임 따라서 WAPE는 실제값이 0인 행의 오차를 분자에 포함함 실제값이 모두 0이면 두 지표는 Python API에서 `NaN`, 터미널에서 `N/A`, CSV에서 빈 필드임 `r_squared`는 무차원이고 실제값이 상수인 그룹에서 `N/A`이며 음수가 될 수 있음
그룹 CLI 표의 계산된 수치는 소수점 이하 네 자리로 표시하고 CSV는 엔진 정밀도를 유지하며 미산출 또는 표본 부족 지표는 `N/A`와 빈 필드로 각각 표시함
두 그룹 명령은 지표 계산에 필요한 값 검사에서 오류가 나면 원래 사유와 실패한 그룹의 열 이름·값을 표준오류로 표시함 표본이 최소 기준보다 적은 그룹은 지표를 계산하지 않으므로 측정값의 실수 변환과 지표 유효성 검사도 건너뜀
두 명령에 `--output-csv`를 지정하면 결과를 새 UTF-8 CSV 파일로 저장하고 표도 출력함
분류·회귀의 기간 비교와 그룹별 CLI는 선택한 열 이름이 원본 CSV 헤더에 중복되면 입력 오류로 처리하고 선택하지 않은 다른 헤더의 중복은 허용함 그룹 CLI의 중복 헤더 오류에는 해당 열을 선택한 `--group-col`, `--actual-col`, `--probability-col` 또는 `--prediction-col` 옵션도 표시함 Python API도 요청한 열 이름의 중복만 거부함
기간 비교의 중복 헤더 오류는 해당 열을 선택한 CLI 옵션도 표시함 기준 열 이름을 명시했으면 기준 옵션을, 생략했으면 그 열의 현재 옵션을 안내함
분류·회귀 모니터링 CLI는 선택한 열을 읽지 못했을 때 pandas가 해석한 헤더의 누락을 확인할 수 있으면 기존 읽기 오류에 누락된 열 이름과 해당 CLI 옵션을 덧붙임
`model-monitor`와 `regression-monitor`는 두 CSV를 모두 읽은 뒤 비교에 넘기기 직전에 각 파일을 헤더 읽기 전의 상태와 대조함
헤더 확인을 시작한 파일은 읽기 오류가 난 경우에도 처음 확인한 상태와 대조함 경로가 사라지거나 상태가 달라지면 경로와 함께 파일 변경 오류를 표시함 기간 비교에서는 기준·현재 기간도 안내함
CSV는 엔진이 반환한 열 순서와 지표 정밀도를 보존하고 결측값을 빈 필드로 저장함 결과 행이 없으면 헤더를 저장함
이미 존재하는 출력 경로는 저장 오류로 처리함
`--output-csv`를 지원하는 네 성능 모니터링 명령과 `drift`, `forecast`, `forecast-backtest`는 상대 경로를 현재 작업 디렉터리 기준으로 해석하고 입력 CSV를 읽기 전에 출력 파일이 아직 존재하지 않으며 상위 디렉터리가 존재하는지 확인함 CLI는 상위 디렉터리를 자동으로 만들지 않음
기존 심볼릭 링크 경로도 출력 대상으로 거부하며 여러 CSV를 함께 요청하면 `realpath` 기준으로 같은 목적지인지 검사함
CSV 저장 중 오류가 발생하면 이미 저장한 CSV의 경로를 표준오류에도 표시함

`timeseries`는 CSV 인수를 받지 않고 프로젝트의 월별 MRR을 사용함 모든 기간에 `total_mrr`와 `new_mrr`가 결측 없이 있어야 하며 비유한 값도 허용하지 않음 명령은 결측 월별 지표를 삭제하거나 보간하지 않음 ADF/KPSS 정상성 검정을 위해 최소 10개의 유한한 `total_mrr` 관측값이 필요함
직접 Python API의 `test_stationarity`는 Series의 결측 행을 제외하고 유한한 실수 표본 10개 이상을 요구함 `test_granger_causality`는 Pandas 인덱스로 두 Series를 짝지은 뒤 어느 한쪽에 결측이 있는 행을 제외하며 유한한 실수 쌍 5개 이상을 요구함 `fit_auto_arima`는 결측 제외 후 유한한 실수 관측값 하나 이상을 요구함 세 API는 무한대, 복소수 및 실수 변환 불가 값을 결측처럼 제외하지 않고 오류로 거부함
직접 API에서 입력 검증과 ADF 실행 예외는 호출자에게 전달됨 KPSS 실행 예외 또는 유효하지 않은 KPSS 결과는 억제되며 KPSS 결과 필드를 `None`으로 반환함 `timeseries` CLI는 정상성 단계에서 `ValueError`와 `MissingDataError`, Granger 단계에서 `ValueError`와 `InfeasibleTestError`를 각각 해당 단계 오류로 표시함 그 밖의 예외 유형은 해당 CLI 경계에서 잡지 않음
정상성 검정과 ARIMA는 Series 인덱스로 빈 시간 간격을 추론하거나 행을 채우지 않고 남은 값을 입력 순서대로 사용함 Granger도 인덱스로 짝을 맞춘 뒤 빠진 쌍을 제거하며 비정규 시간 간격을 보정하지 않음 ARIMA 결과는 예측값과 구간 경계의 목록이며 날짜 인덱스를 포함하지 않으므로 호출자가 출력 시점을 매핑함
`StationarityTestResult`의 ADF/KPSS 통계량은 소수 넷째 자리, p값은 소수 다섯째 자리이며 판정은 반올림 전 값으로 계산함 KPSS를 계산할 수 없으면 관련 통계량·p값·판정은 `None`이고 보간 경계를 벗어난 p값의 실제 관계는 `kpss_p_value_relation`에 담김
`GrangerCausalityResult.lag_p_values`는 시차별 p값의 소수 넷째 자리 표현이고 `raw_lag_p_values`는 원정밀도 값임 최적 시차·`is_causal`·`summary_text`는 원정밀도로 결정함 CLI 표는 네 자리 표시를 기본으로 하며 반올림으로 기각 경계가 가려질 때 부등호를 표시해 판정을 보존함
`fit_auto_arima(round_forecast=True)`는 점 예측과 구간 경계를 소수 둘째 자리로 반환하며 `False`는 그 값을 반올림하지 않음 이 옵션과 관계없이 AIC/BIC는 둘째 자리, 잔차 평균은 넷째 자리, 잔차 표준편차는 둘째 자리로 반환함 `timeseries` CLI는 반올림 기본값을 사용하고 터미널에서 예측 금액·경계는 정수 원 단위, AIC/BIC는 소수 첫째 자리로 표시하며 별도 full-precision 옵션은 제공하지 않음 예측 행의 대상 월은 마지막 관측 월 다음 달부터 `+N개월 후 (YYYY-MM)` 형식으로 표시함
`fit_auto_arima`는 후보 차수별 적합 또는 예측 결과 구성에서 예외가 나면 해당 후보를 건너뛰고 debug 로그에 기록함 유효 후보가 없으면 ARIMA(1, 0, 0)를 대체 모형으로 적합하며 대체 적합·결과 구성 예외는 단계 정보를 예외 노트에 넣어 직접 API 호출자에게 전달함 `timeseries` CLI는 `ValueError`, `RuntimeError`, `MissingDataError`를 `ARIMA 예측` 오류로 표시하고 다른 예외 유형은 해당 경계에서 잡지 않음
`--max-lags`는 Granger 검정의 양의 정수 최대 lag이며 기본값은 3임 짝지어진 유효 관측이 5개 미만이면 검정을 거부하고 짧은 표본에서 요청 범위가 크면 최대 lag를 줄임 결과 표와 요약은 실제로 검정한 lag만 포함함
`--forecast-steps`는 자동 ARIMA의 양의 정수 예측 개월 수이며 기본값은 3임 `--p-range`, `--d-range`, `--q-range`는 이 명령의 ARIMA 탐색에 적용되며 각 경계는 0 이상의 정수이고 하한은 상한 이하임 지정하지 않은 범위는 각각 `(0, 2)`, `(0, 1)`, `(0, 2)`임

`forecast --transactions-csv transactions.csv`로 로컬 거래를 월별 매출로 집계해 예측함 옵션의 기본 입력은 샘플 거래 데이터임
거래 CSV에는 날짜 `transaction_date`, 유한한 금액 `amount`, 비어 있지 않은 사용자 식별자 `user_id` 열이 필요함 사용자 식별자는 문자열로 읽음
거래일은 같은 형식과 시간대 기준의 유효한 날짜를 사용함
시간대가 있는 거래일은 UTC로 변환하지 않고 입력 timestamp의 달력 월 기준으로 MRR에 집계함
직접 API `MetricsCalculator.calculate_mrr`는 날짜가 결측인 거래를 거부함 빈 DataFrame은 결과 행이 없는 동일한 결과 스키마를 반환하고 거래가 없는 구간은 결과에서 생략함 거래 구간 사이에 날짜 간격이 생기면 MRR 성장률은 남은 결과 행끼리 비교함
직접 API 금액 열은 결측값 또는 실수형 숫자를 받으며 문자열·불리언·복소수 금액은 거부함 결측 금액은 MRR 합계와 거래 수에서 제외하지만 해당 행의 사용자 ID는 유료 사용자 수에서 셈함
직접 API는 결측 사용자 ID를 유료 사용자 수에서 제외하지만 해당 행의 유효한 금액은 MRR에 포함하고 빈 문자열은 식별자로 셈함 forecast CSV 입력은 날짜 누락과 결측 또는 공백 사용자 ID를 거부함
`calculate_mrr`는 월별 금액 합계가 비유한 경우 해당 기간 오류를 내며 유료 사용자 수가 0일 때의 ARPU와 전월 MRR이 0이거나 성장률 계산이 실수 범위를 넘을 때의 성장률은 기존 계산 규칙대로 비유한 값일 수 있음
샘플 또는 로컬 거래를 예측하거나 분해 CSV를 요청할 때는 연속된 월별 매출이 필요하며 누락이 있으면 첫 누락 범위를 오류에 표시함 공개 `TimeSeriesForecaster.forecast_metric`도 한 달에 하나의 관측값을 받아들이며 중복 월과 누락 월을 거부함 공개 `decompose_series`는 계절 주기를 관측 개수로 해석하고 중복 날짜 또는 규칙적이지 않은 간격을 거부함
`--output-forecast-csv`를 지정하면 미래 매출의 `period`, `forecast_value`, `lower_bound`, `upper_bound` 열을 예측 엔진의 날짜와 숫자 형식으로 새 UTF-8 CSV에 저장함
직접 API의 미래 `period`는 마지막 관측 날짜에서 각 월 수를 더해 산출하므로 일자는 가능한 경우 유지하고 대상 월에 해당 일이 없으면 월말로 맞춤 CLI 표시는 `YYYY-MM` 월 단위임
예측 CSV의 숫자는 기본적으로 소수 둘째 자리로 반올림하며 `--full-precision`을 지정하면 예측값과 경계를 반올림 전 정밀도로 저장함
`forecast_metric(round_forecast=False)`도 미래 예측값과 경계만 반올림하지 않음 과거 적합값, API의 MAPE·RMSE는 항상 소수 둘째 자리로 반환하며 CLI 표시는 MAPE 소수 첫째 자리, RMSE 정수 원 단위임
MAPE는 실제값이 0인 행을 제외해 계산하며 유효한 분모가 없거나 MAPE·RMSE가 비유한 값이면 CLI 적합도 요약에 `N/A`를 표시함
forecast CLI 예측 표는 점 예측과 각 구간 경계가 비유한 경우 `N/A`를 표시하며 API·CSV 원값은 유지함 마지막 관측값이나 마지막 예측값이 비유한 경우 API 추세 방향은 `N/A`임
API 추세 방향은 마지막 예측값이 마지막 관측값보다 크면 `UPWARD`, 작으면 `DOWNWARD`, 같으면 `FLAT`임
추세 방향은 반올림 전 마지막 점 예측값으로 계산하므로 `round_forecast=True`에서 표시 금액이 관측값과 같아 보여도 원값이 다르면 상승·하락으로 분류될 수 있음
근사 예측 구간의 경계는 점 예측에서 표본 내 RMSE의 1.96배를 빼고 더해 산정함
기본 예측 구간의 두 경계는 0 이상으로 제한함 환불 등으로 순매출이 음수가 될 수 있으면 `--allow-negative-bounds`로 계산된 경계를 사용함
`--output-decomposition-csv`를 지정하면 예측 입력에 사용한 과거 월별 매출의 가법 분해 결과를 새 UTF-8 CSV에 저장함
두 CSV를 함께 요청할 때는 서로 다른 새 경로를 사용함
두 파일을 함께 저장하면 분해 CSV부터 기록함 이후 예측 CSV 저장에 실패해도 이미 완료된 분해 파일은 유지하며 경로를 표준오류에 표시함
`--decomposition-period`는 분해 CSV의 요청 계절 주기이며 2 이상의 개월 수를 받음 기본값은 12개월임
요청 주기의 두 배보다 관측값이 적으면 실제 주기는 `max(2, 관측 수 // 2)`로 줄어듦 분해에는 최소 4개 관측이 필요함 `--periods`는 미래 예측 개월 수를 정함
Python API 결과의 DataFrame `attrs`에는 `requested_decomposition_period`와 실제 `decomposition_period`를 기록하며 CLI는 주기가 줄었을 때 안내함 CSV 열은 그대로 유지함
열은 `period`, `observed`, `trend`, `seasonal`, `residual` 순서이며 분해할 수 없는 양 끝의 추세와 잔차는 빈 필드로 저장함

`forecast-backtest`는 연속된 월별 관측값을 날짜 순으로 정렬해 확장 훈련 창에서 예측을 검증함
기본 열 이름은 날짜 `period`와 숫자 관측값 `value`임 날짜는 정확히 `YYYY-MM` 또는 `YYYY-MM-DD` 형식이어야 하며 시간대·시각이 붙은 문자열은 허용하지 않음 빈 날짜, 유효하지 않은 날짜는 파일 경로와 `--date-col` 옵션을 표시해 거부함
날짜는 월 단위로 정규화한 뒤 오름차순 정렬함 `YYYY-MM-DD`의 일자는 입력 검증에 사용하고 분석 인덱스에는 월 첫날 자정의 timezone-naive timestamp를 사용함 같은 달의 날짜가 둘 이상이면 중복 월로 거부함 예측 상세 CSV의 `target_index`는 `YYYY-MM-DD`이고 fold의 `first_target_month`, `last_target_month`는 `YYYY-MM`임
선택한 날짜·관측값 열 이름은 입력 CSV 헤더에 각각 한 번만 나타나야 하며 중복되면 해당 열 이름과 `--date-col` 또는 `--value-col` 옵션을 오류에 표시함 선택하지 않은 열 이름의 중복은 허용함
선택한 열을 읽지 못했을 때 pandas가 해석한 헤더에서 누락을 확인할 수 있으면 기존 읽기 오류에 누락된 열 이름과 해당 옵션을 덧붙임
헤더 확인을 시작한 파일은 읽기 오류가 난 경우에도 처음 확인한 상태와 대조함 경로가 사라지거나 상태가 달라지면 경로와 함께 파일 변경 오류를 표시함
`--initial-train-size`는 2 이상이어야 하며 MASE의 계절 순진 오차 척도를 계산하기 위해 `--seasonal-period`보다 커야 함 `--horizon`, `--step`, `--seasonal-period`는 양의 정수이고 입력 행은 `initial_train_size + horizon`개 이상이어야 함 기본 `forecaster`는 각 훈련 fold에 최소 4개 관측을 요구하므로 더 작은 초기 창은 첫 fold 예측에서 실패함 `arima`는 같은 초기 크기·MASE 제약을 적용하고 직접 Auto-ARIMA 적합에는 결측 제외 후 유한 관측 하나 이상이 필요함 CSV 로더는 관측값 결측을 허용하지 않음 숫자로 변환할 수 없는 관측값은 파일 경로와 `--value-col` 옵션을 표시해 거부하고 빈 값·`NaN`·양·음의 무한대는 유한한 숫자가 아니므로 거부함
`--horizon`, `--step`, `--seasonal-period`의 기본값은 각각 1개월, 1개월, 12개월임
첫 fold의 훈련 표본 수는 `--initial-train-size`이며 다음 fold부터 `--step`만큼 늘어남 각 fold는 전체 `--horizon` 길이의 검증값을 확보할 때만 생성하고 마지막에 남은 불완전 horizon은 버림 `step < horizon`이면 같은 대상 월이 여러 fold에 반복되고 `step > horizon`이면 일부 월은 검증되지 않을 수 있음 step 격자에 맞지 않는 끝부분도 예측하지 않음
Python API는 전달된 Series/배열의 행 순서를 사용하고 Series 인덱스는 결과의 `target_index`에 보존함 CLI는 입력 월을 오름차순으로 정렬함 `origin_position`은 입력에서 첫 검증 관측값이 차지하는 0 기반 위치이며 `fold` 번호는 1부터 시작함
계절 순진 기준은 각 훈련 구간의 마지막 계절 주기 관측값을 반복함
모델과 계절 순진 기준의 예측 건수, MAE, RMSE, MAPE, sMAPE, WAPE, MASE를 표시하며 계산할 수 없는 지표는 `N/A`로 표시함
전체 요약·fold·horizon 터미널 표에서 결측 및 양·음의 무한대 지표는 `N/A`로 나타내며 API 결과와 CSV는 엔진 원값을 보존함 CSV의 결측값은 빈 필드이고 무한대는 `inf` 또는 `-inf`임
`--include-intervals`를 지정하면 전체 요약에 구간 평가 건수와 적중률을 표시함
적중률은 평가한 구간 중 실측값이 두 경계를 포함한 예측 구간 안에 들어온 비율이며 단위는 %임
`--model forecaster`는 각 훈련 창의 표본 내 RMSE로 점 예측 ± `1.96 × RMSE`를 만드는 정규 근사 구간을 사용하며 backtest에서는 음수 하한을 0으로 자르지 않음 `--model arima`는 Statsmodels `conf_int(alpha=0.05)`의 nominal 95% 모델 기반 예측 구간을 사용함 두 방식은 같은 구간 생성법이 아니며 coverage는 각 방식이 생성한 경계에 대한 검증 자료의 경험적 적중률임
`interval_prediction_count`는 하한과 상한이 모두 유한한 예측 건수이며 적중률의 분모도 전체 예측 건수가 아니라 이 건수임 일부 fold에서만 구간을 반환하면 구간이 제공된 예측만 집계함 유효 구간이 없으면 건수는 0이고 적중률은 `N/A` 또는 CSV/API의 결측값임
터미널 전체 요약·fold·horizon 표의 `interval_coverage_pct`는 % 단위 소수점 이하 네 자리로 표시하며 계산할 수 없으면 `N/A`로 표시함 API는 결측값을 유지하고 CSV는 빈 필드로 저장함
계절 순진 기준의 구간 평가 건수는 0이고 적중률은 `N/A`임
`--write-summary-csv`는 전체 지표를 모델과 계절 순진 기준 순으로 한 행씩 새 UTF-8 CSV에 저장함
`role`은 `model` 또는 `baseline`이며 이어서 `model_name`, `folds_completed`, `n_predictions`, `mae`, `rmse`, `mape_pct`, `smape_pct`, `wape_pct`, `mase`를 저장함
`--include-intervals`를 함께 지정하면 `interval_prediction_count`와 `interval_coverage_pct`를 추가함 지표는 계산된 정밀도로 저장하며 결측값은 빈 필드로 저장함
여러 CSV를 요청하면 예측 상세, fold 지표, horizon 지표, 전체 요약 순으로 저장함 중간 저장에 실패하면 앞서 완료된 파일은 유지하고 해당 경로를 표준오류에 표시함
Python에서는 백테스트 결과의 `summary_metrics(include_intervals=True)`로 구간 평가를 포함한 요약을 반환함
일반 수치 지표의 예측 구간은 음수 경계도 포함할 수 있음 구간을 평가하려면 경계가 유한하고 하한이 상한 이하여야 함
`--include-intervals`는 두 모델이 계산한 구간 경계를 백테스트 집계·표·예측 상세 결과에 포함할지 정하며 모형 적합이나 점 예측은 바꾸지 않음 생략하면 점 예측 지표는 계속 계산하지만 구간 지표는 요약에서 빠지고 예측 상세의 경계 열은 빈 필드로 저장함
기본 모드는 모델이 반환한 점 예측과 경계를 소수 둘째 자리로 반올림한 뒤 지표를 계산하고 같은 값을 예측 상세 CSV에 저장함 `--full-precision`을 지정하면 두 모델의 점 예측과 경계를 반올림 전에 평가하고 그 값을 상세 CSV에 저장함 CSV 직렬화에서 이 값에 추가 반올림을 적용하지 않음
`--full-precision`은 실제값·계절 순진 기준과 ARIMA AIC/BIC 정밀도에는 영향을 주지 않으며 ARIMA 적합도 진단 AIC/BIC는 계속 소수 둘째 자리임
`--output-predictions-csv`를 지정하면 엔진의 예측 상세 행을 새 UTF-8 CSV로 저장함
예측 상세의 기본 열 순서는 `fold`, `origin_position`, `horizon_step`, `target_index`, `actual`, `forecast`, `baseline_forecast`, `lower_bound`, `upper_bound`, `mase_scale`임 행은 fold 오름차순 안에서 horizon 오름차순으로 저장하며 겹치는 예측 월은 각 fold 행으로 반복됨
CLI의 `target_index`는 대상 월의 첫날이며 Python API는 입력 Series 인덱스 값을 보존함 같은 월을 여러 검증 구간에서 예측한 경우 `fold`와 `horizon_step`으로 행을 구분함
`actual`, `forecast`, `baseline_forecast`는 각각 실측값, 모델 점 예측, 계절 순진 예측임 구간 모드에서는 `lower_bound`와 `upper_bound`에 모형이 반환한 경계를 저장하며 기본 모드에서는 빈 필드로 저장함
ARIMA 진단 열을 요청하면 기본 열 뒤에 `arima_used_fallback`, `arima_converged`, `arima_p`, `arima_d`, `arima_q`, `arima_aic`, `arima_bic`, `arima_p_min`, `arima_p_max`, `arima_d_min`, `arima_d_max`, `arima_q_min`, `arima_q_max` 순으로 추가함
`--write-fold-metrics-csv`는 검증 구간 번호와 훈련 표본 수, 모델과 계절 순진 기준의 MAE·RMSE를 새 UTF-8 CSV에 저장함
fold 지표의 기본 열 순서는 `fold`, `origin_position`, `train_size`, `mae`, `rmse`, `baseline_mae`, `baseline_rmse`, `interval_coverage_pct`이며 행은 fold 오름차순임 `--include-fold-interval-counts`를 지정하면 `interval_prediction_count`가 기본 열 뒤에 추가되고 `--include-fold-target-months`를 지정하면 그 뒤에 `first_target_month`, `last_target_month`가 추가됨 ARIMA 진단 열을 요청하면 이 열들 뒤에 추가함
구간 모드에서는 `interval_coverage_pct`에 검증 구간별 적중률을 저장하며 기본 모드에서는 빈 필드로 저장함 예측 상세 CSV와 함께 지정하면 서로 다른 새 경로에 예측 상세부터 저장함
`--include-fold-interval-counts`를 검증 구간별 CSV 옵션과 함께 지정하면 적중률의 분모인 `interval_prediction_count` 열을 추가함 `--include-intervals`를 생략하면 count 값은 0이고 `interval_coverage_pct`는 결측으로 저장함
평가한 예측 구간이 없으면 건수는 0임 Python에서는 백테스트에 `include_fold_interval_counts=True`를 전달함
`--include-fold-target-months`를 검증 구간별 CSV 옵션과 함께 지정하면 첫 검증 월 `first_target_month`와 마지막 검증 월 `last_target_month`를 끝에 추가함
`--show-fold-metrics`를 지정하면 검증 구간 번호, 첫 검증 월과 마지막 검증 월, 훈련 표본 수, 모델 및 계절 순진 기준의 MAE·RMSE를 표로 표시함
검증 월은 각 구간의 예측 대상 월이며 표와 CSV에서 `YYYY-MM` 형식을 사용함
`--include-intervals`를 함께 지정하면 표에 구간 평가 건수와 적중률을 추가함 CSV에 평가 건수를 저장하려면 `--include-fold-interval-counts`를 사용함
`--model arima`는 각 훈련 창에서 자동 ARIMA를 새로 적합함 `--p-range MIN MAX`, `--d-range MIN MAX`, `--q-range MIN MAX`의 양 끝은 0 이상의 정수여야 하며 `MIN`은 `MAX`보다 클 수 없음 범위는 양 끝을 포함하고 지정하지 않은 축은 각각 `(0, 2)`, `(0, 1)`, `(0, 2)`를 사용함 이 범위 옵션은 `--model arima`에서만 사용할 수 있음
`--show-arima-diagnostics`는 검증 구간별 실제 선택 차수, p·d·q 탐색 범위, AIC·BIC, 대체 모형 사용 여부와 최적화 수렴 상태를 표시함 유한한 예측을 만든 후보 중 AIC가 가장 낮은 차수를 선택하며 BIC는 선택에 사용하지 않고 보조 적합도 정보로 제공함
후보 선택에는 반올림 전 AIC를 사용하며 동률이면 p·d·q 오름차순으로 먼저 순회한 유효 후보를 유지함 AIC·BIC 표시는 엔진 반환 정밀도인 소수 둘째 자리로 유지함 수렴 상태를 얻지 못한 경우 `N/A`로 표시하며 옵션을 생략하면 진단 표를 출력하지 않음
후보 탐색 결과를 얻지 못해 대체 ARIMA(1, 0, 0)를 사용한 구간은 대체 여부와 실제 차수를 진단에 표시함 대체 차수는 지정한 후보 탐색 범위 밖일 수 있음
각 검증 구간의 ARIMA 후보와 fallback은 해당 구간의 훈련 데이터만 사용함 fallback까지 실패하면 백테스트가 중단되고 완료 결과나 결과 CSV를 만들지 않음 예측 또는 결과 검증의 `ValueError`에는 fold 번호와 훈련 표본 수가 예외 노트로 붙음 CLI helper는 `RuntimeError`와 `MissingDataError`를 `ValueError`로 감싸며, CLI는 이를 `forecast-backtest 입력 오류`와 노트로 표시함 다른 예외는 해당 CLI 경계에서 잡지 않음
`--include-fold-arima-diagnostics`는 `--model arima`와 `--write-fold-metrics-csv`를 함께 지정할 때만 사용할 수 있음 선택한 차수 `arima_p`, `arima_d`, `arima_q`, `arima_aic`, `arima_bic`, `arima_used_fallback`, `arima_converged`와 축별 하한·상한 `arima_p_min`, `arima_p_max`, `arima_d_min`, `arima_d_max`, `arima_q_min`, `arima_q_max`를 fold-metrics CSV 끝에 추가함 옵션을 생략하면 기존 CSV 열을 유지함
`--include-prediction-arima-diagnostics`는 `--model arima`와 `--output-predictions-csv`를 함께 지정할 때만 사용할 수 있음 선택 차수, AIC·BIC, 대체·수렴 상태와 탐색 범위의 같은 진단 열을 예측 상세 CSV 끝에 추가하며 각 검증 구간의 모든 horizon 행에 해당 fold 값을 반복함 옵션을 생략하면 기존 예측 상세 CSV 열을 유지함
두 진단 CSV에서 `arima_converged`의 `True`는 수렴, `False`는 최적화 미수렴을 뜻하며 빈 필드는 엔진 결과에서 수렴 상태를 알 수 없었음을 뜻함 진단 표에서는 이 빈 상태와 비유한 AIC·BIC를 `N/A`로 표시하고 CSV는 엔진 값을 유지함
`--write-horizon-metrics-csv`는 `horizon_step`별 예측 건수 `n_predictions`와 모델 및 계절 순진 기준의 MAE·RMSE를 새 UTF-8 CSV에 저장함
열 순서는 `horizon_step`, `n_predictions`, `mae`, `rmse`, `baseline_mae`, `baseline_rmse`이며 `--include-intervals`이면 `interval_prediction_count`, `interval_coverage_pct`가 끝에 추가됨 행은 `horizon_step` 오름차순임 전체 요약 CSV 행은 `model`, `baseline` 순임
`--show-horizon-metrics`를 지정하면 같은 지표를 전체 요약 뒤에 선행 개월 수별 표로 표시함
`--include-intervals`를 함께 지정하면 선행 기간별 CSV와 표에 구간 평가 건수 `interval_prediction_count`와 적중률 `interval_coverage_pct`를 추가함

---

## 🧪 테스트 실행 및 검증 (Automated Testing)

```bash
# data-analytics 패키지 단위 테스트 (132개)
uv run pytest

# 모노레포 전체 생태계 통합 테스트 (155개)
./bin/prj test
```
- **132개 단위 테스트** 전체가 10초 이내에 100% 통과합니다.
- 전체 생태계 테스트([`./bin/prj test`](../bin/prj)) 실행 시 **모든 하위 프로젝트 100% 통과 (Zero Error)**를 보장합니다.
