# 📊 data-analytics (스타트업 고성능 순수 데이터 분석 & 계량경제학 플랫폼)

> **Pandas, NumPy, Polars, DuckDB, Lifelines, LightGBM, XGBoost, Optuna, Pingouin, Numba, Pandera, Statsmodels, SciPy** 기반의  
> 실리콘밸리 & 국내 유니콘 스타트업 수준 **도구변수 2SLS(가격 탄력성 내생성 제거), 인과 매개효과 분석(NDE/NIE), 선언적 데이터 품질 단언(벤포드 법칙), 합성 대조군(SCM), 업리프트 모델링(HTE), 시점 정합성 피처 스토어(ASOF Join), BTYD 계량경제 CLV, 순차 A/B 검정(mSPRT), 톰슨 샘플링 MAB, 마르코프 MTA, 데이터 드리프트(PSI), 시계열 계량경제학(그랜저/ARIMA), 몬테카를로 재무 리스크(VaR), 경영진 의사결정 브리프, 고성능 OLAP 벤치마크, 배치 오케스트레이션 파이프라인, 멀티포맷 데이터 레이크** 순수 데이터 분석 플랫폼

---

## 🌟 주요 특징 및 기술 스택 (Technology Architecture)

1. **도구변수 & 2단계 최소자승법 (Instrumental Variables & 2SLS Causal Pricing)**:
   - **내생성(Endogeneity) & 누락 변수 편향(OVB) 제거**: 가격과 미관측 수요 충격이 동시 변동할 때 단순 OLS의 편향을 공급단 비용 충격 도구변수($Z$)로 보정
   - **1단계 도구변수 진단 (Stock-Yogo Weak Instrument Test)**: $F$-통계량 ($F > 10$) 및 Partial $R^2$ 산출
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
   - Top-Line MRR, MoM, NRR, Blended CAC, LTV/CAC 배수, Payback, VaR 95%, 드리프트, MTA 채널을 종합한 Markdown 보고서 자동 발행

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
│   │   └── partitioned_transactions/year=YYYY/month=MM/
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
│   └── cli.py                  # CLI 통합 콘솔 엔트리포인트 (48개 커맨드 완비)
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
from data_analytics import ExperimentDiagnosticsEngine, ForecastValidationEngine, ModelMonitoringEngine

# 실험 배정 비율 확인과 사전 기간 지표 CUPED 보정
srm = ExperimentDiagnosticsEngine.test_sample_ratio_mismatch({"control": 510, "treatment": 490})
cuped = ExperimentDiagnosticsEngine.cuped_adjustment(outcomes, pre_period_metric, treatment)

# 임의 예측기를 확장 창 롤링 백테스트와 계절 순진 예측 기준에 비교
backtest = ForecastValidationEngine.rolling_origin_backtest(
    revenue, forecast_function, initial_train_size=24, horizon=3, seasonal_period=12
)

# 라벨이 도착한 기준·현재 구간의 분류 성능과 calibration 비교
monitoring = ModelMonitoringEngine.compare_binary_windows(
    reference_predictions,
    current_predictions,
    actual_col="actual",
    probability_col="probability",
)
```

---

## 🛠️ 터미널 CLI 명령어 가이드 (48개 커맨드 완비)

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

# 10. 인과추론 & 준실험 평가 (DiD & PSM)
uv run data-analytics causal

# 11. BTYD 계량경제학적 고객 생애 가치 모델링 (BG/NBD & Gamma-Gamma)
uv run data-analytics btyd

# 12. mSPRT 연속 피킹 순차 검정 & 베이지안 톰슨 샘플링 MAB
uv run data-analytics sequential

# 13. 시계열 계량경제학 정상성 검정(ADF/KPSS) & 그랜저 인과성 & Auto-ARIMA
uv run data-analytics timeseries

# 14. 엔드투엔드 배치 데이터 파이프라인 오케스트레이션 실행
uv run data-analytics pipeline

# 15. 멀티포맷 데이터 레이크 직렬화 (Parquet, Arrow, JSONL, Gzip CSV, DuckDB)
uv run data-analytics export

# 16. 마르코프 연쇄 멀티터치 마케팅 기여도 분석 (Removal Effects)
uv run data-analytics attribution

# 17. 데이터 분포 드리프트 & 품질 감시 (PSI & KS-Test)
uv run data-analytics drift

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

# 27. A/B 테스트 검정력 및 표본 크기 계산
uv run data-analytics ab-test --size-a 5000 --conv-a 250 --size-b 5000 --conv-b 320

# 28. 고객 이탈 확률 머신러닝 모델 평가
uv run data-analytics churn

# 29. 시계열 매출 예측 (Holt-Winters)
uv run data-analytics forecast --periods 30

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

```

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
