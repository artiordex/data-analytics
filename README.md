# 📊 data-analytics (스타트업 고성능 순수 데이터 분석 & 계량경제학 플랫폼)

> **Pandas, NumPy, Polars, DuckDB, Lifelines, LightGBM, XGBoost, Optuna, Pingouin, Numba, Pandera, Statsmodels, SciPy** 기반의  
> 실리콘밸리 & 국내 유니콘 스타트업 수준 **인과추론(DiD, PSM, SCM), 업리프트 모델링(HTE S/T/X-Learner), 시점 정합성 피처 스토어(ASOF Join), BTYD 계량경제 CLV, 순차 A/B 검정(mSPRT), 톰슨 샘플링 MAB, 마르코프 멀티터치 기여도(MTA), 데이터 드리프트(PSI), 시계열 계량경제학(그랜저 인과성/ARIMA), 몬테카를로 재무 리스크(VaR/CVaR), 경영진 의사결정 브리프, 고성능 OLAP 벤치마크, 배치 오케스트레이션 파이프라인, 멀티포맷 데이터 레이크** 순수 데이터 분석 플랫폼

---

## 🌟 주요 특징 및 기술 스택 (Technology Architecture)

1. **인과추론 & 준실험 평가 (Causal Inference & Quasi-Experimentation)**:
   - **합성 대조군 기법 (Synthetic Control Method, SCM)**: 볼록 2차 최적화($w_j \ge 0, \sum w_j = 1$)로 비노출 대조군 지역/시장의 최적 가중합(Synthetic Seoul)을 합성하고, 공간적 위약(In-Space Placebo) 순열 검정으로 거시 정책/요금제 인상 효과 추정
   - **분절 시계열 분석 (Interrupted Time Series Analysis, ITSA)**: 개입 전후 즉각적 수준 변동($\beta_2$)과 월간 추세 가속도($\beta_3$) OLS 회귀 분절 모델링
   - **이중차분법 (Difference-in-Differences, DiD)**: 반사실적(Counterfactual) 기대치 및 순수 처치 효과($\beta_3$) 추정
   - **성향점수 매칭 (Propensity Score Matching, PSM)**: Caliper 기반 1:1 최근접 이웃 매칭, ATT, 공변량 균형도(SMD) 자동 검증

2. **업리프트 모델링 & 이질적 처치 효과 (HTE & Uplift Modeling)**:
   - **S-Learner / T-Learner / X-Learner (Künzel et al. 2019)**: LightGBM 기반 불균형 처치 집단 반사실적 대체 효과(Imputed Counterfactuals) 추정
   - **고객 코호트 4분면 세분화**:
     - **Persuadables**: 마케팅 처치 시 전환율이 급증하는 핵심 타겟층
     - **Sure Things**: 프로모션 없이도 자발 결제하는 고객 (판촉비 낭비 방지)
     - **Lost Causes**: 프로모션과 무관하게 결제하지 않는 비전환 고객
     - **Sleeping Dogs**: 프로모션 푸시 시 오히려 이탈하는 역효과 방지층
   - **Qini Curve & AUUC**: 누적 순수 이득(Cumulative Qini Gain) 및 10분위수별 리프트 산출

3. **시점 정합성 피처 스토어 (Point-in-Time Correct Feature Store)**:
   - **DuckDB / Polars 벡터화 ASOF JOIN**: 비동기 스트리밍 피처 스냅샷(주간 활동량, 금융 신용점수 등)을 관측 시점($T$) 이전 최신값에만 정확히 매칭
   - **스누핑 편향(Lookahead Bias) 및 라벨 누수(Data Leakage) 0건 보장**

4. **경영진 의사결정 전략 인텔리전스 브리프 (Executive Analytics Brief)**:
   - Top-Line MRR, MoM 성장률, 순매출 유지율(NRR), Blended CAC, LTV/CAC 배수, CAC 회수 기간(Payback) 실시간 집계
   - 95% 신뢰수준 월간 최대 예상 손실(VaR 95%), 데이터 드리프트, 마케팅 MTA 채널을 종합하여 경영진 액션 플랜 자동 도출
   - `outputs/reports/EXECUTIVE_ANALYTICS_BRIEF.md` 발행

5. **초고속 OLAP 연산 벤치마크 (DuckDB vs Polars vs Pandas)**:
   - 대용량(10만~100만 행) 다중 키 GroupBy 집계, 복합 술어 필터/스캔 처리량(Throughput: 최대 5,000만 rows/s) 및 메모리 레이턴시 정량 벤치마크

6. **대용량 텔레메트리 & 클릭스트림 이벤트 생성기 (Telemetry Event Stream)**:
   - 초당 수만 건의 비즈니스 이벤트(페이지 뷰, 장바구니, 결제 시도/실패, 에러 로그)를 Snappy Parquet로 생성

7. **BTYD 계량경제학적 CLV 모형 (Buy 'Til You Die Models)**:
   - **BG/NBD**: 고객 생존 확률($P(\text{Alive})$) 및 1년 기대 반복 구매 횟수 MLE 추정
   - **Gamma-Gamma**: 지출 모형 할인 현금흐름(DCF) 기반 개별 고객 미래 잔존 CLV 산출

8. **순차 검정 & 멀티암드 밴딧 (Sequential Testing & Multi-Armed Bandit)**:
   - **혼합 순차 확률비 검정 (mSPRT)**: 연속 피킹(Continuous Peeking) 시 제1종 오류 통제 및 실시간 조기 종료 지원
   - **베이지안 톰슨 샘플링 (Thompson Sampling MAB)**: Beta-Bernoulli 적응형 자동 트래픽 라우팅

9. **시계열 계량경제학 & 선행성 분석 (Time-Series Econometrics & Granger Causality)**:
   - **ADF & KPSS** 정상성 단위근 검정, **그랜저 인과성** 선행 시차 F-검정, **Auto-ARIMA** 최적 차수 탐색

10. **마케팅 멀티터치 기여도 분석 (Multi-Touch Attribution, MTA)**:
    - **마르코프 연쇄 제거 효과 (Markov Chain Removal Effects)** 기반 고객 여정 전이 확률 행렬 산출

11. **데이터 드리프트 & 품질 자동 감시 (Data Drift & Stability Monitor)**:
    - **PSI(인구 안정성 지수)**, **2표본 KS-Test**, **카이제곱 적합도 검정**

12. **배치 오케스트레이션 & 멀티포맷 데이터 레이크**:
    - `BatchAnalyticsPipeline`: 수집 ➔ 스키마 계약 ➔ 파티셔닝 ➔ 스코어링 ➔ 드리프트 ➔ 매니페스트
    - `DataExporter`: Snappy Parquet, Arrow IPC Feather, JSONL, Gzip CSV, Embedded DuckDB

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
│   ├── __init__.py             # 패키지 공개 API 익스포트 (v0.6.0)
│   ├── py.typed                # PEP 561 타입 마커
│   ├── uplift.py               # HTE & 업리프트 모델링 (S/T/X-Learners, Qini, 코호트)
│   ├── feature_store.py        # 시점 정합성 피처 스토어 (DuckDB ASOF Join)
│   ├── synthetic_control.py    # 합성 대조군(SCM) 볼록 최적화 & 분절 시계열(ITSA)
│   ├── executive_brief.py      # 경영진 전략 의사결정 브리프 생성기
│   ├── benchmark.py            # OLAP 벤치마크 (DuckDB vs Polars vs Pandas)
│   ├── causal.py               # 이중차분법(DiD) 및 성향점수 매칭(PSM)
│   ├── clv_btyd.py             # BG/NBD 및 Gamma-Gamma 비계약 CLV 모델
│   ├── sequential_test.py      # mSPRT 연속 피킹 순차 검정 및 톰슨 샘플링 MAB
│   ├── ts_econometrics.py      # ADF/KPSS 정상성, 그랜저 인과성, Auto-ARIMA
│   ├── pipeline.py             # 배치 오케스트레이션 파이프라인 매니페스트
│   ├── exporter.py             # Parquet, Arrow, JSONL, DuckDB 다중 포맷 익스포터
│   ├── attribution.py          # 마르코프 연쇄 멀티터치 기여도(MTA)
│   ├── drift.py                # 인구 안정성 지수(PSI) 및 KS 드리프트 감지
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
│   ├── profiling.py            # 다변량 이상치(Isolation Forest), 왜도/첨도 진단
│   ├── metrics.py              # MRR, 코호트, 퍼널 산출기
│   ├── loader.py               # Pandas, Polars, DuckDB, NAS 로더
│   ├── visualizer.py           # Seaborn 차트 생성기
│   ├── reports.py              # 리포트 생성기
│   └── cli.py                  # CLI 통합 콘솔 엔트리포인트 (30개 커맨드 완비)
└── tests/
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

---

## 🛠️ 터미널 CLI 명령어 가이드 (30개 커맨드 완비)

```bash
cd /home/kreverse/projects/data-analytics

# 1. 경영진 의사결정 전략 인텔리전스 브리프
uv run data-analytics brief

# 2. 업리프트 모델링 & HTE 코호트 타겟팅 (S/T/X-Learner)
uv run data-analytics uplift --meta-learner x-learner

# 3. 시점 정합성 피처 스토어 ASOF 결합 (누수 0건)
uv run data-analytics feature-store

# 4. 합성 대조군(SCM) & 분절 시계열(ITSA) 거시 정책 평가
uv run data-analytics synth-control

# 5. 초고속 OLAP 엔진 성능 벤치마크 (DuckDB vs Polars vs Pandas)
uv run data-analytics benchmark --rows 100000

# 6. 대용량 클릭스트림 텔레메트리 이벤트 데이터 생성
uv run data-analytics generate-events --count 50000

# 7. 인과추론 & 준실험 평가 (DiD & PSM)
uv run data-analytics causal

# 8. BTYD 계량경제학적 고객 생애 가치 모델링 (BG/NBD & Gamma-Gamma)
uv run data-analytics btyd

# 9. mSPRT 연속 피킹 순차 검정 & 베이지안 톰슨 샘플링 MAB
uv run data-analytics sequential

# 10. 시계열 계량경제학 정상성 검정(ADF/KPSS) & 그랜저 인과성 & Auto-ARIMA
uv run data-analytics timeseries

# 11. 엔드투엔드 배치 데이터 파이프라인 오케스트레이션 실행
uv run data-analytics pipeline

# 12. 멀티포맷 데이터 레이크 직렬화 (Parquet, Arrow, JSONL, Gzip CSV, DuckDB)
uv run data-analytics export

# 13. 마르코프 연쇄 멀티터치 마케팅 기여도 분석 (Removal Effects)
uv run data-analytics attribution

# 14. 데이터 분포 드리프트 & 품질 감시 (PSI & KS-Test)
uv run data-analytics drift

# 15. 비지도 고객 행동 군집화 (K-Means & GMM & PCA)
uv run data-analytics cluster

# 16. DuckDB 시맨틱 MRR 분해 & 유닛 이코노믹스 & 파티셔닝
uv run data-analytics semantic

# 17. 생존 분석 (카플란-마이어 잔존율 & 콕스 비례위험 회귀)
uv run data-analytics survival

# 18. 그래디언트 부스팅 모델 벤치마크 (LightGBM vs XGBoost)
uv run data-analytics boost

# 19. Optuna 베이지안 하이퍼파라미터 자동 튜닝
uv run data-analytics tune --algorithm lightgbm --trials 15

# 20. 과학적 행동 통계 & 베이지안 가설 검정 (BF10 & ANOVA)
uv run data-analytics bayes

# 21. Numba JIT 10만 회 몬테카를로 재무 리스크 (VaR / CVaR) 가속기
uv run data-analytics monte-carlo --sims 100000 --mrr 20000000

# 22. Pandera 데이터 계약 무결성 검증
uv run data-analytics validate

# 23. RFM 고객 세분화 및 등급별 전략 분석
uv run data-analytics rfm

# 24. A/B 테스트 검정력 및 표본 크기 계산
uv run data-analytics ab-test --size-a 5000 --conv-a 250 --size-b 5000 --conv-b 320

# 25. 고객 이탈 확률 머신러닝 모델 평가
uv run data-analytics churn

# 26. 시계열 매출 예측 (Holt-Winters)
uv run data-analytics forecast --periods 30

# 27. 고차원 다변량 데이터 프로파일링 및 이상치 탐지
uv run data-analytics profile

# 28. 기술 통계 및 분산 분석 요약
uv run data-analytics stats

# 29. DuckDB 인메모리 OLAP SQL 즉시 실행
uv run data-analytics query "SELECT channel, count(*) as cnt, round(avg(total_spend), 0) as avg_spend FROM read_parquet('data/samples/transactions.parquet') GROUP BY channel ORDER BY avg_spend DESC"

# 30. 통합 분석 데모 실행
uv run data-analytics demo
```

---

## 🧪 테스트 실행 및 검증 (Automated Testing)

```bash
# data-analytics 패키지 단위 테스트 (44개)
uv run pytest

# 모노레포 전체 생태계 통합 테스트 (67개)
./bin/prj test
```
- **44개 단위 테스트** 전체가 7초 이내에 100% 통과합니다.
- 전체 생태계 테스트([`./bin/prj test`](file:///home/kreverse/projects/bin/prj)) 실행 시 **67개 전체 테스트 100% 통과 (Zero Error)**를 보장합니다.
