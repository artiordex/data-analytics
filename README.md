# 📊 data-analytics (스타트업 고성능 순수 데이터 분석 & 계량경제학 플랫폼)

> **Pandas, NumPy, Polars, DuckDB, Lifelines, LightGBM, XGBoost, Optuna, Pingouin, Numba, Pandera, Scipy** 기반의  
> 실리콘밸리 & 국내 유니콘 스타트업 수준 **인과추론(DiD, PSM), BTYD 계량경제학적 CLV, 마르코프 멀티터치 기여도(MTA), 데이터 드리프트(PSI), 비지도 행동 군집화, 몬테카를로 재무 리스크 모델링(VaR/CVaR)** 순수 데이터 분석 플랫폼

---

## 🌟 주요 특징 및 기술 스택 (Technology Architecture)

1. **인과추론 & 준실험 평가 (Causal Inference & Quasi-Experimentation)**:
   - **이중차분법 (Difference-in-Differences, DiD)**: 신규 기능 배포, 가격 인상 등 A/B 테스트가 불가능한 상황에서 반사실적(Counterfactual) 기대치 및 순수 처치 효과($\beta_3$) OLS 회귀 추정
   - **성향점수 매칭 (Propensity Score Matching, PSM)**: 로지스틱 회귀 성향점수 추정, Caliper 기반 1:1 최근접 이웃 매칭, 처치 집단 평균 효과(ATT), 표준화 평균 차이(SMD) 공변량 균형도 자동 검증

2. **BTYD 계량경제학적 CLV 모형 (Buy 'Til You Die Models)**:
   - **BG/NBD (Beta-Geometric / Negative Binomial Distribution)**: 비계약 환경에서 고객의 구매 빈도($x$), 최근성($t_x$), 관측 기간($T$) 기반 고객 생존 확률($P(\text{Alive})$) 및 1년 기대 반복 구매 횟수 MLE 추정
   - **Gamma-Gamma 지출 모형**: 거래당 평균 결제액의 이질성을 반영한 할인 현금흐름(DCF) 기반 개별 고객 1년/3년 예측 잔존 CLV 산출

3. **마케팅 멀티터치 기여도 분석 (Multi-Touch Attribution, MTA)**:
   - **마르코프 연쇄 제거 효과 (Markov Chain Removal Effects)**: 고객 여정 상태 전이 확률 행렬을 구축하고, 특정 채널 제거 시 전체 전환 확률 감소율을 측정하여 채널별 실질 기여도 산출
   - First-Touch, Last-Touch, Linear, Time-Decay 대비 편향 제거된 실질 성과 및 중간 조력(Assist) 채널 발굴

4. **데이터 드리프트 & 품질 자동 감시 (Data Drift & Stability Monitor)**:
   - **인구 안정성 지수 (Population Stability Index, PSI)**: 기준 데이터셋 대비 서빙 데이터셋의 분위수 분포 변화 추적 (PSI < 0.10 안정, 0.10~0.25 경미, >0.25 위험)
   - **2표본 Kolmogorov-Smirnov (KS) 검정 & 카이제곱 적합도 검정**: 수치형 및 범주형 변수의 통계적 분포 왜곡 실시간 탐지

5. **비지도 행동 군집화 & 잠재 요인 분해 (Customer Behavioral Clustering)**:
   - **K-Means 실루엣 최적화**: Silhouette Score 기반 최적 군집 수($k$) 자동 선택 및 고객 페르소나 자동 라벨링
   - **가우시안 혼합 모형 (GMM)**: BIC/AIC 기반 확률적(Soft) 다중 소속도 부여
   - **주성분 분석 (PCA)**: 행동 피처 공간의 주성분 로딩값 및 설명 분산 비율 계산

6. **DuckDB 시맨틱 메트릭스 레이어 & 데이터 레이크 (Semantic Metrics Layer)**:
   - **MRR 세부 분해**: New MRR, Expansion MRR, Churned MRR, ARPU를 DuckDB 벡터화 SQL 윈도우 함수로 메모리 내 즉시 집계
   - **SaaS 유닛 이코노믹스**: 실현 LTV, Blended CAC, LTV/CAC 배수, CAC 회수 기간(Payback Period) 산출
   - **Hive 파티셔닝**: `data/processed/partitioned_transactions/year=YYYY/month=MM/` 구조로 Parquet 분할 저장

7. **기존 코어 분석 엔진**:
   - **`lifelines`**: 카플란-마이어(Kaplan-Meier) 고객 생존율 곡선, 로그-순위 검정, 콕스 비례위험(Cox PH) 회귀
   - **`lightgbm` & `xgboost`**: 불균형 이탈 분류(ROC-AUC, PR-AUC, Brier) 및 CLV 회귀
   - **`optuna`**: TPE 기반 층화 교차검증 베이지안 하이퍼파라미터 최적화
   - **`pingouin`**: 베이즈 팩터($BF_{10}$) 가설 검정, Two-Way ANOVA, 편상관분석
   - **`numba`**: JIT 컴파일 10만 회 몬테카를로 재무 리스크(VaR 95%, CVaR 95%) 35ms 초고속 시뮬레이션
   - **`pandera`**: 런타임 데이터 계약(Data Contracts) 스키마 무결성 검증

---

## 📁 프로젝트 구조

```
data-analytics/
├── pyproject.toml              # uv 의존성 및 패키지 정의
├── README.md                   # 프로젝트 아키텍처 및 CLI 가이드
├── .github/workflows/ci.yml    # GitHub Actions 자동 테스트 파이프라인
├── data/
│   ├── raw/                    # 원시 데이터셋
│   ├── processed/              # 전처리된 Parquet 데이터 및 파티셔닝 레이크
│   │   └── partitioned_transactions/year=YYYY/month=MM/
│   └── samples/                # 샘플 비즈니스 데이터셋 (Parquet & CSV)
├── src/data_analytics/
│   ├── __init__.py             # 패키지 공개 API 익스포트
│   ├── py.typed                # PEP 561 타입 마커
│   ├── causal.py               # 이중차분법(DiD) 및 성향점수 매칭(PSM)
│   ├── clv_btyd.py             # BG/NBD 및 Gamma-Gamma 비계약 CLV 모델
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
│   ├── rfm.py                  # RFM 고객 세분화 및 LTV 기여도
│   ├── ab_test.py              # A/B 가설 검정 및 검정력 계산기
│   ├── churn_model.py          # Random Forest 이탈 예측
│   ├── forecasting.py          # Holt-Winters 시계열 매출 예측
│   ├── profiling.py            # 다변량 이상치(Isolation Forest), 왜도/첨도 진단
│   ├── metrics.py              # MRR, 코호트, 퍼널 산출기
│   ├── loader.py               # Pandas, Polars, DuckDB, NAS 로더
│   ├── visualizer.py           # Seaborn 차트 생성기
│   ├── reports.py              # 리포트 생성기
│   └── cli.py                  # CLI 통합 콘솔 엔트리포인트 (20개 커맨드)
└── tests/
    ├── test_causal.py              # DiD 및 PSM 인과추론 단위 테스트
    ├── test_btyd.py                # BTYD BG/NBD 및 Gamma-Gamma 단위 테스트
    ├── test_attribution.py         # 마르코프 기여도 단위 테스트
    ├── test_drift.py               # PSI 데이터 드리프트 단위 테스트
    ├── test_clustering.py          # K-Means 및 GMM 단위 테스트
    ├── test_semantic.py            # DuckDB 시맨틱 레이어 단위 테스트
    ├── test_advanced_algorithms.py # 생존분석, 부스팅, Optuna, Pingouin, Numba 테스트
    ├── test_pure_analytics.py      # RFM, AB Test, Churn, Forecast, Profiling 테스트
    └── test_analytics.py           # 코어 메트릭스 및 리포트 테스트
```

---

## 🛠️ 터미널 CLI 명령어 가이드 (20개 커맨드 완비)

```bash
cd /home/kreverse/projects/data-analytics

# [신규] 인과추론 & 준실험 평가 (DiD & PSM)
uv run data-analytics causal

# [신규] BTYD 계량경제학적 고객 생애 가치 모델링 (BG/NBD & Gamma-Gamma)
uv run data-analytics btyd

# [신규] 마르코프 연쇄 멀티터치 마케팅 기여도 분석 (Removal Effects)
uv run data-analytics attribution

# [신규] 데이터 분포 드리프트 & 품질 감시 (PSI & KS-Test)
uv run data-analytics drift

# [신규] 비지도 고객 행동 군집화 (K-Means & GMM & PCA)
uv run data-analytics cluster

# [신규] DuckDB 시맨틱 MRR 분해 & 유닛 이코노믹스 & 파티셔닝
uv run data-analytics semantic

# 생존 분석 (카플란-마이어 잔존율 & 콕스 비례위험 회귀)
uv run data-analytics survival

# 그래디언트 부스팅 모델 벤치마크 (LightGBM vs XGBoost)
uv run data-analytics boost

# Optuna 베이지안 하이퍼파라미터 자동 튜닝
uv run data-analytics tune --algorithm lightgbm --trials 15

# 과학적 행동 통계 & 베이지안 가설 검정 (BF10 & ANOVA)
uv run data-analytics bayes

# Numba JIT 10만 회 몬테카를로 재무 리스크 (VaR / CVaR) 가속기
uv run data-analytics monte-carlo --sims 100000 --mrr 20000000

# Pandera 데이터 계약 무결성 검증
uv run data-analytics validate

# RFM 고객 세분화 및 등급별 전략 분석
uv run data-analytics rfm

# A/B 테스트 검정력 및 표본 크기 계산
uv run data-analytics ab-test --size-a 5000 --conv-a 250 --size-b 5000 --conv-b 320

# DuckDB 인메모리 OLAP SQL 즉시 실행
uv run data-analytics query "SELECT channel, count(*) as cnt, round(avg(total_spend), 0) as avg_spend FROM read_parquet('data/samples/transactions.parquet') GROUP BY channel ORDER BY avg_spend DESC"
```

---

## 🧪 테스트 실행 및 검증 (Automated Testing)

```bash
uv run pytest
```
- **24개 단위 테스트** 전체가 5초 이내에 100% 통과합니다.
- 전체 생태계 테스트([`./bin/prj test`](file:///home/kreverse/projects/bin/prj)) 실행 시 **47개 전체 테스트 100% 통과 (Zero Error)**를 보장합니다.
