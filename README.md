# 📊 data-analytics (고성능 순수 데이터 분석 & 통계 머신러닝 플랫폼)

> **Pandas, NumPy, Polars, DuckDB, Lifelines, LightGBM, XGBoost, Optuna, Pingouin, Numba, Pandera** 기반의  
> 스타트업 데이터 분석, 생존 분석(Survival Analysis), 베이지안 가설 검정, 고성능 몬테카를로 시뮬레이션 및 정밀 이탈/CLV 예측 플랫폼

---

## 🌟 주요 특징 및 라이브러리 스택 (Core Technology Stack)

1. **고성능 데이터 처리 & 쿼리 엔진**:
   - **Polars 1.x & PyArrow**: Rust 기반 멀티스레딩 데이터프레임 초고속 연산
   - **DuckDB**: 별도 DBMS 설치 없이 SQL로 CSV/Parquet를 즉시 인메모리 OLAP 벡터화 쿼리
   - **Pandas 2.x & NumPy**: 데이터 정제, 피처 엔지니어링, 행렬 연산

2. **생존 분석 & 고객 잔존율 모델링 (`lifelines`)**:
   - **카플란-마이어(Kaplan-Meier)**: 우측 관측중단(Right-Censored) 데이터를 반영한 30일/60일/90일/180일/365일 고객 잔존율 곡선 및 중간 생존 기간(Median Lifespan) 산출
   - **로그-순위 검정(Log-Rank Test)**: 유입 채널별, 요금제별 고객 생존 곡선의 통계적 유의차 검증
   - **콕스 비례위험 회귀(Cox Proportional Hazards)**: 고객 속성별 이탈 위험률(Hazard Ratio) 및 C-Index(일치 지수) 추정

3. **고급 그래디언트 부스팅 & 베이지안 AutoML (`lightgbm`, `xgboost`, `optuna`)**:
   - **불균형 데이터 가중치 분류**: LightGBM vs XGBoost 간 ROC-AUC, PR-AUC(Average Precision), Brier Score 벤치마크
   - **고객 생애 가치(CLV) 예측**: forward 12개월 결제액 회귀 분석 (RMSE, MAE, R², MAPE)
   - **Optuna 베이지안 튜닝**: Tree-structured Parzen Estimator (TPE) 기반 층화 교차검증 하이퍼파라미터 자동 최적화

4. **행동 과학 통계 & 베이지안 가설 검정 (`pingouin`)**:
   - **베이지안 A/B 테스트**: JZS Bayes Factor ($BF_{10}$) 산출을 통해 대립가설($H_1$)과 귀무가설($H_0$) 지지 강도 과학적 판정
   - **이원 분산분석 (Two-Way ANOVA)**: 요인별 주효과 및 상호작용 효과($A \times B$)와 부분 설명분산($\eta^2_p$) 분해
   - **편상관분석 (Partial Correlation)**: 교란 변수(예: 가입 경과일수)를 통제한 순수 피처 간 상관계수 및 $p$-value 검증

5. **Numba JIT 금융 리스크 & 몬테카를로 가속기 (`numba`)**:
   - **초고속 LLVM 컴파일**: Python 루프를 네이티브 기계어로 컴파일하여 10만 회 확률적 경로 시뮬레이션을 수십 밀리초(ms)에 실행
   - **정량적 하방 위험 지표**: 12개월 기대 연매출(ARR Mean), 95% 신뢰수준 최대 하방 위험(**VaR 95%**), 극단적 하방 시나리오 결손액(**CVaR / Expected Shortfall 95%**) 산출
   - **확률적 CLV 분포**: 기하학적 리텐션 붕괴와 로그정규 결제 충격을 반영한 CLV 5만 회 시뮬레이션

6. **데이터 계약 & 런타임 스키마 검증 (`pandera`)**:
   - 결제 트랜잭션, 유저 가입, 전환 퍼널 데이터에 대한 엄격한 런타임 스키마 계약 및 무결성 검증

---

## 📁 프로젝트 구조

```
data-analytics/
├── pyproject.toml              # 패키지 정의 및 전체 의존성 선언
├── README.md                   # 프로젝트 아키텍처 및 CLI 가이드
├── .env.example                # 환경 설정 템플릿
├── data/
│   ├── raw/                    # 원시 데이터셋
│   ├── processed/              # 전처리된 Parquet 데이터
│   └── samples/                # 샘플 비즈니스 데이터셋 (Parquet & CSV)
├── notebooks/                  # 대화형 주피터 노트북 (EDA)
│   └── 01_startup_growth_eda.ipynb
├── src/data_analytics/
│   ├── __init__.py             # 패키지 공개 API 익스포트
│   ├── accelerator.py          # Numba JIT 몬테카를로 가속 & VaR/CVaR 리스크 엔진
│   ├── advanced_stats.py       # Pingouin 베이지안 가설검정, Two-Way ANOVA, 편상관
│   ├── boosting_model.py       # LightGBM & XGBoost CLV 회귀 및 불균형 이탈 분류기
│   ├── tuner.py                # Optuna 베이지안 하이퍼파라미터 최적화 (TPE)
│   ├── survival.py             # Lifelines 카플란-마이어, 로그순위, 콕스 비례위험 회귀
│   ├── contracts.py            # Pandera 데이터 계약 (Data Contracts)
│   ├── rfm.py                  # RFM 고객 세분화 및 LTV 기여도 분석
│   ├── ab_test.py              # 빈도주의 Z-test, t-test, Cohen's d 검정력 계산기
│   ├── churn_model.py          # Random Forest 기반 이탈 예측 및 피처 중요도
│   ├── forecasting.py          # Holt-Winters 지수평활법 시계열 매출 예측
│   ├── profiling.py            # 다변량 이상치(Isolation Forest), 왜도/첨도 진단
│   ├── metrics.py              # MRR, 코호트 잔존율, 퍼널 전환율 산출
│   ├── loader.py               # Pandas, Polars, DuckDB 통합 로더
│   ├── visualizer.py           # Seaborn 한글 폰트 지원 차트 엔진
│   ├── reports.py              # 마크다운 & HTML 리포트 생성기
│   └── cli.py                  # CLI 통합 콘솔 엔트리포인트 (14개 커맨드)
├── outputs/
│   ├── figures/                # 생성 차트 이미지
│   └── reports/                # 최종 분석 보고서
└── tests/
    ├── test_advanced_algorithms.py # 고급 알고리즘 단위 테스트 (Survival, ML, Pingouin, Numba)
    ├── test_pure_analytics.py      # RFM, AB Test, Churn, Forecast, Profiling 테스트
    └── test_analytics.py           # 코어 메트릭스 및 리포트 테스트
```

---

## 🛠️ CLI 커맨드 안내 (CLI Commands)

`uv run data-analytics <command>` 형태로 모든 분석 모듈을 터미널에서 즉시 실행할 수 있습니다.

### 1. 생존 분석 (Survival Analysis)
```bash
uv run data-analytics survival
```
- 카플란-마이어 고객 잔존율 함수 (30d, 60d, 90d, 180d, 365d)
- 유입 채널별 생존 곡선 비교 및 Log-Rank 검정
- 콕스 비례위험(Cox Proportional Hazards) 회귀 분석 및 위험비(Hazard Ratio) 해석

### 2. 그래디언트 부스팅 머신러닝 벤치마크 (Gradient Boosting)
```bash
uv run data-analytics boost
```
- LightGBM vs XGBoost 고객 이탈 예측 벤치마크 (ROC-AUC, PR-AUC, F1, Brier Score)
- 고객 생애 가치(CLV) 매출 예측 회귀 모델 (RMSE, MAE, R², 피처 중요도)

### 3. 베이지안 하이퍼파라미터 튜닝 (AutoML Tuning)
```bash
uv run data-analytics tune --algorithm lightgbm --trials 15
```
- Optuna TPE 샘플러 기반 3-Fold 층화 교차검증 최적 파라미터 탐색

### 4. 고급 행동 통계 & 베이지안 가설 검정 (Advanced Statistics)
```bash
uv run data-analytics bayes
```
- 채널 간 객단가 차이에 대한 베이지안 A/B 검정 ($BF_{10}$, Cohen's d)
- 채널 $\times$ 요금제 이원 분산분석(Two-Way ANOVA) 및 상호작용 효과 검증
- 가입 경과일수(Tenure)를 통제한 편상관분석(Partial Correlation)

### 5. Numba JIT 몬테카를로 재무 가속기 (Financial Risk Simulation)
```bash
uv run data-analytics monte-carlo --sims 100000 --mrr 20000000
```
- 10만 회 확률적 비즈니스 경로 시뮬레이션을 수십 ms 내에 완료
- 12개월 기대 연매출(ARR), 95% 신뢰수준 최대 하방 위험(VaR 95%), 조건부 기대손실(CVaR 95%) 산출
- 5만 회 개별 고객 CLV 분포 확률 시뮬레이션

### 6. 데이터 계약 검증 (Data Contracts)
```bash
uv run data-analytics validate
```
- 유저 가입, 결제 트랜잭션, 전환 퍼널 데이터셋의 Pandera 스키마 무결성 검증

### 7. RFM 고객 세분화
```bash
uv run data-analytics rfm
```

### 8. A/B 테스트 검정력 계산
```bash
uv run data-analytics ab-test --size-a 5000 --conv-a 250 --size-b 5000 --conv-b 320
```

### 9. DuckDB 인메모리 OLAP SQL 쿼리
```bash
uv run data-analytics query "SELECT channel, count(*) as users, round(avg(total_spend), 0) as avg_spend FROM read_parquet('data/samples/transactions.parquet') GROUP BY channel ORDER BY avg_spend DESC"
```

---

## 🧪 테스트 실행 (Running Tests)

```bash
uv run pytest
```
- 17개 단위 테스트를 3.5초 이내에 100% 통과합니다.
