# =============================================================================
# 파일명: __init__.py
# 경로: src/data_analytics/__init__.py
# 목적: 고성능 데이터 분석 및 머신러닝 패키지의 진입점과 공개 API를 정의함
# 작성자: AI전략팀
# 작성일: 2026-09-30
# 수정일: 2026-11-29
# =============================================================================

"""데이터 분석 패키지(고성능 데이터 분석 및 머신러닝)

주요 모듈:
- DataLoader: Pandas, Polars, DuckDB, NAS를 활용한 다양한 형식의 고속 데이터 로딩
- BatchAnalyticsPipeline: 배치 분석 파이프라인 자동화
- SequentialTestingEngine: mSPRT 순차 A/B 검정 및 Thompson Sampling 다중 슬롯머신
- TimeSeriesEconometricsEngine: ADF/KPSS 단위근 검정, Granger 인과성 분석, 자동 ARIMA
- DataExporter: Parquet, Arrow IPC, JSONL, Gzip CSV, DuckDB 형식으로 내보내기
- CausalInferenceEngine: 이중차분법(DiD) 및 성향점수 매칭(PSM)
- BTYDEngine: 비계약형 고객 생애 가치 추정을 위한 BG/NBD 및 Gamma-Gamma 모형
- MultiTouchAttributionEngine: 마르코프 체인 제거 효과 및 휴리스틱 기여도 분석
- DataDriftDetector: PSI 기반 분포 변화 추적
- CustomerClusteringEngine: K-Means, 실루엣 점수, GMM, PCA 기반 고객 군집화
- SemanticMetricsEngine: DuckDB 기반 MRR 분해 및 단위 경제성 분석
- CustomerSurvivalAnalyzer: Kaplan-Meier 리텐션 곡선 및 Cox 비례위험 회귀
- BoostingAnalyticsEngine: CLV 회귀 및 불균형 이탈 예측을 위한 LightGBM·XGBoost
- BayesianModelTuner: 층화 교차 검증을 활용한 Optuna 베이지안 TPE 최적화
- AdvancedStatisticalAnalyzer: Pingouin 베이지안 검정(BF10), 이원 분산분석, 부분 상관분석
- ExperimentDiagnosticsEngine: 표본 비율 불일치(SRM) 진단과 CUPED 실험 효과 보정
- ForecastValidationEngine: 롤링 오리진 백테스트와 계절 순진 예측 기준 비교
- ModelMonitoringEngine: 라벨 유입 후 분류·회귀 성능 및 확률 보정 감시
- NumbaMonteCarloEngine: Numba JIT 기반 10만 회 재무 경로 및 VaR/CVaR 모의실험
- RFMAnalyzer: 고객 RFM 점수화, 세분화, 생애 가치 분석
- ABTestingEngine: 가설 검정, 전환율 상승률, 검정력 기반 표본 크기 계산
- ChurnPredictor: 랜덤 포레스트 기반 이탈 위험 점수화 및 행동 요인 순위화
- TimeSeriesForecaster: 통계적 시계열 분해 및 Holt-Winters 예측
- DataProfiler: 분포 건전성, 왜도, 다변량 이상 탐지
- DataContracts: Pandera 런타임 스키마 검증 계약
"""

from data_analytics.ab_test import ABTestingEngine, ABTestResult
from data_analytics.accelerator import (
    MonteCarloCLVResult,
    MonteCarloRiskResult,
    NumbaMonteCarloEngine,
)
from data_analytics.advanced_stats import (
    AdvancedStatisticalAnalyzer,
    BayesianTestResult,
    PartialCorrResult,
    TwoWayAnovaResult,
)
from data_analytics.anomaly_triage import (
    AnomalyRecord,
    AnomalyTriageResult,
    MultivariateAnomalyEngine,
    generate_synthetic_transaction_stream,
)
from data_analytics.attribution import AttributionResult, MultiTouchAttributionEngine
from data_analytics.bayesian_ab import (
    BayesianABEngine,
    BayesianABResult,
    BayesianVariantResult,
    MultiArmBayesianResult,
)
from data_analytics.benchmark import EngineBenchmarkResult, OLAPBenchmarkSuite
from data_analytics.boosting_model import (
    BoostingAnalyticsEngine,
    ChurnBoostingResult,
    CLVRegressionResult,
)
from data_analytics.bsts import (
    BayesianStructuralTimeSeriesEngine,
    BSTSResult,
    CausalImpactMetrics,
)
from data_analytics.causal import (
    CausalInferenceEngine,
    DiDResult,
    PSMControlReuseSummary,
    PSMNoMatchedPairsError,
    PSMResult,
)
from data_analytics.churn_alert import (
    AccountHealth,
    ChurnAlertSummary,
    ChurnEarlyWarningEngine,
    FactorScore,
    HealthTier,
    generate_synthetic_b2b_accounts,
)
from data_analytics.churn_model import ChurnModelEvaluation, ChurnPredictor
from data_analytics.clustering import (
    ClusteringResult,
    ClusterProfile,
    CustomerClusteringEngine,
)
from data_analytics.clv_btyd import (
    BGNBDParams,
    BTYDEngine,
    BTYDModelResult,
    CustomerBTYDPrediction,
    GammaGammaParams,
)
from data_analytics.cohort_clv import (
    CohortCLVResult,
    ContractualCohortCLVEngine,
    RetentionCurveFit,
    SaaSScorecard,
)
from data_analytics.competing_risks import (
    CauseHazardRatio,
    CauseSummary,
    CompetingRisksEngine,
    CompetingRisksResult,
)
from data_analytics.config import (
    CURRENT_FONT,
    DATA_DIR,
    FIGURES_DIR,
    NAS_STORAGE_DIR,
    OUTPUTS_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    REPORTS_DIR,
    SAMPLES_DATA_DIR,
    setup_korean_font,
)
from data_analytics.contracts import (
    FunnelEventModel,
    TransactionModel,
    UserSignupModel,
    validate_funnel_df,
    validate_transactions_df,
    validate_users_df,
)
from data_analytics.data_quality import (
    DataQualitySuite,
    ExpectationResult,
    QualitySuiteReport,
)
from data_analytics.doubly_robust import (
    AIPWSignificance,
    DoublyRobustEngine,
    DoublyRobustResult,
    EstimatorComparison,
    IPTWBalanceAssessment,
    IPTWBalanceCounts,
    IPTWBalanceReport,
    PropensityCommonSupport,
    WelchTestUnavailable,
)
from data_analytics.drift import (
    DataDriftDetector,
    DatasetDriftSummary,
    FeatureDriftReport,
)
from data_analytics.executive_brief import ExecutiveBriefEngine, ExecutiveKPISnapshot
from data_analytics.experiment_diagnostics import (
    CUPEDResult,
    ExperimentDiagnosticsEngine,
    SampleRatioMismatchResult,
)
from data_analytics.exporter import DataExporter
from data_analytics.feature_store import FeatureStoreEngine, FeatureViewMeta
from data_analytics.forecasting import ForecastResult, TimeSeriesForecaster
from data_analytics.forecast_validation import ForecastMetrics, ForecastValidationEngine, ForecastValidationResult
from data_analytics.funnel_analytics import (
    FunnelAnalyticsEngine,
    FunnelReport,
    FunnelStep,
    event_log_to_funnel_counts,
    generate_synthetic_saas_funnel_events,
)
from data_analytics.generator import generate_high_volume_event_stream
from data_analytics.instrumental_vars import (
    FirstStageDiagnostics,
    InstrumentalVariablesEngine,
    TwoStageLeastSquaresResult,
)
from data_analytics.loader import DataLoader
from data_analytics.market_sizing import (
    CompetitiveLandscape,
    ICPSegment,
    MarketPenetrationModel,
    MarketSizeEstimate,
    MarketSizingEngine,
    MarketSizingReport,
)
from data_analytics.mediation import CausalMediationEngine, MediationResult
from data_analytics.metrics import MetricsCalculator
from data_analytics.model_monitoring import (
    BinaryClassificationMetrics,
    BinaryPerformanceComparison,
    ModelMonitoringEngine,
    RegressionMetrics,
    RegressionPerformanceComparison,
)
from data_analytics.network_effects import (
    BassDiffusionResult,
    KFactorResult,
    NetworkEffectsEngine,
    ViralGrowthReport,
    generate_synthetic_adoption_curve,
)
from data_analytics.pipeline import (
    BatchAnalyticsPipeline,
    PipelineRunReport,
    PipelineStepResult,
)
from data_analytics.price_elasticity import (
    ElasticityEstimate,
    PriceElasticityEngine,
    PriceElasticityResult,
    generate_saas_pricing_dataset,
)
from data_analytics.product_analytics import (
    FeatureAdoptionCurve,
    PowerUserSegment,
    ProductAnalyticsEngine,
    ProductAnalyticsReport,
    ProductHealthScore,
    StickinessMetrics,
    generate_synthetic_product_usage,
)
from data_analytics.profiling import DataProfiler, ProfileReport
from data_analytics.reports import ReportGenerator
from data_analytics.retention_economics import (
    ChurnROISimulation,
    MRRWaterfallResult,
    RetentionCohortMetrics,
    RetentionEconomicsEngine,
    RetentionEconomicsReport,
    generate_synthetic_cohort_specs,
)
from data_analytics.rfm import RFMAnalyzer
from data_analytics.scenario_planning import (
    ScenarioAssumptions,
    ScenarioPlanningEngine,
    ScenarioPlanningReport,
    ScenarioProjection,
    TornadoSensitivity,
)
from data_analytics.semantic_layer import SemanticMetricsEngine, UnitEconomicsResult
from data_analytics.sensitivity import (
    CausalSensitivityEngine,
    CausalSensitivityResult,
    CinelliHazlettResult,
    RosenbaumResult,
)
from data_analytics.sequential_test import (
    BanditArmState,
    BanditSimulationResult,
    MSPRTResult,
    SequentialTestingEngine,
)
from data_analytics.survival import (
    CohortComparisonResult,
    CoxHazardResult,
    CustomerSurvivalAnalyzer,
    SurvivalKMResult,
)
from data_analytics.synthetic_control import (
    ITSAResult,
    SCMResult,
    SyntheticControlEngine,
)
from data_analytics.ts_econometrics import (
    AutoARIMAResult,
    GrangerCausalityResult,
    StationarityTestResult,
    TimeSeriesEconometricsEngine,
)
from data_analytics.tuner import BayesianModelTuner, TuningResult
from data_analytics.uplift import (
    UpliftDecileSummary,
    UpliftEngine,
    UpliftEvaluationResult,
)
from data_analytics.market_sizing import (
    CompetitiveLandscape,
    ICPSegment,
    MarketPenetrationModel,
    MarketSizeEstimate,
    MarketSizingEngine,
    MarketSizingReport,
)
from data_analytics.visualizer import Visualizer

__version__ = "0.20.0"
__all__ = [
    "CURRENT_FONT",
    "DATA_DIR",
    "FIGURES_DIR",
    "NAS_STORAGE_DIR",
    "OUTPUTS_DIR",
    "PROCESSED_DATA_DIR",
    "RAW_DATA_DIR",
    "REPORTS_DIR",
    "SAMPLES_DATA_DIR",
    "ABTestResult",
    "ABTestingEngine",
    "AIPWSignificance",
    "BinaryClassificationMetrics",
    "BinaryPerformanceComparison",
    "AccountHealth",
    "AdvancedStatisticalAnalyzer",
    "AnomalyRecord",
    "AnomalyTriageResult",
    "AttributionResult",
    "AutoARIMAResult",
    "BGNBDParams",
    "BSTSResult",
    "BTYDEngine",
    "BTYDModelResult",
    "BanditArmState",
    "BanditSimulationResult",
    "BatchAnalyticsPipeline",
    "BayesianABEngine",
    "BayesianABResult",
    "BayesianModelTuner",
    "BayesianStructuralTimeSeriesEngine",
    "BayesianTestResult",
    "BayesianVariantResult",
    "BoostingAnalyticsEngine",
    "CLVRegressionResult",
    "CausalImpactMetrics",
    "CausalInferenceEngine",
    "CausalMediationEngine",
    "CausalSensitivityEngine",
    "CausalSensitivityResult",
    "CauseHazardRatio",
    "CauseSummary",
    "CUPEDResult",
    "ChurnAlertSummary",
    "ChurnBoostingResult",
    "ChurnEarlyWarningEngine",
    "ChurnModelEvaluation",
    "ChurnPredictor",
    "CinelliHazlettResult",
    "ClusterProfile",
    "ClusteringResult",
    "CohortCLVResult",
    "CohortComparisonResult",
    "CompetingRisksEngine",
    "CompetingRisksResult",
    "ContractualCohortCLVEngine",
    "CoxHazardResult",
    "CustomerBTYDPrediction",
    "CustomerClusteringEngine",
    "CustomerSurvivalAnalyzer",
    "DataDriftDetector",
    "DataExporter",
    "DataLoader",
    "DataProfiler",
    "DataQualitySuite",
    "DatasetDriftSummary",
    "DiDResult",
    "DoublyRobustEngine",
    "DoublyRobustResult",
    "EngineBenchmarkResult",
    "EstimatorComparison",
    "ExperimentDiagnosticsEngine",
    "ExecutiveBriefEngine",
    "ExecutiveKPISnapshot",
    "ExpectationResult",
    "FactorScore",
    "FeatureDriftReport",
    "FeatureStoreEngine",
    "FeatureViewMeta",
    "FirstStageDiagnostics",
    "ForecastResult",
    "ForecastMetrics",
    "ForecastValidationEngine",
    "ForecastValidationResult",
    "FunnelEventModel",
    "GammaGammaParams",
    "GrangerCausalityResult",
    "HealthTier",
    "IPTWBalanceAssessment",
    "IPTWBalanceCounts",
    "IPTWBalanceReport",
    "ITSAResult",
    "InstrumentalVariablesEngine",
    "MSPRTResult",
    "MediationResult",
    "MetricsCalculator",
    "ModelMonitoringEngine",
    "MonteCarloCLVResult",
    "MonteCarloRiskResult",
    "MultiArmBayesianResult",
    "MultiTouchAttributionEngine",
    "MultivariateAnomalyEngine",
    "NumbaMonteCarloEngine",
    "OLAPBenchmarkSuite",
    "PSMControlReuseSummary",
    "PSMNoMatchedPairsError",
    "PSMResult",
    "PartialCorrResult",
    "PipelineRunReport",
    "PipelineStepResult",
    "ProfileReport",
    "PropensityCommonSupport",
    "QualitySuiteReport",
    "RFMAnalyzer",
    "ReportGenerator",
    "RetentionCurveFit",
    "RegressionMetrics",
    "RegressionPerformanceComparison",
    "RosenbaumResult",
    "SCMResult",
    "SaaSScorecard",
    "SemanticMetricsEngine",
    "SequentialTestingEngine",
    "StationarityTestResult",
    "SurvivalKMResult",
    "SyntheticControlEngine",
    "TimeSeriesEconometricsEngine",
    "TimeSeriesForecaster",
    "TransactionModel",
    "TuningResult",
    "TwoStageLeastSquaresResult",
    "TwoWayAnovaResult",
    "UnitEconomicsResult",
    "UpliftDecileSummary",
    "UpliftEngine",
    "UpliftEvaluationResult",
    "UserSignupModel",
    "Visualizer",
    "WelchTestUnavailable",
    "BassDiffusionResult",
    "ChurnROISimulation",
    "CompetitiveLandscape",
    "ElasticityEstimate",
    "FeatureAdoptionCurve",
    "FunnelAnalyticsEngine",
    "FunnelReport",
    "FunnelStep",
    "ICPSegment",
    "KFactorResult",
    "MRRWaterfallResult",
    "MarketPenetrationModel",
    "MarketSizeEstimate",
    "MarketSizingEngine",
    "MarketSizingReport",
    "NetworkEffectsEngine",
    "PowerUserSegment",
    "PriceElasticityEngine",
    "PriceElasticityResult",
    "ProductAnalyticsEngine",
    "ProductAnalyticsReport",
    "ProductHealthScore",
    "RetentionCohortMetrics",
    "RetentionEconomicsEngine",
    "RetentionEconomicsReport",
    "ScenarioAssumptions",
    "ScenarioPlanningEngine",
    "ScenarioPlanningReport",
    "ScenarioProjection",
    "SampleRatioMismatchResult",
    "StickinessMetrics",
    "TornadoSensitivity",
    "ViralGrowthReport",
    "event_log_to_funnel_counts",
    "generate_high_volume_event_stream",
    "generate_saas_pricing_dataset",
    "generate_synthetic_adoption_curve",
    "generate_synthetic_b2b_accounts",
    "generate_synthetic_cohort_specs",
    "generate_synthetic_product_usage",
    "generate_synthetic_saas_funnel_events",
    "generate_synthetic_transaction_stream",
    "setup_korean_font",
    "validate_funnel_df",
    "validate_transactions_df",
    "validate_users_df",
]
