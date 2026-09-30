# =============================================================================
# 파일명: __init__.py
# 경로: src/data_analytics/__init__.py
# 목적: 고성능 데이터 분석 및 머신러닝 패키지의 진입점과 공개 API를 정의함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""Data Analytics Package (Pure High-Performance Data Analysis & Machine Learning).

Core modules:
- DataLoader: Fast multi-format loading with Pandas, Polars, DuckDB, and NAS integration
- BatchAnalyticsPipeline: Automated batch pipeline orchestrator
- SequentialTestingEngine: mSPRT sequential A/B testing and Thompson Sampling MAB
- TimeSeriesEconometricsEngine: ADF/KPSS unit root testing, Granger causality, and auto-ARIMA
- DataExporter: Parquet, Arrow IPC, JSONL, Gzip CSV, and DuckDB multi-format export
- CausalInferenceEngine: Difference-in-Differences (DiD) and Propensity Score Matching (PSM)
- BTYDEngine: BG/NBD and Gamma-Gamma non-contractual customer lifetime value models
- MultiTouchAttributionEngine: Markov Chain removal effects and heuristic attribution models
- DataDriftDetector: Population Stability Index (PSI) and distribution shift tracking
- CustomerClusteringEngine: Automated K-Means, Silhouette scoring, GMM, and PCA
- SemanticMetricsEngine: DuckDB vectorized MRR decomposition and unit economics
- CustomerSurvivalAnalyzer: Kaplan-Meier retention curves and Cox Proportional Hazards regression (Lifelines)
- BoostingAnalyticsEngine: LightGBM and XGBoost for CLV regression and imbalanced churn prediction
- BayesianModelTuner: Optuna Bayesian TPE hyperparameter optimization with stratified CV
- AdvancedStatisticalAnalyzer: Pingouin Bayesian hypothesis testing (BF10), Two-Way ANOVA, and partial correlation
- NumbaMonteCarloEngine: JIT-compiled 100k-iteration financial path & Value-at-Risk (VaR / CVaR) simulation
- RFMAnalyzer: Customer RFM scoring, segmentation, and lifetime value insights
- ABTestingEngine: Hypothesis testing, conversion rate lift, and sample size power calculator
- ChurnPredictor: Random forest customer churn risk scoring and behavioral driver ranking
- TimeSeriesForecaster: Statistical time-series decomposition and Holt-Winters forecasting
- DataProfiler: Statistical distribution health, skewness, and multivariate anomaly detection
- DataContracts: Pandera runtime schema validation contracts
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
from data_analytics.causal import CausalInferenceEngine, DiDResult, PSMResult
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
    DoublyRobustEngine,
    DoublyRobustResult,
    EstimatorComparison,
)
from data_analytics.drift import (
    DataDriftDetector,
    DatasetDriftSummary,
    FeatureDriftReport,
)
from data_analytics.executive_brief import ExecutiveBriefEngine, ExecutiveKPISnapshot
from data_analytics.exporter import DataExporter
from data_analytics.feature_store import FeatureStoreEngine, FeatureViewMeta
from data_analytics.forecasting import ForecastResult, TimeSeriesForecaster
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
    "ExecutiveBriefEngine",
    "ExecutiveKPISnapshot",
    "ExpectationResult",
    "FactorScore",
    "FeatureDriftReport",
    "FeatureStoreEngine",
    "FeatureViewMeta",
    "FirstStageDiagnostics",
    "ForecastResult",
    "FunnelEventModel",
    "GammaGammaParams",
    "GrangerCausalityResult",
    "HealthTier",
    "ITSAResult",
    "InstrumentalVariablesEngine",
    "MSPRTResult",
    "MediationResult",
    "MetricsCalculator",
    "MonteCarloCLVResult",
    "MonteCarloRiskResult",
    "MultiArmBayesianResult",
    "MultiTouchAttributionEngine",
    "MultivariateAnomalyEngine",
    "NumbaMonteCarloEngine",
    "OLAPBenchmarkSuite",
    "PSMResult",
    "PartialCorrResult",
    "PipelineRunReport",
    "PipelineStepResult",
    "ProfileReport",
    "QualitySuiteReport",
    "RFMAnalyzer",
    "ReportGenerator",
    "RetentionCurveFit",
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
