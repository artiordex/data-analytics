.PHONY: help install test test-fast brief benchmark quality iv mediation competing-risks cohort-clv bsts doubly-robust sensitivity churn-alert anomaly-triage bayesian-ab market-sizing price-elasticity funnel product network-effects retention-economics scenario-planning demo clean lint

help:
	@echo "=================================================================="
	@echo " 🚀 Data Analytics Platform - Developer Workflow Commands (v0.20.0)"
	@echo "=================================================================="
	@echo "  make test             - Run all unit and integration tests (132 tests)"
	@echo "  make test-fast        - Run tests in quiet mode"
	@echo "  make brief            - Generate executive analytics intelligence brief"
	@echo "  make benchmark        - Run DuckDB vs Polars vs Pandas OLAP benchmark"
	@echo "  make quality          - Run declarative data quality & Benford audit"
	@echo "  make iv               - Run 2SLS instrumental variables regression"
	@echo "  make mediation        - Run causal mediation analysis (NDE / NIE)"
	@echo "  make competing-risks  - Run Aalen-Johansen CIF & cause-specific Cox"
	@echo "  make cohort-clv       - Run contractual cohort retention & SaaS scorecard"
	@echo "  make bsts             - Run BSTS counterfactual causal impact"
	@echo "  make doubly-robust    - Run AIPW doubly robust debiased causal inference"
	@echo "  make sensitivity      - Run Rosenbaum bounds & Cinelli-Hazlett OVB sensitivity"
	@echo "  make churn-alert      - Run B2B SaaS customer health scoring & churn triage"
	@echo "  make anomaly-triage   - Run Isolation Forest + LOF + Mahalanobis anomaly detection"
	@echo "  make bayesian-ab      - Run Bayesian Beta-Binomial A/B + ROPE + EOL + K-arm"
	@echo "  make market-sizing    - Run TAM/SAM/SOM + ICP bottom-up + HHI competitive"
	@echo "  make price-elasticity - Run log-log OLS & Huber robust price elasticity"
	@echo "  make funnel           - Run SaaS acquisition funnel conversion analytics"
	@echo "  make product          - Run DAU/MAU stickiness, S-curve & power user segments"
	@echo "  make network-effects  - Run K-factor virality & Bass diffusion modeling"
	@echo "  make retention-economics - Run GRR/NRR cohort & MRR waterfall & churn ROI"
	@echo "  make scenario-planning - Run Bear/Base/Bull Monte Carlo ARR scenario simulation"
	@echo "  make demo             - Run full KPI analytics pipeline"
	@echo "  make clean            - Remove cache and build artifacts"

install:
	uv sync

test:
	uv run pytest -v

test-fast:
	uv run pytest -q

brief:
	uv run data-analytics brief

benchmark:
	uv run data-analytics benchmark

quality:
	uv run data-analytics quality

iv:
	uv run data-analytics iv

mediation:
	uv run data-analytics mediation

competing-risks:
	uv run data-analytics competing-risks

cohort-clv:
	uv run data-analytics cohort-clv

bsts:
	uv run data-analytics bsts

doubly-robust:
	uv run data-analytics doubly-robust

sensitivity:
	uv run data-analytics sensitivity

churn-alert:
	uv run data-analytics churn-alert

anomaly-triage:
	uv run data-analytics anomaly-triage

bayesian-ab:
	uv run data-analytics bayesian-ab

market-sizing:
	uv run data-analytics market-sizing

price-elasticity:
	uv run data-analytics price-elasticity

funnel:
	uv run data-analytics funnel

product:
	uv run data-analytics product

network-effects:
	uv run data-analytics network-effects

retention-economics:
	uv run data-analytics retention-economics

scenario-planning:
	uv run data-analytics scenario-planning

demo:
	uv run data-analytics demo

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -exec rm -rf {} +

lint:
	uv run ruff check src tests

format:
	uv run ruff format src tests

typecheck:
	uv run mypy src
