.PHONY: help install test test-fast brief benchmark quality iv mediation competing-risks cohort-clv bsts doubly-robust sensitivity demo clean lint

help:
	@echo "=================================================================="
	@echo " 🚀 Data Analytics Platform - Developer Workflow Commands"
	@echo "=================================================================="
	@echo "  make test             - Run all unit and integration tests (60 tests)"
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

demo:
	uv run data-analytics demo

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
