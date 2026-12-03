COMPOSE  = docker compose -f infrastructure/compose/docker-compose.yml
PYTHON  ?= $(CURDIR)/.venv/bin/python
SERVICES = api-gateway llm-service embedding-service rag-service

.PHONY: help setup preflight up down test eval verify-up verify

help:
	@echo "make setup      Create .venv (Python 3.11) with test dependencies"
	@echo "make preflight  Check Docker, Ollama, both models and free ports (read-only)"
	@echo "make up         Preflight, then build and start the stack; waits until healthy"
	@echo "make down       Stop the stack; keeps volumes (indexed documents, models)"
	@echo "make test       Unit tests for every service and the repo tooling"
	@echo "make eval       Retrieval quality gate against the running rag-service"
	@echo "make verify-up  Start the stack on throwaway collections for the smoke test"
	@echo "make verify     End-to-end smoke test through the gateway (after verify-up)"

setup:
	python3.11 -m venv .venv
	.venv/bin/pip install -q -r requirements-dev.txt

preflight:
	@bash scripts/preflight.sh

up: preflight
	$(COMPOSE) up -d --build --wait --wait-timeout 300

down:
	$(COMPOSE) --profile monitoring down

# Each service is a top-level package named `app`, so each gets its own
# pytest process.
test:
	@set -e; for s in $(SERVICES); do \
		echo "== $$s"; (cd services/$$s && $(PYTHON) -m pytest -q -p no:warnings tests); \
	done; echo "== repo tooling"; $(PYTHON) -m pytest -q -p no:warnings tests

eval:
	$(PYTHON) evals/run_eval.py --retrieval-only --top-k 1 --min-hit-rate 0.8

verify-up: export QDRANT_COLLECTION_NAME = portfolio_verify_chunks
verify-up: export SEMANTIC_CACHE_COLLECTION_NAME = portfolio_verify_cache
verify-up: up

verify:
	$(PYTHON) scripts/verify_stack.py --report verification-report.json
