# Handy shortcuts. `make help` lists them.
PY ?= python

.PHONY: help install test lint format serve dashboard dashboard-dev bench docker-up clean

help:  ## show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-14s %s\n", $$1, $$2}'

install:  ## install backend (with dev tools) in editable mode
	$(PY) -m pip install -e ".[dev]"

test:  ## run all tests
	$(PY) -m pytest

lint:  ## static checks
	$(PY) -m ruff check .

format:  ## auto-fix what ruff can fix
	$(PY) -m ruff check . --fix

serve:  ## start the API (dashboard is served too if built)
	agentguard serve --reload

dashboard:  ## build the React dashboard into dashboard/dist
	cd dashboard && npm ci && npm run build

dashboard-dev:  ## dashboard with hot reload on http://localhost:5173 (API must run on :8000)
	cd dashboard && npm install && npm run dev

bench:  ## run the repeatable benchmark (simulated models)
	agentguard bench --repeats 5

docker-up:  ## API + dashboard + PostgreSQL + Redis
	docker compose up --build

clean:  ## remove caches and build output
	rm -rf .pytest_cache .ruff_cache dashboard/dist build *.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
