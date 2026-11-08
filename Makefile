.PHONY: check-mlops check-backend check-frontend smoke

check-mlops:
	cd mlops && uv sync --locked --group dev
	$(MAKE) -C mlops check

check-backend:
	cd apps/loansight/backend && uv sync --locked
	cd apps/loansight/backend && SECRET_KEY=$${SECRET_KEY:-test-only-component-check-key} uv run --locked pytest -q

check-frontend:
	cd apps/loansight/frontend && npm ci
	cd apps/loansight/frontend && npm run build

smoke:
	cd mlops && uv sync --locked --group dev
	$(MAKE) -C mlops smoke

.PHONY: infra-up up down train-all deploy-models integration
infra-up:
	docker compose up -d --build --wait postgres mlflow
up:
	docker compose up -d --build --wait postgres mlflow serving backend frontend
down:
	docker compose down
train-all:
	cd mlops && MLFLOW_TRACKING_URI=$${MLFLOW_TRACKING_URI:-http://127.0.0.1:5000} uv run --locked dvc repro train@logreg train@lgbm train@xgb train@catboost
deploy-models:
	@echo "Release producer is pending Task 12; no release has been activated." >&2
	@exit 1
integration:
	python3 scripts/infrastructure_smoke.py
