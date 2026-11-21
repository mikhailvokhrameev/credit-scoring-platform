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
	python3 scripts/host_environment.py
deploy-models:
	@test -n "$(RELEASE_ID)" || (echo "Set RELEASE_ID to a new immutable release name" >&2; exit 1)
	python3 scripts/host_environment.py release --release-id "$(RELEASE_ID)" --activate $(if $(filter 1,$(LOCAL_MLFLOW)),--local-mlflow,)
integration:
	python3 scripts/infrastructure_smoke.py
