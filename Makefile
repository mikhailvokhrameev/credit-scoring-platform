.PHONY: check-mlops check-backend check-frontend smoke

check-mlops:
	cd mlops && uv sync --locked --group dev
	$(MAKE) -C mlops check

check-backend:
	cd apps/credit-risk-sandbox/backend && uv sync --locked
	cd apps/credit-risk-sandbox/backend && SECRET_KEY=$${SECRET_KEY:-test-only-component-check-key} uv run --locked pytest -q

check-frontend:
	cd apps/credit-risk-sandbox/frontend && npm ci
	cd apps/credit-risk-sandbox/frontend && npm run build

smoke:
	cd mlops && uv sync --locked --group dev
	$(MAKE) -C mlops smoke

.PHONY: infra-up up down train-all deploy-models integration
infra-up:
	docker compose up -d --build --wait postgres mlflow
up:
	mkdir -p artifacts/releases
	docker compose up -d --build --wait postgres mlflow serving backend frontend
down:
	docker compose down
train-all:
	python3 scripts/host_environment.py
deploy-models:
	@test -n "$(RELEASE_ID)" || (echo "Set RELEASE_ID to an existing checked release" >&2; exit 1)
	python3 scripts/host_environment.py release --activate-existing "$(RELEASE_ID)"
integration:
	python3 scripts/infrastructure_smoke.py
