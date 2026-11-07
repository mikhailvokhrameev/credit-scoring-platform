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
