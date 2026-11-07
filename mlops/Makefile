.PHONY: check lint test smoke notebooks

check: lint test

lint:
	uv run --locked ruff check src tests

test:
	uv run --locked pytest -q

smoke:
	uv run --locked pytest -q -m smoke

notebooks:
	uv run --locked --group notebooks jupyter nbconvert --to notebook --execute notebooks/04_interpretation.ipynb --output-dir $$(mktemp -d)
