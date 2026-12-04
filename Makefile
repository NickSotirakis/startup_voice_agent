# Development tasks. `make check` runs everything CI-style.
PY := .venv/bin/python

.PHONY: check lint lint-py lint-js typecheck test coverage fix

check: lint typecheck test

lint: lint-py lint-js

lint-py:
	$(PY) -m ruff check .

lint-js:
	npx --no-install eslint static

typecheck:
	$(PY) -m mypy

test:
	$(PY) -m pytest -q -p no:cacheprovider

coverage:
	$(PY) -m pytest -q -p no:cacheprovider --cov --cov-report=term-missing

fix:
	$(PY) -m ruff check . --fix
