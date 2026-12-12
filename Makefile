.PHONY: test verify app audit
test:
	python -m pytest -q
verify:
	python -m morphmamba.cli verify --device cpu
app:
	python run_app.py
audit:
	python -m ruff check morphmamba app tests scripts/python run_app.py
