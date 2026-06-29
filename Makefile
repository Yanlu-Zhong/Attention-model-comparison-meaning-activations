.PHONY: all test clean

all:
	python scripts/run_all.py

test:
	pytest -q

clean:
	rm -rf results/tables/*.csv results/figures/*.png .pytest_cache __pycache__
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
