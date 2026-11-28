.PHONY: install test experiments quick clean

install:
	pip install -r requirements.txt

test:
	python -m pytest -q

experiments:
	python experiments/run_all.py

quick:
	python experiments/run_all.py --quick

clean:
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +
	rm -rf .pytest_cache
