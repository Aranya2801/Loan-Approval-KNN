.PHONY: data train test dashboard api clean

data:
	python3 data/generate_dataset.py

train:
	python3 src/train.py

test:
	python3 -m pytest tests/ -v --tb=short

dashboard:
	streamlit run dashboard/app.py

api:
	uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload

report:
	python3 src/generate_report.py

clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true

all: data train test
