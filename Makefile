.PHONY: install-datasets cache test pipeline api web demo

install-datasets:
	python scripts/install_datasets.py

cache:
	python scripts/precompute_cache.py

test:
	python -m pytest tests -v

pipeline:
	python -m logpulse.orchestrator.graph --dataset $(or $(DATASET),hdfs_synthetic)

api:
	uvicorn logpulse.api.server:app --host 0.0.0.0 --port 8000 --reload

web:
	cd web && npm run dev

demo:
	python scripts/precompute_cache.py
	uvicorn logpulse.api.server:app --host 0.0.0.0 --port 8000
