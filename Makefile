.PHONY: install-datasets cache test smoke pipeline analyze evaluate api dashboard web

install-datasets:
	python scripts/install_datasets.py

cache:
	python scripts/precompute_cache.py

test:
	python -m pytest -q tests -m "not slow"

smoke:
	python -m pytest -q tests/test_loghub_smoke.py

pipeline:
	python -m logpulse.orchestrator.graph --dataset $(or $(DATASET),hdfs_synthetic)

analyze:
	python scripts/run_pipeline.py --input input --output output --no-llm

evaluate:
	python scripts/evaluate.py --run $(RUN)

api:
	uvicorn logpulse.api.server:app --host 0.0.0.0 --port 8000 --reload

dashboard:
	streamlit run dashboard/app.py

web:
	cd web && npm run dev
