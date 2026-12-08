.PHONY: install-datasets cache test smoke pipeline analyze evaluate api dashboard web docker-build docker-serve docker-analyze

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

docker-build:
	docker build -t logai:latest .

docker-serve:
	docker run --rm -p 8000:8000 -p 8501:8501 -v "$(CURDIR)/input:/data/input" -v "$(CURDIR)/output:/data/output" logai:latest serve

docker-analyze:
	docker run --rm -v "$(CURDIR)/input:/data/input" -v "$(CURDIR)/output:/data/output" logai:latest analyze
