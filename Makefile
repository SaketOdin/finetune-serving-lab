.PHONY: install install-ml lint test test-fast data data-check smoke-train baseline eval-claude report serve loadtest up-cpu up-gpu down

install:
	pip install -e ".[dev]"

install-ml:  ## CPU torch from the PyTorch CPU index, then the ML extra
	pip install torch --index-url https://download.pytorch.org/whl/cpu
	pip install -e ".[ml,dev]"

lint:
	ruff check . && mypy ftl tests

test:
	pytest -q

test-fast:  ## skip the CPU smoke-train
	pytest -q -m "not slow"

data:
	python -m ftl.data.build

data-check:
	python -m ftl.data.build --check

smoke-train:
	python -m ftl.train.trainer --config configs/tiny_cpu.yaml

baseline:
	python -m ftl.eval.run --predictor rules

eval-claude:
	python -m ftl.eval.run --predictor claude --name claude-opus-5-5

report:
	python -m ftl.eval.report reports/*.json -o reports/REPORT.md

serve:  ## stub engine; set FTL_ENGINE=hf to load a real model
	uvicorn --factory ftl.serve.app:create_app --port 8001

loadtest:
	python -m ftl.serve.loadtest --base-url http://localhost:8001 --requests 200 --concurrency 16

up-cpu:
	docker compose --profile cpu up --build -d

up-gpu:
	docker compose --profile gpu up -d

down:
	docker compose --profile cpu --profile gpu down
