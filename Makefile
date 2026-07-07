.PHONY: help install dev test lint up down logs migrate seed benchmark benchmark-api

help:
	@echo "install        pip install runtime deps"
	@echo "dev            pip install runtime + dev deps"
	@echo "test           run pytest (fully offline, no services needed)"
	@echo "lint           ruff check"
	@echo "up             docker compose up (postgres, redis, opensearch, rabbitmq, api, worker)"
	@echo "down           docker compose down"
	@echo "migrate        alembic upgrade head"
	@echo "seed           seed 2,400 docs into the running API"
	@echo "benchmark      in-process quality+latency benchmark (real models)"
	@echo "benchmark-api  latency benchmark against the live API"

install:
	pip install -r requirements.txt

dev:
	pip install -r requirements-dev.txt

test:
	python -m pytest tests/ -v

lint:
	ruff check app tests benchmarks scripts

up:
	docker compose up --build -d
	@echo "API:        http://localhost:8000/docs"
	@echo "OpenSearch: http://localhost:9200"
	@echo "RabbitMQ:   http://localhost:15672 (guest/guest)"

down:
	docker compose down

logs:
	docker compose logs -f api worker

migrate:
	alembic upgrade head

seed:
	python scripts/seed_corpus.py --api http://localhost:8000 --docs-per-topic 400 --paragraphs 28

benchmark:
	python -m benchmarks.run_benchmark --docs-per-topic 8 --runs 3

benchmark-api:
	python -m benchmarks.run_benchmark --api http://localhost:8000 --runs 3
