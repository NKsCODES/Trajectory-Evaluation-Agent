.PHONY: install lint typecheck test eval serve payments up down

install:
	uv venv && uv pip install -e ".[dev,eval,openai,anthropic,postgres]"

lint:
	ruff check src tests && ruff format --check src tests

typecheck:
	mypy

test:
	pytest --cov=trajeval --cov-report=term-missing

eval:
	trajeval eval --out reports --max-damage-rate 0 --min-hidden-detected 1.0

serve:
	trajeval serve --reload

payments:
	trajeval payments

up:
	docker compose up --build -d

down:
	docker compose down
