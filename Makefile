export UV_CACHE_DIR = $(HOME)/goinfre/.cache/uv
export HF_HOME = $(HOME)/goinfre/.cache/huggingface

.PHONY: install run debug clean lint

install:
	uv sync

run: install
	uv run python3 -m src $(ARGS) 


debug: install
	uv run python -m pdb -m src

clean: install
	rm -rf data/processed
	find . -type d -name __pycache__ -exec rm -rf {} +
	rm -rf .mypy_cache .pytest_cache

lint: install
	uv run flake8 src
	uv run mypy src --warn-return-any --warn-unused-ignores \
		--ignore-missing-imports --disallow-untyped-defs --check-untyped-defs