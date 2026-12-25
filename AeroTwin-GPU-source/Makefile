.PHONY: setup test lint smoke check cuda
setup:
	uv sync --locked --extra config
test:
	uv run pytest
lint:
	uv run ruff check .
	uv run mypy
smoke:
	uv run aerotwin --grid 32
	uv run aerotwin-experiment numerics.grid=32
check: lint test smoke
cuda:
	cmake -S csrc -B build/cuda -DCMAKE_BUILD_TYPE=Release
	cmake --build build/cuda
	ctest --test-dir build/cuda --output-on-failure
