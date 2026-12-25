.PHONY: setup test lint smoke check cuda
setup:
	uv sync --locked --extra config --extra data
test:
	uv run --no-sync pytest
lint:
	uv run --no-sync ruff check .
	uv run --no-sync mypy --python-version "$$(uv run --no-sync python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
smoke:
	uv run --no-sync aerotwin --grid 32
	uv run --no-sync aerotwin-experiment numerics.grid=32
check: lint test smoke
cuda:
	cmake -S csrc -B build/cuda -DCMAKE_BUILD_TYPE=Release
	cmake --build build/cuda
	ctest --test-dir build/cuda --output-on-failure
