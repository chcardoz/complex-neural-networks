# Makefile for Complex Neural Networks Project
# Uses uv run to ensure virtual environment is activated

.PHONY: help install run run-streamlit test clean lint format

# Default target
help:
	@echo "Complex Neural Networks - Available Commands:"
	@echo ""
	@echo "  install        Install dependencies using uv"
	@echo "  run            Run command-line experiments"
	@echo "  run-streamlit  Launch Streamlit web application"
	@echo "  test           Run tests (if available)"
	@echo "  lint           Run linting with flake8"
	@echo "  format         Format code with black"
	@echo "  clean          Clean generated files and cache"
	@echo "  help           Show this help message"
	@echo ""

# Install dependencies
install:
	@echo "Installing dependencies with uv..."
	uv sync
	@echo "Dependencies installed successfully!"

# Run command-line experiments
run: install
	@echo "Running complex neural network experiments..."
	uv run python main.py

# Launch Streamlit web application
run-streamlit: install
	@echo "Launching Streamlit web application..."
	uv run streamlit run app.py

# Run tests (placeholder for future test implementation)
test: install
	@echo "Running tests..."
	@echo "No tests implemented yet. Use 'make run' to test the main functionality."

# Lint code with flake8
lint: install
	@echo "Running linting with flake8..."
	uv run flake8 models/ training/ data/ utils/ main.py app.py

# Format code with black
format: install
	@echo "Formatting code with black..."
	uv run black models/ training/ data/ utils/ main.py app.py

# Clean generated files and cache
clean:
	@echo "Cleaning project..."
	rm -rf __pycache__/
	rm -rf */__pycache__/
	rm -rf .pytest_cache/
	rm -rf .coverage
	rm -rf *.png
	rm -rf *.jpg
	rm -rf *.jpeg
	rm -rf *.pdf
	rm -rf .streamlit/
	@echo "Cleanup completed!"

# Quick development commands
dev-install: install
	@echo "Development environment ready!"

# Run with specific parameters
run-epochs:
	@echo "Running with custom epochs..."
	uv run python -c "import sys; sys.path.append('.'); from main import run_experiments; results, data_loader = run_experiments(num_epochs=5, batch_size=64); print('Quick experiment completed!')"

# Show project info
info:
	@echo "Complex Neural Networks Project"
	@echo "=============================="
	@echo "Python version: $(shell uv run python --version)"
	@echo "PyTorch version: $(shell uv run python -c 'import torch; print(torch.__version__)')"
	@echo "Project structure:"
	ls -la
