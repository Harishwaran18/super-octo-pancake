.PHONY: install install-dev test test-core coverage lint lint-fix format pre-commit demo benchmark build docker clean

PYTHON ?= python

install:
	$(PYTHON) -m pip install -e ".[vision,export]"

install-dev:
	$(PYTHON) -m pip install -e ".[vision,export,dev]"
	pre-commit install

test:
	PYTHONPATH=src $(PYTHON) -m pytest -v

test-core:
	PYTHONPATH=src $(PYTHON) -m unittest discover -s tests -v

coverage:
	PYTHONPATH=src $(PYTHON) -m pytest --cov=surgtrack --cov-report=term-missing --cov-report=html

lint:
	$(PYTHON) -m ruff check src tests scripts

lint-fix:
	$(PYTHON) -m ruff check --fix src tests scripts

format:
	$(PYTHON) -m ruff format src tests scripts

pre-commit:
	pre-commit run --all-files

demo:
	PYTHONPATH=src $(PYTHON) scripts/generate_demo.py --backend pure --output assets/occlusion_demo.gif

benchmark:
	PYTHONPATH=src $(PYTHON) scripts/benchmark_fps.py --profile rtx4060 --synthetic

build:
	$(PYTHON) -m build

docker:
	docker build -t surgtrack:latest .

clean:
	rm -rf build dist *.egg-info .pytest_cache .ruff_cache .coverage htmlcov
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
