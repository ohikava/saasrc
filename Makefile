PY := .venv/bin/python
PYTHON312 := /Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12

.PHONY: venv install test data smoke benchmark clean

venv:
	uv venv --python $(PYTHON312) .venv

install:
	uv pip install --python $(PY) torch numpy pyyaml tqdm requests pytest
	uv pip install --python $(PY) -e .

test:
	$(PY) -m pytest -q

data:
	$(PY) -m recsys.data.download --dataset ml-1m

# Quick correctness check (1-2 epochs, not converged).
smoke:
	$(PY) -m recsys.train --config configs/sasrec_ml1m.yaml --epochs 2 --smoke

# Full reproduction run (hours). Override EPOCHS/CONFIG as needed.
train:
	$(PY) -m recsys.train --config configs/sasrec_ml1m.yaml

# Negatives x losses grid. Add --smoke for a fast subset.
benchmark:
	$(PY) experiments/run_benchmark.py --config configs/benchmark.yaml

clean:
	rm -rf results/checkpoints results/*.json .pytest_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
