.PHONY: test fetch probe run-c0 run-c1 run-c2 run-c3 run-c4 run-all resume-all audit figures

PYTHON ?= python3
PYTEST_FLAGS = -p no:cacheprovider -v

test:
	PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. $(PYTHON) -m pytest $(PYTEST_FLAGS) tests/test_v11_contract.py

probe:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) scripts/fetch_models.py --probe-only

fetch:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) scripts/fetch_models.py --workers 12

run-c0:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) bench/orchestrate.py --cell c0 --verify-hashes

run-c1:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) bench/orchestrate.py --cell c1 --replicates 5

run-c2:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) bench/orchestrate.py --cell c2

run-c3:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) bench/orchestrate.py --cell c3

run-c4:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) bench/orchestrate.py --cell c4

run-all:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) bench/orchestrate.py --cell all --replicates 5 --verify-hashes

resume-all:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) bench/orchestrate.py --cell all --replicates 5 --resume

audit:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) scripts/audit_artifacts.py --results-dir results --require-full-pack

figures:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) scripts/generate_editorial_svgs.py --results-dir results --out-dir editorial_assets
