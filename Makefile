# Convenience wrapper for the CLEM project.
# Use `make help` for an annotated list of targets.

PY := .venv/bin/python
PIP := .venv/bin/pip

.PHONY: help install train analyze figures dedup clean

help:  ## List the available targets.
	@awk 'BEGIN {FS = ":.*?## "} /^[a-zA-Z_-]+:.*?## / {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

install:  ## Create a venv and install all dependencies.
	python3 -m venv .venv
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	@echo
	@echo "Environment ready. Activate with:  source .venv/bin/activate"

train:  ## Run the full hyperparameter sweep (4*5*3*20 = 1200 runs, DDP).
	@if [ -z "$$N_GPUS" ]; then \
		echo "Set N_GPUS=<number of GPUs>, e.g.  make train N_GPUS=4"; \
		exit 1; \
	fi
	$(PY) -m torch.distributed.run --nproc_per_node=$$N_GPUS main.py

analyze:  ## Generate all figures and statistics from runs/experiment_results.csv.
	$(PY) analysis.py

figures:  ## (Re)generate the two architecture diagrams (Figures 3.3, 3.4).
	$(PY) create_diagram.py

dedup:  ## Deduplicate the raw CSV (1241 -> 1200 rows) by removing crash-resume artifacts.
	$(PY) deduplicate_csv.py

clean:  ## Remove generated analysis outputs (keeps the CSVs).
	rm -rf runs/analysis runs/anomalies
