# CLEM: A Cyclic Latent Embedding Meta-learner for Few-shot Learning on Unseen Classes

This repository contains the source code, raw experimental data, and analysis
pipeline accompanying the master's thesis *CLEM: A Cyclic Latent Embedding
Meta-learner for Few-shot Learning on Unseen Classes* by Patrick Karlsen
(University of Agder, supervised by Prof. Morten Goodwin, 2026).

CLEM is a neural architecture that performs few-shot classification on classes
never seen during meta-training by adapting a single latent embedding vector
through a small, weight-shared *Learning block* at every step of a support
sequence. The network's weights are frozen at deployment time; all
task-specific adaptation lives in the latent state. See Chapter 1 of the
thesis for the full motivation and Chapter 3 for the architectural details.

## Repository layout

| File | Role | Thesis reference |
|---|---|---|
| `main.py` | Defines the CLEM model and runs the full hyperparameter sweep. | Chapter 3 |
| `analysis.py` | Reads the per-run CSV and produces every figure and statistic in Chapter 4. | Chapter 4 |
| `create_diagram.py` | Generates Figures 3.3 and 3.4 (the architecture diagrams) using Graphviz. | Section 3.2, 3.3 |
| `deduplicate_csv.py` | Removes 41 crash-resume duplicate rows from the raw CSV. | Appendix C |
| `runs/experiment_results.csv` | Deduplicated per-run results (1200 rows = 60 conditions x 20 seeds). | Chapter 4 |
| `runs/experiment_results_undeduplicated.csv` | Raw 1241-row CSV before deduplication. | Appendix C |
| `runs/experiment_summary.csv` | Per-condition summary statistics. | Chapter 4 |
| `runs/statistical_significance_report.csv` | Per-condition paired-t-test results. | Table 4.3 |
| `requirements.txt` | Runtime dependencies. | |
| `Makefile` | One-line commands for the common workflows. | |

## Setup

### Quick start (with `make`)

```bash
make install                  # creates .venv and installs all dependencies
source .venv/bin/activate     # activate the environment
make help                     # list the available targets
```

### Manual setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### System requirements

- Python 3.10 or newer
- For `create_diagram.py`: the Graphviz system binaries (`dot` command) must
  be installed separately. On Debian/Ubuntu: `sudo apt install graphviz`.
  On macOS: `brew install graphviz`. On Windows: see https://graphviz.org/.
- For `make train`: one or more NVIDIA GPUs with CUDA-compatible drivers.
  Training was performed on multi-GPU setups using PyTorch's
  `DistributedDataParallel`. A single-GPU run is possible by setting
  `N_GPUS=1` but will take considerably longer.

## Reproducing the thesis

### Regenerating the figures and tables of Chapter 4

The deduplicated CSV (`runs/experiment_results.csv`) is included in the
repository, so the entire analysis can be reproduced without re-running the
sweep:

```bash
make analyze                  # writes figures to runs/analysis/
```

### Regenerating the architecture diagrams (Figures 3.3 and 3.4)

```bash
make figures                  # writes mae_core_architecture.png and
                              # mae_temporal_macro.png to the working directory
```

### Re-running the full hyperparameter sweep

The sweep is expensive: 1200 runs across the 4 x 5 x 3 grid, with 5 epochs
each on CIFAR-100, took several days on multi-GPU hardware during the
original experiments. Re-running it is optional; the included CSVs are
sufficient to regenerate every figure and statistic in the thesis.

```bash
make train N_GPUS=4           # adjust N_GPUS for your hardware
```

The script writes per-run results to `runs/experiment_results.csv` and
flagged-anomaly diagnostics to `runs/anomalies/`. Crash-resume duplicates
can be cleaned up with:

```bash
make dedup                    # move time-estimation run to end, remove
                              # 41 interrupted-then-rerun rows
```

See the docstrings in `deduplicate_csv.py` and Appendix C of the thesis
for the reasoning behind that step.

## Mapping from the code to the thesis

- The dual-stream encoder--decoder architecture (Section 3.2 of the thesis)
  is the `CLEM` class in `main.py`. Method docstrings reference the
  corresponding subsections.
- The cyclic training loop (Section 3.3) lives in `CLEM.forward()`. The
  three-step structure is annotated in the function body.
- The composite loss (Section 3.4, Equations 3.7--3.10) is computed in the
  same method, with the clipped improvement loss using `torch.clamp` on the
  no-learn loss value.
- The disjoint-classes evaluation protocol (Section 3.5.1) is implemented in
  the `train_dual_stream` function via the deterministic class shuffle
  keyed on `run_idx`.
- The anomaly-detection and secondary-test-set protocol (Section 3.7) is
  implemented at the end of `train_dual_stream`.

Variable names in the code use the thesis notation: the latent embedding
is `z`, the Learning block is `learning_block`, the encoder's
token-sequence output is `tokens_full`, etc. The implementation legacy
name `aux` is retained only in the loss subscript `L_aux` for continuity
with Equation 3.8.

## Citation

If you use this code or refer to the experiments, please cite the thesis:

```
Karlsen, P. (2026). CLEM: A Cyclic Latent Embedding Meta-learner for
Few-shot Learning on Unseen Classes. Master's thesis, University of Agder.
```

See `CITATION.cff` for a machine-readable version.

## License

MIT. See `LICENSE` for the full text.
