# Self-Evolving Neural Network for Adaptive Prediction

This repo implements the local project described in the blueprint PDF: an evolutionary neural architecture search pipeline for OPSSAT-AD satellite telemetry anomaly classification.

The v1 workflow uses the feature-level `dataset.csv` from OPSSAT-AD, trains a fixed MLP baseline, evolves compact MLP-style genomes, retrains the best architecture, and exposes saved artifacts in a Streamlit dashboard.

## Setup

Use Python 3.10, 3.11, or 3.12. PyTorch support for Python 3.13+ can lag behind, so avoid Python 3.14 for this project.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Commands

Download OPSSAT-AD feature data:

```powershell
python -m self_evolving_nn download-data
```

Train the fixed baseline:

```powershell
python -m self_evolving_nn train-baseline
```

Run a quick evolutionary smoke test:

```powershell
python -m self_evolving_nn evolve --quick
```

Run the default search:

```powershell
python -m self_evolving_nn evolve
```

Evaluate the saved best model:

```powershell
python -m self_evolving_nn evaluate
```

Launch the dashboard:

```powershell
streamlit run app.py
```

## Artifacts

Runs are stored under timestamped folders in `artifacts/`. The newest outputs are also copied into `artifacts/latest/`.

Expected files include:

- `best_model.pt`
- `best_genome.json`
- `baseline_model.pt`
- `baseline_metrics.json`
- `scaler.joblib`
- `feature_columns.json`
- `metrics.json`
- `evolution_log.csv`
- `fitness_progress.png`

## Notes

- The evolutionary fitness is validation F1 minus a small parameter-count penalty.
- The final test set is held out until evaluation. If OPSSAT provides a `train` column, `train == 0` is used as the held-out test set.
- Raw sequence modeling with `segments.csv`, LSTM/CNN baselines, crossover, and Hugging Face Spaces deployment are planned follow-up extensions.
