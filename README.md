# Build a Machine Learning Pipeline in Azure ML

Starter files for the lab: the three Python scripts you package as Azure Machine Learning components, and the telemetry data the pipeline reads.

## Files

| File | Role |
|---|---|
| `src/prep.py` | Cleans the telemetry readings and splits them into training and test sets |
| `src/train.py` | Trains a failure prediction model on the training set |
| `src/evaluate.py` | Scores the model on the test set and writes `metrics.json` |
| `data/telemetry-2026-01.csv` | Machine telemetry readings for January 2026 |
| `data/telemetry-2026-02.csv` | Machine telemetry readings for February 2026 |
