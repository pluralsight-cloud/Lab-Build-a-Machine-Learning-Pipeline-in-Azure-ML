import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

parser = argparse.ArgumentParser()
parser.add_argument("--model_input", type=str)
parser.add_argument("--test_data", type=str)
parser.add_argument("--evaluation_report", type=str)
args = parser.parse_args()

FEATURES = ["temperature_c", "vibration_mm_s", "pressure_kpa", "runtime_hours", "thermal_load"]

model = joblib.load(Path(args.model_input) / "model.joblib")
df = pd.read_csv(Path(args.test_data) / "test.csv")

# Score the model on the held-back rows
predictions = model.predict(df[FEATURES])
metrics = {
    "test_rows": len(df),
    "accuracy": round(accuracy_score(df["failure_within_7d"], predictions), 4),
    "f1": round(f1_score(df["failure_within_7d"], predictions, zero_division=0), 4),
}

report_dir = Path(args.evaluation_report)
report_dir.mkdir(parents=True, exist_ok=True)
(report_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

print(f"Evaluated on {metrics['test_rows']} rows: accuracy={metrics['accuracy']} f1={metrics['f1']}")
