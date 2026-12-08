import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

parser = argparse.ArgumentParser()
parser.add_argument("--train_data", type=str)
parser.add_argument("--n_estimators", type=int, default=100)
parser.add_argument("--model_output", type=str)
args = parser.parse_args()

FEATURES = ["temperature_c", "vibration_mm_s", "pressure_kpa", "runtime_hours", "thermal_load"]

df = pd.read_csv(Path(args.train_data) / "train.csv")
print(f"Training on {len(df)} rows with n_estimators={args.n_estimators}")

model = RandomForestClassifier(n_estimators=args.n_estimators, random_state=42)
model.fit(df[FEATURES], df["failure_within_7d"])

model_dir = Path(args.model_output)
model_dir.mkdir(parents=True, exist_ok=True)
joblib.dump(model, model_dir / "model.joblib")

print(f"Saved the model to {model_dir}")
