import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

parser = argparse.ArgumentParser()
parser.add_argument("--raw_data", type=str)
parser.add_argument("--train_data", type=str)
parser.add_argument("--test_data", type=str)
args = parser.parse_args()

# Read every monthly CSV in the input folder
csv_files = sorted(Path(args.raw_data).glob("**/*.csv"))
df = pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)
print(f"Read {len(csv_files)} file(s), {len(df)} rows")

# Drop readings the sensors never reported and derive the load feature
df = df.dropna(subset=["temperature_c", "vibration_mm_s", "pressure_kpa"])
df["thermal_load"] = df["temperature_c"] * df["vibration_mm_s"]

# Hold back 20% of the rows so the model is evaluated on data it never saw
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

train_dir = Path(args.train_data)
train_dir.mkdir(parents=True, exist_ok=True)
train_df.to_csv(train_dir / "train.csv", index=False)

test_dir = Path(args.test_data)
test_dir.mkdir(parents=True, exist_ok=True)
test_df.to_csv(test_dir / "test.csv", index=False)

print(f"Wrote {len(train_df)} training rows and {len(test_df)} test rows")
