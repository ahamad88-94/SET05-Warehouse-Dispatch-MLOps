import argparse
from pathlib import Path
import joblib
import pandas as pd
from src.features import RAW_FEATURES

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Input CSV path")
    parser.add_argument("--output", required=True, help="Output CSV path")
    args = parser.parse_args()
    model_path = Path("artifacts/best_model.joblib")
    if not model_path.exists():
        raise SystemExit("Model missing. Run python src/generate_data.py and python src/train.py first.")
    df = pd.read_csv(args.input)
    missing = [c for c in RAW_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    pred = joblib.load(model_path).predict(df[RAW_FEATURES])
    pd.DataFrame({"record_id": df["record_id"] if "record_id" in df else range(len(df)),
                  "prediction": pred.astype(int)}).to_csv(args.output, index=False)
    print(f"Saved predictions to {args.output}")

if __name__ == "__main__":
    main()
