"""Generate the assignment's deterministic V1 and V2 synthetic datasets."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SPLITS = ROOT / "data" / "splits"

def make_dataset(n: int, seed: int, changed: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    # Independent normalized draws. Binary priority is Bernoulli(0.5).
    z = rng.uniform(0, 1, size=(n, 8))
    if changed:
        z[:, 0] = rng.uniform(0.25, 1, n)   # open_orders
        z[:, 2] = rng.uniform(0, 0.75, n)   # robot_availability
        z[:, 4] = rng.uniform(0.25, 1, n)   # packing_queue
        z[:, 6] = rng.uniform(0.25, 1, n)   # aisle_congestion
    z[:, 7] = rng.binomial(1, 0.5, n)

    # Map to physical values; integer counts are rounded, then normalized values
    # are recomputed from the resulting physical values.
    open_orders = np.rint(10 + z[:, 0] * (500 - 10)).astype(int)
    items = np.rint(1 + z[:, 1] * (18 - 1)).astype(int)
    robots = 40 + z[:, 2] * 60
    pickers = 40 + z[:, 3] * 60
    queue = np.rint(z[:, 4] * 180).astype(int)
    cutoff = 20 + z[:, 5] * 220
    congestion = z[:, 6] * 100
    priority = z[:, 7].astype(int)

    a = (open_orders - 10) / 490
    b = (items - 1) / 17
    c = (robots - 40) / 60
    d = (pickers - 40) / 60
    e = queue / 180
    f = (cutoff - 20) / 220
    g = congestion / 100
    h = priority

    risk = (0.17*a + 0.09*b + 0.12*(1-c) + 0.10*(1-d) +
            0.14*e + 0.15*(1-f) + 0.09*g - 0.04*h +
            0.18*a*(1-c))
    noise = rng.normal(0, 0.09, n)
    target = ((risk + noise) >= 0.49).astype(int)

    return pd.DataFrame({
        "record_id": [f"{'V2' if changed else 'V1'}_{i+1:04d}" for i in range(n)],
        "open_orders": open_orders,
        "items_per_order": items,
        "robot_availability": np.round(robots, 2),
        "picker_availability": np.round(pickers, 2),
        "packing_queue": queue,
        "minutes_to_cutoff": np.round(cutoff, 2),
        "aisle_congestion": np.round(congestion, 2),
        "priority_batch": priority,
        "dispatch_missed": target
    })

def save_splits(df: pd.DataFrame, version: str) -> None:
    # Split with seed 21: 60% train, 20% validation, 20% locked test.
    train, remainder = train_test_split(
        df, test_size=0.4, random_state=21, stratify=df["dispatch_missed"])
    valid, test = train_test_split(
        remainder, test_size=0.5, random_state=21, stratify=remainder["dispatch_missed"])
    for name, part in (("train", train), ("validation", valid), ("test", test)):
        part.to_csv(SPLITS / f"{version}_{name}.csv", index=False)

def main():
    RAW.mkdir(parents=True, exist_ok=True)
    SPLITS.mkdir(parents=True, exist_ok=True)
    for version, df in (("V1", make_dataset(800, 42)),
                        ("V2", make_dataset(400, 43, changed=True))):
        df.to_csv(RAW / f"{version}.csv", index=False)
        save_splits(df, version)
    print("Generated V1 (800) and V2 (400), plus train/validation/test splits.")

if __name__ == "__main__":
    main()
