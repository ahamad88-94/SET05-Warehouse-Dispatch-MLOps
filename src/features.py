"""Shared, deterministic feature engineering used by training and inference."""
import numpy as np
import pandas as pd

RAW_FEATURES = [
    "open_orders", "items_per_order", "robot_availability",
    "picker_availability", "packing_queue", "minutes_to_cutoff",
    "aisle_congestion", "priority_batch"
]

def add_features(frame: pd.DataFrame) -> pd.DataFrame:
    x = frame[RAW_FEATURES].copy()
    # Observable operational indicators; no target, noise, or simulation equation.
    x["estimated_item_load"] = x["open_orders"] * x["items_per_order"]
    x["queue_per_robot"] = x["packing_queue"] / x["robot_availability"].clip(lower=1)
    x["congestion_per_picker"] = x["aisle_congestion"] / x["picker_availability"].clip(lower=1)
    x["time_pressure"] = 1 / x["minutes_to_cutoff"].clip(lower=1)
    return x
