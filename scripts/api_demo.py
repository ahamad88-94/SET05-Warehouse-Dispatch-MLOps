"""API client demo: two valid predictions and one rejected request."""
import requests

URL = "http://127.0.0.1:8000/predict"
valid_examples = [
    {"open_orders": 120, "items_per_order": 4, "robot_availability": 90,
     "picker_availability": 88, "packing_queue": 20, "minutes_to_cutoff": 180,
     "aisle_congestion": 15, "priority_batch": 0},
    {"open_orders": 460, "items_per_order": 15, "robot_availability": 48,
     "picker_availability": 55, "packing_queue": 150, "minutes_to_cutoff": 30,
     "aisle_congestion": 90, "priority_batch": 1}
]
for i, payload in enumerate(valid_examples, 1):
    response = requests.post(URL, json=payload, timeout=10)
    print(f"Valid example {i}: HTTP {response.status_code} | {response.json()}")
invalid = dict(valid_examples[0], robot_availability=120)
response = requests.post(URL, json=invalid, timeout=10)
print(f"Invalid example: HTTP {response.status_code} | {response.json()}")
