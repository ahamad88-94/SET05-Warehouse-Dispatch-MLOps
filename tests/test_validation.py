import pytest
from fastapi.testclient import TestClient
from src.api import app

client = TestClient(app)

def test_valid_payload_is_accepted_by_schema():
    # Model must be trained before testing the live prediction route.
    from src.api import MODEL_PATH
    if not MODEL_PATH.exists():
        pytest.skip("Run training before API prediction test")
    response = client.post("/predict", json={
        "open_orders": 100, "items_per_order": 3, "robot_availability": 90,
        "picker_availability": 90, "packing_queue": 10, "minutes_to_cutoff": 180,
        "aisle_congestion": 10, "priority_batch": 0})
    assert response.status_code == 200
    assert response.json()["prediction"] in (0, 1)

def test_negative_open_orders_rejected():
    response = client.post("/predict", json={
        "open_orders": -1, "items_per_order": 3, "robot_availability": 90,
        "picker_availability": 90, "packing_queue": 10, "minutes_to_cutoff": 180,
        "aisle_congestion": 10, "priority_batch": 0})
    assert response.status_code == 422

def test_invalid_robot_availability_rejected():
    response = client.post("/predict", json={
        "open_orders": 100, "items_per_order": 3, "robot_availability": 120,
        "picker_availability": 90, "packing_queue": 10, "minutes_to_cutoff": 180,
        "aisle_congestion": 10, "priority_batch": 0})
    assert response.status_code == 422
