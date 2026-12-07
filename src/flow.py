"""Optional Prefect orchestration of the repeatable pipeline."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prefect import flow, task
from src.generate_data import main as generate
from src.train import main as train

@task
def generate_task():
    generate()

@task
def train_task():
    train()

@flow(name="warehouse-dispatch-mlops")
def dispatch_flow():
    generate_task()
    train_task()

if __name__ == "__main__":
    dispatch_flow()
