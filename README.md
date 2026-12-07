# SET 05 — Same-Day Warehouse Dispatch Failure (Mini MLOps)

A compact, VS Code-friendly project covering synthetic data generation, versioned CSVs,
feature engineering, model comparison, MLflow tracking, Prefect orchestration, FastAPI
serving, CLI prediction, tests and GitHub Actions.

## 1. Setup (Windows PowerShell)

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run `.venv\Scripts\python.exe` directly.

## 2. Generate data and splits

```powershell
python src/generate_data.py
```

Creates `data/raw/V1.csv`, `data/raw/V2.csv` and deterministic train/validation/test
splits in `data/splits/`. The `record_id` column is never used as a model feature.

## 3. Train and evaluate

```powershell
python src/train.py
```

Trains Logistic Regression, Random Forest and HistGradientBoosting; tunes the Random
Forest using validation data; selects the winner by pooled validation macro-F1; logs
runs to MLflow when installed; saves the selected full preprocessing/model pipeline to
`artifacts/best_model.joblib`; and writes metrics and feature-store data.

```powershell
mlflow ui --backend-store-uri ./mlruns
```
Open the local address printed by MLflow.

## 4. Run automated workflow (optional Prefect)

```powershell
python src/flow.py
```

This runs data generation, training and evaluation as a Prefect flow. The ordinary
scripts also work without Prefect.

## 5. Start API and test it (no Swagger UI needed)

Terminal 1:
```powershell
uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Terminal 2:
```powershell
python scripts/api_demo.py
```

The demo sends two valid requests and one invalid request using Python `requests`.
Endpoints: `GET /health`, `POST /predict`.

## 6. Predict from a CSV

```powershell
python predict.py --input data/raw/V2.csv --output predictions.csv
```

Output columns: `record_id,prediction` (0 = Dispatch on Track, 1 = Dispatch at Risk).

## 7. Tests

```powershell
pytest -q
```

GitHub Actions runs tests on every push and pull request.

## 8. Push to GitHub

1. Extract this ZIP.
2. Open the extracted `warehouse_dispatch_mlops` folder in VS Code.
3. Run the setup and training commands above.
4. Create an empty GitHub repository.
5. In the VS Code terminal:

```powershell
git init
git add .
git commit -m "Add warehouse dispatch MLOps mini project"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
```

Do **not** upload `.venv`, `mlruns`, or Python cache folders. They are ignored by `.gitignore`.
Upload the extracted project folder contents, not just the ZIP, so the examiner can run it.
You can also attach the ZIP as a GitHub Release asset if your instructor specifically wants
the ZIP file.

## Dataset design

V1 contains 800 records (seed 42); V2 contains 400 changed-condition records (seed 43).
Both use the specified normalized sampling and risk/noise formula. Each version is split
60/20/20 with seed 21. Feature engineering is limited to observable input columns.
The model is selected on validation macro-F1 only; locked test sets are used only for
final reporting.
