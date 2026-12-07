"""Train candidate classifiers, select by validation macro-F1, then test once."""
from pathlib import Path
import json
import warnings
import sys
import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (f1_score, precision_score, recall_score, accuracy_score,
                             confusion_matrix)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features import add_features, RAW_FEATURES

SPLITS = ROOT / "data" / "splits"
ART = ROOT / "artifacts"
STORE = ROOT / "feature_store"
ART.mkdir(exist_ok=True)
STORE.mkdir(exist_ok=True)

def load_split(part):
    frames = []
    for v in ("V1", "V2"):
        df = pd.read_csv(SPLITS / f"{v}_{part}.csv")
        df["dataset_version"] = v
        frames.append(df)
    return pd.concat(frames, ignore_index=True)

def make_pipeline(model):
    return Pipeline([
        ("features", FunctionTransformer(add_features, validate=False)),
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", model)
    ])

def metrics(y, pred):
    return {
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "precision_macro": float(precision_score(y, pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y, pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist()
    }

def maybe_log(name, params, result, version_note):
    try:
        import mlflow
        mlflow.set_experiment("warehouse-dispatch-failure")
        with mlflow.start_run(run_name=name):
            mlflow.log_params({**params, "data_versions": version_note})
            mlflow.log_metrics({k:v for k,v in result.items() if isinstance(v, (int,float))})
    except ImportError:
        warnings.warn("MLflow not installed; metrics are still saved locally.")

def main():
    train = load_split("train")
    valid = load_split("validation")
    y_train = train.pop("dispatch_missed")
    y_valid = valid.pop("dispatch_missed")
    train.pop("record_id"); train.pop("dataset_version")
    valid.pop("record_id"); valid.pop("dataset_version")

    # Reusable feature store uses the exact same transformation as the pipeline.
    all_raw = pd.concat([train, valid], ignore_index=True)
    add_features(all_raw).to_csv(STORE / "engineered_features_train_validation.csv", index=False)

    candidates = {
        "logistic_regression": make_pipeline(LogisticRegression(max_iter=1500, class_weight="balanced")),
        "random_forest": make_pipeline(RandomForestClassifier(
            n_estimators=300, random_state=21, class_weight="balanced", n_jobs=-1)),
        "hist_gradient_boosting": make_pipeline(HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.08, random_state=21))
    }
    results = {}
    for name, model in candidates.items():
        model.fit(train, y_train)
        pred = model.predict(valid)
        results[name] = {"validation": metrics(y_valid, pred)}
        maybe_log(name, {"algorithm": name}, results[name]["validation"], "V1+V2")
    # Tune one candidate; GridSearchCV sees training data only, selection uses validation.
    tuned = GridSearchCV(
        candidates["random_forest"],
        {"model__max_depth": [None, 8, 14], "model__min_samples_leaf": [1, 3]},
        scoring="f1_macro", cv=3, n_jobs=-1
    )
    tuned.fit(train, y_train)
    tuned_pred = tuned.best_estimator_.predict(valid)
    results["tuned_random_forest"] = {
        "validation": metrics(y_valid, tuned_pred),
        "best_params": tuned.best_params_
    }
    maybe_log("tuned_random_forest", tuned.best_params_,
              results["tuned_random_forest"]["validation"], "V1+V2")

    winner_name = max(results, key=lambda k: results[k]["validation"]["macro_f1"])
    winner = tuned.best_estimator_ if winner_name == "tuned_random_forest" else candidates[winner_name]
    # Refit selected pipeline on train + validation only after validation-based selection.
    x_refit = pd.concat([train, valid], ignore_index=True)
    y_refit = pd.concat([y_train, y_valid], ignore_index=True)
    winner.fit(x_refit, y_refit)
    joblib.dump(winner, ART / "best_model.joblib")

    # Locked test is used only after model choice and final refit.
    test_rows = []
    for version in ("V1", "V2"):
        test = pd.read_csv(SPLITS / f"{version}_test.csv")
        x = test[RAW_FEATURES]
        y = test["dispatch_missed"]
        test_rows.append({"version": version, **metrics(y, winner.predict(x))})
    pooled = pd.concat([pd.read_csv(SPLITS / f"{v}_test.csv") for v in ("V1","V2")])
    test_rows.append({"version": "pooled", **metrics(pooled["dispatch_missed"], winner.predict(pooled[RAW_FEATURES]))})

    # Baseline comparison on the same locked test data.
    baseline = make_pipeline(LogisticRegression(max_iter=1500, class_weight="balanced"))
    baseline.fit(x_refit, y_refit)
    baseline_rows = []
    for version in ("V1", "V2"):
        test = pd.read_csv(SPLITS / f"{version}_test.csv")
        baseline_rows.append({"version": version, **metrics(test.dispatch_missed, baseline.predict(test[RAW_FEATURES]))})
    baseline_rows.append({"version":"pooled", **metrics(pooled.dispatch_missed, baseline.predict(pooled[RAW_FEATURES]))})

    report = {"selected_model": winner_name, "validation_results": results,
              "final_test_results": test_rows, "baseline_test_results": baseline_rows}
    (ART / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
