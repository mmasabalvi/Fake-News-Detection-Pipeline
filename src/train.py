import os
import pickle
import argparse
import mlflow
import mlflow.sklearn
import pandas as pd
from time import sleep
from pathlib import Path
from mlflow.tracking import MlflowClient
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt

# -------------------------------------------------------------------
# Config (file paths & MLflow)
# -------------------------------------------------------------------
DATA_PATH = "./data/processed/clean_news.csv"      # adjust if different
MODEL_OUT = "./data/models/model.pkl"              # best model saved here (for your Flask app)
MODEL_NAME = "FakeNewsDetector"                    # name in MLflow Model Registry
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
# optional: change experiment via env var
EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "fake-news-detection")

# -------------------------------------------------------------------
# CLI for MLproject (keeps your defaults)
# -------------------------------------------------------------------
def _parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="both", choices=["lr", "rf", "both"],
                   help="Which model(s) to run: lr, rf, or both")
    p.add_argument("--tfidf-max-features-lr", type=int, default=5000)
    p.add_argument("--lr-max-iter", type=int, default=400)
    p.add_argument("--tfidf-max-features-rf", type=int, default=7000)
    p.add_argument("--rf-n-estimators", type=int, default=200)
    p.add_argument("--rf-max-depth", default="None",
                   help='Use "None" for unlimited depth, or an int (e.g., 20)')
    return p.parse_args()

# -------------------------------------------------------------------
def _plot_and_log_cm(y_true, y_pred, title):
    print(f"[{title}] Plotting confusion matrix...", flush=True)
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(4, 3))
    plt.imshow(cm)
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    for (i, j), v in zip([(0,0),(0,1),(1,0),(1,1)], cm.ravel()):
        plt.text(j, i, str(v), ha="center", va="center")
    plt.tight_layout()
    fname = f"{title.replace(' ', '_')}_cm.png"
    plt.savefig(fname, dpi=160)
    plt.close()
    print(f"[{title}] Confusion matrix saved -> {fname}. Logging to MLflow...", flush=True)
    try:
        mlflow.log_artifact(fname)
    except Exception as e:
        print(f"[{title}] Warning: failed to log artifact {fname}: {e}", flush=True)

def _train_one(name, pipeline, X_train, X_test, y_train, y_test, params: dict):
    print(f"\n=== Starting run: {name} ===", flush=True)

    # Detect whether MLflow already set an environment run id (e.g., when run via `mlflow run`)
    env_run_id = os.environ.get("MLFLOW_RUN_ID") or os.environ.get("MLFLOW_PARENT_RUN_ID")
    has_env_run = bool(env_run_id)
    if has_env_run:
        print(f"[{name}] Detected environment MLflow run id: {env_run_id}. Using nested run.", flush=True)
    else:
        print(f"[{name}] No environment run detected; starting a top-level run.", flush=True)

    # Start a nested run if an outer run exists to avoid "active run ID mismatch" errors.
    with mlflow.start_run(run_name=name, nested=has_env_run) as run:
        run_id = run.info.run_id
        print(f"[{name}] MLflow run_id: {run_id}", flush=True)

        # log hyperparameters first
        print(f"[{name}] Logging params: {params}", flush=True)
        for k, v in params.items():
            try:
                mlflow.log_param(k, v)
            except Exception as e:
                print(f"[{name}] Warning: failed to log param {k}: {e}", flush=True)

        # fit (vectorization + model happen inside the pipeline)
        print(f"[{name}] Fitting pipeline (TF-IDF + model)...", flush=True)
        pipeline.fit(X_train, y_train)
        print(f"[{name}] Pipeline fit complete.", flush=True)

        print(f"[{name}] Predicting on test set...", flush=True)
        preds = pipeline.predict(X_test)
        print(f"[{name}] Prediction complete.", flush=True)

        print(f"[{name}] Computing metrics...", flush=True)
        acc = accuracy_score(y_test, preds)
        f1  = f1_score(y_test, preds)
        print(f"[{name}] accuracy={acc:.4f}, f1={f1:.4f}", flush=True)

        print(f"[{name}] Logging metrics to MLflow...", flush=True)
        try:
            mlflow.log_metric("accuracy", acc)
            mlflow.log_metric("f1_score", f1)
        except Exception as e:
            print(f"[{name}] Warning: failed to log metrics: {e}", flush=True)

        _plot_and_log_cm(y_test, preds, f"{name}")

        print(f"[{name}] Logging model to MLflow artifacts...", flush=True)
        # artifact_path=name lets us later reference runs:/<run_id>/<name>
        try:
            # input_example expects an example of the model input shape - use first test row if available
            input_example = [X_test.iloc[0]] if len(X_test) > 0 else None
            mlflow.sklearn.log_model(
                pipeline,
                artifact_path=name,
                input_example=input_example
            )
        except Exception as e:
            print(f"[{name}] Warning: failed to log model: {e}", flush=True)
        print(f"[{name}] Run complete.", flush=True)

        return {
            "name": name,
            "pipeline": pipeline,
            "accuracy": acc,
            "f1": f1,
            "run_id": run_id,
            "artifact_path": name
        }

def train_model():
    args = _parse_args()

    # Point to your tracking server (registry requires DB backend)
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    print(f"MLflow tracking URI: {MLFLOW_TRACKING_URI}", flush=True)

    # 1) Load cleaned data
    print(f"Loading data from: {DATA_PATH}", flush=True)
    df = pd.read_csv(DATA_PATH)
    print(f"Data loaded. Rows={len(df)}, columns={list(df.columns)}", flush=True)

    X = df["text_clean"]
    y = df["label"]

    print("Creating train/test split (80/20, stratified)...", flush=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Split complete. Train={len(X_train)}, Test={len(X_test)}", flush=True)

    # 2) Define two different models (params from CLI)
    lr_params = {
        "tfidf__max_features": args.tfidf_max_features_lr,
        "clf__max_iter": args.lr_max_iter
    }
    lr_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=lr_params["tfidf__max_features"])),
        ("clf", LogisticRegression(max_iter=lr_params["clf__max_iter"]))
    ])

    rf_params = {
        "tfidf__max_features": args.tfidf_max_features_rf,
        "clf__n_estimators": args.rf_n_estimators,
        "clf__max_depth": (None if args.rf_max_depth == "None" else int(args.rf_max_depth))
    }
    rf_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=rf_params["tfidf__max_features"])),
        ("clf", RandomForestClassifier(
            n_estimators=rf_params["clf__n_estimators"],
            max_depth=rf_params["clf__max_depth"],
            n_jobs=-1,
            random_state=42
        ))
    ])

    # 3) Track experiments in MLflow
    print(f"Setting MLflow experiment: {EXPERIMENT_NAME}", flush=True)
    mlflow.set_experiment(EXPERIMENT_NAME)

    results = []
    if args.model in ("lr", "both"):
        results.append(_train_one("LogisticRegression", lr_pipe, X_train, X_test, y_train, y_test, lr_params))
    if args.model in ("rf", "both"):
        results.append(_train_one("RandomForest", rf_pipe, X_train, X_test, y_train, y_test, rf_params))

    if not results:
        raise RuntimeError("No runs executed. Check --model argument.")

    # 4) Pick best by F1 (tie-breaker by accuracy)
    print("Selecting best model by F1, then accuracy...", flush=True)
    best = sorted(results, key=lambda r: (r["f1"], r["accuracy"]), reverse=True)[0]
    print(f"Best model selected: {best['name']} | acc={best['accuracy']:.4f} | f1={best['f1']:.4f}", flush=True)

    # 5) Save the best pipeline locally for the frontend
    print(f"Saving best pipeline to: {MODEL_OUT}", flush=True)
    Path(os.path.dirname(MODEL_OUT)).mkdir(parents=True, exist_ok=True)
    with open(MODEL_OUT, "wb") as f:
        pickle.dump(best["pipeline"], f)
    print("Local save complete.", flush=True)

    # 6) Register the best run in the MLflow Model Registry and move to Production
    print(f"Registering best run to Model Registry as '{MODEL_NAME}'...", flush=True)
    model_uri = f"runs:/{best['run_id']}/{best['artifact_path']}"
    try:
        reg_result = mlflow.register_model(model_uri=model_uri, name=MODEL_NAME)
    except Exception as e:
        # This commonly fails when a model registry isn't reachable or the server isn't configured for registry.
        raise RuntimeError(f"Failed to register model to Model Registry: {e}\n"
                           f"Check that your MLflow Tracking server supports Model Registry and is reachable at {MLFLOW_TRACKING_URI}")

    # give the server a moment to create the model version
    sleep(2)

    client = MlflowClient()
    try:
        client.transition_model_version_stage(
            name=MODEL_NAME,
            version=reg_result.version,
            stage="Production",
            archive_existing_versions=True
        )
    except Exception as e:
        print(f"Warning: failed to transition model version stage: {e}", flush=True)

    print(f"Registered {MODEL_NAME} v{reg_result.version} and attempted to transition to Production.", flush=True)
    print("Done.", flush=True)

if __name__ == "__main__":
    train_model()
