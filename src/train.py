import os
import pickle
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
# Config
# -------------------------------------------------------------------
DATA_PATH = "./data/processed/clean_news.csv"      # adjust if different
MODEL_OUT = "./data/models/model.pkl"              # best model saved here (for your Flask app)
MODEL_NAME = "FakeNewsDetector"                    # name in MLflow Model Registry
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")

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
    mlflow.log_artifact(fname)

def _train_one(name, pipeline, X_train, X_test, y_train, y_test, params: dict):
    print(f"\n=== Starting run: {name} ===", flush=True)
    with mlflow.start_run(run_name=name) as run:
        run_id = run.info.run_id
        print(f"[{name}] MLflow run_id: {run_id}", flush=True)

        # log hyperparameters first
        print(f"[{name}] Logging params: {params}", flush=True)
        for k, v in params.items():
            mlflow.log_param(k, v)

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
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1_score", f1)

        _plot_and_log_cm(y_test, preds, f"{name}")

        print(f"[{name}] Logging model to MLflow artifacts...", flush=True)
        # artifact_path=name lets us later reference runs:/<run_id>/<name>
        mlflow.sklearn.log_model(
            pipeline,
            artifact_path=name,
            input_example=[X_test.iloc[0]]  # helps infer signature
        )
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

    # 2) Define two different models
    lr_params = {"tfidf__max_features": 5000, "clf__max_iter": 400}
    lr_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=lr_params["tfidf__max_features"])),
        ("clf", LogisticRegression(max_iter=lr_params["clf__max_iter"]))
    ])

    rf_params = {"tfidf__max_features": 7000, "clf__n_estimators": 200, "clf__max_depth": None}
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
    print("Setting MLflow experiment: fake-news-detection", flush=True)
    mlflow.set_experiment("fake-news-detection")

    results = []
    results.append(_train_one("LogisticRegression", lr_pipe, X_train, X_test, y_train, y_test, lr_params))
    results.append(_train_one("RandomForest", rf_pipe, X_train, X_test, y_train, y_test, rf_params))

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
    reg_result = mlflow.register_model(model_uri=model_uri, name=MODEL_NAME)

    # give the server a moment to create the model version
    sleep(2)

    client = MlflowClient()
    client.transition_model_version_stage(
        name=MODEL_NAME,
        version=reg_result.version,
        stage="Production",
        archive_existing_versions=True
    )
    print(f"Registered {MODEL_NAME} v{reg_result.version} and transitioned to Production.", flush=True)
    print("Done.", flush=True)

if __name__ == "__main__":
    train_model()
