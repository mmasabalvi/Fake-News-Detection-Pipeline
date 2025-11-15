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

# ------------------------------------------------------------
# Config
# ------------------------------------------------------------
# default local path kept for backward compatibility
DEFAULT_DATA_PATH = "./data/processed/clean_news.csv"

MODEL_OUT = "./data/models/model.pkl"              # best text model (LR/RF)
MODEL_OUT_TITLES = "./data/models/model_titles.pkl"  # title-only LR

MODEL_NAME = "FakeNewsDetector"
MODEL_NAME_TITLES = MODEL_NAME + "_Titles"

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "fake-news-detection")

# candidate title column names (in order)
TITLE_COLS = ["title", "title_clean"]


# ------------------------------------------------------------
# Argparse
# ------------------------------------------------------------
def _parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="both", choices=["lr", "rf", "both"])
    p.add_argument("--tfidf-max-features-lr", type=int, default=5000)
    p.add_argument("--lr-max-iter", type=int, default=400)
    p.add_argument("--tfidf-max-features-rf", type=int, default=7000)
    p.add_argument("--rf-n-estimators", type=int, default=200)
    p.add_argument("--rf-max-depth", default="None")
    p.add_argument(
        "--data-dvc-path",
        default=None,
        help=(
            "Path to the dataset tracked by DVC "
            "(e.g. 'data/processed/clean_news.csv' or 'dvc://data/processed/clean_news.csv'). "
            "Falls back to local default path if not provided."
        ),
    )
    return p.parse_args()


# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------
def _plot_and_log_cm(y_true, y_pred, title):
    print(f"[{title}] Plotting confusion matrix...", flush=True)
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(4, 3))
    plt.imshow(cm)
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    for (i, j), v in zip([(0, 0), (0, 1), (1, 0), (1, 1)], cm.ravel()):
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
    """
    Generic training wrapper that logs params, trains, logs metrics, confusion matrix,
    and logs the model to MLflow under artifact_path=name.
    Returns a dict with run info and metrics.
    """
    print(f"\n=== Starting run: {name} ===", flush=True)

    env_run_id = os.environ.get("MLFLOW_RUN_ID") or os.environ.get("MLFLOW_PARENT_RUN_ID")
    has_env_run = bool(env_run_id)
    if has_env_run:
        print(f"[{name}] Detected environment MLflow run id: {env_run_id}. Using nested run.", flush=True)
    else:
        print(f"[{name}] No environment run detected; starting a top-level run.", flush=True)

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
        f1 = f1_score(y_test, preds)
        print(f"[{name}] accuracy={acc:.4f}, f1={f1:.4f}", flush=True)

        print(f"[{name}] Logging metrics to MLflow...", flush=True)
        try:
            mlflow.log_metric("accuracy", acc)
            mlflow.log_metric("f1_score", f1)
        except Exception as e:
            print(f"[{name}] Warning: failed to log metrics: {e}", flush=True)

        _plot_and_log_cm(y_test, preds, f"{name}")

        print(f"[{name}] Logging model to MLflow artifacts...", flush=True)
        try:
            input_example = [X_test.iloc[0]] if len(X_test) > 0 else None
            mlflow.sklearn.log_model(
                pipeline,
                artifact_path=name,
                input_example=input_example,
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
            "artifact_path": name,
        }


def _load_dataframe_using_dvc_or_local(path_ref: str | None):
    """
    Attempts to read the CSV using dvc.api.open(path) if path_ref starts with 'dvc://'.
    Otherwise falls back to direct pd.read_csv(local_path).
    """
    if path_ref is None:
        path_ref = DEFAULT_DATA_PATH

    # If using DVC path
    if path_ref.startswith("dvc://"):
        dvc_path = path_ref[len("dvc://") :]
        try:
            import dvc.api

            print(f"Attempting to open dataset from DVC path: '{dvc_path}'", flush=True)
            with dvc.api.open(path=dvc_path, repo=os.getcwd(), mode="r") as fd:
                df = pd.read_csv(fd)
            print("Loaded dataset via dvc.api.open()", flush=True)
            return df
        except Exception as e:
            print(f"Warning: dvc.api.open() failed or dvc not installed: {e}", flush=True)
            # fall back to local path (without dvc://)
            local_fallback = dvc_path
            print(f"Attempting to read dataset as local file from: '{local_fallback}'", flush=True)
            df = pd.read_csv(local_fallback)
            print("Loaded dataset via local pd.read_csv()", flush=True)
            return df
    else:
        # Direct local CSV load
        print(f"Loading dataset from local path: '{path_ref}'", flush=True)
        df = pd.read_csv(path_ref)
        print("Loaded dataset via local pd.read_csv()", flush=True)
        return df


# ------------------------------------------------------------
# Main training
# ------------------------------------------------------------
def train_model():
    args = _parse_args()

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    print(f"MLflow tracking URI: {MLFLOW_TRACKING_URI}", flush=True)

    # Load data (DVC-aware)
    print("Loading data (DVC-aware)...", flush=True)
    df = _load_dataframe_using_dvc_or_local(args.data_dvc_path)
    print(f"Data loaded. Rows={len(df)}, columns={list(df.columns)}", flush=True)

    # Check for title column to use for title-only logistic regression
    title_col = None
    for c in TITLE_COLS:
        if c in df.columns:
            title_col = c
            break
    if title_col is None:
        raise RuntimeError(
            f"None of the expected title columns {TITLE_COLS} were found in dataframe columns {list(df.columns)}."
        )

    if "text_clean" not in df.columns or "label" not in df.columns:
        raise RuntimeError("Expected 'text_clean' and 'label' in processed dataframe.")

    X_text = df["text_clean"]
    y = df["label"]

    # Prepare title column series
    X_title = df[title_col].fillna("").astype(str)

    # Use a single stratified split so text and titles align on the same rows
    print("Creating train/test split (80/20, stratified) for text & titles...", flush=True)
    idx = df.index
    train_idx, test_idx = train_test_split(
        idx, test_size=0.2, random_state=42, stratify=y
    )

    X_train = X_text.loc[train_idx]
    X_test = X_text.loc[test_idx]
    y_train = y.loc[train_idx]
    y_test = y.loc[test_idx]

    Xt_train = X_title.loc[train_idx]
    Xt_test = X_title.loc[test_idx]
    yt_train = y_train  # same indices
    yt_test = y_test

    print(
        f"Split complete. Text Train={len(X_train)}, Text Test={len(X_test)} | "
        f"Titles Train={len(Xt_train)}, Titles Test={len(Xt_test)}",
        flush=True,
    )

    # 2) Define two different models (params from CLI) for full text
    lr_params = {
        "tfidf__max_features": args.tfidf_max_features_lr,
        "clf__max_iter": args.lr_max_iter,
    }
    lr_pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=lr_params["tfidf__max_features"])),
            ("clf", LogisticRegression(max_iter=lr_params["clf__max_iter"])),
        ]
    )

    rf_params = {
        "tfidf__max_features": args.tfidf_max_features_rf,
        "clf__n_estimators": args.rf_n_estimators,
        "clf__max_depth": (
            None if args.rf_max_depth == "None" else int(args.rf_max_depth)
        ),
    }
    rf_pipe = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(max_features=rf_params["tfidf__max_features"]),
            ),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=rf_params["clf__n_estimators"],
                    max_depth=rf_params["clf__max_depth"],
                    n_jobs=-1,
                    random_state=42,
                ),
            ),
        ]
    )

    # Title-only logistic regression (always trained)
    titles_lr_params = {
        "tfidf__max_features": args.tfidf_max_features_lr,
        "clf__max_iter": args.lr_max_iter,
    }
    titles_lr_pipe = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(max_features=titles_lr_params["tfidf__max_features"]),
            ),
            ("clf", LogisticRegression(max_iter=titles_lr_params["clf__max_iter"])),
        ]
    )

    print(f"Setting MLflow experiment: {EXPERIMENT_NAME}", flush=True)
    mlflow.set_experiment(EXPERIMENT_NAME)

    results = []

    # Train main models according to args
    if args.model in ("lr", "both"):
        results.append(
            _train_one(
                "LogisticRegression",
                lr_pipe,
                X_train,
                X_test,
                y_train,
                y_test,
                lr_params,
            )
        )
    if args.model in ("rf", "both"):
        results.append(
            _train_one(
                "RandomForest",
                rf_pipe,
                X_train,
                X_test,
                y_train,
                y_test,
                rf_params,
            )
        )

    if not results:
        print(
            "No primary LR/RF runs executed due to --model argument; "
            "continuing to train title-only model.",
            flush=True,
        )

    # Train the title-only LR model ALWAYS
    titles_result = _train_one(
        "LogisticRegressionTitles",
        titles_lr_pipe,
        Xt_train,
        Xt_test,
        yt_train,
        yt_test,
        titles_lr_params,
    )

    # Save title-only model locally
    print(f"Saving title-only pipeline locally to: {MODEL_OUT_TITLES}", flush=True)
    Path(os.path.dirname(MODEL_OUT_TITLES)).mkdir(parents=True, exist_ok=True)
    try:
        with open(MODEL_OUT_TITLES, "wb") as f:
            pickle.dump(titles_result["pipeline"], f)
        print("Title-only model saved locally.", flush=True)
    except Exception as e:
        print(f"Warning: failed to save title-only model locally: {e}", flush=True)

    # Register the title-only model in the Model Registry
    print(
        f"Registering title-only run to Model Registry as '{MODEL_NAME_TITLES}'...",
        flush=True,
    )
    model_uri_titles = (
        f"runs:/{titles_result['run_id']}/{titles_result['artifact_path']}"
    )
    try:
        reg_result_titles = mlflow.register_model(
            model_uri=model_uri_titles, name=MODEL_NAME_TITLES
        )
        sleep(2)
        client = MlflowClient()
        try:
            client.transition_model_version_stage(
                name=MODEL_NAME_TITLES,
                version=reg_result_titles.version,
                stage="Production",
                archive_existing_versions=True,
            )
        except Exception as e:
            print(
                f"Warning: failed to transition title-only model version stage: {e}",
                flush=True,
            )
        print(
            f"Registered {MODEL_NAME_TITLES} v{reg_result_titles.version} "
            f"and attempted to transition to Production.",
            flush=True,
        )
    except Exception as e:
        print(
            f"Warning: failed to register title-only model to Model Registry: {e}",
            flush=True,
        )

    # If any primary results exist, pick the best by F1 then accuracy and register/save
    if results:
        print("Selecting best model by F1, then accuracy...", flush=True)
        best = sorted(results, key=lambda r: (r["f1"], r["accuracy"]), reverse=True)[0]
        print(
            f"Best model selected: {best['name']} | "
            f"acc={best['accuracy']:.4f} | f1={best['f1']:.4f}",
            flush=True,
        )

        print(f"Saving best pipeline to: {MODEL_OUT}", flush=True)
        Path(os.path.dirname(MODEL_OUT)).mkdir(parents=True, exist_ok=True)
        try:
            with open(MODEL_OUT, "wb") as f:
                pickle.dump(best["pipeline"], f)
            print("Local save complete.", flush=True)
        except Exception as e:
            print(f"Warning: failed to save best model locally: {e}", flush=True)

        print(
            f"Registering best run to Model Registry as '{MODEL_NAME}'...",
            flush=True,
        )
        model_uri = f"runs:/{best['run_id']}/{best['artifact_path']}"
        try:
            reg_result = mlflow.register_model(model_uri=model_uri, name=MODEL_NAME)
        except Exception as e:
            raise RuntimeError(
                f"Failed to register model to Model Registry: {e}\n"
                f"Check that your MLflow Tracking server supports Model Registry and is reachable at {MLFLOW_TRACKING_URI}"
            )

        # give the server a moment to create the model version
        sleep(2)

        client = MlflowClient()
        try:
            client.transition_model_version_stage(
                name=MODEL_NAME,
                version=reg_result.version,
                stage="Production",
                archive_existing_versions=True,
            )
        except Exception as e:
            print(
                f"Warning: failed to transition model version stage: {e}", flush=True
            )

        print(
            f"Registered {MODEL_NAME} v{reg_result.version} and attempted to "
            f"transition to Production.",
            flush=True,
        )
    else:
        print(
            "No primary LR/RF model was trained, so skipping best-model registration.",
            flush=True,
        )

    print("Done.", flush=True)


if __name__ == "__main__":
    train_model()
