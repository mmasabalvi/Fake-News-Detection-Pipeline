import os
import re
import html
import string

from flask import Flask, render_template, request, redirect, url_for, flash
import mlflow
import mlflow.pyfunc
import numpy as np

# --------------------------------------------------
# Config
# --------------------------------------------------
MODEL_NAME = os.getenv("MODEL_NAME", "FakeNewsDetector")
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")

# --------------------------------------------------
# Text cleaning – mirror preprocess_data.py
# --------------------------------------------------
_URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_MULTI_SPACE_RE = re.compile(r"\s+")
PUNCT_XLATE = str.maketrans("", "", string.punctuation)

MOJIBAKE_MAP = {
    "â€™": "'",
    "â€œ": '"',
    "â€": '"',
    "â€“": "-",
    "â€”": "-",
    "â€˜": "'",
    "â€": '"',
    "Â": " ",
    "Ã©": "é",
}

def fix_mojibake(s: str) -> str:
    if not isinstance(s, str):
        return ""
    for bad, good in MOJIBAKE_MAP.items():
        s = s.replace(bad, good)
    return s

def clean_text(text: str) -> str:
    """Same spirit as training preprocessing: unescape, fix mojibake, strip urls/html,
    lowercase, remove punctuation, collapse whitespace."""
    if not isinstance(text, str):
        return ""
    text = html.unescape(text)
    text = fix_mojibake(text)
    text = _URL_RE.sub(" ", text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = text.lower()
    text = text.translate(PUNCT_XLATE)
    text = _MULTI_SPACE_RE.sub(" ", text).strip()
    return text

# --------------------------------------------------
# Flask app + model load from MLflow Registry
# --------------------------------------------------
app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "dev-secret")  # needed for flash()

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
MODEL_URI = f"models:/{MODEL_NAME}/Production"

try:
    # Load the Production model from registry
    print(f"Loading model from MLflow Registry: {MODEL_URI}")
    model = mlflow.pyfunc.load_model(MODEL_URI)
    model_loaded_ok = True
    print("Model loaded successfully.")
except Exception as e:
    model = None
    model_loaded_ok = False
    load_error = str(e)
    print(f"Failed to load model from MLflow Registry: {load_error}")

# --------------------------------------------------
# Routes
# --------------------------------------------------
@app.route("/", methods=["GET"])
def index():
    if not model_loaded_ok:
        flash(f"Failed to load model from MLflow Registry at '{MODEL_URI}'. Error: {load_error}", "error")
    return render_template("index.html", prediction=None, input_text="")

@app.route("/predict", methods=["POST"])
def predict():
    if not model_loaded_ok:
        flash("Model not available. Check MLflow server/registry and MODEL_NAME.", "error")
        return redirect(url_for("index"))

    raw_text = request.form.get("news_text", "").strip()
    if not raw_text:
        flash("Please enter some text.", "warning")
        return redirect(url_for("index"))

    # Clean text to align with training preprocessing
    cleaned = clean_text(raw_text)
    if not cleaned:
        flash("Text became empty after cleaning. Please enter more meaningful content.", "warning")
        return redirect(url_for("index"))

    try:
        # Ensure input shape is [text], not text-as-characters
        X = [cleaned]

        # Get prediction and probabilities (for debugging)
        pred = model.predict(X)[0]

        # Not all sklearn classifiers expose predict_proba in pyfunc mode,
        # but most do – handle gracefully.
        probs = None
        try:
            # if underlying model is sklearn Pipeline, this usually works:
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(X)[0]
            elif hasattr(model._model_impl, "predict_proba"):
                probs = model._model_impl.predict_proba(X)[0]
        except Exception:
            probs = None

        if probs is not None:
            print(f"DEBUG: probs -> Fake={probs[0]:.4f}, Real={probs[1]:.4f}")
        else:
            print("DEBUG: predict_proba not available; only class prediction logged.")

        label_map = {0: "Fake", 1: "Real"}
        try:
            label = label_map.get(int(pred), str(pred))
        except Exception:
            label = str(pred)

        return render_template("index.html", prediction=label, input_text=raw_text)

    except Exception as e:
        print(f"Inference error: {e}")
        flash(f"Inference error: {e}", "error")
        return redirect(url_for("index"))

if __name__ == "__main__":
    # Example:
    #   set MLFLOW_TRACKING_URI=http://127.0.0.1:5000
    #   set MODEL_NAME=FakeNewsDetector
    #   python app/app.py
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 8000)), debug=True)
