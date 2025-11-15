import os
import re
import html
import string

from flask import Flask, render_template, request, redirect, url_for, flash
import mlflow
import mlflow.pyfunc


MODEL_NAME_FULL = os.getenv("MODEL_NAME", "FakeNewsDetector")
MODEL_NAME_TITLES = MODEL_NAME_FULL + "_Titles"         
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")

WORD_THRESHOLD = 100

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
# Flask app + model loading
# --------------------------------------------------
app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "dev-secret")

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

FULL_MODEL_URI = f"models:/{MODEL_NAME_FULL}/Production"
TITLE_MODEL_URI = f"models:/{MODEL_NAME_TITLES}/Production"

print("\n=== Loading models from MLflow Registry ===")
print(f"Full-text model:   {FULL_MODEL_URI}")
print(f"Title-only model:  {TITLE_MODEL_URI}\n")

# Load full model
try:
    model_full = mlflow.pyfunc.load_model(FULL_MODEL_URI)
    model_full_ok = True
    print("Loaded full-text model OK.")
except Exception as e:
    model_full = None
    model_full_ok = False
    full_model_error = str(e)
    print(f"ERROR loading full-text model: {full_model_error}")

# Load title model
try:
    model_titles = mlflow.pyfunc.load_model(TITLE_MODEL_URI)
    model_titles_ok = True
    print("Loaded title-only model OK.")
except Exception as e:
    model_titles = None
    model_titles_ok = False
    title_model_error = str(e)
    print(f"ERROR loading title-only model: {title_model_error}")

print("====================================================\n")

# --------------------------------------------------
# Helper: choose model based on length
# --------------------------------------------------
def select_model(cleaned_text: str):
    word_count = len(cleaned_text.split())

    if word_count < WORD_THRESHOLD:
        print(f"Using TITLE-ONLY model (words={word_count})")
        return model_titles, model_titles_ok, "title"
    else:
        print(f"Using FULL-TEXT model (words={word_count})")
        return model_full, model_full_ok, "full"

# --------------------------------------------------
# Routes
# --------------------------------------------------
@app.route("/", methods=["GET"])
def index():
    if not (model_full_ok or model_titles_ok):
        flash("Error loading MLflow models. Please check MLflow server.", "error")
    return render_template("index.html", prediction=None, input_text="")

@app.route("/predict", methods=["POST"])
def predict():
    raw_text = request.form.get("news_text", "").strip()

    if not raw_text:
        flash("Please enter some text.", "warning")
        return redirect(url_for("index"))

    cleaned = clean_text(raw_text)

    if not cleaned:
        flash("Text became empty after cleaning. Add more meaningful content.", "warning")
        return redirect(url_for("index"))

    # Select appropriate model
    model, ok, model_type = select_model(cleaned)

    if not ok:
        if model_type == "title":
            flash(f"Title-only model unavailable: {title_model_error}", "error")
        else:
            flash(f"Full-text model unavailable: {full_model_error}", "error")
        return redirect(url_for("index"))

    try:
        X = [cleaned]
        pred = model.predict(X)[0]

        label_map = {0: "Fake", 1: "Real"}
        label = label_map.get(int(pred), str(pred))

        return render_template(
            "index.html",
            prediction=label,
            input_text=raw_text
        )

    except Exception as e:
        print(f"Inference error: {e}")
        flash(f"Inference error: {e}", "error")
        return redirect(url_for("index"))


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 8000)), debug=True)
