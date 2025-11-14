import pickle
import pandas as pd
from sklearn.metrics import classification_report
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.preprocess_data import clean_text

DATA_PATH = "./data/processed/clean_news.csv"
MODEL_OUT = "./data/models/model.pkl"

# 1) Load data and model
df = pd.read_csv(DATA_PATH)
with open(MODEL_OUT, "rb") as f:
    model = pickle.load(f)

X_full = df["text_clean"]
y = df["label"]

# 2) Headline-only input (cleaned similarly)
#    If you don't have cleaned titles saved, re-clean them:
#    df['title_clean'] = df['title'].fillna("").apply(clean_text)
# For now, assume your CSV still has a 'title' column:
df["title"] = df["title"].fillna("")
df["title_clean"] = df["title"].apply(clean_text)
X_title = df["title_clean"]

# 3) Evaluate on a subset to be fast
df_sample = df.sample(n=2000, random_state=42)
X_full_s   = df_sample["text_clean"]
X_title_s  = df_sample["title_clean"]
y_s        = df_sample["label"]

print("=== Full text performance ===")
y_pred_full = model.predict(X_full_s)
print(classification_report(y_s, y_pred_full))

print("=== Title-only performance ===")
y_pred_title = model.predict(X_title_s)
print(classification_report(y_s, y_pred_title))
