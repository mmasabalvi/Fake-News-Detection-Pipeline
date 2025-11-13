import os
import re
import html
import string
import pandas as pd

# Adjust paths if you keep files under data/raw or data/processed
RAW_PATH = "../data/raw/data.csv"
PROCESSED_PATH = "../data/processed/clean_news.csv"

_URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_MULTI_SPACE_RE = re.compile(r"\s+")
PUNCT_XLATE = str.maketrans("", "", string.punctuation)

# Common mojibake fixes (not exhaustive, but covers most)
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

def _read_csv_safely(path: str) -> pd.DataFrame:
    # Try UTF-8 first, then fall back
    try:
        return pd.read_csv(path, encoding="utf-8", encoding_errors="replace", on_bad_lines="skip")
    except TypeError:
        # Older pandas doesn’t support encoding_errors; fall back simply
        return pd.read_csv(path, encoding="utf-8", error_bad_lines=False)

def preprocess():
    if not os.path.exists(RAW_PATH):
        raise FileNotFoundError(f"Raw file not found at {RAW_PATH}")

    df = _read_csv_safely(RAW_PATH)

    # Drop index-like columns created by Excel/previous exports
    to_drop = [c for c in df.columns if c.lower().startswith("unnamed")]
    if to_drop:
        df = df.drop(columns=to_drop)

    # Case-insensitive column normalization
    cols_lower = {c.lower(): c for c in df.columns}
    required = {"title", "text", "label"}
    if not required.issubset(set(cols_lower.keys())):
        raise ValueError(f"CSV must contain columns: {required}. Found: {list(df.columns)}")

    df = df.rename(columns={
        cols_lower["title"]: "title",
        cols_lower["text"]: "text",
        cols_lower["label"]: "label",
    })

    # Basic cleanup
    before = len(df)
    df = df.drop_duplicates()
    df = df.drop_duplicates(subset=["title", "text"], keep="first")

    # Handle nulls
    df["title"] = df["title"].fillna("")
    df["text"] = df["text"].fillna("")

    # Fix mojibake before merging
    df["title"] = df["title"].map(fix_mojibake)
    df["text"]  = df["text"].map(fix_mojibake)

    # Merge title + text (title helps)
    df["full_text"] = (df["title"].str.strip() + ". " + df["text"].str.strip()).str.strip()
    # If one side is empty, use the other
    empty_title = df["title"].str.strip() == ""
    empty_text  = df["text"].str.strip() == ""
    df.loc[empty_title, "full_text"] = df.loc[empty_title, "text"]
    df.loc[empty_text,  "full_text"] = df.loc[empty_text,  "title"]

    # Final clean
    df["text_clean"] = df["full_text"].map(clean_text)
    df = df[df["text_clean"].str.len() >= 5].copy()

    # Ensure labels are {0,1} with your mapping (0=fake, 1=real)
    if df["label"].dtype == object:
        map_ = {"fake": 0, "real": 1, "0": 0, "1": 1}
        df["label"] = df["label"].str.lower().map(map_)

    bad = set(df["label"].dropna().unique()) - {0, 1}
    if bad:
        raise ValueError(f"Labels must be 0/1. Found: {sorted(bad)}")
    df["label"] = df["label"].astype(int)

    out = df[["text_clean", "label", "title", "text"]].reset_index(drop=True)
    out.to_csv(PROCESSED_PATH, index=False)

    print(f"Saved {len(out)} rows to {PROCESSED_PATH} (from {before}).")
    print(out["label"].value_counts().rename({0: "fake(0)", 1: "real(1)"}))

if __name__ == "__main__":
    preprocess()
