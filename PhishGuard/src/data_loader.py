"""Loading, inspecting and splitting the dataset."""
import pandas as pd
from sklearn.model_selection import train_test_split

import config

LABEL_MAP = {"phishing": 1, "phishing email": 1, "spam": 1, "1": 1,
             "legitimate": 0, "safe email": 0, "ham": 0, "0": 0}


def load_dataset(path=None) -> pd.DataFrame:
    """Read a CSV and return a DataFrame with columns: text, label (1=phishing).

    Supported layouts:
      * text_combined,label            (phishing_email.csv from Kaggle)
      * subject,body,label (+others)   (CEAS_08.csv, Enron.csv, ...)
      * text,label / Email Text,Email Type
    """
    path = path or config.default_dataset_path()
    df = pd.read_csv(path)
    cols = {c.lower().strip(): c for c in df.columns}

    if "text_combined" in cols:
        text = df[cols["text_combined"]]
    elif "body" in cols:
        subject = df[cols["subject"]].fillna("") if "subject" in cols else ""
        text = subject.astype(str) + " " + df[cols["body"]].fillna("").astype(str)
    elif "text" in cols:
        text = df[cols["text"]]
    elif "email text" in cols:
        text = df[cols["email text"]]
    else:
        raise ValueError(f"Could not find a text column in {list(df.columns)}")

    label_col = cols.get("label") or cols.get("email type")
    if label_col is None:
        raise ValueError(f"Could not find a label column in {list(df.columns)}")
    label = df[label_col].astype(str).str.lower().str.strip().map(LABEL_MAP)

    out = pd.DataFrame({"text": text, "label": label})
    out.attrs["source"] = str(path)
    return out


def inspect_dataset(df: pd.DataFrame) -> dict:
    """Pandas inspection: size, class balance, missing values, duplicates."""
    return {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "class_counts": {int(k): int(v) for k, v in df["label"].value_counts(dropna=False).items()},
        "missing_text": int(df["text"].isna().sum() + (df["text"].astype(str).str.strip() == "").sum()),
        "missing_label": int(df["label"].isna().sum()),
        "duplicate_texts": int(df["text"].duplicated().sum()),
    }


def clean_dataframe(df: pd.DataFrame, preprocessor) -> pd.DataFrame:
    """Drop rows with no label / empty text, clean text, drop duplicates."""
    df = df.dropna(subset=["label"]).copy()
    df["label"] = df["label"].astype(int)
    df["clean_text"] = preprocessor.clean_many(df["text"])
    df = df[df["clean_text"].str.len() > 0]
    df = df.drop_duplicates(subset="clean_text").reset_index(drop=True)
    return df


def split_data(df: pd.DataFrame):
    """80/20 stratified split with a fixed seed. Returns train_df, test_df."""
    return train_test_split(
        df, test_size=config.TEST_SIZE, random_state=config.RANDOM_SEED,
        stratify=df["label"],
    )
