"""Step 1 - Inspect the dataset with Pandas and draw dataset charts.

Run:  python 01_explore_data.py            (uses real dataset if present, else sample)
      python 01_explore_data.py --data path/to/file.csv
"""
import argparse
import json
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

import config
from src.data_loader import clean_dataframe, inspect_dataset, load_dataset
from src.preprocessing import TextPreprocessor

LABEL_NAMES = {0: "Legitimate", 1: "Phishing"}
PALETTE = {"Legitimate": "#2a9d8f", "Phishing": "#e76f51"}


def top_words(texts, n=12):
    counts = Counter()
    for t in texts:
        counts.update(w for w in t.split() if w not in ENGLISH_STOP_WORDS and len(w) > 2)
    return counts.most_common(n)


def main(path):
    config.OUTPUT_DIR.mkdir(exist_ok=True)
    df = load_dataset(path)
    print(f"\nDataset: {df.attrs['source']}")

    report = inspect_dataset(df)
    print("\n--- RAW DATASET INSPECTION ---")
    print(json.dumps(report, indent=2))
    print("\nFirst 3 rows:\n", df.head(3).to_string(max_colwidth=80))

    df = clean_dataframe(df, TextPreprocessor())
    df["class"] = df["label"].map(LABEL_NAMES)
    df["length"] = df["clean_text"].str.split().str.len()
    print(f"\nAfter cleaning (drop empty/duplicate rows): {len(df)} rows")
    print(df["class"].value_counts().to_string())

    sns.set_theme(style="whitegrid")

    # 1. class balance
    plt.figure(figsize=(5, 4))
    ax = sns.countplot(data=df, x="class", hue="class", palette=PALETTE, order=["Legitimate", "Phishing"], legend=False)
    for c in ax.containers:
        ax.bar_label(c)
    plt.title("Class balance")
    plt.tight_layout()
    plt.savefig(config.OUTPUT_DIR / "class_balance.png", dpi=150)
    plt.close()

    # 2. text length
    plt.figure(figsize=(7, 4))
    cap = df["length"].quantile(0.99)
    sns.histplot(data=df[df["length"] <= cap], x="length", hue="class", palette=PALETTE,
                 bins=40, element="step", stat="density", common_norm=False)
    plt.title("Message length (words, cleaned text)")
    plt.xlabel("words")
    plt.tight_layout()
    plt.savefig(config.OUTPUT_DIR / "text_length.png", dpi=150)
    plt.close()

    # 3. common words per class
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, (lab, name) in zip(axes, LABEL_NAMES.items()):
        words = top_words(df.loc[df["label"] == lab, "clean_text"])
        ax.barh([w for w, _ in words][::-1], [c for _, c in words][::-1], color=PALETTE[name])
        ax.set_title(f"Most common words - {name}")
    plt.tight_layout()
    plt.savefig(config.OUTPUT_DIR / "common_words.png", dpi=150)
    plt.close()

    print(f"\nCharts saved in {config.OUTPUT_DIR}: class_balance.png, text_length.png, common_words.png")
    balance = df["label"].value_counts(normalize=True)
    if balance.min() < 0.4:
        print("NOTE: classes are uneven -> focus on precision / recall / F1 rather than accuracy.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    main(ap.parse_args().data)
