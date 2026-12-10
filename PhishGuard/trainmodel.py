"""Step 2 - Train + evaluate TF-IDF / Logistic Regression and save the model.

Run:  python 02_train_model.py
      python 02_train_model.py --data data/phishing_email.csv
      python 02_train_model.py --stopwords      (test stop-word removal)
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import config
from src.classifier import PhishingClassifier
from src.data_loader import clean_dataframe, inspect_dataset, load_dataset, split_data


def main(path, stopwords):
    config.OUTPUT_DIR.mkdir(exist_ok=True)
    clf = PhishingClassifier(remove_stopwords=stopwords)

    raw = load_dataset(path)
    source = raw.attrs["source"]
    inspection = inspect_dataset(raw)
    df = clean_dataframe(raw, clf.preprocessor)
    print(f"Dataset: {source}\nRows after cleaning: {len(df)} (raw {inspection['rows']})")

    train_df, test_df = split_data(df)
    print(f"Train: {len(train_df)}  Test: {len(test_df)}")

    # TF-IDF is fitted on the training set only (no data leakage)
    clf.train(train_df["clean_text"], train_df["label"])
    metrics = clf.evaluate(test_df["clean_text"], test_df["label"])

    print("\n--- TEST SET RESULTS (phishing = positive class) ---")
    for k in ("accuracy", "precision", "recall", "f1"):
        print(f"{k:>10}: {metrics[k]:.4f}")
    print("Confusion matrix:", metrics["confusion_matrix"])

    # confusion matrix chart
    cm = metrics["confusion_matrix"]
    matrix = [[cm["TN"], cm["FP"]], [cm["FN"], cm["TP"]]]
    plt.figure(figsize=(5, 4))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Pred legit", "Pred phishing"],
                yticklabels=["Actual legit", "Actual phishing"])
    plt.title("Confusion matrix (test set)")
    plt.tight_layout()
    plt.savefig(config.OUTPUT_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    # metrics bar chart
    plt.figure(figsize=(5.5, 4))
    names = ["accuracy", "precision", "recall", "f1"]
    vals = [metrics[n] for n in names]
    ax = sns.barplot(x=names, y=vals, hue=names, palette="viridis", legend=False)
    ax.set_ylim(0, 1.05)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center")
    plt.title("Model performance (test set)")
    plt.tight_layout()
    plt.savefig(config.OUTPUT_DIR / "metrics_bar.png", dpi=150)
    plt.close()

    # most influential words (Logistic Regression weights)
    phish, legit = clf.top_words(15)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    axes[0].barh([w for w, _ in phish][::-1], [c for _, c in phish][::-1], color="#e76f51")
    axes[0].set_title("Words pushing towards PHISHING")
    axes[1].barh([w for w, _ in legit][::-1], [abs(c) for _, c in legit][::-1], color="#2a9d8f")
    axes[1].set_title("Words pushing towards LEGITIMATE")
    plt.tight_layout()
    plt.savefig(config.OUTPUT_DIR / "top_words.png", dpi=150)
    plt.close()

    # review misclassified messages
    probs = clf.predict_proba_clean(test_df["clean_text"])
    review = test_df.assign(p_phishing=probs)
    review["predicted"] = (review["p_phishing"] >= clf.threshold).astype(int)
    wrong = review[review["predicted"] != review["label"]][["text", "label", "predicted", "p_phishing"]]
    wrong.to_csv(config.OUTPUT_DIR / "misclassified.csv", index=False)
    print(f"Misclassified messages: {len(wrong)} (saved to outputs/misclassified.csv)")

    # save metrics (JSON) and model (joblib)
    results = {"dataset": source, "stopwords_removed": stopwords, "inspection": inspection,
               "train_size": len(train_df), "test_size": len(test_df), "logistic_regression": metrics}
    with open(config.METRICS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    clf.save()
    print(f"\nSaved model -> {config.MODEL_PATH}\nSaved metrics -> {config.METRICS_PATH}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--stopwords", action="store_true")
    a = ap.parse_args()
    main(a.data, a.stopwords)
