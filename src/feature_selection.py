# feature_selection.py
# ranks the 30 features with mutual information, using the TRAINING set only
# (if the test set was included, the feature choice would already "know" the test data)
#
# run after prepare_data.py:  python src/feature_selection.py

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.feature_selection import mutual_info_classif

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_PATH = os.path.join(BASE, "data", "train.csv")
IMG_DIR = os.path.join(BASE, "images")
RESULTS_DIR = os.path.join(BASE, "results")
RANK_PATH = os.path.join(RESULTS_DIR, "feature_mi_ranking.csv")

TOP_K = 8
sns.set_theme(style="whitegrid")


def rank_features(X, y):
    mi = mutual_info_classif(X, y, random_state=42)
    return pd.Series(mi, index=X.columns).sort_values(ascending=False)


def top_features(k=TOP_K):
    # used by model.py
    return pd.read_csv(RANK_PATH)["feature"].head(k).tolist()


def main():
    train = pd.read_csv(TRAIN_PATH)
    X = train.drop(columns="diagnosis")
    y = train["diagnosis"]

    ranking = rank_features(X, y)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    ranking.rename("mutual_info").rename_axis("feature").reset_index().to_csv(RANK_PATH, index=False)

    colors = ["#4c72b0" if i < TOP_K else "#b0b0b0" for i in range(len(ranking))]
    ranking.sort_values().plot(kind="barh", figsize=(7, 9), color=colors[::-1])
    plt.xlabel("mutual information with diagnosis")
    plt.title(f"Feature ranking (training set), top {TOP_K} in blue")
    os.makedirs(IMG_DIR, exist_ok=True)
    plt.savefig(os.path.join(IMG_DIR, "feature_mi_ranking.png"), bbox_inches="tight")
    plt.close()

    print(f"top {TOP_K} features:")
    print(ranking.head(TOP_K).round(3).to_string())
    print("\nsaved", RANK_PATH)


if __name__ == "__main__":
    main()
