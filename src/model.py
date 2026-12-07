# model.py
# linear SVM vs RBF SVM, with all 30 features and with the top 8 (mutual information)
# - C (and gamma for RBF) tuned with 5-fold grid search on the training set
# - test set used once at the end
# - confusion matrices, ROC curves, 2D decision boundaries (PCA, just for the picture)
#
# run after feature_selection.py:  python src/model.py

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from feature_selection import top_features

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_PATH = os.path.join(BASE, "data", "train.csv")
TEST_PATH = os.path.join(BASE, "data", "test.csv")
IMG_DIR = os.path.join(BASE, "images")
RESULTS_DIR = os.path.join(BASE, "results")

sns.set_theme(style="whitegrid")

GRIDS = {
    "linear": {"svm__C": [0.01, 0.1, 1, 10, 100]},
    "rbf": {"svm__C": [0.1, 1, 10, 100], "svm__gamma": [0.001, 0.01, 0.1, 1]},
}


def svm_pipeline(kernel):
    # scaling matters a lot for SVM because it works with distances / margins
    return Pipeline([("scaler", StandardScaler()), ("svm", SVC(kernel=kernel, random_state=42))])


def scores(y_true, y_pred, y_score):
    return {"accuracy": round(accuracy_score(y_true, y_pred), 3),
            "precision": round(precision_score(y_true, y_pred), 3),
            "recall": round(recall_score(y_true, y_pred), 3),
            "f1": round(f1_score(y_true, y_pred), 3),
            "roc_auc": round(roc_auc_score(y_true, y_score), 3)}


def save(name):
    plt.savefig(os.path.join(IMG_DIR, name), bbox_inches="tight")
    plt.close()


def plot_confusion(y_test, y_pred, name, title):
    sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d", cmap="Blues",
                xticklabels=["Benign", "Malignant"], yticklabels=["Benign", "Malignant"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(title)
    save(name)


def plot_roc(y_test, curves):
    plt.figure(figsize=(6, 6))
    for label, s in curves.items():
        fpr, tpr, _ = roc_curve(y_test, s)
        plt.plot(fpr, tpr, label=f"{label} (AUC = {roc_auc_score(y_test, s):.3f})")
    plt.plot([0, 1], [0, 1], "k--", label="random guess")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("ROC curves (test set)")
    plt.legend(fontsize=8)
    save("roc_curves.png")


def plot_boundaries(X_train, y_train, params):
    # squash the 30 features into 2 with PCA so the boundary can be drawn.
    # this is only a picture: the real models use all the features
    pipe = Pipeline([("scaler", StandardScaler()), ("pca", PCA(n_components=2, random_state=42))])
    X2 = pipe.fit_transform(X_train)
    xx, yy = np.meshgrid(np.linspace(X2[:, 0].min() - 1, X2[:, 0].max() + 1, 300),
                         np.linspace(X2[:, 1].min() - 1, X2[:, 1].max() + 1, 300))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (kernel, p) in zip(axes, params.items()):
        clf = SVC(kernel=kernel, C=p["svm__C"], gamma=p.get("svm__gamma", "scale")).fit(X2, y_train)
        Z = clf.decision_function(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
        ax.contourf(xx, yy, Z > 0, alpha=0.2, cmap="coolwarm")
        ax.contour(xx, yy, Z, levels=[-1, 0, 1], linestyles=["--", "-", "--"], colors="k", linewidths=1)
        ax.scatter(X2[y_train == 0, 0], X2[y_train == 0, 1], s=12, label="benign")
        ax.scatter(X2[y_train == 1, 0], X2[y_train == 1, 1], s=12, label="malignant")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.set_title(f"{kernel} SVM (solid = boundary, dashed = margin)")
        ax.legend()
    plt.tight_layout()
    save("decision_boundaries_pca.png")


def main():
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    y_train, y_test = train["diagnosis"], test["diagnosis"]
    all_features = list(train.columns.drop("diagnosis"))
    top8 = top_features(8)

    os.makedirs(IMG_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    rows, curves, best_params, fitted = [], {}, {}, {}
    for feat_name, feats in [("all 30", all_features), ("top 8", top8)]:
        for kernel in ["linear", "rbf"]:
            search = GridSearchCV(svm_pipeline(kernel), GRIDS[kernel], cv=folds, scoring="roc_auc")
            search.fit(train[feats], y_train)
            model = search.best_estimator_

            y_score = model.decision_function(test[feats])   # distance from the boundary
            y_pred = model.predict(test[feats])
            s = scores(y_test, y_pred, y_score)
            name = f"{kernel} SVM, {feat_name} features"
            params = {k.replace("svm__", ""): v for k, v in search.best_params_.items()}
            n_sv = int(model.named_steps["svm"].n_support_.sum())

            rows.append({"model": name, "best_params": params, "cv_roc_auc": round(search.best_score_, 3),
                         "support_vectors": n_sv, **s})
            curves[name] = y_score
            fitted[name] = (model, feats)
            if feat_name == "all 30":
                best_params[kernel] = search.best_params_
            print(f"{name:<28} {params}  cv AUC {search.best_score_:.3f}  test {s}  support vectors {n_sv}")

    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(RESULTS_DIR, "test_metrics.csv"), index=False)

    for kernel in ["linear", "rbf"]:
        name = f"{kernel} SVM, all 30 features"
        model, feats = fitted[name]
        plot_confusion(y_test, model.predict(test[feats]), f"cm_{kernel}.png", name)
    plot_roc(y_test, curves)
    plot_boundaries(train[all_features], y_train, best_params)

    with open(os.path.join(RESULTS_DIR, "results.json"), "w") as f:
        json.dump({"top8_features": top8, "models": rows}, f, indent=2, default=str)
    print("\nsaved results/test_metrics.csv and results/results.json")


if __name__ == "__main__":
    main()
